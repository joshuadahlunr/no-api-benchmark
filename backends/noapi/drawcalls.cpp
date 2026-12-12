/// Draw-call throughput benchmark for no-api, shared by no-api/Vulkan and no-api/WebGPU.
///
/// Static geometry, objects, and roots live in MEMORY_GPU with two frames in flight paced on the queue's submission timeline.
/// Variants follow nab/tests/drawcalls.h:
/// - `native`: one root pointer per draw referencing that draw's vertices and object.
/// - `indirect`: one gpuDrawIndexedInstancedIndirect over all draws, selecting objects by firstInstance.
/// - `push` and `baseinstance`: unsupported in no-api.

#include "common.h"

#include <nab/tests/drawcalls.h>

#include <drawcalls_common_src.h>
#include <drawcalls_fs_src.h>
#include <drawcalls_noapi_src.h>
#include <drawcalls_vs_indirect_src.h>
#include <drawcalls_vs_native_src.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nab::noapi {

	namespace {

		// Must match DrawRoot in shaders/drawcalls_noapi.slang.
		struct DrawRoot {
			gpu* vertices;
			gpu* objects;
		};
		static_assert(sizeof(DrawRoot) == 16);

		struct Drawcalls final : Test {
			Context& context;
			GpuQueue* queue = nullptr;
			drawcalls::Config config;
			Frames frames;
			bool indirect = false;

			gpu* vertices = nullptr;
			gpu* indices = nullptr;
			gpu* objects = nullptr;
			gpu* roots = nullptr; // native: one DrawRoot per draw
			gpu* shared_root = nullptr; // indirect: one DrawRoot shared by every draw
			gpu* indirect_args = nullptr; // indirect: one DrawIndexedIndirect per draw

			GpuPipeline* pipeline = nullptr;
			Texture target;

			Drawcalls(Context& owner_context, const Params& params);
			~Drawcalls() override;

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			Image readback() override;
		};

	} // namespace

	static void create_buffers(Drawcalls& state);
	static void create_pipeline(Drawcalls& state);
	static void release_drawcalls_resources(Drawcalls& state);
	static void validate_invariants(const Drawcalls& state);

	std::unique_ptr<Test> create_drawcalls(Context& context, const Params& params) {
		validate_invariants(context);

		auto instance = std::make_unique<Drawcalls>(context, params);

		NAB_ASSERT(instance != nullptr, "created drawcalls test must be non-null");
		return instance;
	}

	Drawcalls::Drawcalls(Context& owner_context, const Params& params) : context(owner_context), queue(owner_context.queue), config(drawcalls::parse(params)), frames(owner_context) {
		validate_invariants(context);
		NAB_ASSERT(config.draws > 0, "drawcalls draw count must be positive");

		if (config.variant == "push") { throw Unsupported("no-api has no push constants; its per-draw data is the root pointer (variant native)"); }
		if (config.variant == "baseinstance") { throw Unsupported("no-api's direct draws take no firstInstance"); }
		indirect = config.variant == "indirect";
		if (indirect) { require_indirect(context); }

		bool committed = false;
		NAB_DEFER(if (!committed) { release_drawcalls_resources(*this); });

		create_buffers(*this);
		create_pipeline(*this);
		target = create_texture(queue, config.width, config.height, USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC);
		check_errors(context);
		committed = true;

		validate_invariants(*this);
	}

	Drawcalls::~Drawcalls() {
		validate_invariants(*this);

		release_drawcalls_resources(*this);
	}

	FrameResult Drawcalls::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		result.gpu = acquire_frame(frames, index);
		const auto start_time = std::chrono::steady_clock::now();

		GpuCommandBuffer* command_buffer = begin_frame(frames);
		const GpuColorAttachment color {
			.texture = target.texture,
			.loadOp = LOAD_OP_CLEAR,
			.storeOp = STORE_OP_STORE,
			.clearValue = { 0, 0, 0, 0 }, // drawcalls::kClearColor
		};
		const GpuRenderPassDesc pass { .colorAttachments = { &color, 1 } };
		gpuBeginRenderPass(command_buffer, pass); // sets viewport and scissor to full target
		gpuSetPipeline(command_buffer, pipeline);

		if (indirect) {
			gpuDrawIndexedInstancedIndirect(command_buffer, shared_root, shared_root, indices, indirect_args);
		} else {
			const uint32_t draw_count = config.draws;
			for (uint32_t i = 0; i < draw_count; ++i) {
				gpu* root = roots + static_cast<size_t>(i) * sizeof(DrawRoot);
				gpuDrawIndexedInstanced(command_buffer, root, root, indices, drawcalls::kIndicesPerDraw, 1);
			}
		}

		gpuEndRenderPass(command_buffer);
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();
		mark_frame_submitted(frames);

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Drawcalls::drain() {
		validate_invariants(*this);

		return drain_frames(frames);
	}

	Image Drawcalls::readback() {
		validate_invariants(*this);

		return read_texture(context, target);
	}

	// --- helpers ---

	static void create_buffers(Drawcalls& state) {
		NAB_ASSERT(state.queue != nullptr, "drawcalls queue must be non-null");
		NAB_ASSERT(state.config.draws > 0, "drawcalls draw count must be positive");

		const std::vector<float> host_vertices = drawcalls::make_vertices(state.config);
		const std::vector<uint32_t> host_indices = drawcalls::make_indices();
		const std::vector<drawcalls::Object> host_objects = drawcalls::make_objects(state.config);
		std::vector<drawcalls::DrawIndexedIndirect> indirect_commands;
		std::vector<DrawRoot> host_roots;
		DrawRoot single_root { };

		UploadBatch batch { .queue = state.queue };
		state.vertices = batch_add_buffer(batch, host_vertices.data(), host_vertices.size() * sizeof(float));
		state.indices = batch_add_buffer(batch, host_indices.data(), host_indices.size() * sizeof(uint32_t));
		state.objects = batch_add_buffer(batch, host_objects.data(), host_objects.size() * sizeof(drawcalls::Object));
		if (state.indirect) {
			single_root = { state.vertices, state.objects };
			state.shared_root = batch_add_buffer(batch, &single_root, sizeof(single_root));
			indirect_commands = drawcalls::make_indirect(state.config);
			// no-api draws every struct up to the allocation end, so size matches draw count exactly.
			state.indirect_args = batch_add_buffer(batch, indirect_commands.data(), indirect_commands.size() * sizeof(drawcalls::DrawIndexedIndirect));
		} else {
			host_roots.resize(state.config.draws);
			for (uint32_t i = 0; i < state.config.draws; ++i) {
				host_roots[i] = {
					state.vertices + static_cast<size_t>(i) * drawcalls::kVerticesPerDraw * 2 * sizeof(float),
					state.objects + static_cast<size_t>(i) * sizeof(drawcalls::Object),
				};
			}
			state.roots = batch_add_buffer(batch, host_roots.data(), host_roots.size() * sizeof(DrawRoot));
		}
		batch_flush(batch);

		NAB_ASSERT(state.vertices != nullptr, "uploaded drawcalls vertex buffer must be non-null");
		NAB_ASSERT(state.indices != nullptr, "uploaded drawcalls index buffer must be non-null");
		NAB_ASSERT(state.objects != nullptr, "uploaded drawcalls object buffer must be non-null");
	}

	static void create_pipeline(Drawcalls& state) {
		NAB_ASSERT(state.queue != nullptr, "drawcalls queue must be non-null");

		// Re-registering replaces existing modules, so per-test registration stays safe.
		add_module("drawcalls_common", embedded(drawcalls_common_src));
		add_module("drawcalls_noapi", embedded(drawcalls_noapi_src));

		const GpuColorTarget color_target { .format = FORMAT_RGBA8_UNORM };
		const GpuRasterDesc descriptor {
			.topology = TOPOLOGY_TRIANGLE_LIST,
			.cull = CULL_NONE,
			.colorTargets = { &color_target, 1 },
		};
		const std::string_view vertex_source = state.indirect ? embedded(drawcalls_vs_indirect_src) : embedded(drawcalls_vs_native_src);
		state.pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(vertex_source), slang_bytes(embedded(drawcalls_fs_src)), descriptor);
		if (state.pipeline == nullptr) { throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)"); }

		NAB_ASSERT(state.pipeline != nullptr, "created drawcalls pipeline must be non-null");
	}

	static void release_drawcalls_resources(Drawcalls& state) {
		NAB_ASSERT(state.queue != nullptr, "drawcalls queue must be non-null during teardown");

		gpuWaitIdleEXT(state.queue);
		if (state.pipeline != nullptr) {
			gpuFreePipeline(state.queue, state.pipeline);
			state.pipeline = nullptr;
		}
		free_texture(state.queue, state.target);
		for (gpu** allocation : { &state.vertices, &state.indices, &state.objects, &state.roots, &state.shared_root, &state.indirect_args }) {
			if (*allocation != nullptr) {
				gpuFree(state.queue, *allocation);
				*allocation = nullptr;
			}
		}

		NAB_ASSERT(state.pipeline == nullptr, "released drawcalls pipeline must be null");
		NAB_ASSERT(state.vertices == nullptr, "released drawcalls vertex buffer must be null");
	}

	static void validate_invariants(const Drawcalls& state) {
		noapi::validate_invariants(state.context);
		noapi::validate_invariants(state.frames);
		noapi::validate_invariants(state.target);
		NAB_ASSERT(state.queue == state.context.queue, "drawcalls queue must match context queue");
		NAB_ASSERT(state.pipeline != nullptr, "drawcalls pipeline must be created");
		NAB_ASSERT(state.vertices != nullptr, "drawcalls vertex buffer must be allocated");
		NAB_ASSERT(state.indices != nullptr, "drawcalls index buffer must be allocated");
		NAB_ASSERT(state.objects != nullptr, "drawcalls object buffer must be allocated");
		NAB_ASSERT(!state.indirect || state.shared_root != nullptr, "indirect variant requires shared root");
		NAB_ASSERT(!state.indirect || state.indirect_args != nullptr, "indirect variant requires indirect arguments");
		NAB_ASSERT(state.indirect || state.roots != nullptr, "native variant requires per-draw roots");
	}

} // namespace nab::noapi
