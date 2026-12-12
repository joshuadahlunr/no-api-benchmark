/// Graphics microbenchmarks for no-api (binding_changes and postprocess), shared by no-api/Vulkan and no-api/WebGPU.
///
/// binding_changes puts all textures in one heap bound once per frame and carries the draw's texture index inside its root data, so only pipeline switches call gpuSetPipeline.
/// postprocess chains fullscreen render passes whose fragment roots name the sampled target by heap index, separated by stage-only gpuBarrier calls.

#include "common.h"

#include <nab/tests/binding_changes.h>
#include <nab/tests/postprocess.h>

#include <binding_changes_noapi_src.h>
#include <drawcalls_common_src.h>
#include <drawcalls_noapi_src.h>
#include <nab_common_src.h>
#include <postprocess_common_src.h>
#include <postprocess_noapi_src.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::noapi {

	static constexpr const char* kBindingVertex = R"slang(
import noapi;
import binding_changes_noapi;
[shader("vertex")]
DrawcallsVaryings vertexMain(uint vertex : SV_VertexID) {
	let root = *gpuVertexData<BindingRoot>();
	return drawcallsVertex(*root.objects, root.vertices[int(vertex)]);
}
)slang";

	static constexpr const char* kBindingFragment = R"slang(
import noapi;
import binding_changes_noapi;
static const uint kPipeline = {}u;
[shader("fragment")]
float4 fragmentMain(DrawcallsVaryings v) : SV_Target {{
	return bindingChangesColor(v.color, gpuFragmentData<BindingRoot>()[0].texture, kPipeline);
}}
)slang";

	static constexpr const char* kPostVertex = R"slang(
import noapi;
import postprocess_noapi;
[shader("vertex")]
FullscreenVaryings vertexMain(uint vertex : SV_VertexID) { return fullscreenVertex(vertex); }
)slang";

	static constexpr const char* kPostPattern = R"slang(
import noapi;
import postprocess_noapi;
[shader("fragment")]
float4 fragmentMain(FullscreenVaryings v) : SV_Target { return postPattern(v.position); }
)slang";

	static constexpr const char* kPostStep = R"slang(
import noapi;
import postprocess_noapi;
[shader("fragment")]
float4 fragmentMain(FullscreenVaryings v) : SV_Target { return postSampleStep(v.position); }
)slang";

	namespace {

		// Must match BindingRoot in shaders/binding_changes_noapi.slang.
		struct BindingRoot {
			gpu* vertices;
			gpu* objects;
			uint32_t texture;
			uint32_t padding;
		};
		static_assert(sizeof(BindingRoot) == 24);

		struct BindingChanges final : Test {
			Context& context;
			GpuQueue* queue = nullptr;
			binding_changes::Config config;
			Frames frames;
			std::vector<void*> owned;
			gpu* vertices = nullptr;
			gpu* indices = nullptr;
			gpu* objects = nullptr;
			gpu* roots = nullptr;
			gpu* heap = nullptr;
			std::vector<Texture> textures;
			Texture target;
			std::vector<GpuPipeline*> pipelines;

			BindingChanges(Context& owner_context, const Params& params);
			~BindingChanges() override;

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			Image readback() override;
		};

		// Must match PostRoot in shaders/postprocess_noapi.slang.
		struct PostRoot {
			uint32_t source;
			uint32_t width;
			uint32_t height;
			uint32_t padding;
		};
		static_assert(sizeof(PostRoot) == 16);

		struct Postprocess final : Test {
			Context& context;
			GpuQueue* queue = nullptr;
			postprocess::Config config;
			Frames frames;
			std::vector<void*> owned;
			std::array<Texture, 2> targets { };
			gpu* heap = nullptr;
			gpu* indices = nullptr;
			gpu* roots = nullptr;
			GpuPipeline* pattern_pipeline = nullptr;
			GpuPipeline* step_pipeline = nullptr;

			Postprocess(Context& owner_context, const Params& params);
			~Postprocess() override;

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			Image readback() override;
		};

	} // namespace

	static void setup_binding_resources(BindingChanges& state);
	static void create_binding_pipelines(BindingChanges& state);
	static void release_binding_resources(BindingChanges& state);
	static void validate_invariants(const BindingChanges& state);

	static void setup_postprocess_resources(Postprocess& state);
	static void create_postprocess_pipelines(Postprocess& state);
	static void release_postprocess_resources(Postprocess& state);
	static void validate_invariants(const Postprocess& state);

	std::unique_ptr<Test> create_binding_changes(Context& context, const Params& params) {
		validate_invariants(context);

		auto instance = std::make_unique<BindingChanges>(context, params);

		NAB_ASSERT(instance != nullptr, "created binding_changes test must be non-null");
		return instance;
	}

	std::unique_ptr<Test> create_postprocess(Context& context, const Params& params) {
		validate_invariants(context);

		auto instance = std::make_unique<Postprocess>(context, params);

		NAB_ASSERT(instance != nullptr, "created postprocess test must be non-null");
		return instance;
	}

	BindingChanges::BindingChanges(Context& owner_context, const Params& params) : context(owner_context), queue(owner_context.queue), config(binding_changes::parse(params)), frames(owner_context) {
		validate_invariants(context);
		NAB_ASSERT(config.distinct > 0, "binding_changes distinct count must be positive");

		bool committed = false;
		NAB_DEFER(if (!committed) { release_binding_resources(*this); });

		setup_binding_resources(*this);
		create_binding_pipelines(*this);
		check_errors(context);
		committed = true;

		validate_invariants(*this);
	}

	BindingChanges::~BindingChanges() {
		validate_invariants(*this);

		release_binding_resources(*this);
	}

	FrameResult BindingChanges::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		result.gpu = acquire_frame(frames, index);
		const auto start_time = std::chrono::steady_clock::now();

		GpuCommandBuffer* command_buffer = begin_frame(frames);
		gpuSetActiveTextureHeapPtr(command_buffer, heap);
		gpuSetEnabledSamplersEXT(command_buffer, { &kNearest, 1 });
		const GpuColorAttachment color {
			.texture = target.texture,
			.loadOp = LOAD_OP_CLEAR,
			.storeOp = STORE_OP_STORE,
			.clearValue = { 0, 0, 0, 0 },
		};
		const GpuRenderPassDesc pass { .colorAttachments = { &color, 1 } };
		gpuBeginRenderPass(command_buffer, pass);
		uint32_t bound = UINT32_MAX;
		for (uint32_t i = 0; i < config.grid.draws; ++i) {
			const uint32_t pipeline_index = binding_changes::pipeline_of(config, i);
			if (pipeline_index != bound) {
				gpuSetPipeline(command_buffer, pipelines[pipeline_index]);
				bound = pipeline_index;
			}
			gpu* root = roots + static_cast<size_t>(i) * sizeof(BindingRoot);
			gpuDrawIndexedInstanced(command_buffer, root, root, indices, drawcalls::kIndicesPerDraw, 1);
		}
		gpuEndRenderPass(command_buffer);
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();
		mark_frame_submitted(frames);

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> BindingChanges::drain() {
		validate_invariants(*this);

		return drain_frames(frames);
	}

	Image BindingChanges::readback() {
		validate_invariants(*this);

		return read_texture(context, target);
	}

	Postprocess::Postprocess(Context& owner_context, const Params& params) : context(owner_context), queue(owner_context.queue), config(postprocess::parse(params)), frames(owner_context) {
		validate_invariants(context);
		NAB_ASSERT(config.passes > 0, "postprocess pass count must be positive");

		bool committed = false;
		NAB_DEFER(if (!committed) { release_postprocess_resources(*this); });

		setup_postprocess_resources(*this);
		create_postprocess_pipelines(*this);
		check_errors(context);
		committed = true;

		validate_invariants(*this);
	}

	Postprocess::~Postprocess() {
		validate_invariants(*this);

		release_postprocess_resources(*this);
	}

	FrameResult Postprocess::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		result.gpu = acquire_frame(frames, index);
		const auto start_time = std::chrono::steady_clock::now();

		GpuCommandBuffer* command_buffer = begin_frame(frames);
		gpuSetActiveTextureHeapPtr(command_buffer, heap);
		gpuSetEnabledSamplersEXT(command_buffer, { &kNearest, 1 });
		for (uint32_t pass_index = 0; pass_index < config.passes; ++pass_index) {
			const uint32_t target_index = pass_index % 2;
			// Synchronize color output and fragment sampling between ping-pong passes.
			gpuBarrier(command_buffer, STAGE_RASTER_COLOR_OUT | STAGE_PIXEL_SHADER, STAGE_PIXEL_SHADER | STAGE_RASTER_COLOR_OUT);
			const GpuColorAttachment color {
				.texture = targets[target_index].texture,
				.loadOp = LOAD_OP_DONT_CARE,
				.storeOp = STORE_OP_STORE,
			};
			const GpuRenderPassDesc pass { .colorAttachments = { &color, 1 } };
			gpuBeginRenderPass(command_buffer, pass);
			gpuSetPipeline(command_buffer, pass_index == 0 ? pattern_pipeline : step_pipeline);
			gpu* root = roots + static_cast<size_t>(target_index) * sizeof(PostRoot);
			gpuDrawIndexedInstanced(command_buffer, root, root, indices, 3, 1);
			gpuEndRenderPass(command_buffer);
		}
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();
		mark_frame_submitted(frames);

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Postprocess::drain() {
		validate_invariants(*this);

		return drain_frames(frames);
	}

	Image Postprocess::readback() {
		validate_invariants(*this);

		return read_texture(context, targets[postprocess::final_target(config)]);
	}

	// --- helpers ---

	static void setup_binding_resources(BindingChanges& state) {
		NAB_ASSERT(state.queue != nullptr, "binding_changes queue must be non-null");
		NAB_ASSERT(state.config.distinct > 0, "binding_changes distinct count must be positive");

		const drawcalls::Config& grid = state.config.grid;
		const std::vector<float> vertices_host = drawcalls::make_vertices(grid);
		const std::vector<uint32_t> indices_host = drawcalls::make_indices();
		const std::vector<drawcalls::Object> objects_host = drawcalls::make_objects(grid);
		std::vector<std::vector<uint32_t>> texels(state.config.distinct);
		std::vector<BindingRoot> host_roots(grid.draws);

		GpuTextureDescriptor* host_heap = alloc_descriptor_heap(state.context, state.config.distinct);
		state.owned.push_back(host_heap);

		UploadBatch batch { .queue = state.queue };
		state.vertices = batch_add_buffer(batch, vertices_host.data(), vertices_host.size() * sizeof(float));
		state.indices = batch_add_buffer(batch, indices_host.data(), indices_host.size() * sizeof(uint32_t));
		state.objects = batch_add_buffer(batch, objects_host.data(), objects_host.size() * sizeof(drawcalls::Object));
		for (uint32_t i = 0; i < grid.draws; ++i) {
			host_roots[i] = {
				state.vertices + static_cast<size_t>(i) * drawcalls::kVerticesPerDraw * 2 * sizeof(float),
				state.objects + static_cast<size_t>(i) * sizeof(drawcalls::Object),
				binding_changes::texture_of(state.config, i),
				0,
			};
		}
		state.roots = batch_add_buffer(batch, host_roots.data(), host_roots.size() * sizeof(BindingRoot));

		state.textures.reserve(state.config.distinct);
		for (uint32_t i = 0; i < state.config.distinct; ++i) {
			const Texture texture = create_texture(state.queue, binding_changes::kTextureSize, binding_changes::kTextureSize, USAGE_SAMPLED | USAGE_TRANSFER_DST);
			texels[i] = binding_changes::make_texture(i);
			batch_add_texture(batch, texture, 0, texels[i].data(), texels[i].size() * sizeof(uint32_t));
			host_heap[i] = gpuTextureViewDescriptor(state.queue, texture.texture, GpuViewDesc { });
			state.textures.push_back(texture);
		}
		batch_flush(batch);
		state.heap = gpuHostToDevicePointer(state.queue, host_heap);
		gpuSyncMemoryEXT(state.queue, state.heap);
		state.target = create_texture(state.queue, grid.width, grid.height, USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC);

		NAB_ASSERT(state.heap != nullptr, "binding_changes descriptor heap device pointer must be non-null");
		NAB_ASSERT(state.textures.size() == state.config.distinct, "binding_changes texture count must match distinct");
	}

	static void create_binding_pipelines(BindingChanges& state) {
		NAB_ASSERT(state.queue != nullptr, "binding_changes queue must be non-null");
		NAB_ASSERT(state.config.distinct > 0, "binding_changes distinct count must be positive");

		add_module("nab_common", embedded(nab_common_src));
		add_module("drawcalls_common", embedded(drawcalls_common_src));
		add_module("drawcalls_noapi", embedded(drawcalls_noapi_src));
		add_module("binding_changes_noapi", embedded(binding_changes_noapi_src));
		const GpuColorTarget color { .format = FORMAT_RGBA8_UNORM };
		const GpuRasterDesc descriptor {
			.topology = TOPOLOGY_TRIANGLE_LIST,
			.cull = CULL_NONE,
			.colorTargets = { &color, 1 },
		};
		state.pipelines.reserve(state.config.distinct);
		for (uint32_t i = 0; i < state.config.distinct; ++i) {
			const std::string fragment = std::vformat(kBindingFragment, std::make_format_args(i));
			GpuPipeline* pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kBindingVertex), slang_bytes(fragment), descriptor);
			if (pipeline == nullptr) { throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)"); }
			state.pipelines.push_back(pipeline);
		}

		NAB_ASSERT(state.pipelines.size() == state.config.distinct, "binding_changes pipeline count must match distinct");
	}

	static void release_binding_resources(BindingChanges& state) {
		NAB_ASSERT(state.queue != nullptr, "binding_changes queue must be non-null during teardown");

		gpuWaitIdleEXT(state.queue);
		for (GpuPipeline* pipeline : state.pipelines) {
			if (pipeline != nullptr) { gpuFreePipeline(state.queue, pipeline); }
		}
		state.pipelines.clear();
		for (Texture& texture : state.textures) { free_texture(state.queue, texture); }
		state.textures.clear();
		free_texture(state.queue, state.target);
		for (gpu** allocation : { &state.vertices, &state.indices, &state.objects, &state.roots }) {
			if (*allocation != nullptr) {
				gpuFree(state.queue, *allocation);
				*allocation = nullptr;
			}
		}
		for (void* pointer : state.owned) {
			if (pointer != nullptr) { gpuFree(state.queue, pointer); }
		}
		state.owned.clear();
		state.heap = nullptr;

		NAB_ASSERT(state.pipelines.empty(), "released binding_changes pipelines must be empty");
		NAB_ASSERT(state.textures.empty(), "released binding_changes textures must be empty");
	}

	static void validate_invariants(const BindingChanges& state) {
		noapi::validate_invariants(state.context);
		noapi::validate_invariants(state.frames);
		noapi::validate_invariants(state.target);
		NAB_ASSERT(state.queue == state.context.queue, "binding_changes queue must match context queue");
		NAB_ASSERT(state.vertices != nullptr, "binding_changes vertex buffer must be allocated");
		NAB_ASSERT(state.indices != nullptr, "binding_changes index buffer must be allocated");
		NAB_ASSERT(state.objects != nullptr, "binding_changes object buffer must be allocated");
		NAB_ASSERT(state.roots != nullptr, "binding_changes roots buffer must be allocated");
		NAB_ASSERT(state.heap != nullptr, "binding_changes descriptor heap must be allocated");
		NAB_ASSERT(state.textures.size() == state.config.distinct, "binding_changes texture count must match distinct");
		NAB_ASSERT(state.pipelines.size() == state.config.distinct, "binding_changes pipeline count must match distinct");
	}

	static void setup_postprocess_resources(Postprocess& state) {
		NAB_ASSERT(state.queue != nullptr, "postprocess queue must be non-null");
		NAB_ASSERT(state.config.width > 0, "postprocess target width must be positive");
		NAB_ASSERT(state.config.height > 0, "postprocess target height must be positive");

		for (Texture& target : state.targets) { target = create_texture(state.queue, state.config.width, state.config.height, USAGE_COLOR_ATTACHMENT | USAGE_SAMPLED | USAGE_TRANSFER_SRC); }
		GpuTextureDescriptor* host_heap = alloc_descriptor_heap(state.context, state.targets.size());
		state.owned.push_back(host_heap);
		for (uint32_t i = 0; i < state.targets.size(); ++i) { host_heap[i] = gpuTextureViewDescriptor(state.queue, state.targets[i].texture, GpuViewDesc { }); }
		state.heap = gpuHostToDevicePointer(state.queue, host_heap);
		gpuSyncMemoryEXT(state.queue, state.heap);

		const std::array<uint32_t, 3> host_indices = { 0, 1, 2 };
		// Pass p samples target (p + 1) % 2 written by pass p - 1.
		const std::array<PostRoot, 2> host_roots = { {
			{ 1, state.config.width, state.config.height, 0 },
			{ 0, state.config.width, state.config.height, 0 },
		} };
		UploadBatch batch { .queue = state.queue };
		state.indices = batch_add_buffer(batch, host_indices.data(), sizeof(host_indices));
		state.roots = batch_add_buffer(batch, host_roots.data(), sizeof(host_roots));
		batch_flush(batch);

		NAB_ASSERT(state.heap != nullptr, "postprocess descriptor heap must be allocated");
		NAB_ASSERT(state.indices != nullptr, "postprocess index buffer must be allocated");
		NAB_ASSERT(state.roots != nullptr, "postprocess roots buffer must be allocated");
	}

	static void create_postprocess_pipelines(Postprocess& state) {
		NAB_ASSERT(state.queue != nullptr, "postprocess queue must be non-null");

		add_module("nab_common", embedded(nab_common_src));
		add_module("postprocess_common", embedded(postprocess_common_src));
		add_module("postprocess_noapi", embedded(postprocess_noapi_src));
		const GpuColorTarget color { .format = FORMAT_RGBA8_UNORM };
		const GpuRasterDesc descriptor {
			.topology = TOPOLOGY_TRIANGLE_LIST,
			.cull = CULL_NONE,
			.colorTargets = { &color, 1 },
		};
		state.pattern_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kPostVertex), slang_bytes(kPostPattern), descriptor);
		state.step_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kPostVertex), slang_bytes(kPostStep), descriptor);
		if (state.pattern_pipeline == nullptr || state.step_pipeline == nullptr) { throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)"); }

		NAB_ASSERT(state.pattern_pipeline != nullptr, "postprocess pattern pipeline must be created");
		NAB_ASSERT(state.step_pipeline != nullptr, "postprocess step pipeline must be created");
	}

	static void release_postprocess_resources(Postprocess& state) {
		NAB_ASSERT(state.queue != nullptr, "postprocess queue must be non-null during teardown");

		gpuWaitIdleEXT(state.queue);
		for (GpuPipeline** pipeline : { &state.pattern_pipeline, &state.step_pipeline }) {
			if (*pipeline != nullptr) {
				gpuFreePipeline(state.queue, *pipeline);
				*pipeline = nullptr;
			}
		}
		for (Texture& target : state.targets) { free_texture(state.queue, target); }
		for (gpu** allocation : { &state.indices, &state.roots }) {
			if (*allocation != nullptr) {
				gpuFree(state.queue, *allocation);
				*allocation = nullptr;
			}
		}
		for (void* pointer : state.owned) {
			if (pointer != nullptr) { gpuFree(state.queue, pointer); }
		}
		state.owned.clear();
		state.heap = nullptr;

		NAB_ASSERT(state.pattern_pipeline == nullptr, "released postprocess pattern pipeline must be null");
		NAB_ASSERT(state.step_pipeline == nullptr, "released postprocess step pipeline must be null");
	}

	static void validate_invariants(const Postprocess& state) {
		noapi::validate_invariants(state.context);
		noapi::validate_invariants(state.frames);
		for (const Texture& target : state.targets) { noapi::validate_invariants(target); }
		NAB_ASSERT(state.queue == state.context.queue, "postprocess queue must match context queue");
		NAB_ASSERT(state.heap != nullptr, "postprocess descriptor heap must be allocated");
		NAB_ASSERT(state.indices != nullptr, "postprocess index buffer must be allocated");
		NAB_ASSERT(state.roots != nullptr, "postprocess roots buffer must be allocated");
		NAB_ASSERT(state.pattern_pipeline != nullptr, "postprocess pattern pipeline must be created");
		NAB_ASSERT(state.step_pipeline != nullptr, "postprocess step pipeline must be created");
	}

} // namespace nab::noapi
