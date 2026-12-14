/// NoGraphicsAPI drawcalls, matching its cube example: vertices are pulled through a root pointer, indices are a GpuRange, and each draw takes a root pointer.
///
/// GPU-read geometry and objects live in a gpu_only heap uploaded via Uploader; CPU-written roots live in a cpu_visible heap written in place.
/// Variants:
/// - `native`: one root per draw, built once at setup pointing to that draw's object.
/// - `push`: one root per draw written into this frame's BumpAllocator while recording, standing in for push constants.
/// - `baseinstance`: one shared root with the object index passed as firstInstance.
/// - `indirect`: one shared root with a single draw_indexed_indirect over every draw.

#include "tests.h"

#include <nab/tests/drawcalls.h>

#include <NoGraphicsAPIUtility/bump_allocator.hpp>

#include <drawcalls_fsMain.h>
#include <drawcalls_vsInstance.h>
#include <drawcalls_vsNative.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace nab::nga {

	namespace {

		// Must match DrawRoot in shaders/drawcalls.slang.
		struct DrawRoot {
			const float* vertices;
			const drawcalls::Object* objects;
		};
		static_assert(sizeof(DrawRoot) == 16);

	} // namespace

	enum class DrawVariant {
		NATIVE,
		PUSH,
		BASE_INSTANCE,
		INDIRECT,
	};

	struct Drawcalls final : Test {
		Context& context;
		drawcalls::Config config { };
		Frames frames { };
		HeapPool gpu_pool { };
		HeapPool cpu_pool { };
		TexturePool texture_pool { };
		gpu::GpuRange vertices { };
		gpu::GpuRange indices { };
		gpu::GpuRange objects { };
		gpu::GpuRange indirect_arguments { };
		std::array<gpu::GpuCpuRange<gpu::byte>, kFramesInFlight> frame_roots { };
		const gpu::byte* roots_gpu = nullptr;
		gpu::Texture* target = nullptr;
		gpu::RenderView* target_view = nullptr;
		gpu::PSO* pipeline = nullptr;
		DrawVariant variant = DrawVariant::NATIVE;

		explicit Drawcalls(Context& owner_context) : context(owner_context) { }
		~Drawcalls() override;
		FrameResult frame(uint64_t index) override;
		std::vector<GpuSample> drain() override;
		nab::Image readback() override;
	};

	static void destroy_drawcalls(Drawcalls& state);
	static void validate_invariants(const Drawcalls& state);
	static void record_draw_variant(const Drawcalls& state, gpu::CommandBuffer* commands);
	[[nodiscard]] static DrawVariant parse_draw_variant(const std::string& variant_name);
	static void upload_draw_buffers(Drawcalls& state);
	static void build_draw_roots(Drawcalls& state);
	static void create_draw_target_and_pipeline(Drawcalls& state);

	std::unique_ptr<Test> create_drawcalls(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<Drawcalls>(context);
		test->config = drawcalls::parse(params);
		test->variant = parse_draw_variant(test->config.variant);
		test->frames = create_frames(context);
		test->gpu_pool = create_heap_pool(context.device, gpu::MemoryType::gpu_only);
		test->cpu_pool = create_heap_pool(context.device, gpu::MemoryType::cpu_visible);
		test->texture_pool = create_texture_pool(context.device, 64ull << 20);

		upload_draw_buffers(*test);
		build_draw_roots(*test);
		create_draw_target_and_pipeline(*test);
		check_errors("drawcalls setup");

		validate_invariants(*test);
		return test;
	}

	Drawcalls::~Drawcalls() { destroy_drawcalls(*this); }

	FrameResult Drawcalls::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> sample = acquire_frame(frames, index)) { result.gpu.push_back(*sample); }
		const auto start_time = std::chrono::steady_clock::now();

		gpu::CommandBuffer* const commands = begin_frame(frames);
		// Order against the previous frame's writes to the same target.
		gpu::barrier(commands, gpu::Stage::color_output, gpu::Access::color_write, gpu::Stage::color_output, gpu::Access::color_write);
		const gpu::ColorAttachment color { .render_view = target_view, .load = gpu::LoadOp::clear, .clear = { 0, 0, 0, 0 } }; // drawcalls::kClearColor
		gpu::begin_render_pass(commands, { .colors = { &color, 1 } });
		gpu::bind_pso(commands, pipeline);
		record_draw_variant(*this, commands);
		gpu::end_render_pass(commands);
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured drawcalls frame CPU time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Drawcalls::drain() {
		validate_invariants(*this);

		return drain_frames(frames);
	}

	nab::Image Drawcalls::readback() {
		validate_invariants(*this);

		return read_texture(context, target, config.width, config.height);
	}

	// --- helpers ---

	static void destroy_drawcalls(Drawcalls& state) {
		finish_context(state.context);
		if (state.pipeline != nullptr) {
			gpu::destroy_pso(state.pipeline);
			state.pipeline = nullptr;
		}
		if (state.target_view != nullptr) {
			gpu::destroy_render_view(state.target_view);
			state.target_view = nullptr;
		}
		destroy_texture_pool(state.texture_pool);
		destroy_heap_pool(state.cpu_pool);
		destroy_heap_pool(state.gpu_pool);
		destroy_frames(state.frames);

		NAB_ASSERT(state.pipeline == nullptr, "destroyed drawcalls pipeline must be null");
		NAB_ASSERT(state.target_view == nullptr, "destroyed drawcalls render view must be null");
	}

	static void validate_invariants(const Drawcalls& state) {
		nga::validate_invariants(state.context);
		nga::validate_invariants(state.frames);
		nga::validate_invariants(state.gpu_pool);
		nga::validate_invariants(state.cpu_pool);
		nga::validate_invariants(state.texture_pool);
		NAB_ASSERT(state.config.draws > 0, "drawcalls draw count must be positive");
		NAB_ASSERT(state.vertices.gpu != nullptr, "vertex buffer GPU address must be non-null");
		NAB_ASSERT(state.indices.gpu != nullptr, "index buffer GPU address must be non-null");
		NAB_ASSERT(state.objects.gpu != nullptr, "object buffer GPU address must be non-null");
		NAB_ASSERT(state.target != nullptr, "drawcalls render target must be non-null");
		NAB_ASSERT(state.target_view != nullptr, "drawcalls render view must be non-null");
		NAB_ASSERT(state.pipeline != nullptr, "drawcalls graphics PSO must be non-null");
		NAB_ASSERT(state.variant == DrawVariant::PUSH || state.roots_gpu != nullptr, "non-push variants require static root GPU pointer");
		NAB_ASSERT(state.variant != DrawVariant::INDIRECT || state.indirect_arguments.gpu != nullptr, "indirect variant requires indirect argument buffer");
	}

	static void record_draw_variant(const Drawcalls& state, gpu::CommandBuffer* commands) {
		NAB_ASSERT(commands != nullptr, "draw recording requires a command buffer");
		NAB_ASSERT(state.config.draws > 0, "draw recording requires positive draw count");

		const uint32_t draw_count = state.config.draws;
		const gpu::GpuRange index_range = state.indices;
		// clang-format off
		switch (state.variant) {
		break; case DrawVariant::NATIVE:
			for (uint32_t i = 0; i < draw_count; ++i) { gpu::draw_indexed(commands, state.roots_gpu + static_cast<size_t>(i) * sizeof(DrawRoot), index_range, gpu::IndexType::uint32, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw)); }
		break; case DrawVariant::PUSH: {
			gpu::BumpAllocator roots(state.frame_roots[state.frames.current_slot]);
			const auto* vertices_ptr = static_cast<const float*>(state.vertices.gpu);
			const auto* objects_ptr = static_cast<const drawcalls::Object*>(state.objects.gpu);
			for (uint32_t i = 0; i < draw_count; ++i) {
				const gpu::GpuCpuRange<DrawRoot> root = roots.allocate<DrawRoot>();
				*root.cpu = { vertices_ptr, objects_ptr + i };
				gpu::draw_indexed(commands, root.gpu, index_range, gpu::IndexType::uint32, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw));
			}
		}
		break; case DrawVariant::BASE_INSTANCE:
			for (uint32_t i = 0; i < draw_count; ++i) { gpu::draw_indexed(commands, state.roots_gpu, index_range, gpu::IndexType::uint32, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), i); }
		break; case DrawVariant::INDIRECT:
			gpu::draw_indexed_indirect(commands, state.roots_gpu, index_range, gpu::IndexType::uint32, state.indirect_arguments, draw_count, sizeof(drawcalls::DrawIndexedIndirect));
		}
		// clang-format on
	}

	static DrawVariant parse_draw_variant(const std::string& variant_name) {
		NAB_ASSERT(!variant_name.empty(), "drawcalls variant name must be non-empty");

		if (variant_name == "push") { return DrawVariant::PUSH; }
		if (variant_name == "native") { return DrawVariant::NATIVE; }
		if (variant_name == "baseinstance") { return DrawVariant::BASE_INSTANCE; }
		return DrawVariant::INDIRECT;
	}

	static void upload_draw_buffers(Drawcalls& state) {
		NAB_ASSERT(state.config.draws > 0, "draw count must be positive for buffer upload");

		const std::vector<float> vertices = drawcalls::make_vertices(state.config);
		const std::vector<uint32_t> indices = drawcalls::make_indices();
		const std::vector<drawcalls::Object> objects = drawcalls::make_objects(state.config);

		Uploader uploader = create_uploader(state.context);
		NAB_DEFER(destroy_uploader(uploader));

		const auto upload_range = [&](const void* data, uint64_t bytes) {
			const gpu::GpuCpuRange<gpu::byte> range = allocate_heap(state.gpu_pool, bytes);
			enqueue_buffer_upload(uploader, { range.gpu, bytes }, data, bytes);
			return gpu::GpuRange { range.gpu, bytes };
		};
		state.vertices = upload_range(vertices.data(), vertices.size() * sizeof(float));
		state.indices = upload_range(indices.data(), indices.size() * sizeof(uint32_t));
		state.objects = upload_range(objects.data(), objects.size() * sizeof(drawcalls::Object));
		if (state.variant == DrawVariant::INDIRECT) {
			const std::vector<drawcalls::DrawIndexedIndirect> commands = drawcalls::make_indirect(state.config);
			state.indirect_arguments = upload_range(commands.data(), commands.size() * sizeof(drawcalls::DrawIndexedIndirect));
		}
		finish_uploader(uploader);

		NAB_ASSERT(state.vertices.gpu != nullptr, "uploaded vertices must be non-null");
		NAB_ASSERT(state.indices.gpu != nullptr, "uploaded indices must be non-null");
	}

	static void build_draw_roots(Drawcalls& state) {
		NAB_ASSERT(state.vertices.gpu != nullptr, "vertices must be uploaded before building roots");
		NAB_ASSERT(state.objects.gpu != nullptr, "objects must be uploaded before building roots");

		const auto* vertices_ptr = static_cast<const float*>(state.vertices.gpu);
		const auto* objects_ptr = static_cast<const drawcalls::Object*>(state.objects.gpu);
		const uint32_t draw_count = state.config.draws;

		// clang-format off
		switch (state.variant) {
		break; case DrawVariant::NATIVE: {
			const gpu::GpuCpuRange<gpu::byte> roots_range = allocate_heap(state.cpu_pool, draw_count * sizeof(DrawRoot), 16);
			for (uint32_t i = 0; i < draw_count; ++i) {
				const DrawRoot root { vertices_ptr, objects_ptr + i };
				std::memcpy(roots_range.cpu + static_cast<size_t>(i) * sizeof(DrawRoot), &root, sizeof(DrawRoot));
			}
			state.roots_gpu = roots_range.gpu;
		}
		break; case DrawVariant::PUSH:
			for (gpu::GpuCpuRange<gpu::byte>& frame_range : state.frame_roots) {
				frame_range = allocate_heap(state.cpu_pool, draw_count * sizeof(DrawRoot), 16);
				NAB_ASSERT(frame_range.size >= draw_count * sizeof(DrawRoot), "frame root storage must hold all draws");
			}
		break; case DrawVariant::BASE_INSTANCE:
		case DrawVariant::INDIRECT: {
			const gpu::GpuCpuRange<gpu::byte> root_range = allocate_heap(state.cpu_pool, sizeof(DrawRoot), 16);
			const DrawRoot root { vertices_ptr, objects_ptr };
			std::memcpy(root_range.cpu, &root, sizeof(DrawRoot));
			state.roots_gpu = root_range.gpu;
		}
		}
		// clang-format on
	}

	static void create_draw_target_and_pipeline(Drawcalls& state) {
		NAB_ASSERT(state.config.width > 0, "drawcalls target width must be positive");
		NAB_ASSERT(state.config.height > 0, "drawcalls target height must be positive");

		state.target = create_pooled_texture(state.texture_pool,
			{
				.extent = { state.config.width, state.config.height, 1 },
				.format = gpu::Format::rgba8_unorm,
				.usage = gpu::TextureUsage::color_attachment | gpu::TextureUsage::transfer_source,
			});
		state.target_view = check(gpu::create_render_view(state.target), "create_render_view");
		run_commands(state.context, [&](gpu::CommandBuffer* commands) { gpu::initialize_texture(commands, state.target); });

		const bool use_instance_shader = state.variant == DrawVariant::BASE_INSTANCE || state.variant == DrawVariant::INDIRECT;
		const gpu::ShaderStage vertex_stage = use_instance_shader ? shader_stage(NAB_SPIRV(drawcalls_vsInstance), "vsInstance") : shader_stage(NAB_SPIRV(drawcalls_vsNative), "vsNative");
		const gpu::ColorTargetDesc color { .format = gpu::Format::rgba8_unorm };
		state.pipeline = check(gpu::create_graphics_pso(state.context.device,
								   {
									   .vertex = vertex_stage,
									   .fragment = shader_stage(NAB_SPIRV(drawcalls_fsMain), "fsMain"),
									   .color_targets = { &color, 1 },
								   }),
			"create_graphics_pso");

		NAB_ASSERT(state.pipeline != nullptr, "created drawcalls PSO must be non-null");
	}

} // namespace nab::nga
