/// NoGraphicsAPI binding_changes: the drawcalls scene with a pipeline or texture switch per draw.
///
/// Each texture is a slot in the texture descriptor heap referenced in the draw's root, so texture switches bind nothing at record time.
/// Pipelines specialize one shader per index by patching the SPIR-V specialization constant default, switching via bind_pso when the pipeline index changes.

#include "tests.h"

#include <nab/tests/binding_changes.h>

#include <binding_changes_fsMain.h>
#include <binding_changes_vsMain.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

namespace nab::nga {

	namespace {

		// Must match DrawRoot in shaders/binding_changes.slang.
		struct DrawRoot {
			const float* vertices;
			const drawcalls::Object* object;
			uint32_t texture;
			uint32_t sampler;
			uint32_t padding[2];
		};
		static_assert(sizeof(DrawRoot) == 32);

	} // namespace

	struct UploadedBuffers {
		gpu::GpuRange vertices { };
		gpu::GpuRange objects { };
	};

	struct BindingChanges final : Test {
		Context& context;
		binding_changes::Config config { };
		Frames frames { };
		HeapPool gpu_pool { };
		HeapPool cpu_pool { };
		TexturePool texture_pool { };
		std::vector<gpu::PSO*> pipelines;
		gpu::GpuRange indices { };
		const gpu::byte* roots_gpu = nullptr;
		gpu::Texture* target = nullptr;
		gpu::RenderView* target_view = nullptr;
		uint32_t texture_slot = 0;
		uint32_t texture_slot_count = 0;
		uint32_t sampler_slot = 0;
		bool has_sampler_slot = false;

		explicit BindingChanges(Context& owner_context) : context(owner_context) { }
		~BindingChanges() override;
		FrameResult frame(uint64_t index) override;
		std::vector<GpuSample> drain() override;
		nab::Image readback() override;
	};

	static void destroy_binding_changes(BindingChanges& state);
	static void validate_invariants(const BindingChanges& state);
	[[nodiscard]] static std::vector<gpu::Texture*> create_textures_and_target(BindingChanges& state, const gpu::TextureDesc& texture_descriptor);
	[[nodiscard]] static UploadedBuffers upload_resources(BindingChanges& state, const gpu::TextureDesc& texture_descriptor, const std::vector<gpu::Texture*>& textures);
	static void create_sampler_and_roots(BindingChanges& state, const UploadedBuffers& uploaded);
	static void create_specialized_pipelines(BindingChanges& state);

	std::unique_ptr<Test> create_binding_changes(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<BindingChanges>(context);
		test->config = binding_changes::parse(params);
		test->frames = create_frames(context, TimestampMode::ENABLED, HeapBindMode::BIND_ON_BEGIN);
		test->gpu_pool = create_heap_pool(context.device, gpu::MemoryType::gpu_only);
		test->cpu_pool = create_heap_pool(context.device, gpu::MemoryType::cpu_visible);
		test->texture_pool = create_texture_pool(context.device, 64ull << 20);

		const gpu::TextureDesc texture_descriptor {
			.extent = { binding_changes::kTextureSize, binding_changes::kTextureSize, 1 },
			.format = gpu::Format::rgba8_unorm,
			.usage = gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_destination,
		};
		const std::vector<gpu::Texture*> textures = create_textures_and_target(*test, texture_descriptor);
		const UploadedBuffers uploaded = upload_resources(*test, texture_descriptor, textures);
		create_sampler_and_roots(*test, uploaded);
		create_specialized_pipelines(*test);
		check_errors("binding_changes setup");

		validate_invariants(*test);
		return test;
	}

	BindingChanges::~BindingChanges() { destroy_binding_changes(*this); }

	FrameResult BindingChanges::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> sample = acquire_frame(frames, index)) { result.gpu.push_back(*sample); }
		const auto start_time = std::chrono::steady_clock::now();

		gpu::CommandBuffer* const commands = begin_frame(frames);
		gpu::barrier(commands, gpu::Stage::color_output, gpu::Access::color_write, gpu::Stage::color_output, gpu::Access::color_write);
		const gpu::ColorAttachment color { .render_view = target_view, .load = gpu::LoadOp::clear, .clear = { 0, 0, 0, 0 } };
		gpu::begin_render_pass(commands, { .colors = { &color, 1 } });
		uint32_t bound_pipeline = UINT32_MAX;
		for (uint32_t i = 0; i < config.grid.draws; ++i) {
			const uint32_t pipeline_index = binding_changes::pipeline_of(config, i);
			if (pipeline_index != bound_pipeline) {
				gpu::bind_pso(commands, pipelines[pipeline_index]);
				bound_pipeline = pipeline_index;
			}
			gpu::draw_indexed(commands, roots_gpu + static_cast<size_t>(i) * sizeof(DrawRoot), indices, gpu::IndexType::uint32, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw));
		}
		gpu::end_render_pass(commands);
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured frame CPU time must be non-negative");
		return result;
	}

	std::vector<GpuSample> BindingChanges::drain() {
		validate_invariants(*this);

		return drain_frames(frames);
	}

	nab::Image BindingChanges::readback() {
		validate_invariants(*this);

		return read_texture(context, target, config.grid.width, config.grid.height);
	}

	// --- helpers ---

	static void destroy_binding_changes(BindingChanges& state) {
		finish_context(state.context);
		for (gpu::PSO* pipeline : state.pipelines) {
			if (pipeline != nullptr) { gpu::destroy_pso(pipeline); }
		}
		state.pipelines.clear();
		if (state.target_view != nullptr) {
			gpu::destroy_render_view(state.target_view);
			state.target_view = nullptr;
		}
		if (state.texture_slot_count > 0) {
			release_slots(state.context.texture_slots, state.texture_slot, state.texture_slot_count);
			state.texture_slot_count = 0;
		}
		if (state.has_sampler_slot) {
			release_slots(state.context.sampler_slots, state.sampler_slot);
			state.has_sampler_slot = false;
		}
		destroy_texture_pool(state.texture_pool);
		destroy_heap_pool(state.cpu_pool);
		destroy_heap_pool(state.gpu_pool);
		destroy_frames(state.frames);

		NAB_ASSERT(state.pipelines.empty(), "destroyed binding_changes must hold no pipelines");
		NAB_ASSERT(state.target_view == nullptr, "destroyed binding_changes view must be null");
	}

	static void validate_invariants(const BindingChanges& state) {
		nga::validate_invariants(state.context);
		nga::validate_invariants(state.frames);
		nga::validate_invariants(state.gpu_pool);
		nga::validate_invariants(state.cpu_pool);
		nga::validate_invariants(state.texture_pool);
		NAB_ASSERT(state.config.distinct > 0, "distinct pipeline and texture count must be positive");
		NAB_ASSERT(state.config.grid.draws > 0, "draw count must be positive");
		NAB_ASSERT(state.target != nullptr, "render target texture must be created");
		NAB_ASSERT(state.target_view != nullptr, "render target view must be created");
		NAB_ASSERT(state.roots_gpu != nullptr, "draw root GPU pointer must be populated");
		NAB_ASSERT(state.indices.gpu != nullptr, "index buffer GPU address must be populated");
		NAB_ASSERT(state.pipelines.size() == state.config.distinct, "pipeline count must match distinct count");
		NAB_ASSERT(state.texture_slot_count == state.config.distinct, "allocated texture slots must match distinct count");
		NAB_ASSERT(state.has_sampler_slot, "sampler slot must be allocated");
	}

	static std::vector<gpu::Texture*> create_textures_and_target(BindingChanges& state, const gpu::TextureDesc& texture_descriptor) {
		NAB_ASSERT(state.config.distinct > 0, "distinct texture count must be positive");
		NAB_ASSERT(state.config.grid.width > 0, "render target width must be positive");
		NAB_ASSERT(state.config.grid.height > 0, "render target height must be positive");

		state.texture_slot = allocate_slots(state.context.texture_slots, state.config.distinct);
		state.texture_slot_count = state.config.distinct;
		std::vector<gpu::Texture*> textures(state.config.distinct, nullptr);
		for (uint32_t texture_index = 0; texture_index < state.config.distinct; ++texture_index) {
			textures[texture_index] = create_pooled_texture(state.texture_pool, texture_descriptor);
			gpu::write_texture_descriptor(state.context.texture_heap, state.texture_slot + texture_index, textures[texture_index], gpu::TextureDescriptorType::sampled);
		}
		state.target = create_pooled_texture(state.texture_pool,
			{
				.extent = { state.config.grid.width, state.config.grid.height, 1 },
				.format = gpu::Format::rgba8_unorm,
				.usage = gpu::TextureUsage::color_attachment | gpu::TextureUsage::transfer_source,
			});
		state.target_view = check(gpu::create_render_view(state.target), "create_render_view");
		run_commands(state.context, [&](gpu::CommandBuffer* commands) {
			for (gpu::Texture* texture : textures) { gpu::initialize_texture(commands, texture); }
			gpu::initialize_texture(commands, state.target);
		});

		NAB_ASSERT(textures.size() == state.config.distinct, "created texture list must match distinct count");
		NAB_ASSERT(state.target_view != nullptr, "target render view must be created");
		return textures;
	}

	static UploadedBuffers upload_resources(BindingChanges& state, const gpu::TextureDesc& texture_descriptor, const std::vector<gpu::Texture*>& textures) {
		NAB_ASSERT(textures.size() == state.config.distinct, "texture array must match distinct count");

		const std::vector<float> vertices = drawcalls::make_vertices(state.config.grid);
		const std::vector<uint32_t> indices = drawcalls::make_indices();
		const std::vector<drawcalls::Object> objects = drawcalls::make_objects(state.config.grid);

		Uploader uploader = create_uploader(state.context, 4ull << 20);
		NAB_DEFER(destroy_uploader(uploader));

		const auto upload_range = [&](const void* data, uint64_t bytes) {
			const gpu::GpuCpuRange<gpu::byte> range = allocate_heap(state.gpu_pool, bytes);
			enqueue_buffer_upload(uploader, { range.gpu, bytes }, data, bytes);
			return gpu::GpuRange { range.gpu, bytes };
		};
		UploadedBuffers uploaded { };
		uploaded.vertices = upload_range(vertices.data(), vertices.size() * sizeof(float));
		state.indices = upload_range(indices.data(), indices.size() * sizeof(uint32_t));
		uploaded.objects = upload_range(objects.data(), objects.size() * sizeof(drawcalls::Object));
		for (uint32_t texture_index = 0; texture_index < state.config.distinct; ++texture_index) {
			const std::vector<uint32_t> texels = binding_changes::make_texture(texture_index);
			std::vector<uint8_t> bytes(texels.size() * sizeof(uint32_t));
			std::memcpy(bytes.data(), texels.data(), bytes.size());
			enqueue_texture_upload(uploader, textures[texture_index], texture_descriptor, { &bytes, 1 });
		}
		finish_uploader(uploader);

		NAB_ASSERT(uploaded.vertices.gpu != nullptr, "uploaded vertices range must be non-null");
		NAB_ASSERT(uploaded.objects.gpu != nullptr, "uploaded objects range must be non-null");
		return uploaded;
	}

	static void create_sampler_and_roots(BindingChanges& state, const UploadedBuffers& uploaded) {
		NAB_ASSERT(uploaded.vertices.gpu != nullptr, "vertex GPU pointer must be non-null");
		NAB_ASSERT(uploaded.objects.gpu != nullptr, "object GPU pointer must be non-null");

		state.sampler_slot = allocate_slots(state.context.sampler_slots);
		state.has_sampler_slot = true;
		gpu::write_sampler_descriptor(state.context.sampler_heap, state.sampler_slot,
			{
				.min_filter = gpu::Filter::nearest,
				.mag_filter = gpu::Filter::nearest,
				.mip_filter = gpu::Filter::nearest,
				.address_u = gpu::AddressMode::clamp_to_edge,
				.address_v = gpu::AddressMode::clamp_to_edge,
				.address_w = gpu::AddressMode::clamp_to_edge,
			});

		const gpu::GpuCpuRange<gpu::byte> roots_range = allocate_heap(state.cpu_pool, state.config.grid.draws * sizeof(DrawRoot), 16);
		const auto* vertices_ptr = static_cast<const float*>(uploaded.vertices.gpu);
		const auto* objects_ptr = static_cast<const drawcalls::Object*>(uploaded.objects.gpu);
		for (uint32_t i = 0; i < state.config.grid.draws; ++i) {
			const DrawRoot root {
				.vertices = vertices_ptr,
				.object = objects_ptr + i,
				.texture = state.texture_slot + binding_changes::texture_of(state.config, i),
				.sampler = state.sampler_slot,
				.padding = { },
			};
			std::memcpy(roots_range.cpu + static_cast<size_t>(i) * sizeof(DrawRoot), &root, sizeof(DrawRoot));
		}
		state.roots_gpu = roots_range.gpu;

		NAB_ASSERT(state.roots_gpu != nullptr, "draw root GPU base must be non-null");
	}

	static void create_specialized_pipelines(BindingChanges& state) {
		NAB_ASSERT(state.config.distinct > 0, "distinct pipeline count must be positive");

		const gpu::ColorTargetDesc color { .format = gpu::Format::rgba8_unorm };
		state.pipelines.reserve(state.config.distinct);
		for (uint32_t pipeline_index = 0; pipeline_index < state.config.distinct; ++pipeline_index) {
			const std::vector<uint32_t> fragment_words = specialize(NAB_SPIRV(binding_changes_fsMain), pipeline_index);
			const gpu::ShaderStage fragment_stage {
				.code = { reinterpret_cast<const gpu::byte*>(fragment_words.data()), fragment_words.size() * sizeof(uint32_t) },
				.entry_point = "fsMain",
			};
			state.pipelines.push_back(check(gpu::create_graphics_pso(state.context.device,
												{
													.vertex = shader_stage(NAB_SPIRV(binding_changes_vsMain), "vsMain"),
													.fragment = fragment_stage,
													.color_targets = { &color, 1 },
												}),
				"create_graphics_pso"));
		}

		NAB_ASSERT(state.pipelines.size() == state.config.distinct, "all distinct pipelines must be created");
	}

} // namespace nab::nga
