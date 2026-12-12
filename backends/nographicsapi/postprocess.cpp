/// NoGraphicsAPI postprocess: alternating render passes between two targets addressed by descriptor heap slots in each pass root.
///
/// Instead of explicit layout transitions or named pass inputs, NoGraphicsAPI uses one resource-free barrier between passes ordering prior color writes against fragment reads and subsequent color writes.

#include "tests.h"

#include <nab/tests/postprocess.h>

#include <postprocess_fsPattern.h>
#include <postprocess_fsStep.h>
#include <postprocess_vsFullscreen.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

namespace nab::nga {

	// Must match PassRoot in shaders/postprocess.slang.
	struct PassRoot {
		uint32_t texture;
		uint32_t sampler;
		uint32_t padding[2];
	};
	static_assert(sizeof(PassRoot) == 16);

	struct Postprocess final : Test {
		Context& context;
		postprocess::Config config { };
		Frames frames { };
		HeapPool cpu_pool { };
		TexturePool texture_pool { };
		std::array<gpu::Texture*, 2> targets { };
		std::array<gpu::RenderView*, 2> target_views { };
		const gpu::byte* roots_gpu = nullptr;
		gpu::PSO* pattern_pso = nullptr;
		gpu::PSO* step_pso = nullptr;
		uint32_t texture_slot = 0;
		uint32_t texture_slot_count = 0;
		uint32_t sampler_slot = 0;
		bool has_sampler_slot = false;

		explicit Postprocess(Context& owner_context) : context(owner_context) { }
		~Postprocess() override;
		FrameResult frame(uint64_t index) override;
		std::vector<GpuSample> drain() override;
		nab::Image readback() override;
	};

	static void destroy_postprocess(Postprocess& state);
	static void validate_invariants(const Postprocess& state);
	static void setup_targets_and_roots(Postprocess& state);
	static void create_postprocess_pipelines(Postprocess& state);

	std::unique_ptr<Test> create_postprocess(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<Postprocess>(context);
		test->config = postprocess::parse(params);
		test->frames = create_frames(context, TimestampMode::ENABLED, HeapBindMode::BIND_ON_BEGIN);
		test->cpu_pool = create_heap_pool(context.device, gpu::MemoryType::cpu_visible);
		test->texture_pool = create_texture_pool(context.device, 64ull << 20);

		setup_targets_and_roots(*test);
		create_postprocess_pipelines(*test);
		check_errors("postprocess setup");

		validate_invariants(*test);
		return test;
	}

	Postprocess::~Postprocess() { destroy_postprocess(*this); }

	FrameResult Postprocess::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> sample = acquire_frame(frames, index)) { result.gpu.push_back(*sample); }
		const auto start_time = std::chrono::steady_clock::now();

		gpu::CommandBuffer* const commands = begin_frame(frames);
		for (uint32_t pass_index = 0; pass_index < config.passes; ++pass_index) {
			const uint32_t destination_index = pass_index % 2;
			// Order prior pass or frame writes and reads of both ping-pong targets before this pass.
			gpu::barrier(commands, gpu::Stage::color_output | gpu::Stage::fragment, gpu::Access::color_write, gpu::Stage::fragment | gpu::Stage::color_output, gpu::Access::shader_read | gpu::Access::color_write);
			const gpu::ColorAttachment color { .render_view = target_views[destination_index], .load = gpu::LoadOp::discard };
			gpu::begin_render_pass(commands, { .colors = { &color, 1 } });
			gpu::bind_pso(commands, pass_index == 0 ? pattern_pso : step_pso);
			const void* const pass_root = pass_index == 0 ? nullptr : (roots_gpu + static_cast<size_t>(destination_index) * sizeof(PassRoot));
			gpu::draw(commands, pass_root, 3);
			gpu::end_render_pass(commands);
		}
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured postprocess frame CPU time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Postprocess::drain() {
		validate_invariants(*this);

		return drain_frames(frames);
	}

	nab::Image Postprocess::readback() {
		validate_invariants(*this);

		const uint32_t target_index = postprocess::final_target(config);
		return read_texture(context, targets[target_index], config.width, config.height);
	}

	// --- helpers ---

	static void destroy_postprocess(Postprocess& state) {
		finish_context(state.context);
		if (state.pattern_pso != nullptr) {
			gpu::destroy_pso(state.pattern_pso);
			state.pattern_pso = nullptr;
		}
		if (state.step_pso != nullptr) {
			gpu::destroy_pso(state.step_pso);
			state.step_pso = nullptr;
		}
		for (gpu::RenderView*& view : state.target_views) {
			if (view != nullptr) {
				gpu::destroy_render_view(view);
				view = nullptr;
			}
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
		destroy_frames(state.frames);

		NAB_ASSERT(state.pattern_pso == nullptr, "destroyed pattern PSO must be null");
		NAB_ASSERT(state.step_pso == nullptr, "destroyed step PSO must be null");
	}

	static void validate_invariants(const Postprocess& state) {
		nga::validate_invariants(state.context);
		nga::validate_invariants(state.frames);
		nga::validate_invariants(state.cpu_pool);
		nga::validate_invariants(state.texture_pool);
		NAB_ASSERT(state.config.passes > 0, "postprocess pass count must be positive");
		NAB_ASSERT(state.config.width > 0, "postprocess target width must be positive");
		NAB_ASSERT(state.config.height > 0, "postprocess target height must be positive");
		for (uint32_t i = 0; i < 2; ++i) {
			NAB_ASSERT(state.targets[i] != nullptr, "ping-pong render target must be created");
			NAB_ASSERT(state.target_views[i] != nullptr, "ping-pong render view must be created");
		}
		NAB_ASSERT(state.roots_gpu != nullptr, "postprocess pass roots must be allocated");
		NAB_ASSERT(state.pattern_pso != nullptr, "pattern PSO must be created");
		NAB_ASSERT(state.step_pso != nullptr, "step PSO must be created");
		NAB_ASSERT(state.texture_slot_count == 2, "two texture descriptor slots must be allocated");
		NAB_ASSERT(state.has_sampler_slot, "sampler descriptor slot must be allocated");
	}

	static void setup_targets_and_roots(Postprocess& state) {
		NAB_ASSERT(state.config.width > 0, "target width must be positive");
		NAB_ASSERT(state.config.height > 0, "target height must be positive");

		state.texture_slot = allocate_slots(state.context.texture_slots, 2);
		state.texture_slot_count = 2;
		for (uint32_t i = 0; i < 2; ++i) {
			state.targets[i] = create_pooled_texture(state.texture_pool,
				{
					.extent = { state.config.width, state.config.height, 1 },
					.format = gpu::Format::rgba8_unorm,
					.usage = gpu::TextureUsage::color_attachment | gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_source,
				});
			state.target_views[i] = check(gpu::create_render_view(state.targets[i]), "create_render_view");
			gpu::write_texture_descriptor(state.context.texture_heap, state.texture_slot + i, state.targets[i], gpu::TextureDescriptorType::sampled);
		}
		run_commands(state.context, [&](gpu::CommandBuffer* commands) {
			for (gpu::Texture* target : state.targets) { gpu::initialize_texture(commands, target); }
		});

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

		// Pass p reads target 1 - p % 2.
		const gpu::GpuCpuRange<gpu::byte> roots_range = allocate_heap(state.cpu_pool, 2 * sizeof(PassRoot), 16);
		for (uint32_t i = 0; i < 2; ++i) {
			const PassRoot root { .texture = state.texture_slot + 1 - i, .sampler = state.sampler_slot, .padding = { } };
			std::memcpy(roots_range.cpu + static_cast<size_t>(i) * sizeof(PassRoot), &root, sizeof(PassRoot));
		}
		state.roots_gpu = roots_range.gpu;

		NAB_ASSERT(state.roots_gpu != nullptr, "postprocess roots GPU pointer must be non-null");
	}

	static void create_postprocess_pipelines(Postprocess& state) {
		validate_invariants(state.context);

		const gpu::ColorTargetDesc color { .format = gpu::Format::rgba8_unorm };
		const gpu::ShaderStage vertex_stage = shader_stage(NAB_SPIRV(postprocess_vsFullscreen), "vsFullscreen");
		state.pattern_pso = check(gpu::create_graphics_pso(state.context.device,
									  {
										  .vertex = vertex_stage,
										  .fragment = shader_stage(NAB_SPIRV(postprocess_fsPattern), "fsPattern"),
										  .color_targets = { &color, 1 },
									  }),
			"create_graphics_pso");
		state.step_pso = check(gpu::create_graphics_pso(state.context.device,
								   {
									   .vertex = vertex_stage,
									   .fragment = shader_stage(NAB_SPIRV(postprocess_fsStep), "fsStep"),
									   .color_targets = { &color, 1 },
								   }),
			"create_graphics_pso");

		NAB_ASSERT(state.pattern_pso != nullptr, "pattern PSO must be non-null");
		NAB_ASSERT(state.step_pso != nullptr, "step PSO must be non-null");
	}

} // namespace nab::nga
