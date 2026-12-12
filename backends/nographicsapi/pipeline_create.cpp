/// NoGraphicsAPI pipeline_create: creates and destroys one compute or graphics PSO from precompiled SPIR-V each frame.
///
/// NoGraphicsAPI creates the Vulkan pipeline synchronously in the call with no deferred compilation or internal cache, so nothing needs to be bound or submitted during timing.
/// Cold frames patch specialization constant 0 into the SPIR-V before the timer starts, while warm frames (salt 0) pass the embedded SPIR-V directly.

#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/pipeline_create.h>

#include <pipeline_create_csSalted.h>
#include <pipeline_create_fsSalted.h>
#include <pipeline_create_vsFullscreen.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

namespace nab::nga {

	struct OutputRoot {
		uint32_t* output;
		uint32_t padding[2];
	};

	struct PipelineCreate final : Test {
		Context& context;
		pipeline_create::Config config { };

		explicit PipelineCreate(Context& owner_context) : context(owner_context) { }
		FrameResult frame(uint64_t index) override;
		std::vector<GpuSample> drain() override;
		nab::Image readback() override;
	};

	static void validate_invariants(const PipelineCreate& state);
	[[nodiscard]] static std::span<const unsigned char> base_spirv(const PipelineCreate& state);
	[[nodiscard]] static gpu::PSO* create_salted_pso(const PipelineCreate& state, std::span<const unsigned char> code);
	[[nodiscard]] static nab::Image readback_graphics(PipelineCreate& state, gpu::PSO* pipeline);
	[[nodiscard]] static nab::Image readback_compute(PipelineCreate& state, gpu::PSO* pipeline);

	std::unique_ptr<Test> create_pipeline_create(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<PipelineCreate>(context);
		test->config = pipeline_create::parse(params);

		validate_invariants(*test);
		return test;
	}

	FrameResult PipelineCreate::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		const uint32_t salt = pipeline_create::salt(config, index);
		std::vector<uint32_t> patched;
		std::span<const unsigned char> code;
		if (salt == 0) {
			code = base_spirv(*this);
		} else {
			patched = specialize(base_spirv(*this), salt);
			code = { reinterpret_cast<const unsigned char*>(patched.data()), patched.size() * sizeof(uint32_t) };
		}
		const auto start_time = std::chrono::steady_clock::now();
		gpu::destroy_pso(create_salted_pso(*this, code));
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(salt == 0 || !patched.empty(), "non-zero salt must produce patched SPIR-V");
		NAB_ASSERT(result.cpu_ns >= 0.0, "measured pipeline creation CPU time must be non-negative");
		return result;
	}

	std::vector<GpuSample> PipelineCreate::drain() {
		validate_invariants(*this);

		return { };
	}

	nab::Image PipelineCreate::readback() {
		validate_invariants(*this);

		gpu::PSO* const pipeline = create_salted_pso(*this, base_spirv(*this));
		NAB_DEFER(gpu::destroy_pso(pipeline));

		if (config.graphics) { return readback_graphics(*this, pipeline); }
		return readback_compute(*this, pipeline);
	}

	// --- helpers ---

	static void validate_invariants(const PipelineCreate& state) { nga::validate_invariants(state.context); }

	static std::span<const unsigned char> base_spirv(const PipelineCreate& state) {
		const std::span<const unsigned char> code = state.config.graphics ? NAB_SPIRV(pipeline_create_fsSalted) : NAB_SPIRV(pipeline_create_csSalted);

		NAB_ASSERT(!code.empty(), "embedded salted SPIR-V must be non-empty");
		return code;
	}

	static gpu::PSO* create_salted_pso(const PipelineCreate& state, std::span<const unsigned char> code) {
		validate_invariants(state);
		NAB_ASSERT(!code.empty(), "shader SPIR-V bytecode must be non-empty");

		gpu::PSO* pipeline = nullptr;
		if (state.config.graphics) {
			const gpu::ColorTargetDesc color { .format = gpu::Format::rgba8_unorm };
			pipeline = check(gpu::create_graphics_pso(state.context.device,
								 {
									 .vertex = shader_stage(NAB_SPIRV(pipeline_create_vsFullscreen), "vsFullscreen"),
									 .fragment = shader_stage(code, "fsSalted"),
									 .color_targets = { &color, 1 },
								 }),
				"create_graphics_pso");
		} else {
			pipeline = check(gpu::create_compute_pso(state.context.device, shader_stage(code, "csSalted")), "create_compute_pso");
		}

		NAB_ASSERT(pipeline != nullptr, "created salted PSO must be non-null");
		return pipeline;
	}

	static nab::Image readback_graphics(PipelineCreate& state, gpu::PSO* pipeline) {
		validate_invariants(state);
		NAB_ASSERT(pipeline != nullptr, "graphics verification pipeline must be non-null");

		TexturePool pool = create_texture_pool(state.context.device, 0);
		NAB_DEFER(destroy_texture_pool(pool));

		gpu::Texture* const target = create_pooled_texture(pool,
			{
				.extent = { pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge, 1 },
				.format = gpu::Format::rgba8_unorm,
				.usage = gpu::TextureUsage::color_attachment | gpu::TextureUsage::transfer_source,
			});
		gpu::RenderView* const view = check(gpu::create_render_view(target), "create_render_view");
		NAB_DEFER(gpu::destroy_render_view(view));

		run_commands(state.context, [&](gpu::CommandBuffer* commands) {
			gpu::initialize_texture(commands, target);
			const gpu::ColorAttachment color { .render_view = view, .load = gpu::LoadOp::clear };
			gpu::begin_render_pass(commands, { .colors = { &color, 1 } });
			gpu::bind_pso(commands, pipeline);
			gpu::draw(commands, nullptr, 3);
			gpu::end_render_pass(commands);
		});
		const nab::Image image = read_texture(state.context, target, pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge);

		NAB_ASSERT(image.width == pipeline_create::kGraphicsEdge, "graphics verification image width mismatch");
		NAB_ASSERT(image.height == pipeline_create::kGraphicsEdge, "graphics verification image height mismatch");
		return image;
	}

	static nab::Image readback_compute(PipelineCreate& state, gpu::PSO* pipeline) {
		validate_invariants(state);
		NAB_ASSERT(pipeline != nullptr, "compute verification pipeline must be non-null");

		HeapPool gpu_pool = create_heap_pool(state.context.device, gpu::MemoryType::gpu_only, 1);
		NAB_DEFER(destroy_heap_pool(gpu_pool));
		HeapPool cpu_pool = create_heap_pool(state.context.device, gpu::MemoryType::cpu_visible, 1);
		NAB_DEFER(destroy_heap_pool(cpu_pool));

		const uint64_t bytes = pipeline_create::kComputeWords * sizeof(uint32_t);
		const gpu::GpuCpuRange<gpu::byte> buffer = allocate_heap(gpu_pool, bytes);
		const gpu::GpuCpuRange<gpu::byte> root_range = allocate_heap(cpu_pool, sizeof(OutputRoot), 16);
		const OutputRoot root { .output = reinterpret_cast<uint32_t*>(buffer.gpu), .padding = { } };
		std::memcpy(root_range.cpu, &root, sizeof(OutputRoot));

		run_commands(state.context, [&](gpu::CommandBuffer* commands) {
			gpu::bind_pso(commands, pipeline);
			gpu::dispatch(commands, root_range.gpu, { 1, 1, 1 });
		});
		const std::vector<uint8_t> data = read_buffer(state.context, { buffer.gpu, bytes });

		NAB_ASSERT(data.size() == bytes, "compute verification readback size mismatch");
		return words_image(data.data(), data.size());
	}

} // namespace nab::nga
