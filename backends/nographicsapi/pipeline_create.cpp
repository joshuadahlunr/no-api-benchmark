// NoGraphicsAPI pipeline_create: create_compute_pso / create_graphics_pso from precompiled SPIR-V and
// destroy_pso, per frame. NoGraphicsAPI creates the Vulkan pipeline in the call (no deferred
// compilation, no pipeline cache of its own), so nothing needs to be bound or submitted. The salt is
// specialization constant 0, prepared in the SPIR-V before the clock starts (as no-api prepares its
// salted source outside t0..t1); warm (salt 0) passes the embedded SPIR-V directly.

#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/pipeline_create.h>

#include <pipeline_create_csSalted.h>
#include <pipeline_create_fsSalted.h>
#include <pipeline_create_vsFullscreen.h>

#include <chrono>

namespace nab::nga {

namespace {

struct OutputRoot {
	uint32_t* output;
	uint32_t padding[2];
};

class PipelineCreate final : public Test {
public:
	PipelineCreate(Context& ctx, const Params& params) : ctx_(ctx), cfg_(pipeline_create::parse(params)) {}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		const uint32_t salt = pipeline_create::salt(cfg_, index);
		std::vector<uint32_t> patched;
		std::span<const unsigned char> code;
		if(salt == 0) {
			code = cfg_.graphics ? NAB_SPIRV(pipeline_create_fsSalted) : NAB_SPIRV(pipeline_create_csSalted);
		} else {
			patched = specialize(cfg_.graphics ? NAB_SPIRV(pipeline_create_fsSalted) : NAB_SPIRV(pipeline_create_csSalted), salt);
			code = {reinterpret_cast<const unsigned char*>(patched.data()), patched.size() * 4};
		}
		auto t0 = std::chrono::steady_clock::now();
		gpu::destroy_pso(create(code));
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		gpu::PSO* pso = create(cfg_.graphics ? NAB_SPIRV(pipeline_create_fsSalted) : NAB_SPIRV(pipeline_create_csSalted));
		nab::Image out;
		if(cfg_.graphics) {
			TexturePool pool(ctx_.device, 0);
			gpu::Texture* target = pool.create({.extent = {pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge, 1},
				.format = gpu::Format::rgba8_unorm, .usage = gpu::TextureUsage::color_attachment | gpu::TextureUsage::transfer_source});
			gpu::RenderView* view = check(gpu::create_render_view(target), "create_render_view");
			ctx_.run([&](gpu::CommandBuffer* c) {
				gpu::initialize_texture(c, target);
				const gpu::ColorAttachment color{.render_view = view, .load = gpu::LoadOp::clear};
				gpu::begin_render_pass(c, {.colors = {&color, 1}});
				gpu::bind_pso(c, pso);
				gpu::draw(c, nullptr, 3);
				gpu::end_render_pass(c);
			});
			out = ctx_.read_texture(target, pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge);
			gpu::destroy_render_view(view);
		} else {
			HeapPool gpu_heap(ctx_.device, gpu::MemoryType::gpu_only, 1), cpu_heap(ctx_.device, gpu::MemoryType::cpu_visible, 1);
			const uint64_t bytes = pipeline_create::kComputeWords * 4;
			auto buffer = gpu_heap.allocate(bytes);
			auto root = cpu_heap.allocate(sizeof(OutputRoot), 16);
			*reinterpret_cast<OutputRoot*>(root.cpu) = {reinterpret_cast<uint32_t*>(buffer.gpu), {}};
			ctx_.run([&](gpu::CommandBuffer* c) {
				gpu::bind_pso(c, pso);
				gpu::dispatch(c, root.gpu, {1, 1, 1});
			});
			auto data = ctx_.read({buffer.gpu, bytes});
			out = words_image(data.data(), data.size());
		}
		gpu::destroy_pso(pso);
		return out;
	}

private:
	gpu::PSO* create(std::span<const unsigned char> code) {
		if(cfg_.graphics) {
			const gpu::ColorTargetDesc color{.format = gpu::Format::rgba8_unorm};
			return check(gpu::create_graphics_pso(ctx_.device, {
				.vertex = stage(NAB_SPIRV(pipeline_create_vsFullscreen), "vsFullscreen"),
				.fragment = stage(code, "fsSalted"),
				.color_targets = {&color, 1},
			}), "create_graphics_pso");
		}
		return check(gpu::create_compute_pso(ctx_.device, stage(code, "csSalted")), "create_compute_pso");
	}

	Context& ctx_;
	pipeline_create::Config cfg_;
};

}  // namespace

std::unique_ptr<Test> create_pipeline_create(Context& ctx, const Params& params) {
	return std::make_unique<PipelineCreate>(ctx, params);
}

}  // namespace nab::nga
