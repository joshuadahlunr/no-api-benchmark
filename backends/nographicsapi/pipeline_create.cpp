// NoGraphicsAPI pipeline_create: create_compute_pso / create_graphics_pso from precompiled SPIR-V and
// destroy_pso, per frame. NoGraphicsAPI creates the Vulkan pipeline in the call (no deferred
// compilation, no pipeline cache of its own), so nothing needs to be bound or submitted. The salt is
// specialization constant 0, set in a copy of the SPIR-V (specialize.cpp; part of the timed work, as
// the specialization info is for raw Vulkan).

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
		auto t0 = std::chrono::steady_clock::now();
		gpu::destroy_pso(create(salt));
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		gpu::PSO* pso = create(0);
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
			HeapPool gpu_heap(ctx_.device, gpu::MemoryType::gpu_only, 0), cpu_heap(ctx_.device, gpu::MemoryType::cpu_visible, 0);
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
	gpu::PSO* create(uint32_t salt) {
		if(cfg_.graphics) {
			auto fs = specialize(NAB_SPIRV(pipeline_create_fsSalted), salt);
			const gpu::ColorTargetDesc color{.format = gpu::Format::rgba8_unorm};
			return check(gpu::create_graphics_pso(ctx_.device, {
				.vertex = stage(NAB_SPIRV(pipeline_create_vsFullscreen), "vsFullscreen"),
				.fragment = {.code = {reinterpret_cast<const gpu::byte*>(fs.data()), fs.size() * 4}, .entry_point = "fsSalted"},
				.color_targets = {&color, 1},
			}), "create_graphics_pso");
		}
		auto cs = specialize(NAB_SPIRV(pipeline_create_csSalted), salt);
		return check(gpu::create_compute_pso(ctx_.device, {.code = {reinterpret_cast<const gpu::byte*>(cs.data()), cs.size() * 4}, .entry_point = "csSalted"}),
			"create_compute_pso");
	}

	Context& ctx_;
	pipeline_create::Config cfg_;
};

}  // namespace

std::unique_ptr<Test> create_pipeline_create(Context& ctx, const Params& params) {
	return std::make_unique<PipelineCreate>(ctx, params);
}

}  // namespace nab::nga
