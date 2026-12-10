// NoGraphicsAPI postprocess: a render pass per pass into one of two targets, the other read through
// its descriptor heap slot in the pass's root. Where lvk names a pass's inputs and raw Vulkan writes
// layout transitions, NoGraphicsAPI needs one resource-free barrier between passes: the previous
// pass's color writes before this pass's fragment reads (and its writes after the last reads).

#include "tests.h"

#include <nab/tests/postprocess.h>

#include <postprocess_fsPattern.h>
#include <postprocess_fsStep.h>
#include <postprocess_vsFullscreen.h>

#include <chrono>

namespace nab::nga {

namespace {

// Must match PassRoot in shaders/postprocess.slang
struct PassRoot {
	uint32_t texture;
	uint32_t sampler;
	uint32_t padding[2];
};

class Postprocess final : public Test {
public:
	Postprocess(Context& ctx, const Params& params) : ctx_(ctx), cfg_(postprocess::parse(params)), frames_(ctx, true, true), cpu_(ctx.device, gpu::MemoryType::cpu_visible) {
		slot_ = ctx_.texture_slots.allocate(2);
		for(uint32_t i = 0; i < 2; ++i) {
			targets_[i] = textures_.create({.extent = {cfg_.width, cfg_.height, 1}, .format = gpu::Format::rgba8_unorm,
				.usage = gpu::TextureUsage::color_attachment | gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_source});
			views_[i] = check(gpu::create_render_view(targets_[i]), "create_render_view");
			gpu::write_texture_descriptor(ctx_.texture_heap, slot_ + i, targets_[i], gpu::TextureDescriptorType::sampled);
		}
		ctx_.run([&](gpu::CommandBuffer* c) {
			for(auto* t: targets_) gpu::initialize_texture(c, t);
		});
		sampler_ = ctx_.sampler_slots.allocate();
		gpu::write_sampler_descriptor(ctx_.sampler_heap, sampler_, {.min_filter = gpu::Filter::nearest, .mag_filter = gpu::Filter::nearest,
			.mip_filter = gpu::Filter::nearest, .address_u = gpu::AddressMode::clamp_to_edge, .address_v = gpu::AddressMode::clamp_to_edge,
			.address_w = gpu::AddressMode::clamp_to_edge});
		// Pass p reads target 1 - p % 2
		auto roots = cpu_.allocate(2 * sizeof(PassRoot), 16);
		auto* r = reinterpret_cast<PassRoot*>(roots.cpu);
		for(uint32_t i = 0; i < 2; ++i) r[i] = {slot_ + 1 - i, sampler_, {}};
		roots_ = reinterpret_cast<const PassRoot*>(roots.gpu);

		const gpu::ColorTargetDesc color{.format = gpu::Format::rgba8_unorm};
		pattern_ = check(gpu::create_graphics_pso(ctx_.device, {.vertex = stage(NAB_SPIRV(postprocess_vsFullscreen), "vsFullscreen"),
			.fragment = stage(NAB_SPIRV(postprocess_fsPattern), "fsPattern"), .color_targets = {&color, 1}}), "create_graphics_pso");
		step_ = check(gpu::create_graphics_pso(ctx_.device, {.vertex = stage(NAB_SPIRV(postprocess_vsFullscreen), "vsFullscreen"),
			.fragment = stage(NAB_SPIRV(postprocess_fsStep), "fsStep"), .color_targets = {&color, 1}}), "create_graphics_pso");
		check_errors("postprocess setup");
	}

	~Postprocess() override {
		ctx_.finish();
		gpu::destroy_pso(pattern_);
		gpu::destroy_pso(step_);
		for(auto* v: views_) gpu::destroy_render_view(v);
		ctx_.texture_slots.release(slot_, 2);
		ctx_.sampler_slots.release(sampler_);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		gpu::CommandBuffer* c = frames_.begin();
		for(uint32_t p = 0; p < cfg_.passes; ++p) {
			const uint32_t dst = p % 2;
			// The previous pass's (or frame's) writes and reads of these targets come first
			gpu::barrier(c, gpu::Stage::color_output | gpu::Stage::fragment, gpu::Access::color_write,
				gpu::Stage::fragment | gpu::Stage::color_output, gpu::Access::shader_read | gpu::Access::color_write);
			const gpu::ColorAttachment color{.render_view = views_[dst], .load = gpu::LoadOp::discard};
			gpu::begin_render_pass(c, {.colors = {&color, 1}});
			gpu::bind_pso(c, p == 0 ? pattern_ : step_);
			gpu::draw(c, p == 0 ? nullptr : roots_ + dst, 3);
			gpu::end_render_pass(c);
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override { return ctx_.read_texture(targets_[postprocess::final_target(cfg_)], cfg_.width, cfg_.height); }

private:
	Context& ctx_;
	postprocess::Config cfg_;
	Frames frames_;
	HeapPool cpu_;
	TexturePool textures_{ctx_.device, 64ull << 20};
	gpu::Texture* targets_[2]{};
	gpu::RenderView* views_[2]{};
	uint32_t slot_ = 0, sampler_ = 0;
	const PassRoot* roots_ = nullptr;
	gpu::PSO *pattern_ = nullptr, *step_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_postprocess(Context& ctx, const Params& params) {
	return std::make_unique<Postprocess>(ctx, params);
}

}  // namespace nab::nga
