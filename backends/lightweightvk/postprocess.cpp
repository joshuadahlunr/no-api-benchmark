// LightweightVK postprocess: a cmdBeginRendering per pass into one of two targets, the other read
// through its bindless index in a push constant and named in the pass's Dependencies, which is how lvk
// is told to transition it for sampling (its replacement for hand-written layout barriers).

#include "tests.h"

#include <nab/tests/postprocess.h>

#include <postprocess_fs_pattern.h>
#include <postprocess_fs_step.h>
#include <postprocess_vs.h>

#include <chrono>

namespace nab::lvkb {

namespace {

struct Push {
	uint32_t texture;
	uint32_t sampler;
};

class Postprocess final : public Test {
public:
	Postprocess(Context& ctx, const Params& params) : ctx_(ctx), cfg_(postprocess::parse(params)), frames_(ctx) {
		lvk::Result result;
		for(auto& t: targets_) {
			t = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {cfg_.width, cfg_.height, 1},
				.usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled}, "nab target", &result);
			check(result, "createTexture");
		}
		sampler_ = ctx_.ctx->createSampler({.minFilter = lvk::SamplerFilter_Nearest, .magFilter = lvk::SamplerFilter_Nearest,
			.wrapU = lvk::SamplerWrap_Clamp, .wrapV = lvk::SamplerWrap_Clamp, .wrapW = lvk::SamplerWrap_Clamp}, &result);
		check(result, "createSampler");
		vs_ = ctx_.shader(postprocess_vs, sizeof postprocess_vs, lvk::Stage_Vert);
		fs_pattern_ = ctx_.shader(postprocess_fs_pattern, sizeof postprocess_fs_pattern, lvk::Stage_Frag);
		fs_step_ = ctx_.shader(postprocess_fs_step, sizeof postprocess_fs_step, lvk::Stage_Frag);
		lvk::RenderPipelineDesc desc{.smVert = vs_, .smFrag = fs_pattern_};
		desc.color[0].format = lvk::Format_RGBA_UN8;
		pattern_ = ctx_.ctx->createRenderPipeline(desc, &result);
		check(result, "createRenderPipeline");
		desc.smFrag = fs_step_;
		step_ = ctx_.ctx->createRenderPipeline(desc, &result);
		check(result, "createRenderPipeline");
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		auto& cmd = frames_.begin();
		lvk::RenderPass pass;
		pass.color[0] = {.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store};
		for(uint32_t p = 0; p < cfg_.passes; ++p) {
			const uint32_t dst = p % 2, src = 1 - dst;
			lvk::Framebuffer fb;
			fb.color[0].texture = targets_[dst];
			lvk::TextureHandle source = targets_[src];
			lvk::Dependencies deps;
			if(p > 0) deps.sampledImages = {&source, 1};
			cmd.cmdBeginRendering(pass, fb, deps);
			cmd.cmdBindViewport({0, 0, (float)cfg_.width, (float)cfg_.height, 0, 1});
			cmd.cmdBindScissorRect({0, 0, cfg_.width, cfg_.height});
			if(p == 0) {
				cmd.cmdBindRenderPipeline(pattern_);
			} else {
				cmd.cmdBindRenderPipeline(step_);
				Push push{.texture = source.index(), .sampler = sampler_.index()};
				cmd.cmdPushConstants(push);
			}
			cmd.cmdDraw(3);
			cmd.cmdEndRendering();
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override {
		return ctx_.read_texture(targets_[postprocess::final_target(cfg_)], cfg_.width, cfg_.height);
	}

private:
	Context& ctx_;
	postprocess::Config cfg_;
	Frames frames_;
	lvk::Holder<lvk::TextureHandle> targets_[2];
	lvk::Holder<lvk::SamplerHandle> sampler_;
	lvk::Holder<lvk::ShaderModuleHandle> vs_, fs_pattern_, fs_step_;
	lvk::Holder<lvk::RenderPipelineHandle> pattern_, step_;
};

}  // namespace

std::unique_ptr<Test> create_postprocess(Context& ctx, const Params& params) {
	return std::make_unique<Postprocess>(ctx, params);
}

}  // namespace nab::lvkb
