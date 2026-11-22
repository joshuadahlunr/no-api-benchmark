// LightweightVK pipeline_create: createShaderModule from precompiled SPIR-V and create*Pipeline, then
// destroy, per frame, as raw Vulkan does. lvk creates a pipeline lazily, the first time it is bound,
// so each frame binds it in a command buffer that is then submitted: without that the measurement
// would contain no pipeline at all. lvk's destruction is deferred to that submit, as is its cost.

#include "tests.h"

#include <nab/tests/common.h>
#include <nab/tests/pipeline_create.h>

#include <pipeline_create_cs.h>
#include <pipeline_create_fs.h>
#include <pipeline_create_vs.h>

#include <chrono>

namespace nab::lvkb {

namespace {

class PipelineCreate final : public Test {
public:
	PipelineCreate(Context& ctx, const Params& params) : ctx_(ctx), cfg_(pipeline_create::parse(params)) {}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		uint32_t salt = pipeline_create::salt(cfg_, index);
		auto t0 = std::chrono::steady_clock::now();
		{
			Pipeline p = create(salt);
			auto& cmd = ctx_.ctx->acquireCommandBuffer();
			if(cfg_.graphics) {
				bind_graphics(cmd, p);
				cmd.cmdEndRendering();
			} else {
				cmd.cmdBindComputePipeline(p.compute);
			}
			ctx_.ctx->submit(cmd);
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override {
		ctx_.ctx->wait({});
		return {};
	}

	nab::Image readback() override {
		Pipeline p = create(0);
		if(cfg_.graphics) {
			auto& cmd = ctx_.ctx->acquireCommandBuffer();
			bind_graphics(cmd, p);
			cmd.cmdDraw(3);
			cmd.cmdEndRendering();
			ctx_.ctx->wait(ctx_.ctx->submit(cmd));
			return ctx_.read_texture(target_, pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge);
		}
		auto buffer = ctx_.device_buffer(pipeline_create::kComputeWords * 4);
		uint64_t address = ctx_.ctx->gpuAddress(buffer);
		auto& cmd = ctx_.ctx->acquireCommandBuffer();
		cmd.cmdBindComputePipeline(p.compute);
		cmd.cmdPushConstants(address);
		cmd.cmdDispatch({1, 1, 1});
		ctx_.ctx->wait(ctx_.ctx->submit(cmd));
		auto bytes = ctx_.read_buffer(buffer, pipeline_create::kComputeWords * 4);
		return words_image(bytes.data(), bytes.size());
	}

private:
	struct Pipeline {
		lvk::Holder<lvk::ShaderModuleHandle> a, b;
		lvk::Holder<lvk::ComputePipelineHandle> compute;
		lvk::Holder<lvk::RenderPipelineHandle> graphics;
	};

	Pipeline create(uint32_t salt) {
		salt_ = salt;
		lvk::SpecializationConstantDesc spec;
		spec.entries[0] = {.constantId = 0, .offset = 0, .size = sizeof(uint32_t)};
		spec.data = &salt_;
		spec.dataSize = sizeof salt_;
		Pipeline p;
		lvk::Result result;
		if(cfg_.graphics) {
			p.a = ctx_.shader(pipeline_create_vs, sizeof pipeline_create_vs, lvk::Stage_Vert);
			p.b = ctx_.shader(pipeline_create_fs, sizeof pipeline_create_fs, lvk::Stage_Frag);
			lvk::RenderPipelineDesc desc{.smVert = p.a, .smFrag = p.b, .specInfo = spec};
			desc.color[0].format = lvk::Format_RGBA_UN8;
			p.graphics = ctx_.ctx->createRenderPipeline(desc, &result);
			check(result, "createRenderPipeline");
		} else {
			p.a = ctx_.shader(pipeline_create_cs, sizeof pipeline_create_cs, lvk::Stage_Comp);
			p.compute = ctx_.ctx->createComputePipeline({.smComp = p.a, .specInfo = spec}, &result);
			check(result, "createComputePipeline");
		}
		return p;
	}

	// Binding inside a render pass is what makes lvk build a graphics pipeline; the pass is left open
	// for readback() to draw in
	void bind_graphics(lvk::ICommandBuffer& cmd, const Pipeline& p) {
		if(target_.empty()) {
			lvk::Result result;
			target_ = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8,
				.dimensions = {pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge, 1},
				.usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled}, "nab target", &result);
			check(result, "createTexture");
		}
		lvk::RenderPass pass;
		pass.color[0] = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store};
		lvk::Framebuffer fb;
		fb.color[0].texture = target_;
		cmd.cmdBeginRendering(pass, fb);
		cmd.cmdBindViewport({0, 0, (float)pipeline_create::kGraphicsEdge, (float)pipeline_create::kGraphicsEdge, 0, 1});
		cmd.cmdBindScissorRect({0, 0, pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge});
		cmd.cmdBindRenderPipeline(p.graphics);
	}

	Context& ctx_;
	pipeline_create::Config cfg_;
	uint32_t salt_ = 0;
	lvk::Holder<lvk::TextureHandle> target_;
};

}  // namespace

std::unique_ptr<Test> create_pipeline_create(Context& ctx, const Params& params) {
	return std::make_unique<PipelineCreate>(ctx, params);
}

}  // namespace nab::lvkb
