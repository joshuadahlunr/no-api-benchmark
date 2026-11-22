// LightweightVK binding_changes: the drawcalls scene with a pipeline and/or texture switch per draw.
// Textures are lvk's bindless path: the texture's index travels in the per-draw push constant, so a
// texture switch binds nothing. Pipelines are one shader specialized per index, switched with
// cmdBindRenderPipeline when the draw uses another one.

#include "tests.h"

#include <nab/tests/binding_changes.h>

#include <binding_changes_fs.h>
#include <binding_changes_vs.h>

#include <chrono>

namespace nab::lvkb {

namespace {

struct Push {
	uint64_t objects;
	uint32_t object;
	uint32_t texture;
	uint32_t sampler;
	uint32_t pad;
};

class BindingChanges final : public Test {
public:
	BindingChanges(Context& ctx, const Params& params) : ctx_(ctx), cfg_(binding_changes::parse(params)), frames_(ctx) {
		const auto& g = cfg_.grid;
		auto vertices = drawcalls::make_vertices(g);
		auto indices = drawcalls::make_indices();
		auto objects = drawcalls::make_objects(g);
		vertices_ = ctx_.device_buffer(vertices.size() * sizeof(float), vertices.data(), lvk::BufferUsageBits_Vertex);
		indices_ = ctx_.device_buffer(indices.size() * sizeof(uint32_t), indices.data(), lvk::BufferUsageBits_Index);
		objects_ = ctx_.device_buffer(objects.size() * sizeof(drawcalls::Object), objects.data());
		objects_address_ = ctx_.ctx->gpuAddress(objects_);

		lvk::Result result;
		for(uint32_t t = 0; t < cfg_.distinct; ++t) {
			auto texels = binding_changes::make_texture(t);
			textures_.push_back(ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8,
				.dimensions = {binding_changes::kTextureSize, binding_changes::kTextureSize, 1}, .usage = lvk::TextureUsageBits_Sampled,
				.data = texels.data()}, "nab texture", &result));
			check(result, "createTexture");
		}
		sampler_ = ctx_.ctx->createSampler({.minFilter = lvk::SamplerFilter_Nearest, .magFilter = lvk::SamplerFilter_Nearest,
			.wrapU = lvk::SamplerWrap_Clamp, .wrapV = lvk::SamplerWrap_Clamp, .wrapW = lvk::SamplerWrap_Clamp}, &result);
		check(result, "createSampler");
		target_ = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {g.width, g.height, 1},
			.usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled}, "nab target", &result);
		check(result, "createTexture");

		vs_ = ctx_.shader(binding_changes_vs, sizeof binding_changes_vs, lvk::Stage_Vert);
		fs_ = ctx_.shader(binding_changes_fs, sizeof binding_changes_fs, lvk::Stage_Frag);
		specialization_.resize(cfg_.distinct);
		for(uint32_t p = 0; p < cfg_.distinct; ++p) {
			specialization_[p] = p;
			lvk::RenderPipelineDesc desc{.vertexInput = grid_vertex_input(), .smVert = vs_, .smFrag = fs_};
			desc.specInfo.entries[0] = {.constantId = 0, .offset = 0, .size = sizeof(uint32_t)};
			desc.specInfo.data = &specialization_[p];
			desc.specInfo.dataSize = sizeof(uint32_t);
			desc.color[0].format = lvk::Format_RGBA_UN8;
			pipelines_.push_back(ctx_.ctx->createRenderPipeline(desc, &result));
			check(result, "createRenderPipeline");
		}
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		auto& cmd = frames_.begin();
		lvk::RenderPass pass;
		pass.color[0] = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {.float32 = {0, 0, 0, 0}}};
		lvk::Framebuffer fb;
		fb.color[0].texture = target_;
		cmd.cmdBeginRendering(pass, fb);
		cmd.cmdBindViewport({0, 0, (float)cfg_.grid.width, (float)cfg_.grid.height, 0, 1});
		cmd.cmdBindScissorRect({0, 0, cfg_.grid.width, cfg_.grid.height});
		cmd.cmdBindVertexBuffer(0, vertices_);
		cmd.cmdBindIndexBuffer(indices_, lvk::IndexFormat_UI32);
		Push push{.objects = objects_address_, .sampler = sampler_.index()};
		uint32_t bound_pipeline = UINT32_MAX;
		for(uint32_t i = 0; i < cfg_.grid.draws; ++i) {
			uint32_t p = binding_changes::pipeline_of(cfg_, i);
			if(p != bound_pipeline) {
				cmd.cmdBindRenderPipeline(pipelines_[p]);
				bound_pipeline = p;
			}
			push.object = i;
			push.texture = textures_[binding_changes::texture_of(cfg_, i)].index();
			cmd.cmdPushConstants(push);
			cmd.cmdDrawIndexed(drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), 0);
		}
		cmd.cmdEndRendering();
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override { return ctx_.read_texture(target_, cfg_.grid.width, cfg_.grid.height); }

private:
	Context& ctx_;
	binding_changes::Config cfg_;
	Frames frames_;
	lvk::Holder<lvk::BufferHandle> vertices_, indices_, objects_;
	uint64_t objects_address_ = 0;
	std::vector<lvk::Holder<lvk::TextureHandle>> textures_;
	lvk::Holder<lvk::SamplerHandle> sampler_;
	lvk::Holder<lvk::TextureHandle> target_;
	lvk::Holder<lvk::ShaderModuleHandle> vs_, fs_;
	std::vector<uint32_t> specialization_;
	std::vector<lvk::Holder<lvk::RenderPipelineHandle>> pipelines_;
};

}  // namespace

std::unique_ptr<Test> create_binding_changes(Context& ctx, const Params& params) {
	return std::make_unique<BindingChanges>(ctx, params);
}

}  // namespace nab::lvkb
