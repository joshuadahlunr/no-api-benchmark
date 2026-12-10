// LightweightVK drawcalls, written the way lvk's samples draw: buffers created with their data, the
// object buffer reached by device address through a push constant, cmdBeginRendering with a
// Framebuffer, and lvk's own command buffer ring.
//   native / push  push constant {objects address, object index} per draw: lvk has no buffer
//                  descriptors, so this is its idiomatic per-draw path and both variants use it
//   baseinstance   the address pushed once, the object index as firstInstance
//   indirect       the address pushed once, one cmdDrawIndexedIndirect for every draw

#include "tests.h"

#include <nab/tests/drawcalls.h>

#include <drawcalls_fs.h>
#include <drawcalls_vs_instance.h>
#include <drawcalls_vs_push.h>

#include <chrono>

namespace nab::lvkb {

lvk::VertexInput grid_vertex_input() {
	lvk::VertexInput input;
	input.attributes[0] = {.location = 0, .binding = 0, .format = lvk::VertexFormat_Float2, .offset = 0};
	input.inputBindings[0] = {.stride = 2 * sizeof(float)};
	return input;
}

namespace {

struct Push {
	uint64_t objects;
	uint32_t object;
	uint32_t pad;
};

class Drawcalls final : public Test {
public:
	Drawcalls(Context& ctx, const Params& params) : ctx_(ctx), cfg_(drawcalls::parse(params)), frames_(ctx) {
		if(cfg_.variant == "push" || cfg_.variant == "native") variant_ = Variant::Push;
		else if(cfg_.variant == "baseinstance") variant_ = Variant::BaseInstance;
		else variant_ = Variant::Indirect;

		auto vertices = drawcalls::make_vertices(cfg_);
		auto indices = drawcalls::make_indices();
		auto objects = drawcalls::make_objects(cfg_);
		vertices_ = ctx_.device_buffer(vertices.size() * sizeof(float), vertices.data(), lvk::BufferUsageBits_Vertex);
		indices_ = ctx_.device_buffer(indices.size() * sizeof(uint32_t), indices.data(), lvk::BufferUsageBits_Index);
		objects_ = ctx_.device_buffer(objects.size() * sizeof(drawcalls::Object), objects.data());
		if(variant_ == Variant::Indirect) {
			auto cmds = drawcalls::make_indirect(cfg_);
			indirect_ = ctx_.device_buffer(cmds.size() * sizeof(drawcalls::DrawIndexedIndirect), cmds.data(), lvk::BufferUsageBits_Indirect);
		}
		objects_address_ = ctx_.ctx->gpuAddress(objects_);

		lvk::Result result;
		target_ = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {cfg_.width, cfg_.height, 1},
			.usage = lvk::TextureUsageBits_Attachment}, "nab target", &result);
		check(result, "createTexture");

		vs_ = variant_ == Variant::Push ? ctx_.shader(drawcalls_vs_push, sizeof drawcalls_vs_push, lvk::Stage_Vert)
			: ctx_.shader(drawcalls_vs_instance, sizeof drawcalls_vs_instance, lvk::Stage_Vert);
		fs_ = ctx_.shader(drawcalls_fs, sizeof drawcalls_fs, lvk::Stage_Frag);
		lvk::RenderPipelineDesc desc{.vertexInput = grid_vertex_input(), .smVert = vs_, .smFrag = fs_};
		desc.color[0].format = lvk::Format_RGBA_UN8;
		pipeline_ = ctx_.ctx->createRenderPipeline(desc, &result);
		check(result, "createRenderPipeline");
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		auto& cmd = frames_.begin();
		lvk::RenderPass pass;
		pass.color[0] = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {.float32 = {0, 0, 0, 0}}};  // drawcalls::kClearColor
		lvk::Framebuffer fb;
		fb.color[0].texture = target_;
		cmd.cmdBeginRendering(pass, fb);
		cmd.cmdBindRenderPipeline(pipeline_);
		cmd.cmdBindVertexBuffer(0, vertices_);
		cmd.cmdBindIndexBuffer(indices_, lvk::IndexFormat_UI32);

		const uint32_t n = cfg_.draws;
		Push push{.objects = objects_address_};
		cmd.cmdPushConstants(push);
		switch(variant_) {
		case Variant::Push:
			for(uint32_t i = 0; i < n; ++i) {
				if(i > 0) cmd.cmdPushConstants(i, offsetof(Push, object));
				cmd.cmdDrawIndexed(drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), 0);
			}
			break;
		case Variant::BaseInstance:
			for(uint32_t i = 0; i < n; ++i)
				cmd.cmdDrawIndexed(drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), i);
			break;
		case Variant::Indirect:
			for(uint32_t offset = 0; offset < n; offset += ctx_.max_draw_indirect_count) {
				uint32_t chunk = std::min(ctx_.max_draw_indirect_count, n - offset);
				cmd.cmdDrawIndexedIndirect(indirect_, (size_t)offset * sizeof(drawcalls::DrawIndexedIndirect), chunk, sizeof(drawcalls::DrawIndexedIndirect));
			}
			break;
		}
		cmd.cmdEndRendering();
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override { return ctx_.read_texture(target_, cfg_.width, cfg_.height); }

private:
	enum class Variant { Push, BaseInstance, Indirect };

	Context& ctx_;
	drawcalls::Config cfg_;
	Frames frames_;
	Variant variant_ = Variant::Push;
	lvk::Holder<lvk::BufferHandle> vertices_, indices_, objects_, indirect_;
	uint64_t objects_address_ = 0;
	lvk::Holder<lvk::TextureHandle> target_;
	lvk::Holder<lvk::ShaderModuleHandle> vs_, fs_;
	lvk::Holder<lvk::RenderPipelineHandle> pipeline_;
};

}  // namespace

std::unique_ptr<Test> create_drawcalls(Context& ctx, const Params& params) {
	return std::make_unique<Drawcalls>(ctx, params);
}

}  // namespace nab::lvkb
