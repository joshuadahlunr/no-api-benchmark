// LightweightVK sponza (harness/include/nab/tests/sponza.h), the way lvk's mesh samples draw: vertex
// input for the vertices, bindless textures named by index, and a push constant block per draw with
// buffer device addresses (frame constants, materials) and the draw's material. lvk makes the mips
// itself (createTexture's generateMipmaps) and turns the shadow map's Dependencies into barriers.

#include "tests.h"

#include <nab/tests/sponza.h>

#include <sponza_fsMasked.h>
#include <sponza_fsOpaque.h>
#include <sponza_fsShadow.h>
#include <sponza_vsMain.h>
#include <sponza_vsShadow.h>

#include <chrono>

namespace nab::lvkb {

namespace {

// Must match PushData in shaders/sponza.slang
struct Push {
	uint64_t frame;
	uint64_t materials;
	uint32_t material;
	uint32_t shadow_map;
	uint32_t material_sampler;
	uint32_t shadow_sampler;
};

class Sponza final : public Test {
public:
	Sponza(Context& ctx, const Params& params) : ctx_(ctx), cfg_(sponza::parse(params)), frames_(ctx) {
		auto scene = sponza::load();
		draws_ = scene.draws;
		opaque_ = scene.opaque_draws;
		auto constants = sponza::frame_constants(scene, cfg_);

		lvk::Result result;
		for(auto& t: scene.textures) {
			textures_.push_back(ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {t.width, t.height, 1},
				.usage = lvk::TextureUsageBits_Sampled, .numMipLevels = scene::mip_count(t.width, t.height), .data = t.rgba.data(),
				.generateMipmaps = true}, "nab sponza texture", &result));
			check(result, "createTexture");
		}
		// The shaders name textures by lvk's bindless index
		for(auto& m: scene.materials) {
			m.base_color_texture = textures_[m.base_color_texture].index();
			m.normal_texture = textures_[m.normal_texture].index();
			m.metal_rough_texture = textures_[m.metal_rough_texture].index();
		}
		vertices_ = ctx_.device_buffer(scene.vertices.size() * sizeof(scene::Vertex), scene.vertices.data(), lvk::BufferUsageBits_Vertex);
		indices_ = ctx_.device_buffer(scene.indices.size() * sizeof(uint32_t), scene.indices.data(), lvk::BufferUsageBits_Index);
		constants_ = ctx_.device_buffer(sizeof constants, &constants);
		materials_ = ctx_.device_buffer(scene.materials.size() * sizeof(scene::Material), scene.materials.data());

		shadow_color_ = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {sponza::kShadowSize, sponza::kShadowSize, 1},
			.usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled}, "nab shadow map", &result);
		check(result, "createTexture");
		shadow_depth_ = ctx_.ctx->createTexture({.format = lvk::Format_Z_F32, .dimensions = {sponza::kShadowSize, sponza::kShadowSize, 1},
			.usage = lvk::TextureUsageBits_Attachment}, "nab shadow depth", &result);
		check(result, "createTexture");
		color_ = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {cfg_.width, cfg_.height, 1},
			.usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled}, "nab target", &result);
		check(result, "createTexture");
		depth_ = ctx_.ctx->createTexture({.format = lvk::Format_Z_F32, .dimensions = {cfg_.width, cfg_.height, 1},
			.usage = lvk::TextureUsageBits_Attachment}, "nab depth", &result);
		check(result, "createTexture");
		material_sampler_ = ctx_.ctx->createSampler({.minFilter = lvk::SamplerFilter_Linear, .magFilter = lvk::SamplerFilter_Linear,
			.mipMap = lvk::SamplerMip_Linear, .wrapU = lvk::SamplerWrap_Repeat, .wrapV = lvk::SamplerWrap_Repeat, .wrapW = lvk::SamplerWrap_Repeat},
			&result);
		check(result, "createSampler");
		shadow_sampler_ = ctx_.ctx->createSampler({.minFilter = lvk::SamplerFilter_Nearest, .magFilter = lvk::SamplerFilter_Nearest,
			.wrapU = lvk::SamplerWrap_Clamp, .wrapV = lvk::SamplerWrap_Clamp, .wrapW = lvk::SamplerWrap_Clamp}, &result);
		check(result, "createSampler");

		vs_ = ctx_.shader(sponza_vsMain, sizeof sponza_vsMain, lvk::Stage_Vert);
		vs_shadow_ = ctx_.shader(sponza_vsShadow, sizeof sponza_vsShadow, lvk::Stage_Vert);
		fs_shadow_ = ctx_.shader(sponza_fsShadow, sizeof sponza_fsShadow, lvk::Stage_Frag);
		fs_opaque_ = ctx_.shader(sponza_fsOpaque, sizeof sponza_fsOpaque, lvk::Stage_Frag);
		fs_masked_ = ctx_.shader(sponza_fsMasked, sizeof sponza_fsMasked, lvk::Stage_Frag);
		shadow_pipeline_ = pipeline(vs_shadow_, fs_shadow_, false);
		opaque_pipeline_ = pipeline(vs_, fs_opaque_, true);
		masked_pipeline_ = pipeline(vs_, fs_masked_, true);
		push_ = {.frame = ctx_.ctx->gpuAddress(constants_), .materials = ctx_.ctx->gpuAddress(materials_), .material = 0,
			.shadow_map = shadow_color_.index(), .material_sampler = material_sampler_.index(), .shadow_sampler = shadow_sampler_.index()};
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		auto& cmd = frames_.begin();
		Push push = push_;

		begin(cmd, shadow_color_, shadow_depth_, sponza::kShadowSize, sponza::kShadowSize, {1, 1, 1, 1}, {});
		cmd.cmdBindRenderPipeline(shadow_pipeline_);
		cmd.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
		cmd.cmdBindVertexBuffer(0, vertices_);
		cmd.cmdBindIndexBuffer(indices_, lvk::IndexFormat_UI32);
		cmd.cmdPushConstants(push);
		for(const auto& d: draws_) cmd.cmdDrawIndexed(d.index_count, 1, d.first_index, d.vertex_offset, 0);
		cmd.cmdEndRendering();

		lvk::TextureHandle shadow = shadow_color_;
		begin(cmd, color_, depth_, cfg_.width, cfg_.height, {0.5f, 0.6f, 0.75f, 1}, {.sampledImages = {&shadow, 1}});
		cmd.cmdBindRenderPipeline(opaque_pipeline_);
		cmd.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
		cmd.cmdBindVertexBuffer(0, vertices_);
		cmd.cmdBindIndexBuffer(indices_, lvk::IndexFormat_UI32);
		uint32_t bound = UINT32_MAX;
		for(uint32_t i = 0; i < draws_.size(); ++i) {
			const auto& d = draws_[i];
			if(i == opaque_) cmd.cmdBindRenderPipeline(masked_pipeline_);
			if(d.material != bound) {
				push.material = d.material;
				cmd.cmdPushConstants(push);
				bound = d.material;
			}
			cmd.cmdDrawIndexed(d.index_count, 1, d.first_index, d.vertex_offset, 0);
		}
		cmd.cmdEndRendering();
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override { return ctx_.read_texture(color_, cfg_.width, cfg_.height); }

private:
	static void begin(lvk::ICommandBuffer& cmd, lvk::TextureHandle color, lvk::TextureHandle depth, uint32_t width, uint32_t height,
		std::array<float, 4> clear, const lvk::Dependencies& deps) {
		lvk::RenderPass pass;
		pass.color[0] = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {.float32 = {clear[0], clear[1], clear[2], clear[3]}}};
		pass.depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_DontCare, .clearDepth = 1.0f};
		lvk::Framebuffer fb;
		fb.color[0].texture = color;
		fb.depthStencil.texture = depth;
		cmd.cmdBeginRendering(pass, fb, deps);
		cmd.cmdBindViewport({0, 0, (float)width, (float)height, 0, 1});
		cmd.cmdBindScissorRect({0, 0, width, height});
	}

	lvk::Holder<lvk::RenderPipelineHandle> pipeline(lvk::ShaderModuleHandle vs, lvk::ShaderModuleHandle fs, bool full_vertex) {
		lvk::VertexInput input;
		input.attributes[0] = {.location = 0, .binding = 0, .format = lvk::VertexFormat_Float3, .offset = offsetof(scene::Vertex, position)};
		if(full_vertex) {
			input.attributes[1] = {.location = 1, .binding = 0, .format = lvk::VertexFormat_Float3, .offset = offsetof(scene::Vertex, normal)};
			input.attributes[2] = {.location = 2, .binding = 0, .format = lvk::VertexFormat_Float4, .offset = offsetof(scene::Vertex, tangent)};
			input.attributes[3] = {.location = 3, .binding = 0, .format = lvk::VertexFormat_Float2, .offset = offsetof(scene::Vertex, uv)};
		}
		input.inputBindings[0].stride = sizeof(scene::Vertex);
		lvk::RenderPipelineDesc desc{.vertexInput = input, .smVert = vs, .smFrag = fs};
		desc.color[0].format = lvk::Format_RGBA_UN8;
		desc.depthFormat = lvk::Format_Z_F32;
		lvk::Result result;
		auto p = ctx_.ctx->createRenderPipeline(desc, &result);
		check(result, "createRenderPipeline");
		return p;
	}

	Context& ctx_;
	sponza::Config cfg_;
	Frames frames_;
	std::vector<scene::Draw> draws_;
	uint32_t opaque_ = 0;
	Push push_{};
	std::vector<lvk::Holder<lvk::TextureHandle>> textures_;
	lvk::Holder<lvk::BufferHandle> vertices_, indices_, constants_, materials_;
	lvk::Holder<lvk::TextureHandle> shadow_color_, shadow_depth_, color_, depth_;
	lvk::Holder<lvk::SamplerHandle> material_sampler_, shadow_sampler_;
	lvk::Holder<lvk::ShaderModuleHandle> vs_, vs_shadow_, fs_shadow_, fs_opaque_, fs_masked_;
	lvk::Holder<lvk::RenderPipelineHandle> shadow_pipeline_, opaque_pipeline_, masked_pipeline_;
};

}  // namespace

std::unique_ptr<Test> create_sponza(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params); }

}  // namespace nab::lvkb
