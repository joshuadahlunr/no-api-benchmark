// LightweightVK sponza (harness/include/nab/tests/sponza.h), the way lvk's mesh samples draw: vertex
// input for the vertices, bindless textures named by index, and a push constant block per draw with
// buffer device addresses (frame constants, materials) and the draw's material. lvk makes the mips
// itself (createTexture's generateMipmaps), or takes every level of Bistro's compressed textures in
// one upload, and turns the shadow map's Dependencies into barriers.
//
// Bistro's gpu variant (nab/tests/bistro.h) is lvk's GPU-driven path: textures are bindless already,
// so a compute pipeline writes the arguments to buffers named by device address, and each array is
// one cmdDrawIndexedIndirect; the Dependencies on those buffers become the barriers.

#include "tests.h"

#include <nab/tests/bistro.h>
#include <nab/tests/sponza.h>

#include <bistro_csCull.h>
#include <bistro_fsMasked.h>
#include <bistro_fsOpaque.h>
#include <bistro_vsMain.h>
#include <post_fsBloomDown.h>
#include <post_fsBloomUp.h>
#include <post_fsComposite.h>
#include <post_fsGtao.h>
#include <post_vsFullscreen.h>
#include <sponza_fsMasked.h>
#include <sponza_fsSky.h>
#include <sponza_vsFullscreen.h>
#include <sponza_fsOpaque.h>
#include <sponza_fsShadow.h>
#include <sponza_vsMain.h>
#include <sponza_vsShadow.h>

#include <array>
#include <chrono>
#include <format>
#include <span>
#include <stdexcept>
#include <vector>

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
	uint32_t sky;
	uint32_t padding;
};

// Must match PostPush in shaders/scene_post.slang
struct PostPush {
	uint64_t frame;
	uint32_t padding[2];
	uint32_t inputs[4];  // bindless indices
	uint32_t linear_sampler;
	uint32_t padding2[3];
	float params[4];
};
static_assert(sizeof(PostPush) == 64);

constexpr uint32_t kBloomLevels = 6;

// How a pipeline takes its vertices, and whether it attaches a depth buffer
enum class Vertices { full, position, none };
enum class DepthMode { write, none };

// KTX2 names its formats by VkFormat; lvk's BC formats are the ones mapped
lvk::Format lvk_format(uint32_t vk_format) {
	switch(vk_format) {
	case 133: return lvk::Format_BC1_RGBA;  // VK_FORMAT_BC1_RGBA_UNORM_BLOCK
	case 134: return lvk::Format_BC1_SRGBA;
	case 135: return lvk::Format_BC2_RGBA;
	case 136: return lvk::Format_BC2_SRGBA;
	case 137: return lvk::Format_BC3_RGBA;
	case 138: return lvk::Format_BC3_SRGBA;
	case 145: return lvk::Format_BC7_RGBA;  // VK_FORMAT_BC7_UNORM_BLOCK
	case 146: return lvk::Format_BC7_SRGBA;
	case 97: return lvk::Format_RGBA_F16;  // VK_FORMAT_R16G16B16A16_SFLOAT, the sky
	}
	throw std::runtime_error(std::format("no lvk format mapped for VkFormat {}", vk_format));
}

// Must match PushData in shaders/bistro.slang and CullPush in shaders/bistro_cull.slang
struct BistroPush {
	uint64_t frame;
	uint64_t materials;
	uint64_t draw_materials;
	uint32_t shadow_map;
	uint32_t material_sampler;
	uint32_t shadow_sampler;
	uint32_t sky;
};

struct CullPush {
	uint64_t frame;
	uint64_t draws;
	uint64_t shadow_args;
	uint64_t opaque_args;
	uint64_t masked_args;
	uint32_t draw_count;
	uint32_t padding;
};

class Sponza final : public Test {
public:
	Sponza(Context& ctx, const Params& params, sponza::RasterScene which) : ctx_(ctx), cfg_(sponza::parse(params, which)), frames_(ctx) {
		gpu_driven_ = which == sponza::RasterScene::bistro && bistro::parse_variant(params) == bistro::Variant::gpu;
		cpu_culled_ = which == sponza::RasterScene::bistro && !gpu_driven_;
		if(cfg_.samples > 1 && !(ctx_.ctx->getFramebufferMSAABitMask() & cfg_.samples))
			throw Unsupported(std::format("device does not support {}x MSAA", cfg_.samples));
		auto [scene, constants, sky] = sponza::load(which, cfg_);
		draws_ = scene.draws;
		opaque_ = scene.opaque_draws;
		frame_constants_ = constants;
		for(uint32_t i = 0; i < draws_.size(); ++i) shadow_list_.push_back(i), main_list_.push_back(i);

		lvk::Result result;
		std::vector<lvk::TextureHandle> need_mips;
		for(auto& t: scene.textures) {
			if(t.compressed()) {
				const lvk::Format format = lvk_format(t.vk_format);
				if(!ctx_.ctx->supportsTextureFormat(format)) throw Unsupported(std::format("device can't sample VkFormat {} textures", t.vk_format));
				std::vector<uint8_t> packed;  // lvk takes the levels back to back
				for(auto& l: t.levels) packed.insert(packed.end(), l.begin(), l.end());
				textures_.push_back(ctx_.ctx->createTexture({.format = format, .dimensions = {t.width, t.height, 1}, .usage = lvk::TextureUsageBits_Sampled,
					.numMipLevels = (uint32_t)t.levels.size(), .data = packed.data(), .dataNumMipLevels = (uint32_t)t.levels.size()},
					"nab bistro texture", &result));
				check(result, "createTexture");
				continue;
			}
			const uint32_t mips = scene::mip_count(t.width, t.height);
			textures_.push_back(ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {t.width, t.height, 1},
				.usage = lvk::TextureUsageBits_Sampled, .numMipLevels = mips, .data = t.rgba.data(),
				.generateMipmaps = false}, "nab sponza texture", &result));
			check(result, "createTexture");
			if(mips > 1) need_mips.push_back(textures_.back());
		}
		if(!need_mips.empty()) {
			auto& cmd = ctx_.ctx->acquireCommandBuffer();
			for(lvk::TextureHandle t: need_mips) cmd.cmdGenerateMipmap(t);
			ctx_.ctx->wait(ctx_.ctx->submit(cmd));
		}
		// The shaders name textures by lvk's bindless index
		for(auto& m: scene.materials) {
			m.base_color_texture = textures_[m.base_color_texture].index();
			m.normal_texture = textures_[m.normal_texture].index();
			m.metal_rough_texture = textures_[m.metal_rough_texture].index();
			m.emissive_texture = textures_[m.emissive_texture].index();
		}
		vertices_ = ctx_.device_buffer(scene.vertices.size() * sizeof(scene::Vertex), scene.vertices.data(), lvk::BufferUsageBits_Vertex);
		indices_ = ctx_.device_buffer(scene.indices.size() * sizeof(uint32_t), scene.indices.data(), lvk::BufferUsageBits_Index);
		constants_ = ctx_.device_buffer(sizeof constants, &constants);
		materials_ = ctx_.device_buffer(scene.materials.size() * sizeof(scene::Material), scene.materials.data());

		shadow_color_ = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {cfg_.shadow_size, cfg_.shadow_size, 1},
			.usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled}, "nab shadow map", &result);
		check(result, "createTexture");
		shadow_depth_ = ctx_.ctx->createTexture({.format = lvk::Format_Z_F32, .dimensions = {cfg_.shadow_size, cfg_.shadow_size, 1},
			.usage = lvk::TextureUsageBits_Attachment}, "nab shadow depth", &result);
		check(result, "createTexture");
		color_ = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_UN8, .dimensions = {cfg_.width, cfg_.height, 1},
			.usage = lvk::TextureUsageBits_Attachment}, "nab target", &result);
		check(result, "createTexture");
		depth_ = ctx_.ctx->createTexture({.format = lvk::Format_Z_F32, .dimensions = {cfg_.width, cfg_.height, 1},
			.numSamples = cfg_.samples, .usage = lvk::TextureUsageBits_Attachment}, "nab depth", &result);
		check(result, "createTexture");
		if(cfg_.samples > 1) {  // at 1x the main pass renders straight into hdr_ and ambient_
			hdr_msaa_ = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_F16, .dimensions = {cfg_.width, cfg_.height, 1},
				.numSamples = cfg_.samples, .usage = lvk::TextureUsageBits_Attachment}, "nab radiance samples", &result);
			check(result, "createTexture");
			ambient_msaa_ = ctx_.ctx->createTexture({.format = lvk::Format_RGBA_F16, .dimensions = {cfg_.width, cfg_.height, 1},
				.numSamples = cfg_.samples, .usage = lvk::TextureUsageBits_Attachment}, "nab ambient samples", &result);
			check(result, "createTexture");
		}
		auto post_target = [&](lvk::Format format, uint32_t width, uint32_t height, const char* name) {
			auto t = ctx_.ctx->createTexture({.format = format, .dimensions = {width, height, 1},
				.usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled}, name, &result);
			check(result, "createTexture");
			return t;
		};
		hdr_ = post_target(lvk::Format_RGBA_F16, cfg_.width, cfg_.height, "nab radiance");
		ambient_ = post_target(lvk::Format_RGBA_F16, cfg_.width, cfg_.height, "nab ambient");
		ao_ = post_target(lvk::Format_RGBA_UN8, cfg_.width, cfg_.height, "nab ambient occlusion");
		for(uint32_t i = 0; i < kBloomLevels; ++i) {
			bloom_size_[i] = {std::max(cfg_.width >> (i + 1), 1u), std::max(cfg_.height >> (i + 1), 1u)};
			bloom_down_[i] = post_target(lvk::Format_RGBA_F16, bloom_size_[i][0], bloom_size_[i][1], "nab bloom down");
			if(i + 1 < kBloomLevels) bloom_up_[i] = post_target(lvk::Format_RGBA_F16, bloom_size_[i][0], bloom_size_[i][1], "nab bloom up");
		}
		post_sampler_ = ctx_.ctx->createSampler({.minFilter = lvk::SamplerFilter_Linear, .magFilter = lvk::SamplerFilter_Linear,
			.wrapU = lvk::SamplerWrap_Clamp, .wrapV = lvk::SamplerWrap_Clamp, .wrapW = lvk::SamplerWrap_Clamp}, &result);
		check(result, "createSampler");
		{
			std::vector<uint8_t> packed;  // lvk takes the levels back to back
			for(auto& l: sky.levels) packed.insert(packed.end(), l.begin(), l.end());
			sky_ = ctx_.ctx->createTexture({.format = lvk_format(sky.vk_format), .dimensions = {sky.width, sky.height, 1}, .usage = lvk::TextureUsageBits_Sampled,
				.numMipLevels = (uint32_t)sky.levels.size(), .data = packed.data(), .dataNumMipLevels = (uint32_t)sky.levels.size()}, "nab sky", &result);
			check(result, "createTexture");
		}
		material_sampler_ = ctx_.ctx->createSampler({.minFilter = lvk::SamplerFilter_Linear, .magFilter = lvk::SamplerFilter_Linear,
			.mipMap = lvk::SamplerMip_Linear, .wrapU = lvk::SamplerWrap_Repeat, .wrapV = lvk::SamplerWrap_Repeat, .wrapW = lvk::SamplerWrap_Repeat,
			.maxAnisotropic = sponza::kMaxAnisotropy},
			&result);
		check(result, "createSampler");
		shadow_sampler_ = ctx_.ctx->createSampler({.minFilter = lvk::SamplerFilter_Nearest, .magFilter = lvk::SamplerFilter_Nearest,
			.wrapU = lvk::SamplerWrap_Clamp, .wrapV = lvk::SamplerWrap_Clamp, .wrapW = lvk::SamplerWrap_Clamp}, &result);
		check(result, "createSampler");

		vs_shadow_ = ctx_.shader(sponza_vsShadow, sizeof sponza_vsShadow, lvk::Stage_Vert);
		fs_shadow_ = ctx_.shader(sponza_fsShadow, sizeof sponza_fsShadow, lvk::Stage_Frag);
		vs_fullscreen_ = ctx_.shader(sponza_vsFullscreen, sizeof sponza_vsFullscreen, lvk::Stage_Vert);
		fs_sky_ = ctx_.shader(sponza_fsSky, sizeof sponza_fsSky, lvk::Stage_Frag);
		post_vs_ = ctx_.shader(post_vsFullscreen, sizeof post_vsFullscreen, lvk::Stage_Vert);
		post_fs_composite_ = ctx_.shader(post_fsComposite, sizeof post_fsComposite, lvk::Stage_Frag);
		post_fs_gtao_ = ctx_.shader(post_fsGtao, sizeof post_fsGtao, lvk::Stage_Frag);
		post_fs_down_ = ctx_.shader(post_fsBloomDown, sizeof post_fsBloomDown, lvk::Stage_Frag);
		post_fs_up_ = ctx_.shader(post_fsBloomUp, sizeof post_fsBloomUp, lvk::Stage_Frag);
		shadow_pipeline_ = pipeline(vs_shadow_, fs_shadow_, Vertices::position, lvk::Format_RGBA_UN8);
		if(!gpu_driven_) {
			vs_ = ctx_.shader(sponza_vsMain, sizeof sponza_vsMain, lvk::Stage_Vert);
			fs_opaque_ = ctx_.shader(sponza_fsOpaque, sizeof sponza_fsOpaque, lvk::Stage_Frag);
			fs_masked_ = ctx_.shader(sponza_fsMasked, sizeof sponza_fsMasked, lvk::Stage_Frag);
			opaque_pipeline_ = pipeline(vs_, fs_opaque_, Vertices::full, lvk::Format_RGBA_F16, DepthMode::write, cfg_.samples, 2);
			masked_pipeline_ = pipeline(vs_, fs_masked_, Vertices::full, lvk::Format_RGBA_F16, DepthMode::write, cfg_.samples, 2);
		}
		sky_pipeline_ = pipeline(vs_fullscreen_, fs_sky_, Vertices::none, lvk::Format_RGBA_F16, DepthMode::write, cfg_.samples, 2);
		gtao_pipeline_ = pipeline(post_vs_, post_fs_gtao_, Vertices::none, lvk::Format_RGBA_UN8, DepthMode::none);
		down_pipeline_ = pipeline(post_vs_, post_fs_down_, Vertices::none, lvk::Format_RGBA_F16, DepthMode::none);
		up_pipeline_ = pipeline(post_vs_, post_fs_up_, Vertices::none, lvk::Format_RGBA_F16, DepthMode::none);
		composite_pipeline_ = pipeline(post_vs_, post_fs_composite_, Vertices::none, lvk::Format_RGBA_UN8, DepthMode::none);
		push_ = {.frame = ctx_.ctx->gpuAddress(constants_), .materials = ctx_.ctx->gpuAddress(materials_), .material = 0,
			.shadow_map = shadow_color_.index(), .material_sampler = material_sampler_.index(), .shadow_sampler = shadow_sampler_.index(), .sky = sky_.index()};
		make_post_passes();
		if(gpu_driven_) make_gpu_driven(scene);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		if(cpu_culled_) bistro::cull_cpu(frame_constants_, draws_, shadow_list_, main_list_);
		auto& cmd = frames_.begin();
		Push push = push_;
		auto draw_indirect = [&](lvk::BufferHandle buf, uint32_t count) {
			for(uint32_t offset = 0; offset < count; offset += ctx_.max_draw_indirect_count) {
				uint32_t chunk = std::min(ctx_.max_draw_indirect_count, count - offset);
				cmd.cmdDrawIndexedIndirect(buf, (size_t)offset * sizeof(bistro::DrawArgs), chunk, sizeof(bistro::DrawArgs));
			}
		};

		if(gpu_driven_) {
			// WAR against last frame's indirect reads, then RAW into this frame's indirect reads
			cmd.cmdBarrier({
				.srcStages = lvk::PipelineStageBits_DrawIndirect,
				.srcAccess = 0,
				.dstStages = lvk::PipelineStageBits_Compute,
				.dstAccess = 0,
			});
			cmd.cmdBindComputePipeline(cull_pipeline_);
			cmd.cmdPushConstants(cull_push_);
			cmd.cmdDispatch({cull_groups_, 1, 1});
			cmd.cmdBarrier({
				.srcStages = lvk::PipelineStageBits_Compute,
				.srcAccess = lvk::AccessBits_ShaderWrite,
				.dstStages = lvk::PipelineStageBits_DrawIndirect,
				.dstAccess = lvk::AccessBits_IndirectRead,
			});
		}
		begin(cmd, shadow_color_, shadow_depth_, {1, 1, 1, 1}, {});
		cmd.cmdBindRenderPipeline(shadow_pipeline_);
		cmd.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
		cmd.cmdBindVertexBuffer(0, vertices_);
		cmd.cmdBindIndexBuffer(indices_, lvk::IndexFormat_UI32);
		cmd.cmdPushConstants(push);
		if(gpu_driven_) draw_indirect(shadow_args_, (uint32_t)draws_.size());
		else
			for(uint32_t i: shadow_list_) cmd.cmdDrawIndexed(draws_[i].index_count, 1, draws_[i].first_index, draws_[i].vertex_offset, 0);
		cmd.cmdEndRendering();

		lvk::TextureHandle shadow = shadow_color_;
		if(cfg_.samples > 1) begin(cmd, hdr_msaa_, depth_, {0, 0, 0, 1}, {.sampledImages = {&shadow, 1}}, hdr_, ambient_msaa_, ambient_);
		else begin(cmd, hdr_, depth_, {0, 0, 0, 1}, {.sampledImages = {&shadow, 1}}, {}, ambient_, {});
		cmd.cmdBindRenderPipeline(gpu_driven_ ? gd_opaque_ : opaque_pipeline_);
		cmd.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
		if(gpu_driven_) {
			cmd.cmdPushConstants(gd_push_);
			draw_indirect(opaque_args_, opaque_);
			cmd.cmdBindRenderPipeline(gd_masked_);
			draw_indirect(masked_args_, (uint32_t)draws_.size() - opaque_);
		} else {
			uint32_t bound = UINT32_MAX;
			bool masked = false;
			for(uint32_t i: main_list_) {
				const auto& d = draws_[i];
				if(!masked && i >= opaque_) cmd.cmdBindRenderPipeline(masked_pipeline_), masked = true;
				if(d.material != bound) {
					if(bound == UINT32_MAX) {
						push.material = d.material;
						cmd.cmdPushConstants(push);
					} else {
						cmd.cmdPushConstants(d.material, offsetof(Push, material));
					}
					bound = d.material;
				}
				cmd.cmdDrawIndexed(d.index_count, 1, d.first_index, d.vertex_offset, 0);
			}
		}
		// The sky behind everything
		cmd.cmdBindRenderPipeline(sky_pipeline_);
		cmd.cmdBindDepthState({.compareOp = lvk::CompareOp_LessEqual, .isDepthWriteEnabled = false});
		if(gpu_driven_) cmd.cmdPushConstants(push_);
		cmd.cmdDraw(3);
		cmd.cmdEndRendering();

		// GTAO, the bloom chains, the composite: a fullscreen triangle each, transitioning only newly written inputs
		for(auto& p: post_passes_) {
			begin(cmd, p.target, {}, {0, 0, 0, 1}, {.sampledImages = {p.inputs.data(), p.input_count}}, {}, {}, {}, false);
			cmd.cmdBindRenderPipeline(p.pipeline);
			cmd.cmdPushConstants(p.push);
			cmd.cmdDraw(3);
			cmd.cmdEndRendering();
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override { return ctx_.read_texture(color_, cfg_.width, cfg_.height); }

private:
	// The passes after the main one, in order: GTAO, the bloom down chain, back up, the composite. An
	// input a pass doesn't read names the sky, which no pass renders to. Only inputs that have not
	// already been transitioned to SHADER_READ_ONLY_OPTIMAL this frame are listed in `deps`, avoiding
	// redundant same-layout barriers in lvk's transitionLayout().
	void make_post_passes() {
		auto pass = [&](lvk::RenderPipelineHandle pipeline, std::vector<lvk::TextureHandle> inputs, std::vector<lvk::TextureHandle> deps,
			lvk::TextureHandle target, uint32_t width, uint32_t height, float tx = 0, float ty = 0) {
			PostPass p{pipeline, target, width, height, {}, (uint32_t)deps.size(),
				{.frame = ctx_.ctx->gpuAddress(constants_), .linear_sampler = post_sampler_.index(), .params = {tx, ty, float(width), float(height)}}};
			for(uint32_t k = 0; k < 4; ++k) {
				lvk::TextureHandle input = k < inputs.size() ? inputs[k] : lvk::TextureHandle(sky_);
				p.push.inputs[k] = input.index();
				if(k < deps.size()) p.inputs[k] = deps[k];
			}
			post_passes_.push_back(p);
		};
		pass(gtao_pipeline_, {ambient_}, {ambient_}, ao_, cfg_.width, cfg_.height);
		for(uint32_t i = 0; i < kBloomLevels; ++i) {
			const uint32_t sw = i ? bloom_size_[i - 1][0] : cfg_.width, sh = i ? bloom_size_[i - 1][1] : cfg_.height;
			lvk::TextureHandle src = i ? lvk::TextureHandle(bloom_down_[i - 1]) : lvk::TextureHandle(hdr_);
			pass(down_pipeline_, {src}, {src}, bloom_down_[i], bloom_size_[i][0], bloom_size_[i][1], 1.0f / sw, 1.0f / sh);
		}
		for(uint32_t i = kBloomLevels - 1; i-- > 0;) {
			// bloom_down_[i] was already transitioned when downsampled into bloom_down_[i + 1]; only `below` is newly written
			lvk::TextureHandle below = i + 2 < kBloomLevels ? lvk::TextureHandle(bloom_up_[i + 1]) : lvk::TextureHandle(bloom_down_[i + 1]);
			pass(up_pipeline_, {bloom_down_[i], below}, {below}, bloom_up_[i], bloom_size_[i][0], bloom_size_[i][1],
				1.0f / bloom_size_[i + 1][0], 1.0f / bloom_size_[i + 1][1]);
		}
		// hdr_ and ambient_ were already transitioned by bloom_down_[0] and gtao; only ao_ and bloom_up_[0] are newly written
		pass(composite_pipeline_, {hdr_, ambient_, ao_, bloom_up_[0]}, {ao_, bloom_up_[0]}, color_, cfg_.width, cfg_.height);
	}

	void make_gpu_driven(const scene::Scene& scene) {
		auto draws = bistro::cull_draws(scene);
		const uint32_t n = (uint32_t)draws.size();
		std::vector<uint32_t> draw_materials;
		for(auto& d: draws) draw_materials.push_back(d.material);
		cull_draws_ = ctx_.device_buffer(draws.size() * sizeof(bistro::CullDraw), draws.data());
		draw_materials_ = ctx_.device_buffer(draw_materials.size() * sizeof(uint32_t), draw_materials.data());
		shadow_args_ = ctx_.device_buffer(n * sizeof(bistro::DrawArgs), nullptr, lvk::BufferUsageBits_Indirect);
		opaque_args_ = ctx_.device_buffer(std::max(opaque_, 1u) * sizeof(bistro::DrawArgs), nullptr, lvk::BufferUsageBits_Indirect);
		masked_args_ = ctx_.device_buffer(std::max(n - opaque_, 1u) * sizeof(bistro::DrawArgs), nullptr, lvk::BufferUsageBits_Indirect);
		cull_groups_ = (n + bistro::kCullGroupSize - 1) / bistro::kCullGroupSize;

		auto address = [&](lvk::BufferHandle b) { return ctx_.ctx->gpuAddress(b); };
		cull_push_ = {address(constants_), address(cull_draws_), address(shadow_args_), address(opaque_args_), address(masked_args_), n, 0};
		gd_push_ = {address(constants_), address(materials_), address(draw_materials_), shadow_color_.index(), material_sampler_.index(), shadow_sampler_.index(), sky_.index()};

		lvk::Result result;
		cs_cull_ = ctx_.shader(bistro_csCull, sizeof bistro_csCull, lvk::Stage_Comp);
		cull_pipeline_ = ctx_.ctx->createComputePipeline({.smComp = cs_cull_}, &result);
		check(result, "createComputePipeline");
		gd_vs_ = ctx_.shader(bistro_vsMain, sizeof bistro_vsMain, lvk::Stage_Vert);
		gd_fs_opaque_ = ctx_.shader(bistro_fsOpaque, sizeof bistro_fsOpaque, lvk::Stage_Frag);
		gd_fs_masked_ = ctx_.shader(bistro_fsMasked, sizeof bistro_fsMasked, lvk::Stage_Frag);
		gd_opaque_ = pipeline(gd_vs_, gd_fs_opaque_, Vertices::full, lvk::Format_RGBA_F16, DepthMode::write, cfg_.samples, 2);
		gd_masked_ = pipeline(gd_vs_, gd_fs_masked_, Vertices::full, lvk::Format_RGBA_F16, DepthMode::write, cfg_.samples, 2);
	}

	// With `resolve`, the color is multisampled and averaged into it at the end; color1 is a second target, resolved into resolve1
	static void begin(lvk::ICommandBuffer& cmd, lvk::TextureHandle color, lvk::TextureHandle depth,
		std::array<float, 4> clear, const lvk::Dependencies& deps, lvk::TextureHandle resolve = {}, lvk::TextureHandle color1 = {},
		lvk::TextureHandle resolve1 = {}, bool clear_color = true) {
		lvk::RenderPass pass;
		for(int k = 0; k < (color1.valid() ? 2 : 1); ++k)
			pass.color[k] = {.loadOp = clear_color ? lvk::LoadOp_Clear : lvk::LoadOp_DontCare,
				.storeOp = resolve.valid() ? lvk::StoreOp_DontCare : lvk::StoreOp_Store,
				.clearColor = {.float32 = {clear[0], clear[1], clear[2], clear[3]}}};
		pass.depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_DontCare, .clearDepth = 1.0f};
		lvk::Framebuffer fb;
		fb.color[0].texture = color;
		fb.color[0].resolveTexture = resolve;
		fb.color[1].texture = color1;
		fb.color[1].resolveTexture = resolve1;
		fb.depthStencil.texture = depth;
		cmd.cmdBeginRendering(pass, fb, deps);
	}

	lvk::Holder<lvk::RenderPipelineHandle> pipeline(lvk::ShaderModuleHandle vs, lvk::ShaderModuleHandle fs, Vertices vertices = Vertices::full,
		lvk::Format color = lvk::Format_RGBA_F16, DepthMode depth = DepthMode::write, uint32_t samples = 1, uint32_t colors = 1) {
		lvk::VertexInput input;
		if(vertices != Vertices::none)
			input.attributes[0] = {.location = 0, .binding = 0, .format = lvk::VertexFormat_Float3, .offset = offsetof(scene::Vertex, position)};
		if(vertices == Vertices::full) {
			input.attributes[1] = {.location = 1, .binding = 0, .format = lvk::VertexFormat_Float3, .offset = offsetof(scene::Vertex, normal)};
			input.attributes[2] = {.location = 2, .binding = 0, .format = lvk::VertexFormat_Float4, .offset = offsetof(scene::Vertex, tangent)};
			input.attributes[3] = {.location = 3, .binding = 0, .format = lvk::VertexFormat_Float2, .offset = offsetof(scene::Vertex, uv)};
		}
		if(vertices != Vertices::none) input.inputBindings[0].stride = sizeof(scene::Vertex);
		lvk::RenderPipelineDesc desc{.vertexInput = input, .smVert = vs, .smFrag = fs};
		for(uint32_t k = 0; k < colors; ++k) desc.color[k].format = color;
		desc.depthFormat = depth == DepthMode::none ? lvk::Format_Invalid : lvk::Format_Z_F32;
		desc.samplesCount = samples;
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
	lvk::Holder<lvk::TextureHandle> sky_, hdr_, hdr_msaa_, ambient_, ambient_msaa_, ao_;
	lvk::Holder<lvk::TextureHandle> bloom_down_[kBloomLevels], bloom_up_[kBloomLevels];  // the last up level is the last down level
	std::array<uint32_t, 2> bloom_size_[kBloomLevels];
	lvk::Holder<lvk::SamplerHandle> post_sampler_;
	struct PostPass {
		lvk::RenderPipelineHandle pipeline;
		lvk::TextureHandle target;
		uint32_t width, height;
		std::array<lvk::TextureHandle, 4> inputs;
		uint32_t input_count;
		PostPush push;
	};
	std::vector<PostPass> post_passes_;
	lvk::Holder<lvk::ShaderModuleHandle> vs_fullscreen_, fs_sky_, post_vs_, post_fs_composite_, post_fs_gtao_, post_fs_down_, post_fs_up_;
	lvk::Holder<lvk::RenderPipelineHandle> sky_pipeline_, gtao_pipeline_, down_pipeline_, up_pipeline_, composite_pipeline_;
	// Every draw, or bistro's cpu variant's culled each frame
	bool cpu_culled_ = false;
	sponza::FrameConstants frame_constants_{};
	std::vector<uint32_t> shadow_list_, main_list_;
	// The gpu variant's
	bool gpu_driven_ = false;
	uint32_t cull_groups_ = 0;
	CullPush cull_push_{};
	BistroPush gd_push_{};
	lvk::Holder<lvk::BufferHandle> cull_draws_, draw_materials_, shadow_args_, opaque_args_, masked_args_;
	lvk::Holder<lvk::ShaderModuleHandle> cs_cull_, gd_vs_, gd_fs_opaque_, gd_fs_masked_;
	lvk::Holder<lvk::ComputePipelineHandle> cull_pipeline_;
	lvk::Holder<lvk::RenderPipelineHandle> gd_opaque_, gd_masked_;
};

}  // namespace

std::unique_ptr<Test> create_sponza(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params, sponza::RasterScene::sponza); }
std::unique_ptr<Test> create_bistro(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params, sponza::RasterScene::bistro); }

}  // namespace nab::lvkb
