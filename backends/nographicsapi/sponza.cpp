// NoGraphicsAPI sponza and bistro (harness/include/nab/tests/sponza.h, bistro.h), written the way its
// deferred_renderer example draws: vertices pulled through a pointer in the root (it has no vertex
// input), an index buffer as a GpuRange, textures and samplers named by descriptor heap slot, a root
// per material built once, and resource-free barriers between passes.
//
// Where it differs from the other backends, because NoGraphicsAPI has no equivalent:
//   - no multisampling: its textures and PSOs have no sample count, so only the samples=1
//     configuration runs (samples=4 is reported unsupported);
//   - no blit: the RGBA8 textures' mips are made by a downsampling pass per level, each sampling the
//     level above with a linear sampler at the texel's center (what a linear blit computes);
//   - anisotropic filtering is its one profile, fixed at 4x, which is why every backend uses
//     sponza::kMaxAnisotropy = 4.
// Bistro's gpu variant is its GPU-driven path: a compute PSO writes the indirect arguments, a barrier
// makes them visible to the indirect stage, and each argument array is one draw_indexed_indirect.

#include "tests.h"

#include <nab/tests/bistro.h>
#include <nab/tests/sponza.h>

#include <post_fsBloomDown.h>
#include <post_fsBloomUp.h>
#include <post_fsComposite.h>
#include <post_fsDownsample.h>
#include <post_fsGtao.h>
#include <post_vsFullscreen.h>
#include <sponza_csCull.h>
#include <sponza_fsBistroMasked.h>
#include <sponza_fsBistroOpaque.h>
#include <sponza_fsMasked.h>
#include <sponza_fsOpaque.h>
#include <sponza_fsShadow.h>
#include <sponza_fsSky.h>
#include <sponza_vsBistro.h>
#include <sponza_vsFullscreen.h>
#include <sponza_vsMain.h>
#include <sponza_vsShadow.h>

#include <algorithm>
#include <chrono>
#include <format>
#include <span>
#include <stdexcept>
#include <vector>

namespace nab::nga {

namespace {

// Must match SceneRoot, BistroRoot and CullRoot in shaders/sponza.slang
struct SceneRoot {
	const scene::Vertex* vertices;
	const sponza::FrameConstants* frame;
	const scene::Material* material;
	uint32_t shadow_map, material_sampler, shadow_sampler, sky;
	uint32_t padding[2];
};
static_assert(sizeof(SceneRoot) == 48);

struct BistroRoot {
	const scene::Vertex* vertices;
	const sponza::FrameConstants* frame;
	const scene::Material* materials;
	const uint32_t* draw_materials;
	uint32_t shadow_map, material_sampler, shadow_sampler, sky;
};
static_assert(sizeof(BistroRoot) == 48);

struct CullRoot {
	const sponza::FrameConstants* frame;
	const bistro::CullDraw* draws;
	bistro::DrawArgs* shadow_args;
	bistro::DrawArgs* opaque_args;
	bistro::DrawArgs* masked_args;
	uint32_t draw_count, padding;
};
static_assert(sizeof(CullRoot) == 48);

// Must match PostRoot in shaders/scene_post.slang
struct PostRoot {
	const sponza::FrameConstants* frame;
	uint32_t padding[2];
	uint32_t inputs[4];  // descriptor heap slots
	uint32_t linear_sampler;
	uint32_t padding2[3];
	float params[4];
};
static_assert(sizeof(PostRoot) == 64);

constexpr uint32_t kBloomLevels = 6;
constexpr gpu::Format kHdr = gpu::Format::rgba16_float;

// KTX2 names its formats by VkFormat; NoGraphicsAPI's BC formats are BC3, BC5, BC6H and BC7
gpu::Format nga_format(uint32_t vk_format) {
	switch(vk_format) {
	case 137: return gpu::Format::bc3_unorm;  // VK_FORMAT_BC3_UNORM_BLOCK
	case 138: return gpu::Format::bc3_srgb;
	case 145: return gpu::Format::bc7_unorm;  // VK_FORMAT_BC7_UNORM_BLOCK
	case 146: return gpu::Format::bc7_srgb;
	case 97: return gpu::Format::rgba16_float;  // VK_FORMAT_R16G16B16A16_SFLOAT, the sky
	}
	throw Unsupported(std::format("NoGraphicsAPI has no format for VkFormat {}", vk_format));
}

enum class DepthMode { write, sky, none };

class Sponza final : public Test {
public:
	Sponza(Context& ctx, const Params& params, sponza::RasterScene which)
		: ctx_(ctx), cfg_(sponza::parse(params, which)), frames_(ctx, true, true), gpu_(ctx.device, gpu::MemoryType::gpu_only), cpu_(ctx.device, gpu::MemoryType::cpu_visible) {
		if(cfg_.samples != 1) throw Unsupported("NoGraphicsAPI has no multisampling: its textures and PSOs have no sample count (run samples=1)");
		gpu_driven_ = which == sponza::RasterScene::bistro && bistro::parse_variant(params) == bistro::Variant::gpu;
		cpu_culled_ = which == sponza::RasterScene::bistro && !gpu_driven_;
		auto [scene, constants, sky] = sponza::load(which, cfg_);
		draws_ = scene.draws;
		opaque_ = scene.opaque_draws;
		frame_constants_ = constants;
		if(!gpu_driven_)
			for(uint32_t i = 0; i < draws_.size(); ++i) shadow_list_.push_back(i), main_list_.push_back(i);

		samplers_ = ctx_.sampler_slots.allocate(3);
		material_sampler_ = samplers_, shadow_sampler_ = samplers_ + 1, linear_sampler_ = samplers_ + 2;
		gpu::write_sampler_descriptor(ctx_.sampler_heap, material_sampler_, {.anisotropic = true});  // linear, repeat
		gpu::write_sampler_descriptor(ctx_.sampler_heap, shadow_sampler_, {.min_filter = gpu::Filter::nearest, .mag_filter = gpu::Filter::nearest,
			.mip_filter = gpu::Filter::nearest, .address_u = gpu::AddressMode::clamp_to_edge, .address_v = gpu::AddressMode::clamp_to_edge,
			.address_w = gpu::AddressMode::clamp_to_edge});
		gpu::write_sampler_descriptor(ctx_.sampler_heap, linear_sampler_, {.mip_filter = gpu::Filter::nearest, .address_u = gpu::AddressMode::clamp_to_edge,
			.address_v = gpu::AddressMode::clamp_to_edge, .address_w = gpu::AddressMode::clamp_to_edge});

		vs_fullscreen_post_ = stage(NAB_SPIRV(post_vsFullscreen), "vsFullscreen");

		// Create all scene textures, the sky, and render targets first so all initialize_texture calls
		// and all uploads batch into one command buffer + one UploadQueue
		texture_slots_ = (uint32_t)scene.textures.size() + 1;
		first_slot_ = ctx_.texture_slots.allocate(texture_slots_ + kPostSlots);
		sky_slot_ = first_slot_ + (uint32_t)scene.textures.size();

		struct PendingTex {
			gpu::Texture* texture;
			gpu::TextureDesc desc;
			const scene::Texture* src;
			uint32_t slot;
			uint32_t mips;
		};
		std::vector<PendingTex> pending;
		pending.reserve(scene.textures.size() + 1);
		auto queue_tex = [&](const scene::Texture& t, uint32_t slot) {
			if(t.compressed()) {
				const gpu::Format format = nga_format(t.vk_format);
				if(!gpu::supports_texture_format(ctx_.device, format, gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_destination))
					throw Unsupported(std::format("device can't sample VkFormat {} textures", t.vk_format));
				const gpu::TextureDesc desc{.extent = {t.width, t.height, 1}, .mip_levels = (uint32_t)t.levels.size(), .format = format,
					.usage = gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_destination};
				gpu::Texture* tex = textures_.create(desc);
				gpu::write_texture_descriptor(ctx_.texture_heap, slot, tex, gpu::TextureDescriptorType::sampled);
				pending.push_back({tex, desc, &t, slot, 0});
				return;
			}
			const uint32_t mips = scene::mip_count(t.width, t.height);
			const gpu::TextureDesc desc{.extent = {t.width, t.height, 1}, .mip_levels = mips, .format = gpu::Format::rgba8_unorm,
				.usage = gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_destination
					| (mips > 1 ? gpu::TextureUsage::color_attachment : gpu::TextureUsage::none)};
			gpu::Texture* tex = textures_.create(desc);
			gpu::write_texture_descriptor(ctx_.texture_heap, slot, tex, gpu::TextureDescriptorType::sampled);
			pending.push_back({tex, desc, &t, slot, mips});
		};
		for(uint32_t i = 0; i < scene.textures.size(); ++i) queue_tex(scene.textures[i], first_slot_ + i);
		queue_tex(sky, sky_slot_);
		for(auto& m: scene.materials) {
			m.base_color_texture += first_slot_;
			m.normal_texture += first_slot_;
			m.metal_rough_texture += first_slot_;
			m.emissive_texture += first_slot_;
		}

		create_targets();
		ctx_.run([&](gpu::CommandBuffer* c) {
			for(auto& pt: pending) gpu::initialize_texture(c, pt.texture);
			for(auto* t: targets_) gpu::initialize_texture(c, t);
		});

		std::vector<bistro::CullDraw> cull_draws_host;
		std::vector<uint32_t> draw_materials_host;
		gpu::GpuRange cull_draws_gpu{}, dm_gpu{};
		if(gpu_driven_) {
			cull_draws_host = bistro::cull_draws(scene);
			draw_materials_host.reserve(cull_draws_host.size());
			for(auto& d: cull_draws_host) draw_materials_host.push_back(d.material);
		}
		{
			Uploader up(ctx_, 64ull << 20);
			auto add = [&](const void* data, uint64_t bytes) {
				auto r = gpu_.allocate(bytes);
				up.buffer({r.gpu, bytes}, data, bytes);
				return gpu::GpuRange{r.gpu, bytes};
			};
			vertices_ = add(scene.vertices.data(), scene.vertices.size() * sizeof(scene::Vertex));
			indices_ = add(scene.indices.data(), scene.indices.size() * sizeof(uint32_t));
			constants_ = add(&constants, sizeof constants);
			materials_ = add(scene.materials.data(), scene.materials.size() * sizeof(scene::Material));
			if(gpu_driven_) {
				cull_draws_gpu = add(cull_draws_host.data(), cull_draws_host.size() * sizeof(bistro::CullDraw));
				dm_gpu = add(draw_materials_host.data(), draw_materials_host.size() * sizeof(uint32_t));
			}
			for(auto& pt: pending) {
				if(pt.src->compressed()) up.texture(pt.texture, pt.desc, pt.src->levels);
				else up.texture(pt.texture, pt.desc, {&pt.src->rgba, 1});
			}
			up.finish();
		}

		// Batch all RGBA8 mip chains into one command buffer (skipped for pre-mipped Bistro)
		uint32_t total_mips = 0;
		for(auto& pt: pending)
			if(pt.mips > 1) total_mips += pt.mips - 1;
		if(total_mips > 0) {
			downsample_ = pso(vs_fullscreen_post_, stage(NAB_SPIRV(post_fsDownsample), "fsDownsample"), gpu::Format::rgba8_unorm, DepthMode::none);
			const uint32_t scratch = ctx_.texture_slots.allocate(total_mips);
			HeapPool mip_cpu(ctx_.device, gpu::MemoryType::cpu_visible, 1);
			auto roots = mip_cpu.allocate(total_mips * sizeof(PostRoot), 16);
			auto* r = reinterpret_cast<PostRoot*>(roots.cpu);
			std::vector<gpu::RenderView*> views;
			views.reserve(total_mips);
			uint32_t cursor = 0;
			struct MipStep {
				uint32_t level;
				gpu::RenderView* view;
				const PostRoot* root;
			};
			std::vector<MipStep> steps;
			steps.reserve(total_mips);
			for(auto& pt: pending) {
				for(uint32_t m = 1; m < pt.mips; ++m) {
					gpu::write_texture_descriptor(ctx_.texture_heap, scratch + cursor, pt.texture, gpu::TextureDescriptorType::sampled, {.base_mip = m - 1, .mip_count = 1});
					r[cursor] = {.inputs = {scratch + cursor}, .linear_sampler = linear_sampler_};
					views.push_back(check(gpu::create_render_view(pt.texture, {.mip_level = m}), "create_render_view"));
					steps.push_back({m, views.back(), reinterpret_cast<const PostRoot*>(roots.gpu) + cursor});
					++cursor;
				}
			}
			// Group by mip level so only one barrier is needed per level across all textures
			uint32_t max_level = 0;
			for(auto& s: steps) max_level = std::max(max_level, s.level);
			ctx_.run([&](gpu::CommandBuffer* c) {
				for(uint32_t level = 1; level <= max_level; ++level) {
					gpu::barrier(c, gpu::Stage::transfer | gpu::Stage::color_output, gpu::Access::transfer_write | gpu::Access::color_write,
						gpu::Stage::fragment, gpu::Access::shader_read);
					for(auto& s: steps) {
						if(s.level != level) continue;
						const gpu::ColorAttachment color{.render_view = s.view, .load = gpu::LoadOp::discard};
						gpu::begin_render_pass(c, {.colors = {&color, 1}});
						gpu::bind_pso(c, downsample_);
						gpu::draw(c, s.root, 3);
						gpu::end_render_pass(c);
					}
				}
			});
			for(auto* v: views) gpu::destroy_render_view(v);
			ctx_.texture_slots.release(scratch, total_mips);
		}

		// A root per material for CPU-driven draws, or just one frame root for GPU-driven shadow+sky
		const auto* v = static_cast<const scene::Vertex*>(vertices_.gpu);
		const auto* f = static_cast<const sponza::FrameConstants*>(constants_.gpu);
		const auto* m = static_cast<const scene::Material*>(materials_.gpu);
		if(gpu_driven_) {
			auto root = cpu_.allocate(sizeof(SceneRoot), 16);
			*reinterpret_cast<SceneRoot*>(root.cpu) = {v, f, nullptr, shadow_slot_, material_sampler_, shadow_sampler_, sky_slot_, {}};
			frame_root_ = reinterpret_cast<const SceneRoot*>(root.gpu);
		} else {
			auto roots = cpu_.allocate((scene.materials.size() + 1) * sizeof(SceneRoot), 16);
			auto* r = reinterpret_cast<SceneRoot*>(roots.cpu);
			for(uint32_t i = 0; i <= scene.materials.size(); ++i)
				r[i] = {v, f, i < scene.materials.size() ? m + i : nullptr, shadow_slot_, material_sampler_, shadow_sampler_, sky_slot_, {}};
			material_roots_ = reinterpret_cast<const SceneRoot*>(roots.gpu);
			frame_root_ = material_roots_ + scene.materials.size();
		}

		shadow_pso_ = pso(stage(NAB_SPIRV(sponza_vsShadow), "vsShadow"), stage(NAB_SPIRV(sponza_fsShadow), "fsShadow"), gpu::Format::rgba8_unorm);
		if(!gpu_driven_) {
			opaque_pso_ = pso(stage(NAB_SPIRV(sponza_vsMain), "vsMain"), stage(NAB_SPIRV(sponza_fsOpaque), "fsOpaque"), kHdr, DepthMode::write, 2);
			masked_pso_ = pso(stage(NAB_SPIRV(sponza_vsMain), "vsMain"), stage(NAB_SPIRV(sponza_fsMasked), "fsMasked"), kHdr, DepthMode::write, 2);
		}
		sky_pso_ = pso(stage(NAB_SPIRV(sponza_vsFullscreen), "vsFullscreen"), stage(NAB_SPIRV(sponza_fsSky), "fsSky"), kHdr, DepthMode::sky, 2);
		gtao_pso_ = pso(vs_fullscreen_post_, stage(NAB_SPIRV(post_fsGtao), "fsGtao"), gpu::Format::rgba8_unorm, DepthMode::none);
		down_pso_ = pso(vs_fullscreen_post_, stage(NAB_SPIRV(post_fsBloomDown), "fsBloomDown"), kHdr, DepthMode::none);
		up_pso_ = pso(vs_fullscreen_post_, stage(NAB_SPIRV(post_fsBloomUp), "fsBloomUp"), kHdr, DepthMode::none);
		composite_pso_ = pso(vs_fullscreen_post_, stage(NAB_SPIRV(post_fsComposite), "fsComposite"), gpu::Format::rgba8_unorm, DepthMode::none);
		make_post_passes();
		if(gpu_driven_) make_gpu_driven((uint32_t)cull_draws_host.size(), cull_draws_gpu, dm_gpu);
		check_errors("sponza setup");
	}

	~Sponza() override {
		ctx_.finish();
		for(auto* p: psos_) gpu::destroy_pso(p);
		for(auto* v: views_) gpu::destroy_render_view(v);
		ctx_.texture_slots.release(first_slot_, texture_slots_ + kPostSlots);
		ctx_.sampler_slots.release(samplers_, 3);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		if(cpu_culled_) bistro::cull_cpu(frame_constants_, draws_, shadow_list_, main_list_);
		gpu::CommandBuffer* c = frames_.begin();

		if(gpu_driven_) {
			// WAR against last frame's indirect draw argument reads
			gpu::barrier(c, gpu::Stage::indirect, gpu::Access::none, gpu::Stage::compute, gpu::Access::none);
			gpu::bind_pso(c, cull_pso_);
			gpu::dispatch(c, cull_root_, {cull_groups_, 1, 1});
			gpu::barrier(c, gpu::Stage::compute, gpu::Access::shader_write, gpu::Stage::indirect, gpu::Access::indirect_read);
		}

		// Last frame's shadow-map fragment reads and shadow depth/color writes before this shadow pass
		gpu::barrier(c, gpu::Stage::fragment | gpu::Stage::color_output | gpu::Stage::depth_stencil_tests,
			gpu::Access::color_write | gpu::Access::depth_stencil_write,
			gpu::Stage::color_output | gpu::Stage::depth_stencil_tests,
			gpu::Access::color_write | gpu::Access::depth_stencil_write);
		begin(c, {shadow_view_}, shadow_depth_view_, {1, 1, 1, 1});
		gpu::set_depth_stencil(c, {.depth_test = true, .depth_write = true, .depth_compare = gpu::CompareOp::less});
		gpu::bind_pso(c, shadow_pso_);
		if(gpu_driven_) gpu::draw_indexed_indirect(c, frame_root_, indices_, gpu::IndexType::uint32, shadow_args_, (uint32_t)draws_.size(), sizeof(bistro::DrawArgs));
		else
			for(uint32_t i: shadow_list_) gpu::draw_indexed(c, frame_root_, indices_, gpu::IndexType::uint32, draws_[i].index_count, 1, draws_[i].first_index, draws_[i].vertex_offset);
		gpu::end_render_pass(c);

		// Shadow-map RAW + last frame's hdr/ambient fragment reads and main-pass writes
		gpu::barrier(c, gpu::Stage::color_output | gpu::Stage::fragment | gpu::Stage::depth_stencil_tests,
			gpu::Access::color_write | gpu::Access::depth_stencil_write,
			gpu::Stage::fragment | gpu::Stage::color_output | gpu::Stage::depth_stencil_tests,
			gpu::Access::shader_read | gpu::Access::color_write | gpu::Access::depth_stencil_write);
		begin(c, {hdr_view_, ambient_view_}, depth_view_, {0, 0, 0, 1});
		gpu::set_depth_stencil(c, {.depth_test = true, .depth_write = true, .depth_compare = gpu::CompareOp::less});
		if(gpu_driven_) {
			gpu::bind_pso(c, gd_opaque_);
			if(opaque_) gpu::draw_indexed_indirect(c, gd_root_, indices_, gpu::IndexType::uint32, opaque_args_, opaque_, sizeof(bistro::DrawArgs));
			gpu::bind_pso(c, gd_masked_);
			if(draws_.size() > opaque_)
				gpu::draw_indexed_indirect(c, gd_root_, indices_, gpu::IndexType::uint32, masked_args_, (uint32_t)draws_.size() - opaque_, sizeof(bistro::DrawArgs));
		} else {
			gpu::bind_pso(c, opaque_pso_);
			bool masked = false;
			for(uint32_t i: main_list_) {
				const auto& d = draws_[i];
				if(!masked && i >= opaque_) gpu::bind_pso(c, masked_pso_), masked = true;
				gpu::draw_indexed(c, material_roots_ + d.material, indices_, gpu::IndexType::uint32, d.index_count, 1, d.first_index, d.vertex_offset);
			}
		}
		// The sky behind everything
		gpu::set_depth_stencil(c, {.depth_test = true, .depth_write = false, .depth_compare = gpu::CompareOp::less_equal});
		gpu::bind_pso(c, sky_pso_);
		gpu::draw(c, frame_root_, 3);
		gpu::end_render_pass(c);

		// GTAO, the bloom chains, the composite: a fullscreen triangle each, discarding prior target contents
		for(auto& p: post_passes_) {
			gpu::barrier(c, gpu::Stage::color_output | gpu::Stage::fragment, gpu::Access::color_write,
				gpu::Stage::fragment | gpu::Stage::color_output, gpu::Access::shader_read | gpu::Access::color_write);
			begin(c, {p.view}, nullptr, {0, 0, 0, 1}, false);
			gpu::bind_pso(c, p.pso);
			gpu::draw(c, p.root, 3);
			gpu::end_render_pass(c);
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override { return ctx_.read_texture(color_, cfg_.width, cfg_.height); }

private:
	// Slots after the scene's textures: the shadow map, radiance, ambient, AO, and the bloom levels
	static constexpr uint32_t kPostSlots = 4 + 2 * kBloomLevels;

	gpu::RenderView* view(gpu::Texture* t, uint32_t mip = 0) {
		views_.push_back(check(gpu::create_render_view(t, {.mip_level = mip}), "create_render_view"));
		return views_.back();
	}

	gpu::Texture* target(gpu::Format format, uint32_t width, uint32_t height, gpu::TextureUsage extra = gpu::TextureUsage::sampled) {
		const bool depth = format == gpu::Format::d32_float;
		auto* t = textures_.create({.extent = {width, height, 1}, .format = format,
			.usage = (depth ? gpu::TextureUsage::depth_stencil_attachment : gpu::TextureUsage::color_attachment) | extra});
		targets_.push_back(t);
		return t;
	}

	void create_targets() {
		uint32_t slot = first_slot_ + texture_slots_;
		auto sampled = [&](gpu::Texture* t) {
			gpu::write_texture_descriptor(ctx_.texture_heap, slot, t, gpu::TextureDescriptorType::sampled);
			return slot++;
		};
		shadow_color_ = target(gpu::Format::rgba8_unorm, cfg_.shadow_size, cfg_.shadow_size);
		shadow_slot_ = sampled(shadow_color_);
		shadow_depth_ = target(gpu::Format::d32_float, cfg_.shadow_size, cfg_.shadow_size, gpu::TextureUsage::none);
		hdr_ = target(kHdr, cfg_.width, cfg_.height);
		hdr_slot_ = sampled(hdr_);
		ambient_ = target(kHdr, cfg_.width, cfg_.height);
		ambient_slot_ = sampled(ambient_);
		depth_ = target(gpu::Format::d32_float, cfg_.width, cfg_.height, gpu::TextureUsage::none);
		ao_ = target(gpu::Format::rgba8_unorm, cfg_.width, cfg_.height);
		ao_slot_ = sampled(ao_);
		for(uint32_t i = 0; i < kBloomLevels; ++i) {
			bloom_size_[i] = {std::max(cfg_.width >> (i + 1), 1u), std::max(cfg_.height >> (i + 1), 1u)};
			bloom_down_[i] = target(kHdr, bloom_size_[i][0], bloom_size_[i][1]);
			bloom_down_slot_[i] = sampled(bloom_down_[i]);
			if(i + 1 < kBloomLevels) {
				bloom_up_[i] = target(kHdr, bloom_size_[i][0], bloom_size_[i][1]);
				bloom_up_slot_[i] = sampled(bloom_up_[i]);
			}
		}
		color_ = target(gpu::Format::rgba8_unorm, cfg_.width, cfg_.height, gpu::TextureUsage::transfer_source);
		shadow_view_ = view(shadow_color_);
		shadow_depth_view_ = view(shadow_depth_);
		hdr_view_ = view(hdr_);
		ambient_view_ = view(ambient_);
		depth_view_ = view(depth_);
		color_view_ = view(color_);
	}

	// The passes after the main one, in order: GTAO, the bloom down chain, back up, the composite. An
	// input a pass doesn't read names the sky, which no pass renders to.
	void make_post_passes() {
		struct Pass {
			gpu::PSO* pso;
			std::vector<uint32_t> inputs;
			gpu::Texture* target;
			uint32_t width, height;
			float tx = 0, ty = 0;
		};
		std::vector<Pass> passes;
		passes.push_back({gtao_pso_, {ambient_slot_}, ao_, cfg_.width, cfg_.height});
		for(uint32_t i = 0; i < kBloomLevels; ++i) {
			const uint32_t sw = i ? bloom_size_[i - 1][0] : cfg_.width, sh = i ? bloom_size_[i - 1][1] : cfg_.height;
			passes.push_back({down_pso_, {i ? bloom_down_slot_[i - 1] : hdr_slot_}, bloom_down_[i], bloom_size_[i][0], bloom_size_[i][1], 1.0f / sw, 1.0f / sh});
		}
		for(uint32_t i = kBloomLevels - 1; i-- > 0;) {
			const uint32_t below = i + 2 < kBloomLevels ? bloom_up_slot_[i + 1] : bloom_down_slot_[i + 1];
			passes.push_back({up_pso_, {bloom_down_slot_[i], below}, bloom_up_[i], bloom_size_[i][0], bloom_size_[i][1],
				1.0f / bloom_size_[i + 1][0], 1.0f / bloom_size_[i + 1][1]});
		}
		passes.push_back({composite_pso_, {hdr_slot_, ambient_slot_, ao_slot_, bloom_up_slot_[0]}, color_, cfg_.width, cfg_.height});

		auto roots = cpu_.allocate(passes.size() * sizeof(PostRoot), 16);
		auto* r = reinterpret_cast<PostRoot*>(roots.cpu);
		for(size_t i = 0; i < passes.size(); ++i) {
			const auto& p = passes[i];
			r[i] = {.frame = static_cast<const sponza::FrameConstants*>(constants_.gpu), .linear_sampler = linear_sampler_,
				.params = {p.tx, p.ty, float(p.width), float(p.height)}};
			for(uint32_t k = 0; k < 4; ++k) r[i].inputs[k] = k < p.inputs.size() ? p.inputs[k] : sky_slot_;
			post_passes_.push_back({p.pso, p.target == color_ ? color_view_ : view(p.target), reinterpret_cast<const PostRoot*>(roots.gpu) + i});
		}
	}

	void make_gpu_driven(uint32_t n, gpu::GpuRange cull_draws, gpu::GpuRange dm) {
		auto args = [&](uint32_t count) {
			auto r = gpu_.allocate(std::max(count, 1u) * sizeof(bistro::DrawArgs));
			return gpu::GpuRange{r.gpu, count * sizeof(bistro::DrawArgs)};
		};
		shadow_args_ = args(n);
		opaque_args_ = args(opaque_);
		masked_args_ = args(n - opaque_);
		cull_groups_ = (n + bistro::kCullGroupSize - 1) / bistro::kCullGroupSize;

		auto roots = cpu_.allocate(sizeof(CullRoot) + sizeof(BistroRoot), 16);
		const auto* f = static_cast<const sponza::FrameConstants*>(constants_.gpu);
		*reinterpret_cast<CullRoot*>(roots.cpu) = {f, static_cast<const bistro::CullDraw*>(cull_draws.gpu), static_cast<bistro::DrawArgs*>(shadow_args_.gpu),
			static_cast<bistro::DrawArgs*>(opaque_args_.gpu), static_cast<bistro::DrawArgs*>(masked_args_.gpu), n, 0};
		*reinterpret_cast<BistroRoot*>(roots.cpu + sizeof(CullRoot)) = {static_cast<const scene::Vertex*>(vertices_.gpu), f,
			static_cast<const scene::Material*>(materials_.gpu), static_cast<const uint32_t*>(dm.gpu), shadow_slot_, material_sampler_, shadow_sampler_, sky_slot_};
		cull_root_ = reinterpret_cast<const CullRoot*>(roots.gpu);
		gd_root_ = reinterpret_cast<const BistroRoot*>(roots.gpu + sizeof(CullRoot));

		cull_pso_ = ctx_.compute_pso(NAB_SPIRV(sponza_csCull), "csCull");
		psos_.push_back(cull_pso_);
		gd_opaque_ = pso(stage(NAB_SPIRV(sponza_vsBistro), "vsBistro"), stage(NAB_SPIRV(sponza_fsBistroOpaque), "fsBistroOpaque"), kHdr, DepthMode::write, 2);
		gd_masked_ = pso(stage(NAB_SPIRV(sponza_vsBistro), "vsBistro"), stage(NAB_SPIRV(sponza_fsBistroMasked), "fsBistroMasked"), kHdr, DepthMode::write, 2);
	}

	void begin(gpu::CommandBuffer* c, std::initializer_list<gpu::RenderView*> colors, gpu::RenderView* depth, std::array<float, 4> clear,
		bool clear_color = true) {
		std::array<gpu::ColorAttachment, 2> attachments{};
		uint32_t k = 0;
		for(auto* v: colors)
			attachments[k++] = {.render_view = v, .load = clear_color ? gpu::LoadOp::clear : gpu::LoadOp::discard,
				.clear = {clear[0], clear[1], clear[2], clear[3]}};
		gpu::begin_render_pass(c, {.colors = {attachments.data(), k},
			.depth = {.render_view = depth, .load = gpu::LoadOp::clear, .store = gpu::StoreOp::discard, .clear = 1.0f}});
	}

	gpu::PSO* pso(gpu::ShaderStage vs, gpu::ShaderStage fs, gpu::Format color, DepthMode depth = DepthMode::write, uint32_t colors = 1) {
		std::array<gpu::ColorTargetDesc, 2> targets{};
		for(uint32_t k = 0; k < colors; ++k) targets[k] = {.format = color};
		auto* p = check(gpu::create_graphics_pso(ctx_.device, {.vertex = vs, .fragment = fs, .color_targets = {targets.data(), colors},
			.depth_format = depth == DepthMode::none ? gpu::Format::undefined : gpu::Format::d32_float}), "create_graphics_pso");
		psos_.push_back(p);
		return p;
	}

	struct PostPass {
		gpu::PSO* pso;
		gpu::RenderView* view;
		const PostRoot* root;
	};

	Context& ctx_;
	sponza::Config cfg_;
	Frames frames_;
	HeapPool gpu_, cpu_;
	TexturePool textures_{ctx_.device};
	std::vector<scene::Draw> draws_;
	uint32_t opaque_ = 0;
	std::vector<gpu::PSO*> psos_;
	std::vector<gpu::RenderView*> views_;
	std::vector<gpu::Texture*> targets_;
	uint32_t samplers_ = 0, material_sampler_ = 0, shadow_sampler_ = 0, linear_sampler_ = 0;
	uint32_t first_slot_ = 0, texture_slots_ = 0, sky_slot_ = 0;
	gpu::GpuRange vertices_{}, indices_{}, constants_{}, materials_{};
	gpu::ShaderStage vs_fullscreen_post_{};
	gpu::PSO *downsample_ = nullptr, *shadow_pso_ = nullptr, *opaque_pso_ = nullptr, *masked_pso_ = nullptr, *sky_pso_ = nullptr;
	gpu::PSO *gtao_pso_ = nullptr, *down_pso_ = nullptr, *up_pso_ = nullptr, *composite_pso_ = nullptr;
	gpu::Texture *shadow_color_ = nullptr, *shadow_depth_ = nullptr, *hdr_ = nullptr, *ambient_ = nullptr, *depth_ = nullptr, *ao_ = nullptr, *color_ = nullptr;
	gpu::Texture* bloom_down_[kBloomLevels]{};
	gpu::Texture* bloom_up_[kBloomLevels]{};  // the last up level is the last down level
	std::array<uint32_t, 2> bloom_size_[kBloomLevels]{};
	uint32_t shadow_slot_ = 0, hdr_slot_ = 0, ambient_slot_ = 0, ao_slot_ = 0;
	uint32_t bloom_down_slot_[kBloomLevels]{}, bloom_up_slot_[kBloomLevels]{};
	gpu::RenderView *shadow_view_ = nullptr, *shadow_depth_view_ = nullptr, *hdr_view_ = nullptr, *ambient_view_ = nullptr, *depth_view_ = nullptr, *color_view_ = nullptr;
	const SceneRoot* material_roots_ = nullptr;
	const SceneRoot* frame_root_ = nullptr;
	std::vector<PostPass> post_passes_;
	// Every draw, or bistro's cpu variant's culled each frame
	bool cpu_culled_ = false;
	sponza::FrameConstants frame_constants_{};
	std::vector<uint32_t> shadow_list_, main_list_;
	// The gpu variant's
	bool gpu_driven_ = false;
	uint32_t cull_groups_ = 0;
	gpu::GpuRange shadow_args_{}, opaque_args_{}, masked_args_{};
	const CullRoot* cull_root_ = nullptr;
	const BistroRoot* gd_root_ = nullptr;
	gpu::PSO *cull_pso_ = nullptr, *gd_opaque_ = nullptr, *gd_masked_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_sponza(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params, sponza::RasterScene::sponza); }
std::unique_ptr<Test> create_bistro(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params, sponza::RasterScene::bistro); }

}  // namespace nab::nga
