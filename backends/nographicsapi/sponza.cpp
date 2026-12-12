/// NoGraphicsAPI sponza and bistro renderer (harness/include/nab/tests/sponza.h, bistro.h), following its deferred_renderer example.
///
/// Vertices are pulled through a GPU pointer in the root, indices are a GpuRange, textures and samplers are addressed by descriptor heap slot, and barriers are resource-free.
/// Differences dictated by NoGraphicsAPI's feature set:
/// - No multisampling: textures and PSOs have no sample count, so samples != 1 throws nab::Unsupported.
/// - No blit: RGBA8 texture mip chains are generated via fullscreen downsample passes with a linear sampler at texel centers.
/// - Anisotropic filtering is fixed at 4x (matching sponza::kMaxAnisotropy across every backend).
///
/// Bistro's gpu variant runs a compute culling PSO that writes indirect argument arrays consumed by draw_indexed_indirect after a compute-to-indirect barrier.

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
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <memory>
#include <optional>
#include <vector>

namespace nab::nga {

	// Must match SceneRoot, BistroRoot, and CullRoot in shaders/sponza.slang.
	struct SceneRoot {
		const scene::Vertex* vertices;
		const sponza::FrameConstants* frame;
		const scene::Material* material;
		uint32_t shadow_map;
		uint32_t material_sampler;
		uint32_t shadow_sampler;
		uint32_t sky;
		uint32_t padding[2];
	};
	static_assert(sizeof(SceneRoot) == 48);

	struct BistroRoot {
		const scene::Vertex* vertices;
		const sponza::FrameConstants* frame;
		const scene::Material* materials;
		const uint32_t* draw_materials;
		uint32_t shadow_map;
		uint32_t material_sampler;
		uint32_t shadow_sampler;
		uint32_t sky;
	};
	static_assert(sizeof(BistroRoot) == 48);

	struct CullRoot {
		const sponza::FrameConstants* frame;
		const bistro::CullDraw* draws;
		bistro::DrawArgs* shadow_args;
		bistro::DrawArgs* opaque_args;
		bistro::DrawArgs* masked_args;
		uint32_t draw_count;
		uint32_t padding;
	};
	static_assert(sizeof(CullRoot) == 48);

	// Must match PostRoot in shaders/scene_post.slang.
	struct PostRoot {
		const sponza::FrameConstants* frame;
		uint32_t padding[2];
		uint32_t inputs[4]; // descriptor heap slots
		uint32_t linear_sampler;
		uint32_t padding2[3];
		float params[4];
	};
	static_assert(sizeof(PostRoot) == 64);

	static constexpr uint32_t kBloomLevels = 6;
	// Slots after scene textures: shadow map, radiance, ambient, AO, and bloom down/up chains.
	static constexpr uint32_t kPostTextureSlots = 4 + 2 * kBloomLevels;
	static constexpr uint32_t kSceneSamplerCount = 3;
	static constexpr gpu::Format kHdrFormat = gpu::Format::rgba16_float;

	enum class DepthMode {
		WRITE,
		SKY,
		NONE,
	};

	enum class ColorLoadMode {
		CLEAR,
		DISCARD,
	};

	struct FormatMapping {
		uint32_t vk_format;
		gpu::Format nga_format;
	};

	struct PostPass {
		gpu::PSO* pso = nullptr;
		gpu::RenderView* view = nullptr;
		const gpu::byte* root_gpu = nullptr;
	};

	struct PendingTexture {
		gpu::Texture* texture = nullptr;
		const scene::Texture* source = nullptr;
		gpu::TextureDesc descriptor { };
		uint32_t slot = 0;
		uint32_t mip_count = 0;
	};

	struct MipStep {
		gpu::RenderView* view = nullptr;
		const gpu::byte* root_gpu = nullptr;
		uint32_t level = 0;
	};

	struct BistroUploadRanges {
		gpu::GpuRange cull_draws { };
		gpu::GpuRange draw_materials { };
	};

	struct Sponza final : Test {
		Context& context;
		sponza::Config config { };
		Frames frames { };
		HeapPool gpu_pool { };
		HeapPool cpu_pool { };
		TexturePool texture_pool { };
		std::vector<scene::Draw> draws;
		std::vector<gpu::PSO*> psos;
		std::vector<gpu::RenderView*> views;
		std::vector<gpu::Texture*> targets;
		std::vector<PostPass> post_passes;
		std::vector<uint32_t> shadow_list;
		std::vector<uint32_t> main_list;
		sponza::FrameConstants frame_constants { };
		gpu::GpuRange vertices { };
		gpu::GpuRange indices { };
		gpu::GpuRange constants { };
		gpu::GpuRange materials { };
		gpu::GpuRange shadow_arguments { };
		gpu::GpuRange opaque_arguments { };
		gpu::GpuRange masked_arguments { };
		gpu::ShaderStage vs_fullscreen_post { };
		gpu::PSO* downsample_pso = nullptr;
		gpu::PSO* shadow_pso = nullptr;
		gpu::PSO* opaque_pso = nullptr;
		gpu::PSO* masked_pso = nullptr;
		gpu::PSO* sky_pso = nullptr;
		gpu::PSO* gtao_pso = nullptr;
		gpu::PSO* bloom_down_pso = nullptr;
		gpu::PSO* bloom_up_pso = nullptr;
		gpu::PSO* composite_pso = nullptr;
		gpu::PSO* cull_pso = nullptr;
		gpu::PSO* gpu_driven_opaque_pso = nullptr;
		gpu::PSO* gpu_driven_masked_pso = nullptr;
		gpu::Texture* shadow_color = nullptr;
		gpu::Texture* shadow_depth = nullptr;
		gpu::Texture* hdr_target = nullptr;
		gpu::Texture* ambient_target = nullptr;
		gpu::Texture* depth_target = nullptr;
		gpu::Texture* ao_target = nullptr;
		gpu::Texture* color_target = nullptr;
		std::array<gpu::Texture*, kBloomLevels> bloom_down { };
		std::array<gpu::Texture*, kBloomLevels> bloom_up { }; // last up level aliases last down level
		gpu::RenderView* shadow_view = nullptr;
		gpu::RenderView* shadow_depth_view = nullptr;
		gpu::RenderView* hdr_view = nullptr;
		gpu::RenderView* ambient_view = nullptr;
		gpu::RenderView* depth_view = nullptr;
		gpu::RenderView* color_view = nullptr;
		const gpu::byte* material_roots_gpu = nullptr;
		const gpu::byte* frame_root_gpu = nullptr;
		const gpu::byte* cull_root_gpu = nullptr;
		const gpu::byte* gpu_driven_root_gpu = nullptr;
		std::array<std::array<uint32_t, 2>, kBloomLevels> bloom_size { };
		std::array<uint32_t, kBloomLevels> bloom_down_slot { };
		std::array<uint32_t, kBloomLevels> bloom_up_slot { };
		uint32_t opaque_draws = 0;
		uint32_t first_sampler_slot = 0;
		uint32_t sampler_slot_count = 0;
		uint32_t material_sampler = 0;
		uint32_t shadow_sampler = 0;
		uint32_t linear_sampler = 0;
		uint32_t first_texture_slot = 0;
		uint32_t scene_texture_slots = 0;
		uint32_t total_texture_slot_count = 0;
		uint32_t sky_slot = 0;
		uint32_t shadow_slot = 0;
		uint32_t hdr_slot = 0;
		uint32_t ambient_slot = 0;
		uint32_t ao_slot = 0;
		uint32_t cull_groups = 0;
		bool cpu_culled = false;
		bool gpu_driven = false;

		explicit Sponza(Context& owner_context) : context(owner_context) { }
		~Sponza() override;
		FrameResult frame(uint64_t index) override;
		std::vector<GpuSample> drain() override;
		nab::Image readback() override;
	};

	[[nodiscard]] static std::unique_ptr<Test> create_scene_test(Context& context, const Params& params, sponza::RasterScene scene_kind);
	static void destroy_sponza(Sponza& state);
	static void validate_invariants(const Sponza& state);
	static void record_cull_pass(const Sponza& state, gpu::CommandBuffer* commands);
	static void record_shadow_pass(const Sponza& state, gpu::CommandBuffer* commands);
	static void record_main_pass(const Sponza& state, gpu::CommandBuffer* commands);
	static void record_post_passes(const Sponza& state, gpu::CommandBuffer* commands);
	[[nodiscard]] static gpu::Format nga_format(uint32_t vk_format);
	static void create_samplers(Sponza& state);
	[[nodiscard]] static std::vector<PendingTexture> prepare_scene_textures(Sponza& state, scene::Scene& scene, const scene::Texture& sky);
	static void create_render_targets(Sponza& state);
	[[nodiscard]] static BistroUploadRanges upload_scene_resources(Sponza& state, const scene::Scene& scene, const sponza::FrameConstants& constants, const std::vector<PendingTexture>& pending_textures, const std::vector<bistro::CullDraw>& cull_draws_host, const std::vector<uint32_t>& draw_materials_host);
	static void generate_texture_mips(Sponza& state, const std::vector<PendingTexture>& pending_textures);
	static void record_mip_downsample_levels(Sponza& state, const std::vector<MipStep>& steps, uint32_t max_level);
	static void create_scene_roots(Sponza& state, size_t material_count);
	static void create_scene_pipelines(Sponza& state);
	static void create_post_passes(Sponza& state);
	static void create_gpu_driven_resources(Sponza& state, uint32_t draw_count, BistroUploadRanges ranges);
	[[nodiscard]] static gpu::RenderView* add_render_view(Sponza& state, gpu::Texture* texture, uint32_t mip_level = 0);
	[[nodiscard]] static gpu::Texture* add_render_target(Sponza& state, gpu::Format format, uint32_t width, uint32_t height, gpu::TextureUsage extra_usage = gpu::TextureUsage::sampled);
	[[nodiscard]] static gpu::PSO* create_scene_pso(Sponza& state, gpu::ShaderStage vertex, gpu::ShaderStage fragment, gpu::Format color_format, DepthMode depth_mode = DepthMode::WRITE, uint32_t color_count = 1);
	static void begin_scene_pass(gpu::CommandBuffer* commands, std::initializer_list<gpu::RenderView*> colors, gpu::RenderView* depth_view, std::array<float, 4> clear_color, ColorLoadMode load_mode = ColorLoadMode::CLEAR);

	std::unique_ptr<Test> create_sponza(Context& context, const Params& params) {
		validate_invariants(context);

		return create_scene_test(context, params, sponza::RasterScene::sponza);
	}

	std::unique_ptr<Test> create_bistro(Context& context, const Params& params) {
		validate_invariants(context);

		return create_scene_test(context, params, sponza::RasterScene::bistro);
	}

	Sponza::~Sponza() { destroy_sponza(*this); }

	FrameResult Sponza::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> sample = acquire_frame(frames, index)) { result.gpu.push_back(*sample); }
		const auto start_time = std::chrono::steady_clock::now();

		if (cpu_culled) { bistro::cull_cpu(frame_constants, draws, shadow_list, main_list); }
		gpu::CommandBuffer* const commands = begin_frame(frames);
		if (gpu_driven) { record_cull_pass(*this, commands); }
		record_shadow_pass(*this, commands);
		record_main_pass(*this, commands);
		record_post_passes(*this, commands);
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured sponza frame CPU time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Sponza::drain() {
		validate_invariants(*this);

		return drain_frames(frames);
	}

	nab::Image Sponza::readback() {
		validate_invariants(*this);

		return read_texture(context, color_target, config.width, config.height);
	}

	// --- helpers ---

	// KTX2 names formats by VkFormat; NoGraphicsAPI exposes BC3, BC5, BC6H, and BC7.
	static constexpr std::array<FormatMapping, 5> kKtxFormats = { {
		{ 137u, gpu::Format::bc3_unorm }, // VK_FORMAT_BC3_UNORM_BLOCK
		{ 138u, gpu::Format::bc3_srgb }, // VK_FORMAT_BC3_SRGB_BLOCK
		{ 145u, gpu::Format::bc7_unorm }, // VK_FORMAT_BC7_UNORM_BLOCK
		{ 146u, gpu::Format::bc7_srgb }, // VK_FORMAT_BC7_SRGB_BLOCK
		{ 97u, gpu::Format::rgba16_float }, // VK_FORMAT_R16G16B16A16_SFLOAT
	} };
	static_assert(kKtxFormats.size() == 5);

	static std::unique_ptr<Test> create_scene_test(Context& context, const Params& params, sponza::RasterScene scene_kind) {
		validate_invariants(context);

		auto test = std::make_unique<Sponza>(context);
		test->config = sponza::parse(params, scene_kind);
		if (test->config.samples != 1) { throw Unsupported("NoGraphicsAPI has no multisampling: its textures and PSOs have no sample count (run samples=1)"); }
		test->gpu_driven = scene_kind == sponza::RasterScene::bistro && bistro::parse_variant(params) == bistro::Variant::gpu;
		test->cpu_culled = scene_kind == sponza::RasterScene::bistro && !test->gpu_driven;
		test->frames = create_frames(context, TimestampMode::ENABLED, HeapBindMode::BIND_ON_BEGIN);
		test->gpu_pool = create_heap_pool(context.device, gpu::MemoryType::gpu_only);
		test->cpu_pool = create_heap_pool(context.device, gpu::MemoryType::cpu_visible);
		test->texture_pool = create_texture_pool(context.device);

		sponza::Loaded loaded = sponza::load(scene_kind, test->config);
		test->draws = loaded.scene.draws;
		test->opaque_draws = loaded.scene.opaque_draws;
		test->frame_constants = loaded.constants;
		if (!test->gpu_driven) {
			test->shadow_list.reserve(test->draws.size());
			test->main_list.reserve(test->draws.size());
			for (uint32_t i = 0; i < test->draws.size(); ++i) {
				test->shadow_list.push_back(i);
				test->main_list.push_back(i);
			}
		}

		create_samplers(*test);
		test->vs_fullscreen_post = shader_stage(NAB_SPIRV(post_vsFullscreen), "vsFullscreen");

		// Create textures and render targets first so all initialization and uploads batch together.
		const std::vector<PendingTexture> pending_textures = prepare_scene_textures(*test, loaded.scene, loaded.sky);
		create_render_targets(*test);
		run_commands(context, [&](gpu::CommandBuffer* commands) {
			for (const PendingTexture& pending : pending_textures) { gpu::initialize_texture(commands, pending.texture); }
			for (gpu::Texture* target : test->targets) { gpu::initialize_texture(commands, target); }
		});

		std::vector<bistro::CullDraw> cull_draws_host;
		std::vector<uint32_t> draw_materials_host;
		if (test->gpu_driven) {
			cull_draws_host = bistro::cull_draws(loaded.scene);
			draw_materials_host.reserve(cull_draws_host.size());
			for (const bistro::CullDraw& draw : cull_draws_host) { draw_materials_host.push_back(draw.material); }
		}
		const BistroUploadRanges bistro_ranges = upload_scene_resources(*test, loaded.scene, loaded.constants, pending_textures, cull_draws_host, draw_materials_host);
		generate_texture_mips(*test, pending_textures);
		create_scene_roots(*test, loaded.scene.materials.size());
		create_scene_pipelines(*test);
		create_post_passes(*test);
		if (test->gpu_driven) { create_gpu_driven_resources(*test, static_cast<uint32_t>(cull_draws_host.size()), bistro_ranges); }
		check_errors("sponza setup");

		validate_invariants(*test);
		return test;
	}

	static void destroy_sponza(Sponza& state) {
		finish_context(state.context);
		for (gpu::PSO* pipeline : state.psos) {
			if (pipeline != nullptr) { gpu::destroy_pso(pipeline); }
		}
		state.psos.clear();
		for (gpu::RenderView* render_view : state.views) {
			if (render_view != nullptr) { gpu::destroy_render_view(render_view); }
		}
		state.views.clear();
		if (state.total_texture_slot_count > 0) {
			release_slots(state.context.texture_slots, state.first_texture_slot, state.total_texture_slot_count);
			state.total_texture_slot_count = 0;
		}
		if (state.sampler_slot_count > 0) {
			release_slots(state.context.sampler_slots, state.first_sampler_slot, state.sampler_slot_count);
			state.sampler_slot_count = 0;
		}
		destroy_texture_pool(state.texture_pool);
		destroy_heap_pool(state.cpu_pool);
		destroy_heap_pool(state.gpu_pool);
		destroy_frames(state.frames);

		NAB_ASSERT(state.psos.empty(), "destroyed sponza must hold no PSOs");
		NAB_ASSERT(state.views.empty(), "destroyed sponza must hold no render views");
	}

	static void validate_invariants(const Sponza& state) {
		nga::validate_invariants(state.context);
		nga::validate_invariants(state.frames);
		nga::validate_invariants(state.gpu_pool);
		nga::validate_invariants(state.cpu_pool);
		nga::validate_invariants(state.texture_pool);
		NAB_ASSERT(state.config.samples == 1, "NoGraphicsAPI scene sample count must be 1");
		NAB_ASSERT(!state.draws.empty(), "scene must contain at least one draw");
		NAB_ASSERT(state.opaque_draws <= state.draws.size(), "opaque draw count cannot exceed total draws");
		NAB_ASSERT(state.shadow_pso != nullptr, "shadow PSO must be created");
		NAB_ASSERT(state.sky_pso != nullptr, "sky PSO must be created");
		NAB_ASSERT(state.color_target != nullptr, "final color render target must be created");
		NAB_ASSERT(state.frame_root_gpu != nullptr, "frame root GPU pointer must be populated");
		NAB_ASSERT(!state.post_passes.empty(), "post-processing pass list must be non-empty");
		NAB_ASSERT(!state.gpu_driven || state.cull_pso != nullptr, "GPU-driven mode requires cull compute PSO");
		NAB_ASSERT(state.gpu_driven || state.material_roots_gpu != nullptr, "CPU-driven mode requires material roots");
	}

	static void record_cull_pass(const Sponza& state, gpu::CommandBuffer* commands) {
		NAB_ASSERT(commands != nullptr, "cull pass requires a command buffer");
		NAB_ASSERT(state.cull_pso != nullptr, "cull pass requires a compute PSO");

		// Order against the previous frame's indirect draw argument reads.
		gpu::barrier(commands, gpu::Stage::indirect, gpu::Access::none, gpu::Stage::compute, gpu::Access::none);
		gpu::bind_pso(commands, state.cull_pso);
		gpu::dispatch(commands, state.cull_root_gpu, { state.cull_groups, 1, 1 });
		gpu::barrier(commands, gpu::Stage::compute, gpu::Access::shader_write, gpu::Stage::indirect, gpu::Access::indirect_read);
	}

	static void record_shadow_pass(const Sponza& state, gpu::CommandBuffer* commands) {
		NAB_ASSERT(commands != nullptr, "shadow pass requires a command buffer");
		NAB_ASSERT(state.shadow_view != nullptr, "shadow color view must be non-null");

		// Order previous frame's shadow reads and depth/color writes before this shadow pass.
		gpu::barrier(commands, gpu::Stage::fragment | gpu::Stage::color_output | gpu::Stage::depth_stencil_tests, gpu::Access::color_write | gpu::Access::depth_stencil_write, gpu::Stage::color_output | gpu::Stage::depth_stencil_tests, gpu::Access::color_write | gpu::Access::depth_stencil_write);
		begin_scene_pass(commands, { state.shadow_view }, state.shadow_depth_view, { 1.0f, 1.0f, 1.0f, 1.0f });
		gpu::set_depth_stencil(commands, { .depth_test = true, .depth_write = true, .depth_compare = gpu::CompareOp::less });
		gpu::bind_pso(commands, state.shadow_pso);
		if (state.gpu_driven) {
			gpu::draw_indexed_indirect(commands, state.frame_root_gpu, state.indices, gpu::IndexType::uint32, state.shadow_arguments, static_cast<uint32_t>(state.draws.size()), sizeof(bistro::DrawArgs));
		} else {
			for (const uint32_t draw_index : state.shadow_list) {
				const scene::Draw& draw = state.draws[draw_index];
				gpu::draw_indexed(commands, state.frame_root_gpu, state.indices, gpu::IndexType::uint32, draw.index_count, 1, draw.first_index, draw.vertex_offset);
			}
		}
		gpu::end_render_pass(commands);
	}

	static void record_main_pass(const Sponza& state, gpu::CommandBuffer* commands) {
		NAB_ASSERT(commands != nullptr, "main pass requires a command buffer");
		NAB_ASSERT(state.hdr_view != nullptr, "HDR render view must be non-null");

		// Order shadow writes and previous frame's HDR/ambient reads before the main pass.
		gpu::barrier(commands, gpu::Stage::color_output | gpu::Stage::fragment | gpu::Stage::depth_stencil_tests, gpu::Access::color_write | gpu::Access::depth_stencil_write, gpu::Stage::fragment | gpu::Stage::color_output | gpu::Stage::depth_stencil_tests, gpu::Access::shader_read | gpu::Access::color_write | gpu::Access::depth_stencil_write);
		begin_scene_pass(commands, { state.hdr_view, state.ambient_view }, state.depth_view, { 0.0f, 0.0f, 0.0f, 1.0f });
		gpu::set_depth_stencil(commands, { .depth_test = true, .depth_write = true, .depth_compare = gpu::CompareOp::less });
		if (state.gpu_driven) {
			gpu::bind_pso(commands, state.gpu_driven_opaque_pso);
			if (state.opaque_draws > 0) { gpu::draw_indexed_indirect(commands, state.gpu_driven_root_gpu, state.indices, gpu::IndexType::uint32, state.opaque_arguments, state.opaque_draws, sizeof(bistro::DrawArgs)); }
			gpu::bind_pso(commands, state.gpu_driven_masked_pso);
			if (state.draws.size() > state.opaque_draws) {
				const auto masked_count = static_cast<uint32_t>(state.draws.size() - state.opaque_draws);
				gpu::draw_indexed_indirect(commands, state.gpu_driven_root_gpu, state.indices, gpu::IndexType::uint32, state.masked_arguments, masked_count, sizeof(bistro::DrawArgs));
			}
		} else {
			gpu::bind_pso(commands, state.opaque_pso);
			bool masked_bound = false;
			for (const uint32_t draw_index : state.main_list) {
				const scene::Draw& draw = state.draws[draw_index];
				if (!masked_bound && draw_index >= state.opaque_draws) {
					gpu::bind_pso(commands, state.masked_pso);
					masked_bound = true;
				}
				gpu::draw_indexed(commands, state.material_roots_gpu + static_cast<size_t>(draw.material) * sizeof(SceneRoot), state.indices, gpu::IndexType::uint32, draw.index_count, 1, draw.first_index, draw.vertex_offset);
			}
		}
		// Draw the sky behind every shaded surface.
		gpu::set_depth_stencil(commands, { .depth_test = true, .depth_write = false, .depth_compare = gpu::CompareOp::less_equal });
		gpu::bind_pso(commands, state.sky_pso);
		gpu::draw(commands, state.frame_root_gpu, 3);
		gpu::end_render_pass(commands);
	}

	static void record_post_passes(const Sponza& state, gpu::CommandBuffer* commands) {
		NAB_ASSERT(commands != nullptr, "post passes require a command buffer");
		NAB_ASSERT(!state.post_passes.empty(), "post pass list must be non-empty");

		// Record GTAO, bloom down/up chains, and composite as fullscreen triangles discarding prior contents.
		for (const PostPass& pass : state.post_passes) {
			gpu::barrier(commands, gpu::Stage::color_output | gpu::Stage::fragment, gpu::Access::color_write, gpu::Stage::fragment | gpu::Stage::color_output, gpu::Access::shader_read | gpu::Access::color_write);
			begin_scene_pass(commands, { pass.view }, nullptr, { 0.0f, 0.0f, 0.0f, 1.0f }, ColorLoadMode::DISCARD);
			gpu::bind_pso(commands, pass.pso);
			gpu::draw(commands, pass.root_gpu, 3);
			gpu::end_render_pass(commands);
		}
	}

	static gpu::Format nga_format(uint32_t vk_format) {
		NAB_ASSERT(vk_format != 0, "KTX2 VkFormat value must be non-zero");

		for (const FormatMapping& mapping : kKtxFormats) {
			if (mapping.vk_format == vk_format) { return mapping.nga_format; }
		}
		throw Unsupported(std::format("NoGraphicsAPI has no format for VkFormat {}", vk_format));
	}

	static void create_samplers(Sponza& state) {
		validate_invariants(state.context);

		state.first_sampler_slot = allocate_slots(state.context.sampler_slots, kSceneSamplerCount);
		state.sampler_slot_count = kSceneSamplerCount;
		state.material_sampler = state.first_sampler_slot;
		state.shadow_sampler = state.first_sampler_slot + 1;
		state.linear_sampler = state.first_sampler_slot + 2;
		gpu::write_sampler_descriptor(state.context.sampler_heap, state.material_sampler, { .anisotropic = true }); // linear, repeat
		gpu::write_sampler_descriptor(state.context.sampler_heap, state.shadow_sampler,
			{
				.min_filter = gpu::Filter::nearest,
				.mag_filter = gpu::Filter::nearest,
				.mip_filter = gpu::Filter::nearest,
				.address_u = gpu::AddressMode::clamp_to_edge,
				.address_v = gpu::AddressMode::clamp_to_edge,
				.address_w = gpu::AddressMode::clamp_to_edge,
			});
		gpu::write_sampler_descriptor(state.context.sampler_heap, state.linear_sampler,
			{
				.mip_filter = gpu::Filter::nearest,
				.address_u = gpu::AddressMode::clamp_to_edge,
				.address_v = gpu::AddressMode::clamp_to_edge,
				.address_w = gpu::AddressMode::clamp_to_edge,
			});

		NAB_ASSERT(state.sampler_slot_count == kSceneSamplerCount, "three scene samplers must be allocated");
	}

	static std::vector<PendingTexture> prepare_scene_textures(Sponza& state, scene::Scene& scene, const scene::Texture& sky) {
		validate_invariants(state.texture_pool);
		NAB_ASSERT(sky.width > 0, "sky texture width must be positive");
		NAB_ASSERT(sky.height > 0, "sky texture height must be positive");

		state.scene_texture_slots = static_cast<uint32_t>(scene.textures.size()) + 1;
		const uint32_t total_slots = state.scene_texture_slots + kPostTextureSlots;
		state.first_texture_slot = allocate_slots(state.context.texture_slots, total_slots);
		state.total_texture_slot_count = total_slots;
		state.sky_slot = state.first_texture_slot + static_cast<uint32_t>(scene.textures.size());

		std::vector<PendingTexture> pending_textures;
		pending_textures.reserve(scene.textures.size() + 1);
		const auto queue_texture = [&](const scene::Texture& source, uint32_t slot) {
			if (source.compressed()) {
				const gpu::Format format = nga_format(source.vk_format);
				const gpu::TextureUsage usage = gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_destination;
				if (!gpu::supports_texture_format(state.context.device, format, usage)) { throw Unsupported(std::format("device can't sample VkFormat {} textures", source.vk_format)); }
				const gpu::TextureDesc descriptor {
					.extent = { source.width, source.height, 1 },
					.mip_levels = static_cast<uint32_t>(source.levels.size()),
					.format = format,
					.usage = usage,
				};
				gpu::Texture* const texture = create_pooled_texture(state.texture_pool, descriptor);
				gpu::write_texture_descriptor(state.context.texture_heap, slot, texture, gpu::TextureDescriptorType::sampled);
				pending_textures.push_back({ texture, &source, descriptor, slot, 0 });
				return;
			}
			const uint32_t mip_count = scene::mip_count(source.width, source.height);
			const gpu::TextureUsage mip_usage = mip_count > 1 ? gpu::TextureUsage::color_attachment : gpu::TextureUsage::none;
			const gpu::TextureDesc descriptor {
				.extent = { source.width, source.height, 1 },
				.mip_levels = mip_count,
				.format = gpu::Format::rgba8_unorm,
				.usage = gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_destination | mip_usage,
			};
			gpu::Texture* const texture = create_pooled_texture(state.texture_pool, descriptor);
			gpu::write_texture_descriptor(state.context.texture_heap, slot, texture, gpu::TextureDescriptorType::sampled);
			pending_textures.push_back({ texture, &source, descriptor, slot, mip_count });
		};
		for (uint32_t i = 0; i < scene.textures.size(); ++i) { queue_texture(scene.textures[i], state.first_texture_slot + i); }
		queue_texture(sky, state.sky_slot);
		for (scene::Material& material : scene.materials) {
			material.base_color_texture += state.first_texture_slot;
			material.normal_texture += state.first_texture_slot;
			material.metal_rough_texture += state.first_texture_slot;
			material.emissive_texture += state.first_texture_slot;
		}

		NAB_ASSERT(pending_textures.size() == state.scene_texture_slots, "queued texture count must match scene plus sky");
		return pending_textures;
	}

	static void create_render_targets(Sponza& state) {
		NAB_ASSERT(state.config.width > 0, "scene width must be positive");
		NAB_ASSERT(state.config.height > 0, "scene height must be positive");
		NAB_ASSERT(state.config.shadow_size > 0, "shadow map size must be positive");

		uint32_t slot = state.first_texture_slot + state.scene_texture_slots;
		const auto register_sampled = [&](gpu::Texture* texture) {
			gpu::write_texture_descriptor(state.context.texture_heap, slot, texture, gpu::TextureDescriptorType::sampled);
			return slot++;
		};
		state.shadow_color = add_render_target(state, gpu::Format::rgba8_unorm, state.config.shadow_size, state.config.shadow_size);
		state.shadow_slot = register_sampled(state.shadow_color);
		state.shadow_depth = add_render_target(state, gpu::Format::d32_float, state.config.shadow_size, state.config.shadow_size, gpu::TextureUsage::none);
		state.hdr_target = add_render_target(state, kHdrFormat, state.config.width, state.config.height);
		state.hdr_slot = register_sampled(state.hdr_target);
		state.ambient_target = add_render_target(state, kHdrFormat, state.config.width, state.config.height);
		state.ambient_slot = register_sampled(state.ambient_target);
		state.depth_target = add_render_target(state, gpu::Format::d32_float, state.config.width, state.config.height, gpu::TextureUsage::none);
		state.ao_target = add_render_target(state, gpu::Format::rgba8_unorm, state.config.width, state.config.height);
		state.ao_slot = register_sampled(state.ao_target);
		for (uint32_t i = 0; i < kBloomLevels; ++i) {
			state.bloom_size[i] = { std::max(state.config.width >> (i + 1), 1u), std::max(state.config.height >> (i + 1), 1u) };
			state.bloom_down[i] = add_render_target(state, kHdrFormat, state.bloom_size[i][0], state.bloom_size[i][1]);
			state.bloom_down_slot[i] = register_sampled(state.bloom_down[i]);
			if (i + 1 < kBloomLevels) {
				state.bloom_up[i] = add_render_target(state, kHdrFormat, state.bloom_size[i][0], state.bloom_size[i][1]);
				state.bloom_up_slot[i] = register_sampled(state.bloom_up[i]);
			}
		}
		state.color_target = add_render_target(state, gpu::Format::rgba8_unorm, state.config.width, state.config.height, gpu::TextureUsage::transfer_source);
		state.shadow_view = add_render_view(state, state.shadow_color);
		state.shadow_depth_view = add_render_view(state, state.shadow_depth);
		state.hdr_view = add_render_view(state, state.hdr_target);
		state.ambient_view = add_render_view(state, state.ambient_target);
		state.depth_view = add_render_view(state, state.depth_target);
		state.color_view = add_render_view(state, state.color_target);

		NAB_ASSERT(slot <= state.first_texture_slot + state.total_texture_slot_count, "post texture slots must fit allocation");
		NAB_ASSERT(state.color_view != nullptr, "final color view must be created");
	}

	static BistroUploadRanges upload_scene_resources(Sponza& state, const scene::Scene& scene, const sponza::FrameConstants& constants, const std::vector<PendingTexture>& pending_textures, const std::vector<bistro::CullDraw>& cull_draws_host, const std::vector<uint32_t>& draw_materials_host) {
		NAB_ASSERT(!scene.vertices.empty(), "scene vertices must be non-empty");
		NAB_ASSERT(!scene.indices.empty(), "scene indices must be non-empty");

		Uploader uploader = create_uploader(state.context, 64ull << 20);
		NAB_DEFER(destroy_uploader(uploader));

		const auto upload_range = [&](const void* data, uint64_t bytes) {
			const gpu::GpuCpuRange<gpu::byte> range = allocate_heap(state.gpu_pool, bytes);
			enqueue_buffer_upload(uploader, { range.gpu, bytes }, data, bytes);
			return gpu::GpuRange { range.gpu, bytes };
		};
		state.vertices = upload_range(scene.vertices.data(), scene.vertices.size() * sizeof(scene::Vertex));
		state.indices = upload_range(scene.indices.data(), scene.indices.size() * sizeof(uint32_t));
		state.constants = upload_range(&constants, sizeof(constants));
		state.materials = upload_range(scene.materials.data(), scene.materials.size() * sizeof(scene::Material));
		BistroUploadRanges ranges { };
		if (state.gpu_driven) {
			ranges.cull_draws = upload_range(cull_draws_host.data(), cull_draws_host.size() * sizeof(bistro::CullDraw));
			ranges.draw_materials = upload_range(draw_materials_host.data(), draw_materials_host.size() * sizeof(uint32_t));
		}
		for (const PendingTexture& pending : pending_textures) {
			if (pending.source->compressed()) {
				enqueue_texture_upload(uploader, pending.texture, pending.descriptor, pending.source->levels);
			} else {
				enqueue_texture_upload(uploader, pending.texture, pending.descriptor, { &pending.source->rgba, 1 });
			}
		}
		finish_uploader(uploader);

		NAB_ASSERT(state.vertices.gpu != nullptr, "scene vertices GPU range must be populated");
		NAB_ASSERT(state.indices.gpu != nullptr, "scene indices GPU range must be populated");
		return ranges;
	}

	static void generate_texture_mips(Sponza& state, const std::vector<PendingTexture>& pending_textures) {
		validate_invariants(state.context);

		// Batch all RGBA8 mip chains into one command buffer (skipped for pre-mipped Bistro).
		uint32_t total_mips = 0;
		for (const PendingTexture& pending : pending_textures) {
			if (pending.mip_count > 1) { total_mips += pending.mip_count - 1; }
		}
		if (total_mips == 0) { return; }
		state.downsample_pso = create_scene_pso(state, state.vs_fullscreen_post, shader_stage(NAB_SPIRV(post_fsDownsample), "fsDownsample"), gpu::Format::rgba8_unorm, DepthMode::NONE);
		const uint32_t scratch_slot = allocate_slots(state.context.texture_slots, total_mips);
		NAB_DEFER(release_slots(state.context.texture_slots, scratch_slot, total_mips));
		HeapPool mip_cpu_pool = create_heap_pool(state.context.device, gpu::MemoryType::cpu_visible, 1);
		NAB_DEFER(destroy_heap_pool(mip_cpu_pool));
		std::vector<gpu::RenderView*> mip_views;
		mip_views.reserve(total_mips);
		NAB_DEFER(for (gpu::RenderView* mip_view : mip_views) { gpu::destroy_render_view(mip_view); });

		const gpu::GpuCpuRange<gpu::byte> roots_range = allocate_heap(mip_cpu_pool, total_mips * sizeof(PostRoot), 16);
		std::vector<MipStep> steps;
		steps.reserve(total_mips);
		uint32_t cursor = 0;
		uint32_t max_level = 0;
		for (const PendingTexture& pending : pending_textures) {
			for (uint32_t mip_level = 1; mip_level < pending.mip_count; ++mip_level) {
				gpu::write_texture_descriptor(state.context.texture_heap, scratch_slot + cursor, pending.texture, gpu::TextureDescriptorType::sampled, { .base_mip = mip_level - 1, .mip_count = 1 });
				const PostRoot root { .inputs = { scratch_slot + cursor }, .linear_sampler = state.linear_sampler };
				std::memcpy(roots_range.cpu + static_cast<size_t>(cursor) * sizeof(PostRoot), &root, sizeof(PostRoot));
				mip_views.push_back(check(gpu::create_render_view(pending.texture, { .mip_level = mip_level }), "create_render_view"));
				steps.push_back({ mip_views.back(), roots_range.gpu + static_cast<size_t>(cursor) * sizeof(PostRoot), mip_level });
				max_level = std::max(max_level, mip_level);
				++cursor;
			}
		}
		record_mip_downsample_levels(state, steps, max_level);

		NAB_ASSERT(cursor == total_mips, "mip generation cursor must cover every mip level");
	}

	static void record_mip_downsample_levels(Sponza& state, const std::vector<MipStep>& steps, uint32_t max_level) {
		NAB_ASSERT(state.downsample_pso != nullptr, "downsample PSO must be created before mip passes");
		NAB_ASSERT(!steps.empty(), "mip downsample recording requires at least one step");
		NAB_ASSERT(max_level >= 1, "mip downsample recording requires at least mip level 1");

		// Group by mip level so only one barrier is needed per level across all textures.
		run_commands(state.context, [&](gpu::CommandBuffer* commands) {
			for (uint32_t level = 1; level <= max_level; ++level) {
				gpu::barrier(commands, gpu::Stage::transfer | gpu::Stage::color_output, gpu::Access::transfer_write | gpu::Access::color_write, gpu::Stage::fragment, gpu::Access::shader_read);
				for (const MipStep& step : steps) {
					if (step.level != level) { continue; }
					const gpu::ColorAttachment color { .render_view = step.view, .load = gpu::LoadOp::discard };
					gpu::begin_render_pass(commands, { .colors = { &color, 1 } });
					gpu::bind_pso(commands, state.downsample_pso);
					gpu::draw(commands, step.root_gpu, 3);
					gpu::end_render_pass(commands);
				}
			}
		});
	}

	static void create_scene_roots(Sponza& state, size_t material_count) {
		NAB_ASSERT(state.vertices.gpu != nullptr, "vertices must be uploaded before building scene roots");
		NAB_ASSERT(state.constants.gpu != nullptr, "frame constants must be uploaded before building scene roots");

		// Allocate one root per material for CPU-driven draws, or one frame root for GPU-driven shadow and sky.
		const auto* vertices_ptr = static_cast<const scene::Vertex*>(state.vertices.gpu);
		const auto* frame_ptr = static_cast<const sponza::FrameConstants*>(state.constants.gpu);
		const auto* materials_ptr = static_cast<const scene::Material*>(state.materials.gpu);
		if (state.gpu_driven) {
			const gpu::GpuCpuRange<gpu::byte> root_range = allocate_heap(state.cpu_pool, sizeof(SceneRoot), 16);
			const SceneRoot root {
				.vertices = vertices_ptr,
				.frame = frame_ptr,
				.material = nullptr,
				.shadow_map = state.shadow_slot,
				.material_sampler = state.material_sampler,
				.shadow_sampler = state.shadow_sampler,
				.sky = state.sky_slot,
				.padding = { },
			};
			std::memcpy(root_range.cpu, &root, sizeof(SceneRoot));
			state.frame_root_gpu = root_range.gpu;
		} else {
			const gpu::GpuCpuRange<gpu::byte> roots_range = allocate_heap(state.cpu_pool, (material_count + 1) * sizeof(SceneRoot), 16);
			for (size_t i = 0; i <= material_count; ++i) {
				const scene::Material* const material_ptr = i < material_count ? materials_ptr + i : nullptr;
				const SceneRoot root {
					.vertices = vertices_ptr,
					.frame = frame_ptr,
					.material = material_ptr,
					.shadow_map = state.shadow_slot,
					.material_sampler = state.material_sampler,
					.shadow_sampler = state.shadow_sampler,
					.sky = state.sky_slot,
					.padding = { },
				};
				std::memcpy(roots_range.cpu + i * sizeof(SceneRoot), &root, sizeof(SceneRoot));
			}
			state.material_roots_gpu = roots_range.gpu;
			state.frame_root_gpu = state.material_roots_gpu + material_count * sizeof(SceneRoot);
		}

		NAB_ASSERT(state.frame_root_gpu != nullptr, "scene frame root GPU pointer must be non-null");
	}

	static void create_scene_pipelines(Sponza& state) {
		validate_invariants(state.context);

		state.shadow_pso = create_scene_pso(state, shader_stage(NAB_SPIRV(sponza_vsShadow), "vsShadow"), shader_stage(NAB_SPIRV(sponza_fsShadow), "fsShadow"), gpu::Format::rgba8_unorm);
		if (!state.gpu_driven) {
			state.opaque_pso = create_scene_pso(state, shader_stage(NAB_SPIRV(sponza_vsMain), "vsMain"), shader_stage(NAB_SPIRV(sponza_fsOpaque), "fsOpaque"), kHdrFormat, DepthMode::WRITE, 2);
			state.masked_pso = create_scene_pso(state, shader_stage(NAB_SPIRV(sponza_vsMain), "vsMain"), shader_stage(NAB_SPIRV(sponza_fsMasked), "fsMasked"), kHdrFormat, DepthMode::WRITE, 2);
		}
		state.sky_pso = create_scene_pso(state, shader_stage(NAB_SPIRV(sponza_vsFullscreen), "vsFullscreen"), shader_stage(NAB_SPIRV(sponza_fsSky), "fsSky"), kHdrFormat, DepthMode::SKY, 2);
		state.gtao_pso = create_scene_pso(state, state.vs_fullscreen_post, shader_stage(NAB_SPIRV(post_fsGtao), "fsGtao"), gpu::Format::rgba8_unorm, DepthMode::NONE);
		state.bloom_down_pso = create_scene_pso(state, state.vs_fullscreen_post, shader_stage(NAB_SPIRV(post_fsBloomDown), "fsBloomDown"), kHdrFormat, DepthMode::NONE);
		state.bloom_up_pso = create_scene_pso(state, state.vs_fullscreen_post, shader_stage(NAB_SPIRV(post_fsBloomUp), "fsBloomUp"), kHdrFormat, DepthMode::NONE);
		state.composite_pso = create_scene_pso(state, state.vs_fullscreen_post, shader_stage(NAB_SPIRV(post_fsComposite), "fsComposite"), gpu::Format::rgba8_unorm, DepthMode::NONE);

		NAB_ASSERT(state.shadow_pso != nullptr, "shadow PSO must be created");
		NAB_ASSERT(state.composite_pso != nullptr, "composite PSO must be created");
	}

	/// Builds the post-processing pass chain: GTAO, bloom down, bloom up, and composite.
	/// Unused input slots reference the sky texture, which no pass writes to.
	static void create_post_passes(Sponza& state) {
		NAB_ASSERT(state.gtao_pso != nullptr, "GTAO PSO must be created before post passes");
		NAB_ASSERT(state.composite_pso != nullptr, "composite PSO must be created before post passes");

		struct PassSpec {
			gpu::PSO* pso = nullptr;
			gpu::Texture* target = nullptr;
			std::vector<uint32_t> inputs;
			uint32_t width = 0;
			uint32_t height = 0;
			float texel_x = 0.0f;
			float texel_y = 0.0f;
		};
		std::vector<PassSpec> passes;
		passes.push_back({ state.gtao_pso, state.ao_target, { state.ambient_slot }, state.config.width, state.config.height });
		for (uint32_t i = 0; i < kBloomLevels; ++i) {
			const uint32_t source_width = i > 0 ? state.bloom_size[i - 1][0] : state.config.width;
			const uint32_t source_height = i > 0 ? state.bloom_size[i - 1][1] : state.config.height;
			const uint32_t source_slot = i > 0 ? state.bloom_down_slot[i - 1] : state.hdr_slot;
			passes.push_back({
				state.bloom_down_pso,
				state.bloom_down[i],
				{ source_slot },
				state.bloom_size[i][0],
				state.bloom_size[i][1],
				1.0f / static_cast<float>(source_width),
				1.0f / static_cast<float>(source_height),
			});
		}
		for (uint32_t i = kBloomLevels - 1; i-- > 0;) {
			const uint32_t below_slot = i + 2 < kBloomLevels ? state.bloom_up_slot[i + 1] : state.bloom_down_slot[i + 1];
			passes.push_back({
				state.bloom_up_pso,
				state.bloom_up[i],
				{ state.bloom_down_slot[i], below_slot },
				state.bloom_size[i][0],
				state.bloom_size[i][1],
				1.0f / static_cast<float>(state.bloom_size[i + 1][0]),
				1.0f / static_cast<float>(state.bloom_size[i + 1][1]),
			});
		}
		passes.push_back({
			state.composite_pso,
			state.color_target,
			{ state.hdr_slot, state.ambient_slot, state.ao_slot, state.bloom_up_slot[0] },
			state.config.width,
			state.config.height,
		});

		const gpu::GpuCpuRange<gpu::byte> roots_range = allocate_heap(state.cpu_pool, passes.size() * sizeof(PostRoot), 16);
		state.post_passes.reserve(passes.size());
		for (size_t i = 0; i < passes.size(); ++i) {
			const PassSpec& pass = passes[i];
			PostRoot root {
				.frame = static_cast<const sponza::FrameConstants*>(state.constants.gpu),
				.linear_sampler = state.linear_sampler,
				.params = { pass.texel_x, pass.texel_y, static_cast<float>(pass.width), static_cast<float>(pass.height) },
			};
			for (uint32_t k = 0; k < 4; ++k) { root.inputs[k] = k < pass.inputs.size() ? pass.inputs[k] : state.sky_slot; }
			std::memcpy(roots_range.cpu + i * sizeof(PostRoot), &root, sizeof(PostRoot));
			gpu::RenderView* const pass_view = pass.target == state.color_target ? state.color_view : add_render_view(state, pass.target);
			state.post_passes.push_back({ pass.pso, pass_view, roots_range.gpu + i * sizeof(PostRoot) });
		}

		NAB_ASSERT(state.post_passes.size() == passes.size(), "all post-processing passes must be registered");
	}

	static void create_gpu_driven_resources(Sponza& state, uint32_t draw_count, BistroUploadRanges ranges) {
		NAB_ASSERT(draw_count > 0, "GPU-driven Bistro requires at least one draw");
		NAB_ASSERT(ranges.cull_draws.gpu != nullptr, "cull draw buffer must be uploaded");
		NAB_ASSERT(ranges.draw_materials.gpu != nullptr, "draw material buffer must be uploaded");

		const auto allocate_arguments = [&](uint32_t count) {
			const gpu::GpuCpuRange<gpu::byte> range = allocate_heap(state.gpu_pool, std::max(count, 1u) * sizeof(bistro::DrawArgs));
			return gpu::GpuRange { range.gpu, count * sizeof(bistro::DrawArgs) };
		};
		state.shadow_arguments = allocate_arguments(draw_count);
		state.opaque_arguments = allocate_arguments(state.opaque_draws);
		state.masked_arguments = allocate_arguments(draw_count - state.opaque_draws);
		state.cull_groups = (draw_count + bistro::kCullGroupSize - 1) / bistro::kCullGroupSize;

		const gpu::GpuCpuRange<gpu::byte> roots_range = allocate_heap(state.cpu_pool, sizeof(CullRoot) + sizeof(BistroRoot), 16);
		const auto* frame_ptr = static_cast<const sponza::FrameConstants*>(state.constants.gpu);
		const CullRoot cull_root {
			.frame = frame_ptr,
			.draws = static_cast<const bistro::CullDraw*>(ranges.cull_draws.gpu),
			.shadow_args = static_cast<bistro::DrawArgs*>(state.shadow_arguments.gpu),
			.opaque_args = static_cast<bistro::DrawArgs*>(state.opaque_arguments.gpu),
			.masked_args = static_cast<bistro::DrawArgs*>(state.masked_arguments.gpu),
			.draw_count = draw_count,
			.padding = 0,
		};
		const BistroRoot bistro_root {
			.vertices = static_cast<const scene::Vertex*>(state.vertices.gpu),
			.frame = frame_ptr,
			.materials = static_cast<const scene::Material*>(state.materials.gpu),
			.draw_materials = static_cast<const uint32_t*>(ranges.draw_materials.gpu),
			.shadow_map = state.shadow_slot,
			.material_sampler = state.material_sampler,
			.shadow_sampler = state.shadow_sampler,
			.sky = state.sky_slot,
		};
		std::memcpy(roots_range.cpu, &cull_root, sizeof(CullRoot));
		std::memcpy(roots_range.cpu + sizeof(CullRoot), &bistro_root, sizeof(BistroRoot));
		state.cull_root_gpu = roots_range.gpu;
		state.gpu_driven_root_gpu = roots_range.gpu + sizeof(CullRoot);

		state.cull_pso = create_compute_pso(state.context, NAB_SPIRV(sponza_csCull), "csCull");
		state.psos.push_back(state.cull_pso);
		state.gpu_driven_opaque_pso = create_scene_pso(state, shader_stage(NAB_SPIRV(sponza_vsBistro), "vsBistro"), shader_stage(NAB_SPIRV(sponza_fsBistroOpaque), "fsBistroOpaque"), kHdrFormat, DepthMode::WRITE, 2);
		state.gpu_driven_masked_pso = create_scene_pso(state, shader_stage(NAB_SPIRV(sponza_vsBistro), "vsBistro"), shader_stage(NAB_SPIRV(sponza_fsBistroMasked), "fsBistroMasked"), kHdrFormat, DepthMode::WRITE, 2);

		NAB_ASSERT(state.cull_pso != nullptr, "GPU-driven cull PSO must be created");
		NAB_ASSERT(state.gpu_driven_opaque_pso != nullptr, "GPU-driven opaque PSO must be created");
	}

	static gpu::RenderView* add_render_view(Sponza& state, gpu::Texture* texture, uint32_t mip_level) {
		NAB_ASSERT(texture != nullptr, "render view target texture must be non-null");

		gpu::RenderView* const render_view = check(gpu::create_render_view(texture, { .mip_level = mip_level }), "create_render_view");
		state.views.push_back(render_view);

		NAB_ASSERT(render_view != nullptr, "created render view must be non-null");
		return render_view;
	}

	static gpu::Texture* add_render_target(Sponza& state, gpu::Format format, uint32_t width, uint32_t height, gpu::TextureUsage extra_usage) {
		NAB_ASSERT(width > 0, "render target width must be positive");
		NAB_ASSERT(height > 0, "render target height must be positive");

		const bool is_depth = format == gpu::Format::d32_float;
		const gpu::TextureUsage base_usage = is_depth ? gpu::TextureUsage::depth_stencil_attachment : gpu::TextureUsage::color_attachment;
		gpu::Texture* const texture = create_pooled_texture(state.texture_pool,
			{
				.extent = { width, height, 1 },
				.format = format,
				.usage = base_usage | extra_usage,
			});
		state.targets.push_back(texture);

		NAB_ASSERT(texture != nullptr, "created render target texture must be non-null");
		return texture;
	}

	static gpu::PSO* create_scene_pso(Sponza& state, gpu::ShaderStage vertex, gpu::ShaderStage fragment, gpu::Format color_format, DepthMode depth_mode, uint32_t color_count) {
		NAB_ASSERT(color_count >= 1, "graphics PSO requires at least one color target");
		NAB_ASSERT(color_count <= 2, "scene graphics PSO supports at most two color targets");

		std::array<gpu::ColorTargetDesc, 2> color_targets { };
		for (uint32_t k = 0; k < color_count; ++k) { color_targets[k] = { .format = color_format }; }
		const gpu::Format depth_format = depth_mode == DepthMode::NONE ? gpu::Format::undefined : gpu::Format::d32_float;
		gpu::PSO* const pipeline = check(gpu::create_graphics_pso(state.context.device,
											 {
												 .vertex = vertex,
												 .fragment = fragment,
												 .color_targets = { color_targets.data(), color_count },
												 .depth_format = depth_format,
											 }),
			"create_graphics_pso");
		state.psos.push_back(pipeline);

		NAB_ASSERT(pipeline != nullptr, "created scene graphics PSO must be non-null");
		return pipeline;
	}

	static void begin_scene_pass(gpu::CommandBuffer* commands, std::initializer_list<gpu::RenderView*> colors, gpu::RenderView* depth_view, std::array<float, 4> clear_color, ColorLoadMode load_mode) {
		NAB_ASSERT(commands != nullptr, "render pass requires a command buffer");
		NAB_ASSERT(colors.size() >= 1, "render pass requires at least one color view");
		NAB_ASSERT(colors.size() <= 2, "scene render pass supports at most two color views");

		std::array<gpu::ColorAttachment, 2> attachments { };
		const gpu::LoadOp color_load = load_mode == ColorLoadMode::CLEAR ? gpu::LoadOp::clear : gpu::LoadOp::discard;
		uint32_t attachment_count = 0;
		for (gpu::RenderView* color_view : colors) {
			NAB_ASSERT(color_view != nullptr, "color attachment view must be non-null");
			attachments[attachment_count] = {
				.render_view = color_view,
				.load = color_load,
				.clear = { clear_color[0], clear_color[1], clear_color[2], clear_color[3] },
			};
			++attachment_count;
		}
		gpu::begin_render_pass(commands,
			{
				.colors = { attachments.data(), attachment_count },
				.depth = { .render_view = depth_view, .load = gpu::LoadOp::clear, .store = gpu::StoreOp::discard, .clear = 1.0f },
			});
	}

} // namespace nab::nga
