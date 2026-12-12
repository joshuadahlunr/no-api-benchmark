/// Raw WebGPU (Dawn) Sponza and Bistro forward PBR workloads (see nab/tests/sponza.h and nab/tests/bistro.h).
/// Uses interleaved vertices, a single index buffer, frame constants/shadow/samplers in group 0, per-material bindings in group 1, and per-level mipgen passes when mips are not prebuilt.
/// Bistro's GPU-driven variant runs a compute culling pass into indirect argument buffers, replays pre-recorded WGPURenderBundles via ExecuteBundles, and packs scene textures into per-shape 2D texture arrays.

#include "context.h"

#include <nab/ktx2.h>
#include <nab/tests/bistro.h>
#include <nab/tests/sponza.h>

#include <bistro_cs_cull.h>
#include <bistro_fs_masked.h>
#include <bistro_fs_opaque.h>
#include <bistro_vs.h>
#include <mipgen_fs.h>
#include <mipgen_vs.h>
#include <post_fs_bloom_down.h>
#include <post_fs_bloom_up.h>
#include <post_fs_composite.h>
#include <post_fs_gtao.h>
#include <post_vs.h>
#include <sponza_fs_masked.h>
#include <sponza_fs_opaque.h>
#include <sponza_fs_shadow.h>
#include <sponza_fs_sky.h>
#include <sponza_vs.h>
#include <sponza_vs_fullscreen.h>
#include <sponza_vs_shadow.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace nab::dawn {

	namespace {

		constexpr WGPUTextureFormat kColorFormat = WGPUTextureFormat_RGBA8Unorm;
		constexpr WGPUTextureFormat kDepthFormat = WGPUTextureFormat_Depth32Float;
		constexpr WGPUTextureFormat kHdrFormat = WGPUTextureFormat_RGBA16Float;
		constexpr uint32_t kBloomLevels = 6;
		constexpr uint32_t kBuckets = 12; // matches shaders/bistro.slang's kBistroBuckets
		constexpr uint32_t kVkFormatR16G16B16A16Sfloat = 97;
		constexpr uint32_t kVkFormatBc1RgbaUnorm = 133;
		constexpr uint32_t kVkFormatBc7RgbaUnormSrgb = 146;

		enum class VertexLayout : uint8_t {
			FULL,
			POSITION,
			NONE,
		};

		enum class DepthMode : uint8_t {
			WRITE,
			SKY,
			NONE,
		};

		enum class SceneMode : uint8_t {
			DIRECT,
			CPU_CULLED,
			GPU_DRIVEN,
		};

		struct Target {
			WGPUTexture texture = nullptr;
			WGPUTextureView view = nullptr;
		};

		struct FormatMapping {
			WGPUTextureFormat format = WGPUTextureFormat_Undefined;
			std::optional<WGPUFeatureName> required_feature;
		};

		struct TextureShape {
			uint32_t width = 0;
			uint32_t height = 0;
			uint32_t mip_count = 0;
			WGPUTextureFormat format = WGPUTextureFormat_Undefined;

			auto operator<=>(const TextureShape&) const = default;
		};

		struct BloomSize {
			uint32_t width = 0;
			uint32_t height = 0;
		};

		struct PostPass {
			WGPURenderPipeline pipeline = nullptr;
			WGPUBindGroup bind_group = nullptr;
			WGPUTextureView target_view = nullptr;
		};

		struct PlannedPostPass {
			WGPURenderPipeline pipeline = nullptr;
			std::array<WGPUTextureView, 4> inputs { };
			WGPUTextureView target_view = nullptr;
			std::array<float, 4> parameters { };
		};

		struct RenderPipelineSpec {
			WGPUPipelineLayout layout = nullptr;
			WGPUShaderModule vertex_shader = nullptr;
			WGPUShaderModule fragment_shader = nullptr;
			WGPUTextureFormat color_format = kHdrFormat;
			uint32_t sample_count = 1;
			uint32_t color_target_count = 1;
			VertexLayout vertex_layout = VertexLayout::FULL;
			DepthMode depth_mode = DepthMode::WRITE;
		};

		struct RenderPassSpec {
			WGPUTextureView color_view = nullptr;
			WGPUTextureView depth_view = nullptr;
			WGPUTextureView resolve_view = nullptr;
			WGPUTextureView secondary_color_view = nullptr;
			WGPUTextureView secondary_resolve_view = nullptr;
			WGPUColor clear_color { 0.0, 0.0, 0.0, 1.0 };
		};

		struct Sponza final : Test {
			wgpudev::Device* device = nullptr;
			sponza::Config config { };
			sponza::FrameConstants frame_constants { };
			Frames frames { };
			std::vector<scene::Draw> draws;
			std::vector<uint32_t> shadow_list;
			std::vector<uint32_t> main_list;
			std::vector<Target> textures;
			std::vector<WGPUBindGroup> material_bind_groups;
			std::vector<PostPass> post_passes;
			std::vector<Target> buckets;
			std::array<Target, kBloomLevels> bloom_down { };
			std::array<Target, kBloomLevels> bloom_up { }; // last entry stays unused because bloom_down holds the lowest level
			std::array<BloomSize, kBloomLevels> bloom_sizes { };
			std::array<WGPUBindGroupLayout, 2> group_layouts { };
			Texture color { };
			Target shadow_color { };
			Target shadow_depth { };
			Target depth { };
			Target sky { };
			Target hdr { };
			Target hdr_msaa { };
			Target ambient { };
			Target ambient_msaa { };
			Target ao { };
			WGPUBuffer vertices = nullptr;
			WGPUBuffer indices = nullptr;
			WGPUBuffer constants = nullptr;
			WGPUBuffer materials = nullptr;
			WGPUBuffer post_params = nullptr;
			WGPUBuffer gd_materials = nullptr;
			WGPUBuffer draw_materials = nullptr;
			WGPUBuffer texture_slots = nullptr;
			WGPUBuffer cull_params = nullptr;
			WGPUBuffer cull_draws = nullptr;
			WGPUBuffer shadow_args = nullptr;
			WGPUBuffer opaque_args = nullptr;
			WGPUBuffer masked_args = nullptr;
			WGPUSampler shadow_sampler = nullptr;
			WGPUSampler material_sampler = nullptr;
			WGPUSampler mipgen_sampler = nullptr;
			WGPUSampler post_sampler = nullptr;
			WGPUBindGroupLayout shadow_group_layout = nullptr;
			WGPUBindGroupLayout mipgen_layout = nullptr;
			WGPUBindGroupLayout post_group_layout = nullptr;
			WGPUBindGroupLayout gd_group_layout = nullptr;
			WGPUBindGroupLayout cull_group_layout = nullptr;
			WGPUPipelineLayout pipeline_layout = nullptr;
			WGPUPipelineLayout shadow_layout = nullptr;
			WGPUPipelineLayout sky_layout = nullptr;
			WGPUPipelineLayout post_layout = nullptr;
			WGPUPipelineLayout gd_layout = nullptr;
			WGPUPipelineLayout cull_layout = nullptr;
			WGPUBindGroup frame_group = nullptr;
			WGPUBindGroup shadow_group = nullptr;
			WGPUBindGroup gd_group = nullptr;
			WGPUBindGroup cull_group = nullptr;
			WGPURenderPipeline shadow_pipeline = nullptr;
			WGPURenderPipeline opaque_pipeline = nullptr;
			WGPURenderPipeline masked_pipeline = nullptr;
			WGPURenderPipeline mipgen_pipeline = nullptr;
			WGPURenderPipeline sky_pipeline = nullptr;
			WGPURenderPipeline gtao_pipeline = nullptr;
			WGPURenderPipeline down_pipeline = nullptr;
			WGPURenderPipeline up_pipeline = nullptr;
			WGPURenderPipeline composite_pipeline = nullptr;
			WGPURenderPipeline gd_opaque_pipeline = nullptr;
			WGPURenderPipeline gd_masked_pipeline = nullptr;
			WGPUComputePipeline cull_pipeline = nullptr;
			WGPURenderBundle shadow_bundle = nullptr;
			WGPURenderBundle main_bundle = nullptr;
			uint64_t material_stride_bytes = sizeof(scene::Material);
			uint32_t opaque_draws = 0;
			uint32_t cull_groups = 0;
			SceneMode mode = SceneMode::DIRECT;

			~Sponza() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static std::unique_ptr<Test> create_scene_test(wgpudev::Device& device, const Params& params, sponza::RasterScene which);
	[[nodiscard]] static SceneMode resolve_scene_mode(const wgpudev::Device& device, const Params& params, sponza::RasterScene which);
	[[nodiscard]] static WGPUBindGroupLayoutEntry make_layout_entry(uint32_t binding, WGPUShaderStage visibility);
	[[nodiscard]] static WGPUBindGroupEntry make_group_entry(uint32_t binding);
	[[nodiscard]] static FormatMapping map_wgpu_format(uint32_t vk_format);
	[[nodiscard]] static WGPUExtent3D mip_copy_extent(WGPUTexture texture, uint32_t mip_level);
	[[nodiscard]] static WGPUTextureUsage array_source_usage(const Sponza& state);
	[[nodiscard]] static Target create_target(wgpudev::Device& device, uint32_t width, uint32_t height, WGPUTextureFormat format, WGPUTextureUsage usage, uint32_t mip_count = 1, uint32_t sample_count = 1);
	static void release_target(Target& target);
	static void submit_encoder(wgpudev::Device& device, WGPUCommandEncoder encoder);
	[[nodiscard]] static WGPURenderPipeline create_scene_pipeline(wgpudev::Device& device, const RenderPipelineSpec& spec);
	[[nodiscard]] static WGPURenderPassEncoder begin_scene_pass(WGPUCommandEncoder encoder, const RenderPassSpec& spec);
	static void create_scene_buffers_and_samplers(Sponza& state, const scene::Scene& scene, const sponza::FrameConstants& constants);
	static void create_scene_targets(Sponza& state);
	static void create_bloom_targets(Sponza& state);
	static void create_mipgen_resources(Sponza& state);
	[[nodiscard]] static Target upload_compressed_texture(const Sponza& state, const scene::Texture& source_texture);
	static void generate_mip_chain(const Sponza& state, WGPUTexture texture, uint32_t mip_count);
	[[nodiscard]] static Target upload_scene_texture(const Sponza& state, const scene::Texture& source_texture);
	static void create_scene_bind_group_layouts(Sponza& state, uint64_t constants_size_bytes);
	static void create_frame_and_material_groups(Sponza& state, const scene::Scene& scene, uint64_t constants_size_bytes);
	static void create_main_pipelines(Sponza& state);
	static void create_post_layouts(Sponza& state, uint64_t constants_size_bytes);
	static void create_post_pipelines(Sponza& state);
	[[nodiscard]] static std::vector<PlannedPostPass> plan_post_passes(const Sponza& state);
	static void create_post_bind_groups(Sponza& state, const std::vector<PlannedPostPass>& planned_passes, uint64_t constants_size_bytes);
	static void copy_texture_array_bucket(Sponza& state, WGPUCommandEncoder encoder, const TextureShape& shape, const std::vector<uint32_t>& members, std::vector<uint32_t>& slots);
	static void pad_unused_texture_buckets(Sponza& state);
	[[nodiscard]] static std::vector<uint32_t> create_gpu_driven_texture_arrays(Sponza& state);
	static void create_gpu_driven_buffers(Sponza& state, const scene::Scene& scene, const std::vector<uint32_t>& texture_slots);
	static void create_gpu_driven_draw_layout(Sponza& state, uint64_t constants_size_bytes);
	static void create_gpu_driven_draw_group(Sponza& state, uint64_t constants_size_bytes);
	static void create_gpu_driven_cull_bindings(Sponza& state, uint64_t constants_size_bytes);
	static void create_gpu_driven_pipelines(Sponza& state);
	static void record_indirect_draws(WGPURenderBundleEncoder bundle, WGPUBuffer arguments_buffer, uint32_t draw_count);
	static void create_gpu_driven_bundles(Sponza& state);
	static void record_cull_pass(const Sponza& state, WGPUCommandEncoder encoder);
	static void record_shadow_pass(const Sponza& state, WGPUCommandEncoder encoder);
	static void record_main_pass(const Sponza& state, WGPUCommandEncoder encoder);
	static void record_post_passes(const Sponza& state, WGPUCommandEncoder encoder);
	static void release_gpu_driven_resources(Sponza& state);
	static void release_post_resources(Sponza& state);
	static void release_scene_bindings(Sponza& state);
	static void release_sponza(Sponza& state);
	static void validate_invariants(const Sponza& state);

	std::unique_ptr<Test> create_sponza(wgpudev::Device& device, const Params& params) {
		wgpudev::validate_invariants(device);

		return create_scene_test(device, params, sponza::RasterScene::sponza);
	}

	std::unique_ptr<Test> create_bistro(wgpudev::Device& device, const Params& params) {
		wgpudev::validate_invariants(device);

		return create_scene_test(device, params, sponza::RasterScene::bistro);
	}

	Sponza::~Sponza() {
		release_sponza(*this);

		NAB_ASSERT(opaque_pipeline == nullptr, "destroyed scene opaque pipeline must be null");
		NAB_ASSERT(color.texture == nullptr, "destroyed scene color target must be null");
	}

	FrameResult Sponza::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> completed = acquire_frame(frames, index)) { result.gpu.push_back(*completed); }
		const auto start_time = std::chrono::steady_clock::now();

		if (mode == SceneMode::CPU_CULLED) { bistro::cull_cpu(frame_constants, draws, shadow_list, main_list); }
		const WGPUCommandEncoder encoder = begin_frame(frames);
		if (mode == SceneMode::GPU_DRIVEN) { record_cull_pass(*this, encoder); }
		record_shadow_pass(*this, encoder);
		record_main_pass(*this, encoder);
		record_post_passes(*this, encoder);
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();
		mark_frame_submitted(frames);

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Sponza::drain() {
		validate_invariants(*this);

		std::vector<GpuSample> samples = drain_frames(frames);

		NAB_ASSERT(samples.size() <= Frames::kInFlight, "drained sample count cannot exceed frames in flight");
		return samples;
	}

	nab::Image Sponza::readback() {
		validate_invariants(*this);

		wait_idle(*device);
		nab::Image image = read_texture(*device, color);

		NAB_ASSERT(image.width == config.width, "scene readback width must match config");
		NAB_ASSERT(image.height == config.height, "scene readback height must match config");
		return image;
	}

	// --- helpers ---

	static constexpr std::array<WGPUTextureFormat, 14> kBcFormats = {
		WGPUTextureFormat_BC1RGBAUnorm,
		WGPUTextureFormat_BC1RGBAUnormSrgb,
		WGPUTextureFormat_BC2RGBAUnorm,
		WGPUTextureFormat_BC2RGBAUnormSrgb,
		WGPUTextureFormat_BC3RGBAUnorm,
		WGPUTextureFormat_BC3RGBAUnormSrgb,
		WGPUTextureFormat_BC4RUnorm,
		WGPUTextureFormat_BC4RSnorm,
		WGPUTextureFormat_BC5RGUnorm,
		WGPUTextureFormat_BC5RGSnorm,
		WGPUTextureFormat_BC6HRGBUfloat,
		WGPUTextureFormat_BC6HRGBFloat,
		WGPUTextureFormat_BC7RGBAUnorm,
		WGPUTextureFormat_BC7RGBAUnormSrgb,
	};
	static_assert(kBcFormats.size() == kVkFormatBc7RgbaUnormSrgb - kVkFormatBc1RgbaUnorm + 1);

	static std::unique_ptr<Test> create_scene_test(wgpudev::Device& device, const Params& params, sponza::RasterScene which) {
		wgpudev::validate_invariants(device);

		const sponza::Config config = sponza::parse(params, which);
		const SceneMode mode = resolve_scene_mode(device, params, which);
		const sponza::Loaded loaded = sponza::load(which, config);

		auto test = std::make_unique<Sponza>();
		test->device = &device;
		test->config = config;
		test->mode = mode;
		test->frames = create_frames(device);
		test->draws = loaded.scene.draws;
		test->opaque_draws = loaded.scene.opaque_draws;
		test->frame_constants = loaded.constants;
		test->shadow_list.reserve(test->draws.size());
		test->main_list.reserve(test->draws.size());
		for (uint32_t i = 0; i < test->draws.size(); ++i) {
			test->shadow_list.push_back(i);
			test->main_list.push_back(i);
		}

		create_scene_buffers_and_samplers(*test, loaded.scene, loaded.constants);
		create_mipgen_resources(*test);
		for (const scene::Texture& source_texture : loaded.scene.textures) { test->textures.push_back(upload_scene_texture(*test, source_texture)); }
		test->sky = upload_scene_texture(*test, loaded.sky);
		create_scene_targets(*test);
		create_scene_bind_group_layouts(*test, sizeof(loaded.constants));
		create_frame_and_material_groups(*test, loaded.scene, sizeof(loaded.constants));
		create_main_pipelines(*test);
		create_post_layouts(*test, sizeof(loaded.constants));
		create_post_pipelines(*test);
		const std::vector<PlannedPostPass> planned_passes = plan_post_passes(*test);
		create_post_bind_groups(*test, planned_passes, sizeof(loaded.constants));
		if (test->mode == SceneMode::GPU_DRIVEN) {
			const std::vector<uint32_t> texture_slots = create_gpu_driven_texture_arrays(*test);
			create_gpu_driven_buffers(*test, loaded.scene, texture_slots);
			create_gpu_driven_draw_layout(*test, sizeof(loaded.constants));
			create_gpu_driven_draw_group(*test, sizeof(loaded.constants));
			create_gpu_driven_cull_bindings(*test, sizeof(loaded.constants));
			create_gpu_driven_pipelines(*test);
			create_gpu_driven_bundles(*test);
		}
		wgpudev::check_errors(device);

		validate_invariants(*test);
		return test;
	}

	static SceneMode resolve_scene_mode(const wgpudev::Device& device, const Params& params, sponza::RasterScene which) {
		wgpudev::validate_invariants(device);

		if (which != sponza::RasterScene::bistro) { return SceneMode::DIRECT; }
		if (bistro::parse_variant(params) != bistro::Variant::gpu) { return SceneMode::CPU_CULLED; }
		if (wgpuDeviceHasFeature(device.device, WGPUFeatureName_IndirectFirstInstance) == WGPU_FALSE) { throw Unsupported("device lacks indirect-first-instance"); }

		NAB_ASSERT(wgpuDeviceHasFeature(device.device, WGPUFeatureName_IndirectFirstInstance) != WGPU_FALSE, "GPU-driven Bistro requires indirect-first-instance");
		return SceneMode::GPU_DRIVEN;
	}

	static WGPUBindGroupLayoutEntry make_layout_entry(uint32_t binding, WGPUShaderStage visibility) {
		NAB_ASSERT(visibility != WGPUShaderStage_None, "bind group layout entry visibility must be non-zero");

		WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
		entry.binding = binding;
		entry.visibility = visibility;
		return entry;
	}

	static WGPUBindGroupEntry make_group_entry(uint32_t binding) {
		WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
		entry.binding = binding;

		NAB_ASSERT(entry.binding == binding, "bind group entry binding must match argument");
		return entry;
	}

	static FormatMapping map_wgpu_format(uint32_t vk_format) {
		NAB_ASSERT(vk_format != 0, "compressed KTX2 VkFormat must be non-zero");

		if (vk_format >= kVkFormatBc1RgbaUnorm && vk_format <= kVkFormatBc7RgbaUnormSrgb) { return { kBcFormats[vk_format - kVkFormatBc1RgbaUnorm], WGPUFeatureName_TextureCompressionBC }; }
		if (vk_format == kVkFormatR16G16B16A16Sfloat) { return { WGPUTextureFormat_RGBA16Float, std::nullopt }; }
		throw std::runtime_error(std::format("no WebGPU format mapped for VkFormat {}", vk_format));
	}

	static WGPUExtent3D mip_copy_extent(WGPUTexture texture, uint32_t mip_level) {
		NAB_ASSERT(texture != nullptr, "source texture for mip copy extent must be non-null");
		NAB_ASSERT(mip_level < wgpuTextureGetMipLevelCount(texture), "mip level must be within texture mip count");

		// Round BC levels smaller than one 4x4 block up to a full block.
		const WGPUTextureFormat format = wgpuTextureGetFormat(texture);
		const bool is_bc_format = format >= WGPUTextureFormat_BC1RGBAUnorm && format <= WGPUTextureFormat_BC7RGBAUnormSrgb;
		const uint32_t block_size = is_bc_format ? 4u : 1u;
		const auto round_up = [block_size](uint32_t texels) { return ((std::max(texels, 1u) + block_size - 1) / block_size) * block_size; };
		const WGPUExtent3D extent {
			round_up(wgpuTextureGetWidth(texture) >> mip_level),
			round_up(wgpuTextureGetHeight(texture) >> mip_level),
			1,
		};

		NAB_ASSERT(extent.width > 0, "mip copy width must be positive");
		NAB_ASSERT(extent.height > 0, "mip copy height must be positive");
		return extent;
	}

	static WGPUTextureUsage array_source_usage(const Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");

		// GPU-driven mode copies every scene texture into its texture array.
		return state.mode == SceneMode::GPU_DRIVEN ? WGPUTextureUsage_CopySrc : WGPUTextureUsage_None;
	}

	static Target create_target(wgpudev::Device& device, uint32_t width, uint32_t height, WGPUTextureFormat format, WGPUTextureUsage usage, uint32_t mip_count, uint32_t sample_count) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(width > 0, "target width must be positive");
		NAB_ASSERT(height > 0, "target height must be positive");
		NAB_ASSERT(mip_count > 0, "target mip count must be positive");
		NAB_ASSERT(sample_count > 0, "target sample count must be positive");

		Target target;
		bool committed = false;
		NAB_DEFER(if (!committed) { release_target(target); });

		WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
		descriptor.usage = usage;
		descriptor.dimension = WGPUTextureDimension_2D;
		descriptor.size = { width, height, 1 };
		descriptor.format = format;
		descriptor.mipLevelCount = mip_count;
		descriptor.sampleCount = sample_count;
		target.texture = wgpuDeviceCreateTexture(device.device, &descriptor);
		if (target.texture == nullptr) { throw std::runtime_error("creating a texture failed"); }
		target.view = wgpuTextureCreateView(target.texture, nullptr);
		if (target.view == nullptr) { throw std::runtime_error("creating a texture failed"); }
		committed = true;

		NAB_ASSERT(target.texture != nullptr, "created target texture must be non-null");
		NAB_ASSERT(target.view != nullptr, "created target view must be non-null");
		return target;
	}

	static void release_target(Target& target) {
		NAB_ASSERT(target.view == nullptr || target.texture != nullptr, "target view requires a live texture handle");

		if (target.view != nullptr) { wgpuTextureViewRelease(target.view); }
		if (target.texture != nullptr) {
			wgpuTextureDestroy(target.texture);
			wgpuTextureRelease(target.texture);
		}
		target = { };

		NAB_ASSERT(target.texture == nullptr, "released target texture must be null");
		NAB_ASSERT(target.view == nullptr, "released target view must be null");
	}

	static void submit_encoder(wgpudev::Device& device, WGPUCommandEncoder encoder) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(encoder != nullptr, "command encoder to submit must be non-null");

		NAB_DEFER(wgpuCommandEncoderRelease(encoder));
		const WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		if (commands == nullptr) { throw std::runtime_error("wgpuCommandEncoderFinish failed"); }
		NAB_DEFER(wgpuCommandBufferRelease(commands));
		wgpuQueueSubmit(device.queue, 1, &commands);

		NAB_ASSERT(commands != nullptr, "finished command buffer must be non-null");
	}

	static WGPURenderPipeline create_scene_pipeline(wgpudev::Device& device, const RenderPipelineSpec& spec) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(spec.layout != nullptr, "scene pipeline layout must be non-null");
		NAB_ASSERT(spec.vertex_shader != nullptr, "scene vertex shader must be non-null");
		NAB_ASSERT(spec.fragment_shader != nullptr, "scene fragment shader must be non-null");
		NAB_ASSERT(spec.color_target_count >= 1, "scene pipeline must have at least one color target");
		NAB_ASSERT(spec.color_target_count <= 2, "scene pipeline supports at most two color targets");

		std::array<WGPUVertexAttribute, 4> attributes = {
			WGPU_VERTEX_ATTRIBUTE_INIT,
			WGPU_VERTEX_ATTRIBUTE_INIT,
			WGPU_VERTEX_ATTRIBUTE_INIT,
			WGPU_VERTEX_ATTRIBUTE_INIT,
		};
		constexpr std::array<WGPUVertexFormat, 4> kFormats = {
			WGPUVertexFormat_Float32x3,
			WGPUVertexFormat_Float32x3,
			WGPUVertexFormat_Float32x4,
			WGPUVertexFormat_Float32x2,
		};
		constexpr std::array<uint64_t, 4> kOffsets = {
			offsetof(scene::Vertex, position),
			offsetof(scene::Vertex, normal),
			offsetof(scene::Vertex, tangent),
			offsetof(scene::Vertex, uv),
		};
		for (uint32_t i = 0; i < attributes.size(); ++i) {
			attributes[i].format = kFormats[i];
			attributes[i].offset = kOffsets[i];
			attributes[i].shaderLocation = i;
		}
		WGPUVertexBufferLayout vertex_layout = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
		vertex_layout.stepMode = WGPUVertexStepMode_Vertex;
		vertex_layout.arrayStride = sizeof(scene::Vertex);
		vertex_layout.attributeCount = spec.vertex_layout == VertexLayout::FULL ? 4 : 1;
		vertex_layout.attributes = attributes.data();

		std::array<WGPUColorTargetState, 2> targets = { WGPU_COLOR_TARGET_STATE_INIT, WGPU_COLOR_TARGET_STATE_INIT };
		targets[0].format = spec.color_format;
		targets[1].format = spec.color_format;
		WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
		fragment.module = spec.fragment_shader;
		fragment.targetCount = spec.color_target_count;
		fragment.targets = targets.data();

		WGPUDepthStencilState depth_state = WGPU_DEPTH_STENCIL_STATE_INIT;
		depth_state.format = kDepthFormat;
		depth_state.depthWriteEnabled = spec.depth_mode == DepthMode::WRITE ? WGPUOptionalBool_True : WGPUOptionalBool_False;
		depth_state.depthCompare = spec.depth_mode == DepthMode::SKY ? WGPUCompareFunction_LessEqual : WGPUCompareFunction_Less;

		WGPURenderPipelineDescriptor descriptor = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		descriptor.layout = spec.layout;
		descriptor.vertex.module = spec.vertex_shader;
		descriptor.vertex.bufferCount = spec.vertex_layout == VertexLayout::NONE ? 0 : 1;
		descriptor.vertex.buffers = spec.vertex_layout == VertexLayout::NONE ? nullptr : &vertex_layout;
		descriptor.primitive.topology = WGPUPrimitiveTopology_TriangleList;
		descriptor.primitive.cullMode = WGPUCullMode_None;
		descriptor.depthStencil = spec.depth_mode == DepthMode::NONE ? nullptr : &depth_state;
		descriptor.multisample.count = spec.sample_count;
		descriptor.fragment = &fragment;
		const WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(device.device, &descriptor);
		if (pipeline == nullptr) { throw std::runtime_error("wgpuDeviceCreateRenderPipeline failed"); }

		NAB_ASSERT(pipeline != nullptr, "created scene render pipeline must be non-null");
		return pipeline;
	}

	static WGPURenderPassEncoder begin_scene_pass(WGPUCommandEncoder encoder, const RenderPassSpec& spec) {
		NAB_ASSERT(encoder != nullptr, "command encoder must be non-null");
		NAB_ASSERT(spec.color_view != nullptr, "primary render pass color view must be non-null");

		std::array<WGPURenderPassColorAttachment, 2> attachments = {
			WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT,
			WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT,
		};
		const std::array<WGPUTextureView, 2> views = { spec.color_view, spec.secondary_color_view };
		const std::array<WGPUTextureView, 2> resolves = { spec.resolve_view, spec.secondary_resolve_view };
		for (size_t i = 0; i < attachments.size(); ++i) {
			attachments[i].view = views[i];
			attachments[i].resolveTarget = resolves[i];
			attachments[i].loadOp = WGPULoadOp_Clear;
			attachments[i].storeOp = resolves[i] != nullptr ? WGPUStoreOp_Discard : WGPUStoreOp_Store;
			attachments[i].clearValue = spec.clear_color;
		}

		WGPURenderPassDepthStencilAttachment depth_attachment = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
		depth_attachment.view = spec.depth_view;
		depth_attachment.depthLoadOp = WGPULoadOp_Clear;
		depth_attachment.depthStoreOp = WGPUStoreOp_Discard;
		depth_attachment.depthClearValue = 1.0f;

		WGPURenderPassDescriptor descriptor = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
		descriptor.colorAttachmentCount = spec.secondary_color_view != nullptr ? 2 : 1;
		descriptor.colorAttachments = attachments.data();
		descriptor.depthStencilAttachment = spec.depth_view != nullptr ? &depth_attachment : nullptr;
		const WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &descriptor);
		if (pass == nullptr) { throw std::runtime_error("wgpuCommandEncoderBeginRenderPass failed"); }

		NAB_ASSERT(pass != nullptr, "begun scene render pass must be non-null");
		return pass;
	}

	static void create_scene_buffers_and_samplers(Sponza& state, const scene::Scene& scene, const sponza::FrameConstants& constants) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(!scene.vertices.empty(), "scene vertex buffer must be non-empty");
		NAB_ASSERT(!scene.indices.empty(), "scene index buffer must be non-empty");
		NAB_ASSERT(!scene.materials.empty(), "scene material list must be non-empty");

		state.vertices = create_buffer(*state.device, scene.vertices.size() * sizeof(scene::Vertex), WGPUBufferUsage_Vertex, scene.vertices.data());
		state.indices = create_buffer(*state.device, scene.indices.size() * sizeof(uint32_t), WGPUBufferUsage_Index, scene.indices.data());
		state.constants = create_buffer(*state.device, sizeof(constants), WGPUBufferUsage_Uniform, &constants);

		state.material_stride_bytes = align_up(sizeof(scene::Material), state.device->limits.minUniformBufferOffsetAlignment);
		std::vector<uint8_t> spaced(state.material_stride_bytes * scene.materials.size());
		for (size_t i = 0; i < scene.materials.size(); ++i) { std::memcpy(spaced.data() + (i * state.material_stride_bytes), &scene.materials[i], sizeof(scene::Material)); }
		state.materials = create_buffer(*state.device, spaced.size(), WGPUBufferUsage_Uniform, spaced.data());

		WGPUSamplerDescriptor nearest = WGPU_SAMPLER_DESCRIPTOR_INIT;
		nearest.magFilter = WGPUFilterMode_Nearest;
		nearest.minFilter = WGPUFilterMode_Nearest;
		nearest.mipmapFilter = WGPUMipmapFilterMode_Nearest;
		nearest.addressModeU = WGPUAddressMode_ClampToEdge;
		nearest.addressModeV = WGPUAddressMode_ClampToEdge;
		nearest.addressModeW = WGPUAddressMode_ClampToEdge;
		state.shadow_sampler = wgpuDeviceCreateSampler(state.device->device, &nearest);
		if (state.shadow_sampler == nullptr) { throw std::runtime_error("wgpuDeviceCreateSampler failed"); }

		WGPUSamplerDescriptor linear = WGPU_SAMPLER_DESCRIPTOR_INIT;
		linear.magFilter = WGPUFilterMode_Linear;
		linear.minFilter = WGPUFilterMode_Linear;
		linear.mipmapFilter = WGPUMipmapFilterMode_Linear;
		linear.addressModeU = WGPUAddressMode_Repeat;
		linear.addressModeV = WGPUAddressMode_Repeat;
		linear.addressModeW = WGPUAddressMode_Repeat;
		linear.lodMaxClamp = 32.0f;
		linear.maxAnisotropy = sponza::kMaxAnisotropy;
		state.material_sampler = wgpuDeviceCreateSampler(state.device->device, &linear);
		if (state.material_sampler == nullptr) { throw std::runtime_error("wgpuDeviceCreateSampler failed"); }

		NAB_ASSERT(state.shadow_sampler != nullptr, "created shadow sampler must be non-null");
		NAB_ASSERT(state.material_sampler != nullptr, "created material sampler must be non-null");
	}

	static void create_scene_targets(Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.config.width > 0, "scene render width must be positive");
		NAB_ASSERT(state.config.height > 0, "scene render height must be positive");
		NAB_ASSERT(state.config.shadow_size > 0, "scene shadow map size must be positive");

		const WGPUTextureUsage post_usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
		state.shadow_color = create_target(*state.device, state.config.shadow_size, state.config.shadow_size, kColorFormat, post_usage);
		state.shadow_depth = create_target(*state.device, state.config.shadow_size, state.config.shadow_size, kDepthFormat, WGPUTextureUsage_RenderAttachment);
		state.color = create_texture(*state.device, state.config.width, state.config.height, WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc);
		state.depth = create_target(*state.device, state.config.width, state.config.height, kDepthFormat, WGPUTextureUsage_RenderAttachment, 1, state.config.samples);
		if (state.config.samples > 1) {
			// At 1x MSAA the main pass renders straight into hdr and ambient.
			state.hdr_msaa = create_target(*state.device, state.config.width, state.config.height, kHdrFormat, WGPUTextureUsage_RenderAttachment, 1, state.config.samples);
			state.ambient_msaa = create_target(*state.device, state.config.width, state.config.height, kHdrFormat, WGPUTextureUsage_RenderAttachment, 1, state.config.samples);
		}
		state.hdr = create_target(*state.device, state.config.width, state.config.height, kHdrFormat, post_usage);
		state.ambient = create_target(*state.device, state.config.width, state.config.height, kHdrFormat, post_usage);
		state.ao = create_target(*state.device, state.config.width, state.config.height, kColorFormat, post_usage);
		create_bloom_targets(state);

		NAB_ASSERT(state.hdr.texture != nullptr, "created HDR target must be non-null");
		NAB_ASSERT(state.bloom_up[kBloomLevels - 1].texture == nullptr, "lowest bloom_up slot must remain unused");
	}

	static void create_bloom_targets(Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.config.width > 0, "scene render width must be positive");
		NAB_ASSERT(state.config.height > 0, "scene render height must be positive");

		const WGPUTextureUsage post_usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
		for (uint32_t i = 0; i < kBloomLevels; ++i) {
			state.bloom_sizes[i] = {
				std::max(state.config.width >> (i + 1), 1u),
				std::max(state.config.height >> (i + 1), 1u),
			};
			state.bloom_down[i] = create_target(*state.device, state.bloom_sizes[i].width, state.bloom_sizes[i].height, kHdrFormat, post_usage);
			if (i + 1 < kBloomLevels) { state.bloom_up[i] = create_target(*state.device, state.bloom_sizes[i].width, state.bloom_sizes[i].height, kHdrFormat, post_usage); }
		}

		NAB_ASSERT(state.bloom_down[0].texture != nullptr, "top bloom_down target must be allocated");
		NAB_ASSERT(state.bloom_up[kBloomLevels - 1].texture == nullptr, "lowest bloom_up slot must stay empty");
	}

	static void create_mipgen_resources(Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");

		std::array<WGPUBindGroupLayoutEntry, 2> entries = {
			make_layout_entry(0, WGPUShaderStage_Fragment),
			make_layout_entry(1, WGPUShaderStage_Fragment),
		};
		entries[0].texture.sampleType = WGPUTextureSampleType_Float;
		entries[0].texture.viewDimension = WGPUTextureViewDimension_2D;
		entries[1].sampler.type = WGPUSamplerBindingType_Filtering;
		WGPUBindGroupLayoutDescriptor layout_descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		layout_descriptor.entryCount = entries.size();
		layout_descriptor.entries = entries.data();
		state.mipgen_layout = wgpuDeviceCreateBindGroupLayout(state.device->device, &layout_descriptor);
		if (state.mipgen_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroupLayout failed"); }

		WGPUPipelineLayoutDescriptor pipeline_layout_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		pipeline_layout_descriptor.bindGroupLayoutCount = 1;
		pipeline_layout_descriptor.bindGroupLayouts = &state.mipgen_layout;
		const WGPUPipelineLayout pipeline_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &pipeline_layout_descriptor);
		if (pipeline_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreatePipelineLayout failed"); }
		NAB_DEFER(wgpuPipelineLayoutRelease(pipeline_layout));

		const WGPUShaderModule vertex_shader = create_shader(*state.device, wgsl_text(mipgen_vs));
		NAB_DEFER(wgpuShaderModuleRelease(vertex_shader));
		const WGPUShaderModule fragment_shader = create_shader(*state.device, wgsl_text(mipgen_fs));
		NAB_DEFER(wgpuShaderModuleRelease(fragment_shader));

		state.mipgen_pipeline = create_scene_pipeline(*state.device,
			{
				.layout = pipeline_layout,
				.vertex_shader = vertex_shader,
				.fragment_shader = fragment_shader,
				.color_format = kColorFormat,
				.vertex_layout = VertexLayout::NONE,
				.depth_mode = DepthMode::NONE,
			});

		WGPUSamplerDescriptor sampler_descriptor = WGPU_SAMPLER_DESCRIPTOR_INIT;
		sampler_descriptor.magFilter = WGPUFilterMode_Linear;
		sampler_descriptor.minFilter = WGPUFilterMode_Linear;
		sampler_descriptor.addressModeU = WGPUAddressMode_ClampToEdge;
		sampler_descriptor.addressModeV = WGPUAddressMode_ClampToEdge;
		sampler_descriptor.addressModeW = WGPUAddressMode_ClampToEdge;
		state.mipgen_sampler = wgpuDeviceCreateSampler(state.device->device, &sampler_descriptor);
		if (state.mipgen_sampler == nullptr) { throw std::runtime_error("wgpuDeviceCreateSampler failed"); }

		NAB_ASSERT(state.mipgen_pipeline != nullptr, "created mipgen pipeline must be non-null");
		NAB_ASSERT(state.mipgen_sampler != nullptr, "created mipgen sampler must be non-null");
	}

	static Target upload_compressed_texture(const Sponza& state, const scene::Texture& source_texture) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(source_texture.compressed(), "compressed upload requires a KTX2 texture");
		NAB_ASSERT(!source_texture.levels.empty(), "compressed texture must contain at least one mip level");

		const FormatMapping mapping = map_wgpu_format(source_texture.vk_format);
		if (mapping.required_feature.has_value() && wgpuDeviceHasFeature(state.device->device, *mapping.required_feature) == WGPU_FALSE) { throw Unsupported(std::format("device can't sample VkFormat {} textures", source_texture.vk_format)); }
		const ktx2::FormatInfo info = ktx2::format_info(source_texture.vk_format);
		const auto mip_count = static_cast<uint32_t>(source_texture.levels.size());
		const WGPUTextureUsage usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst | array_source_usage(state);
		Target target = create_target(*state.device, source_texture.width, source_texture.height, mapping.format, usage, mip_count);
		for (uint32_t mip = 0; mip < mip_count; ++mip) {
			const uint32_t blocks_x = (std::max(source_texture.width >> mip, 1u) + info.block_width - 1) / info.block_width;
			const uint32_t blocks_y = (std::max(source_texture.height >> mip, 1u) + info.block_height - 1) / info.block_height;
			WGPUTexelCopyTextureInfo destination = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
			destination.texture = target.texture;
			destination.mipLevel = mip;
			WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
			layout.bytesPerRow = blocks_x * info.block_bytes;
			layout.rowsPerImage = blocks_y;
			const WGPUExtent3D extent { blocks_x * info.block_width, blocks_y * info.block_height, 1 };
			wgpuQueueWriteTexture(state.device->queue, &destination, source_texture.levels[mip].data(), source_texture.levels[mip].size(), &layout, &extent);
		}

		NAB_ASSERT(target.texture != nullptr, "uploaded compressed texture handle must be non-null");
		return target;
	}

	static void generate_mip_chain(const Sponza& state, WGPUTexture texture, uint32_t mip_count) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(texture != nullptr, "mipgen texture handle must be non-null");
		NAB_ASSERT(mip_count > 0, "mipgen level count must be positive");

		std::vector<WGPUTextureView> mip_views;
		std::vector<WGPUBindGroup> mip_groups;
		NAB_DEFER({
			for (const WGPUBindGroup group : mip_groups) { wgpuBindGroupRelease(group); }
			for (const WGPUTextureView view : mip_views) { wgpuTextureViewRelease(view); }
		});
		mip_views.reserve(mip_count);
		for (uint32_t mip = 0; mip < mip_count; ++mip) {
			WGPUTextureViewDescriptor view_descriptor = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
			view_descriptor.baseMipLevel = mip;
			view_descriptor.mipLevelCount = 1;
			const WGPUTextureView view = wgpuTextureCreateView(texture, &view_descriptor);
			if (view == nullptr) { throw std::runtime_error("wgpuTextureCreateView failed"); }
			mip_views.push_back(view);
		}

		const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(state.device->device, nullptr);
		if (encoder == nullptr) { throw std::runtime_error("wgpuDeviceCreateCommandEncoder failed"); }
		for (uint32_t mip = 1; mip < mip_count; ++mip) {
			std::array<WGPUBindGroupEntry, 2> entries = { make_group_entry(0), make_group_entry(1) };
			entries[0].textureView = mip_views[mip - 1];
			entries[1].sampler = state.mipgen_sampler;
			WGPUBindGroupDescriptor descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			descriptor.layout = state.mipgen_layout;
			descriptor.entryCount = entries.size();
			descriptor.entries = entries.data();
			const WGPUBindGroup group = wgpuDeviceCreateBindGroup(state.device->device, &descriptor);
			if (group == nullptr) {
				wgpuCommandEncoderRelease(encoder);
				throw std::runtime_error("wgpuDeviceCreateBindGroup failed");
			}
			mip_groups.push_back(group);
			const WGPURenderPassEncoder pass = begin_pass(encoder, mip_views[mip]);
			wgpuRenderPassEncoderSetPipeline(pass, state.mipgen_pipeline);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
			wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
			wgpuRenderPassEncoderEnd(pass);
			wgpuRenderPassEncoderRelease(pass);
		}
		submit_encoder(*state.device, encoder);

		NAB_ASSERT(mip_views.size() == mip_count, "mipgen must create one view per mip level");
	}

	static Target upload_scene_texture(const Sponza& state, const scene::Texture& source_texture) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(source_texture.width > 0, "scene texture width must be positive");
		NAB_ASSERT(source_texture.height > 0, "scene texture height must be positive");

		if (source_texture.compressed()) { return upload_compressed_texture(state, source_texture); }
		const uint32_t mip_count = scene::mip_count(source_texture.width, source_texture.height);
		const WGPUTextureUsage usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst | WGPUTextureUsage_RenderAttachment | array_source_usage(state);
		Target target = create_target(*state.device, source_texture.width, source_texture.height, kColorFormat, usage, mip_count);
		bool committed = false;
		NAB_DEFER(if (!committed) { release_target(target); });

		WGPUTexelCopyTextureInfo destination = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		destination.texture = target.texture;
		WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
		layout.bytesPerRow = source_texture.width * 4;
		layout.rowsPerImage = source_texture.height;
		const WGPUExtent3D extent { source_texture.width, source_texture.height, 1 };
		wgpuQueueWriteTexture(state.device->queue, &destination, source_texture.rgba.data(), source_texture.rgba.size(), &layout, &extent);
		generate_mip_chain(state, target.texture, mip_count);
		committed = true;

		NAB_ASSERT(target.texture != nullptr, "uploaded RGBA8 texture handle must be non-null");
		return target;
	}

	static void create_scene_bind_group_layouts(Sponza& state, uint64_t constants_size_bytes) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(constants_size_bytes > 0, "frame constants size must be positive");

		const WGPUShaderStage both_stages = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
		std::array<WGPUBindGroupLayoutEntry, 5> frame_entries = {
			make_layout_entry(0, both_stages),
			make_layout_entry(1, WGPUShaderStage_Fragment),
			make_layout_entry(2, WGPUShaderStage_Fragment),
			make_layout_entry(3, WGPUShaderStage_Fragment),
			make_layout_entry(4, WGPUShaderStage_Fragment),
		};
		frame_entries[0].buffer.type = WGPUBufferBindingType_Uniform;
		frame_entries[0].buffer.minBindingSize = constants_size_bytes;
		frame_entries[1].texture.sampleType = WGPUTextureSampleType_Float;
		frame_entries[1].texture.viewDimension = WGPUTextureViewDimension_2D;
		frame_entries[2].sampler.type = WGPUSamplerBindingType_Filtering;
		frame_entries[3].sampler.type = WGPUSamplerBindingType_Filtering;
		frame_entries[4].texture.sampleType = WGPUTextureSampleType_Float;
		frame_entries[4].texture.viewDimension = WGPUTextureViewDimension_2D;

		std::array<WGPUBindGroupLayoutEntry, 5> material_entries = {
			make_layout_entry(0, WGPUShaderStage_Fragment),
			make_layout_entry(1, WGPUShaderStage_Fragment),
			make_layout_entry(2, WGPUShaderStage_Fragment),
			make_layout_entry(3, WGPUShaderStage_Fragment),
			make_layout_entry(4, WGPUShaderStage_Fragment),
		};
		material_entries[0].buffer.type = WGPUBufferBindingType_Uniform;
		material_entries[0].buffer.minBindingSize = sizeof(scene::Material);
		for (size_t i = 1; i < material_entries.size(); ++i) {
			material_entries[i].texture.sampleType = WGPUTextureSampleType_Float;
			material_entries[i].texture.viewDimension = WGPUTextureViewDimension_2D;
		}

		WGPUBindGroupLayoutDescriptor layout_descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		layout_descriptor.entryCount = frame_entries.size();
		layout_descriptor.entries = frame_entries.data();
		state.group_layouts[0] = wgpuDeviceCreateBindGroupLayout(state.device->device, &layout_descriptor);
		layout_descriptor.entryCount = material_entries.size();
		layout_descriptor.entries = material_entries.data();
		state.group_layouts[1] = wgpuDeviceCreateBindGroupLayout(state.device->device, &layout_descriptor);
		// Shadow rendering writes the shadow map, so its group 0 binds only the constants.
		layout_descriptor.entryCount = 1;
		layout_descriptor.entries = frame_entries.data();
		state.shadow_group_layout = wgpuDeviceCreateBindGroupLayout(state.device->device, &layout_descriptor);
		if (state.group_layouts[0] == nullptr || state.group_layouts[1] == nullptr || state.shadow_group_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroupLayout failed"); }

		WGPUPipelineLayoutDescriptor pipeline_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		pipeline_descriptor.bindGroupLayoutCount = state.group_layouts.size();
		pipeline_descriptor.bindGroupLayouts = state.group_layouts.data();
		state.pipeline_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &pipeline_descriptor);
		pipeline_descriptor.bindGroupLayoutCount = 1;
		pipeline_descriptor.bindGroupLayouts = &state.shadow_group_layout;
		state.shadow_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &pipeline_descriptor);
		if (state.pipeline_layout == nullptr || state.shadow_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreatePipelineLayout failed"); }

		NAB_ASSERT(state.pipeline_layout != nullptr, "created main pipeline layout must be non-null");
		NAB_ASSERT(state.shadow_layout != nullptr, "created shadow pipeline layout must be non-null");
	}

	static void create_frame_and_material_groups(Sponza& state, const scene::Scene& scene, uint64_t constants_size_bytes) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.group_layouts[0] != nullptr, "frame bind group layout must exist before creating groups");
		NAB_ASSERT(state.group_layouts[1] != nullptr, "material bind group layout must exist before creating groups");

		std::array<WGPUBindGroupEntry, 5> frame_group_entries = {
			make_group_entry(0),
			make_group_entry(1),
			make_group_entry(2),
			make_group_entry(3),
			make_group_entry(4),
		};
		frame_group_entries[0].buffer = state.constants;
		frame_group_entries[0].size = constants_size_bytes;
		frame_group_entries[1].textureView = state.shadow_color.view;
		frame_group_entries[2].sampler = state.shadow_sampler;
		frame_group_entries[3].sampler = state.material_sampler;
		frame_group_entries[4].textureView = state.sky.view;
		WGPUBindGroupDescriptor group_descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		group_descriptor.layout = state.group_layouts[0];
		group_descriptor.entryCount = frame_group_entries.size();
		group_descriptor.entries = frame_group_entries.data();
		state.frame_group = wgpuDeviceCreateBindGroup(state.device->device, &group_descriptor);
		group_descriptor.layout = state.shadow_group_layout;
		group_descriptor.entryCount = 1;
		state.shadow_group = wgpuDeviceCreateBindGroup(state.device->device, &group_descriptor);
		if (state.frame_group == nullptr || state.shadow_group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }

		state.material_bind_groups.reserve(scene.materials.size());
		for (size_t material_index = 0; material_index < scene.materials.size(); ++material_index) {
			const scene::Material& material = scene.materials[material_index];
			std::array<WGPUBindGroupEntry, 5> entries = {
				make_group_entry(0),
				make_group_entry(1),
				make_group_entry(2),
				make_group_entry(3),
				make_group_entry(4),
			};
			entries[0].buffer = state.materials;
			entries[0].offset = material_index * state.material_stride_bytes;
			entries[0].size = sizeof(scene::Material);
			entries[1].textureView = state.textures[material.base_color_texture].view;
			entries[2].textureView = state.textures[material.normal_texture].view;
			entries[3].textureView = state.textures[material.metal_rough_texture].view;
			entries[4].textureView = state.textures[material.emissive_texture].view;
			group_descriptor.layout = state.group_layouts[1];
			group_descriptor.entryCount = entries.size();
			group_descriptor.entries = entries.data();
			const WGPUBindGroup group = wgpuDeviceCreateBindGroup(state.device->device, &group_descriptor);
			if (group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }
			state.material_bind_groups.push_back(group);
		}

		NAB_ASSERT(state.material_bind_groups.size() == scene.materials.size(), "material bind group count must match scene");
	}

	static void create_main_pipelines(Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.pipeline_layout != nullptr, "main pipeline layout must exist");
		NAB_ASSERT(state.shadow_layout != nullptr, "shadow pipeline layout must exist");

		const WGPUShaderModule main_vs = create_shader(*state.device, wgsl_text(sponza_vs));
		NAB_DEFER(wgpuShaderModuleRelease(main_vs));
		const WGPUShaderModule shadow_vs = create_shader(*state.device, wgsl_text(sponza_vs_shadow));
		NAB_DEFER(wgpuShaderModuleRelease(shadow_vs));
		const WGPUShaderModule shadow_fs = create_shader(*state.device, wgsl_text(sponza_fs_shadow));
		NAB_DEFER(wgpuShaderModuleRelease(shadow_fs));
		const WGPUShaderModule opaque_fs = create_shader(*state.device, wgsl_text(sponza_fs_opaque));
		NAB_DEFER(wgpuShaderModuleRelease(opaque_fs));
		const WGPUShaderModule masked_fs = create_shader(*state.device, wgsl_text(sponza_fs_masked));
		NAB_DEFER(wgpuShaderModuleRelease(masked_fs));

		state.shadow_pipeline = create_scene_pipeline(*state.device,
			{
				.layout = state.shadow_layout,
				.vertex_shader = shadow_vs,
				.fragment_shader = shadow_fs,
				.color_format = kColorFormat,
				.vertex_layout = VertexLayout::POSITION,
				.depth_mode = DepthMode::WRITE,
			});
		state.opaque_pipeline = create_scene_pipeline(*state.device,
			{
				.layout = state.pipeline_layout,
				.vertex_shader = main_vs,
				.fragment_shader = opaque_fs,
				.color_format = kHdrFormat,
				.sample_count = state.config.samples,
				.color_target_count = 2,
				.vertex_layout = VertexLayout::FULL,
				.depth_mode = DepthMode::WRITE,
			});
		state.masked_pipeline = create_scene_pipeline(*state.device,
			{
				.layout = state.pipeline_layout,
				.vertex_shader = main_vs,
				.fragment_shader = masked_fs,
				.color_format = kHdrFormat,
				.sample_count = state.config.samples,
				.color_target_count = 2,
				.vertex_layout = VertexLayout::FULL,
				.depth_mode = DepthMode::WRITE,
			});

		NAB_ASSERT(state.shadow_pipeline != nullptr, "created shadow pipeline must be non-null");
		NAB_ASSERT(state.opaque_pipeline != nullptr, "created opaque pipeline must be non-null");
		NAB_ASSERT(state.masked_pipeline != nullptr, "created masked pipeline must be non-null");
	}

	static void create_post_layouts(Sponza& state, uint64_t constants_size_bytes) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.group_layouts[0] != nullptr, "frame bind group layout must exist before sky layout");

		WGPUPipelineLayoutDescriptor pipeline_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		pipeline_descriptor.bindGroupLayoutCount = 1;
		pipeline_descriptor.bindGroupLayouts = &state.group_layouts[0];
		state.sky_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &pipeline_descriptor);

		std::array<WGPUBindGroupLayoutEntry, 7> entries { };
		for (uint32_t binding = 0; binding < entries.size(); ++binding) { entries[binding] = make_layout_entry(binding, WGPUShaderStage_Fragment); }
		entries[0].buffer.type = WGPUBufferBindingType_Uniform;
		entries[0].buffer.minBindingSize = constants_size_bytes;
		for (uint32_t binding = 1; binding < 5; ++binding) {
			entries[binding].texture.sampleType = WGPUTextureSampleType_Float;
			entries[binding].texture.viewDimension = WGPUTextureViewDimension_2D;
		}
		entries[5].sampler.type = WGPUSamplerBindingType_Filtering;
		entries[6].buffer.type = WGPUBufferBindingType_Uniform;
		entries[6].buffer.minBindingSize = 4 * sizeof(float);

		WGPUBindGroupLayoutDescriptor group_descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		group_descriptor.entryCount = entries.size();
		group_descriptor.entries = entries.data();
		state.post_group_layout = wgpuDeviceCreateBindGroupLayout(state.device->device, &group_descriptor);
		pipeline_descriptor.bindGroupLayouts = &state.post_group_layout;
		state.post_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &pipeline_descriptor);
		if (state.sky_layout == nullptr || state.post_group_layout == nullptr || state.post_layout == nullptr) { throw std::runtime_error("creating post-process layouts failed"); }

		WGPUSamplerDescriptor clamped = WGPU_SAMPLER_DESCRIPTOR_INIT;
		clamped.magFilter = WGPUFilterMode_Linear;
		clamped.minFilter = WGPUFilterMode_Linear;
		clamped.addressModeU = WGPUAddressMode_ClampToEdge;
		clamped.addressModeV = WGPUAddressMode_ClampToEdge;
		clamped.addressModeW = WGPUAddressMode_ClampToEdge;
		state.post_sampler = wgpuDeviceCreateSampler(state.device->device, &clamped);
		if (state.post_sampler == nullptr) { throw std::runtime_error("wgpuDeviceCreateSampler failed"); }

		NAB_ASSERT(state.post_layout != nullptr, "created post-process pipeline layout must be non-null");
		NAB_ASSERT(state.post_sampler != nullptr, "created post-process sampler must be non-null");
	}

	static void create_post_pipelines(Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.sky_layout != nullptr, "sky pipeline layout must exist");
		NAB_ASSERT(state.post_layout != nullptr, "post-process pipeline layout must exist");

		const WGPUShaderModule sky_vs = create_shader(*state.device, wgsl_text(sponza_vs_fullscreen));
		NAB_DEFER(wgpuShaderModuleRelease(sky_vs));
		const WGPUShaderModule sky_fs = create_shader(*state.device, wgsl_text(sponza_fs_sky));
		NAB_DEFER(wgpuShaderModuleRelease(sky_fs));
		const WGPUShaderModule post_vertex = create_shader(*state.device, wgsl_text(post_vs));
		NAB_DEFER(wgpuShaderModuleRelease(post_vertex));
		const WGPUShaderModule composite_fs = create_shader(*state.device, wgsl_text(post_fs_composite));
		NAB_DEFER(wgpuShaderModuleRelease(composite_fs));
		const WGPUShaderModule gtao_fs = create_shader(*state.device, wgsl_text(post_fs_gtao));
		NAB_DEFER(wgpuShaderModuleRelease(gtao_fs));
		const WGPUShaderModule down_fs = create_shader(*state.device, wgsl_text(post_fs_bloom_down));
		NAB_DEFER(wgpuShaderModuleRelease(down_fs));
		const WGPUShaderModule up_fs = create_shader(*state.device, wgsl_text(post_fs_bloom_up));
		NAB_DEFER(wgpuShaderModuleRelease(up_fs));

		const auto make_post = [&](WGPUShaderModule fragment_shader, WGPUTextureFormat format) {
			return create_scene_pipeline(*state.device,
				{
					.layout = state.post_layout,
					.vertex_shader = post_vertex,
					.fragment_shader = fragment_shader,
					.color_format = format,
					.vertex_layout = VertexLayout::NONE,
					.depth_mode = DepthMode::NONE,
				});
		};
		state.sky_pipeline = create_scene_pipeline(*state.device,
			{
				.layout = state.sky_layout,
				.vertex_shader = sky_vs,
				.fragment_shader = sky_fs,
				.color_format = kHdrFormat,
				.sample_count = state.config.samples,
				.color_target_count = 2,
				.vertex_layout = VertexLayout::NONE,
				.depth_mode = DepthMode::SKY,
			});
		state.gtao_pipeline = make_post(gtao_fs, kColorFormat);
		state.down_pipeline = make_post(down_fs, kHdrFormat);
		state.up_pipeline = make_post(up_fs, kHdrFormat);
		state.composite_pipeline = make_post(composite_fs, kColorFormat);

		NAB_ASSERT(state.sky_pipeline != nullptr, "created sky pipeline must be non-null");
		NAB_ASSERT(state.composite_pipeline != nullptr, "created composite pipeline must be non-null");
	}

	static std::vector<PlannedPostPass> plan_post_passes(const Sponza& state) {
		NAB_ASSERT(state.gtao_pipeline != nullptr, "GTAO pipeline must exist before planning post passes");
		NAB_ASSERT(state.composite_pipeline != nullptr, "composite pipeline must exist before planning post passes");

		std::vector<PlannedPostPass> planned;
		const auto add_pass = [&](WGPURenderPipeline pipeline, std::array<WGPUTextureView, 4> inputs, WGPUTextureView target_view, uint32_t width, uint32_t height, float texel_x, float texel_y) {
			planned.push_back({
				pipeline,
				inputs,
				target_view,
				{ texel_x, texel_y, static_cast<float>(width), static_cast<float>(height) },
			});
		};

		add_pass(state.gtao_pipeline, { state.ambient.view }, state.ao.view, state.config.width, state.config.height, 0.0f, 0.0f);
		for (uint32_t i = 0; i < kBloomLevels; ++i) {
			const uint32_t source_width = i > 0 ? state.bloom_sizes[i - 1].width : state.config.width;
			const uint32_t source_height = i > 0 ? state.bloom_sizes[i - 1].height : state.config.height;
			const WGPUTextureView source_view = i > 0 ? state.bloom_down[i - 1].view : state.hdr.view;
			add_pass(state.down_pipeline, { source_view }, state.bloom_down[i].view, state.bloom_sizes[i].width, state.bloom_sizes[i].height, 1.0f / static_cast<float>(source_width), 1.0f / static_cast<float>(source_height));
		}
		for (uint32_t i = kBloomLevels - 1; i-- > 0;) {
			const Target& lower_target = (i + 2 < kBloomLevels) ? state.bloom_up[i + 1] : state.bloom_down[i + 1];
			add_pass(state.up_pipeline, { state.bloom_down[i].view, lower_target.view }, state.bloom_up[i].view, state.bloom_sizes[i].width, state.bloom_sizes[i].height, 1.0f / static_cast<float>(state.bloom_sizes[i + 1].width), 1.0f / static_cast<float>(state.bloom_sizes[i + 1].height));
		}
		add_pass(state.composite_pipeline, { state.hdr.view, state.ambient.view, state.ao.view, state.bloom_up[0].view }, state.color.view, state.config.width, state.config.height, 0.0f, 0.0f);

		NAB_ASSERT(planned.size() == (2 * kBloomLevels) + 1, "post pass plan must contain GTAO, bloom, and composite");
		return planned;
	}

	static void create_post_bind_groups(Sponza& state, const std::vector<PlannedPostPass>& planned_passes, uint64_t constants_size_bytes) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(!planned_passes.empty(), "post pass plan must be non-empty");
		NAB_ASSERT(state.post_group_layout != nullptr, "post bind group layout must exist");

		const uint64_t stride = align_up(4 * sizeof(float), state.device->limits.minUniformBufferOffsetAlignment);
		std::vector<uint8_t> params(stride * planned_passes.size());
		for (size_t i = 0; i < planned_passes.size(); ++i) { std::memcpy(params.data() + (i * stride), planned_passes[i].parameters.data(), 4 * sizeof(float)); }
		state.post_params = create_buffer(*state.device, params.size(), WGPUBufferUsage_Uniform, params.data());

		state.post_passes.reserve(planned_passes.size());
		for (size_t i = 0; i < planned_passes.size(); ++i) {
			std::array<WGPUBindGroupEntry, 7> entries { };
			for (uint32_t binding = 0; binding < entries.size(); ++binding) { entries[binding] = make_group_entry(binding); }
			entries[0].buffer = state.constants;
			entries[0].size = constants_size_bytes;
			for (size_t k = 0; k < 4; ++k) {
				// Bind the sky view for unused slots since no post pass writes to it.
				entries[1 + k].textureView = planned_passes[i].inputs[k] != nullptr ? planned_passes[i].inputs[k] : state.sky.view;
			}
			entries[5].sampler = state.post_sampler;
			entries[6].buffer = state.post_params;
			entries[6].offset = i * stride;
			entries[6].size = 4 * sizeof(float);
			WGPUBindGroupDescriptor descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			descriptor.layout = state.post_group_layout;
			descriptor.entryCount = entries.size();
			descriptor.entries = entries.data();
			const WGPUBindGroup bind_group = wgpuDeviceCreateBindGroup(state.device->device, &descriptor);
			if (bind_group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }
			state.post_passes.push_back({ planned_passes[i].pipeline, bind_group, planned_passes[i].target_view });
		}

		NAB_ASSERT(state.post_passes.size() == planned_passes.size(), "created post passes must match plan");
	}

	static void copy_texture_array_bucket(Sponza& state, WGPUCommandEncoder encoder, const TextureShape& shape, const std::vector<uint32_t>& members, std::vector<uint32_t>& slots) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(encoder != nullptr, "texture array copy encoder must be non-null");
		NAB_ASSERT(!members.empty(), "texture array bucket must contain at least one layer");

		const auto bucket = static_cast<uint32_t>(state.buckets.size());
		WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
		descriptor.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
		descriptor.dimension = WGPUTextureDimension_2D;
		descriptor.size = { shape.width, shape.height, static_cast<uint32_t>(members.size()) };
		descriptor.format = shape.format;
		descriptor.mipLevelCount = shape.mip_count;
		Target array_target;
		array_target.texture = wgpuDeviceCreateTexture(state.device->device, &descriptor);
		WGPUTextureViewDescriptor view_descriptor = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
		view_descriptor.dimension = WGPUTextureViewDimension_2DArray;
		array_target.view = array_target.texture != nullptr ? wgpuTextureCreateView(array_target.texture, &view_descriptor) : nullptr;
		if (array_target.texture == nullptr || array_target.view == nullptr) {
			release_target(array_target);
			throw std::runtime_error("creating a texture array failed");
		}
		state.buckets.push_back(array_target);
		for (uint32_t layer = 0; layer < members.size(); ++layer) {
			slots[members[layer]] = (bucket << 16) | layer;
			for (uint32_t mip = 0; mip < shape.mip_count; ++mip) {
				WGPUTexelCopyTextureInfo source = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
				source.texture = state.textures[members[layer]].texture;
				source.mipLevel = mip;
				WGPUTexelCopyTextureInfo destination = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
				destination.texture = array_target.texture;
				destination.mipLevel = mip;
				destination.origin = { 0, 0, layer };
				const WGPUExtent3D extent = mip_copy_extent(source.texture, mip);
				wgpuCommandEncoderCopyTextureToTexture(encoder, &source, &destination, &extent);
			}
		}

		NAB_ASSERT(state.buckets.size() == bucket + 1, "bucket list must grow by one array");
	}

	static void pad_unused_texture_buckets(Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.buckets.size() <= kBuckets, "bucket count cannot exceed shader limit");

		// Pad remaining unused shader texture array slots with 1x1 dummy arrays.
		while (state.buckets.size() < kBuckets) {
			Target filler = create_target(*state.device, 1, 1, kColorFormat, WGPUTextureUsage_TextureBinding);
			wgpuTextureViewRelease(filler.view);
			filler.view = nullptr;
			WGPUTextureViewDescriptor view_descriptor = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
			view_descriptor.dimension = WGPUTextureViewDimension_2DArray;
			filler.view = wgpuTextureCreateView(filler.texture, &view_descriptor);
			if (filler.view == nullptr) {
				release_target(filler);
				throw std::runtime_error("creating a filler texture array view failed");
			}
			state.buckets.push_back(filler);
		}

		NAB_ASSERT(state.buckets.size() == kBuckets, "padded bucket count must match shader bindings");
	}

	static std::vector<uint32_t> create_gpu_driven_texture_arrays(Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(!state.textures.empty(), "GPU-driven scene must have uploaded textures");

		// Group textures by dimensions, mip count, and format so each shape becomes one 2D array.
		std::map<TextureShape, std::vector<uint32_t>> shapes;
		for (uint32_t i = 0; i < state.textures.size(); ++i) {
			const WGPUTexture texture = state.textures[i].texture;
			const TextureShape shape {
				wgpuTextureGetWidth(texture),
				wgpuTextureGetHeight(texture),
				wgpuTextureGetMipLevelCount(texture),
				wgpuTextureGetFormat(texture),
			};
			shapes[shape].push_back(i);
		}
		if (shapes.size() > kBuckets) { throw Unsupported(std::format("the scene's textures need {} texture arrays; the shaders name {}", shapes.size(), kBuckets)); }

		std::vector<uint32_t> slots(state.textures.size());
		const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(state.device->device, nullptr);
		if (encoder == nullptr) { throw std::runtime_error("wgpuDeviceCreateCommandEncoder failed"); }
		bool submitted = false;
		NAB_DEFER(if (!submitted) { wgpuCommandEncoderRelease(encoder); });
		for (const auto& [shape, members] : shapes) { copy_texture_array_bucket(state, encoder, shape, members, slots); }
		submitted = true;
		submit_encoder(*state.device, encoder);
		pad_unused_texture_buckets(state);

		NAB_ASSERT(state.buckets.size() == kBuckets, "texture array bucket count must match shader bindings");
		return slots;
	}

	static void create_gpu_driven_buffers(Sponza& state, const scene::Scene& scene, const std::vector<uint32_t>& texture_slots) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(texture_slots.size() == state.textures.size(), "texture slot table must cover every texture");

		const std::vector<bistro::CullDraw> cull_draws = bistro::cull_draws(scene);
		const auto draw_count = static_cast<uint32_t>(cull_draws.size());
		std::vector<uint32_t> draw_materials;
		draw_materials.reserve(cull_draws.size());
		for (const bistro::CullDraw& draw : cull_draws) { draw_materials.push_back(draw.material); }
		const bistro::CullParams cull_params { draw_count, { } };
		state.gd_materials = create_buffer(*state.device, scene.materials.size() * sizeof(scene::Material), WGPUBufferUsage_Storage, scene.materials.data());
		state.draw_materials = create_buffer(*state.device, draw_materials.size() * sizeof(uint32_t), WGPUBufferUsage_Storage, draw_materials.data());
		state.texture_slots = create_buffer(*state.device, texture_slots.size() * sizeof(uint32_t), WGPUBufferUsage_Storage, texture_slots.data());
		state.cull_params = create_buffer(*state.device, sizeof(cull_params), WGPUBufferUsage_Uniform, &cull_params);
		state.cull_draws = create_buffer(*state.device, cull_draws.size() * sizeof(bistro::CullDraw), WGPUBufferUsage_Storage, cull_draws.data());

		const WGPUBufferUsage args_usage = WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect;
		state.shadow_args = create_buffer(*state.device, draw_count * sizeof(bistro::DrawArgs), args_usage);
		state.opaque_args = create_buffer(*state.device, std::max(state.opaque_draws, 1u) * sizeof(bistro::DrawArgs), args_usage);
		state.masked_args = create_buffer(*state.device, std::max(draw_count - state.opaque_draws, 1u) * sizeof(bistro::DrawArgs), args_usage);
		state.cull_groups = (draw_count + bistro::kCullGroupSize - 1) / bistro::kCullGroupSize;

		NAB_ASSERT(state.cull_groups > 0, "GPU culling dispatch group count must be positive");
		NAB_ASSERT(state.shadow_args != nullptr, "created shadow indirect args buffer must be non-null");
	}

	static void create_gpu_driven_draw_layout(Sponza& state, uint64_t constants_size_bytes) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(constants_size_bytes > 0, "frame constants size must be positive");

		const WGPUShaderStage both_stages = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
		constexpr uint32_t kTotalBindings = 8 + kBuckets;
		std::array<WGPUBindGroupLayoutEntry, kTotalBindings> layout_entries { };
		for (uint32_t binding = 0; binding < kTotalBindings; ++binding) { layout_entries[binding] = make_layout_entry(binding, binding == 0 ? both_stages : WGPUShaderStage_Fragment); }
		layout_entries[0].buffer.type = WGPUBufferBindingType_Uniform;
		layout_entries[0].buffer.minBindingSize = constants_size_bytes;
		layout_entries[1].texture.sampleType = WGPUTextureSampleType_Float;
		layout_entries[1].texture.viewDimension = WGPUTextureViewDimension_2D;
		layout_entries[2].sampler.type = WGPUSamplerBindingType_Filtering;
		layout_entries[3].sampler.type = WGPUSamplerBindingType_Filtering;
		for (uint32_t binding = 4; binding < 7; ++binding) { layout_entries[binding].buffer.type = WGPUBufferBindingType_ReadOnlyStorage; }
		for (uint32_t binding = 7; binding < 7 + kBuckets; ++binding) {
			layout_entries[binding].texture.sampleType = WGPUTextureSampleType_Float;
			layout_entries[binding].texture.viewDimension = WGPUTextureViewDimension_2DArray;
		}
		layout_entries[7 + kBuckets].texture.sampleType = WGPUTextureSampleType_Float;
		layout_entries[7 + kBuckets].texture.viewDimension = WGPUTextureViewDimension_2D;

		WGPUBindGroupLayoutDescriptor layout_descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		layout_descriptor.entryCount = layout_entries.size();
		layout_descriptor.entries = layout_entries.data();
		state.gd_group_layout = wgpuDeviceCreateBindGroupLayout(state.device->device, &layout_descriptor);
		if (state.gd_group_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroupLayout failed"); }

		WGPUPipelineLayoutDescriptor pipeline_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		pipeline_descriptor.bindGroupLayoutCount = 1;
		pipeline_descriptor.bindGroupLayouts = &state.gd_group_layout;
		state.gd_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &pipeline_descriptor);
		if (state.gd_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreatePipelineLayout failed"); }

		NAB_ASSERT(state.gd_group_layout != nullptr, "created GPU-driven draw group layout must be non-null");
		NAB_ASSERT(state.gd_layout != nullptr, "created GPU-driven draw pipeline layout must be non-null");
	}

	static void create_gpu_driven_draw_group(Sponza& state, uint64_t constants_size_bytes) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.gd_group_layout != nullptr, "GPU-driven draw group layout must exist");
		NAB_ASSERT(state.buckets.size() == kBuckets, "texture array buckets must exist before draw bind group");

		constexpr uint32_t kTotalBindings = 8 + kBuckets;
		std::array<WGPUBindGroupEntry, kTotalBindings> group_entries { };
		for (uint32_t binding = 0; binding < kTotalBindings; ++binding) { group_entries[binding] = make_group_entry(binding); }
		group_entries[0].buffer = state.constants;
		group_entries[0].size = constants_size_bytes;
		group_entries[1].textureView = state.shadow_color.view;
		group_entries[2].sampler = state.shadow_sampler;
		group_entries[3].sampler = state.material_sampler;
		const std::array<WGPUBuffer, 3> storage_buffers = { state.gd_materials, state.draw_materials, state.texture_slots };
		for (size_t i = 0; i < storage_buffers.size(); ++i) {
			group_entries[4 + i].buffer = storage_buffers[i];
			group_entries[4 + i].size = wgpuBufferGetSize(storage_buffers[i]);
		}
		for (size_t i = 0; i < kBuckets; ++i) { group_entries[7 + i].textureView = state.buckets[i].view; }
		group_entries[7 + kBuckets].textureView = state.sky.view;

		WGPUBindGroupDescriptor group_descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		group_descriptor.layout = state.gd_group_layout;
		group_descriptor.entryCount = group_entries.size();
		group_descriptor.entries = group_entries.data();
		state.gd_group = wgpuDeviceCreateBindGroup(state.device->device, &group_descriptor);
		if (state.gd_group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }

		NAB_ASSERT(state.gd_group != nullptr, "created GPU-driven draw bind group must be non-null");
	}

	static void create_gpu_driven_cull_bindings(Sponza& state, uint64_t constants_size_bytes) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.cull_draws != nullptr, "GPU-driven cull draw buffer must exist");

		std::array<WGPUBindGroupLayoutEntry, 6> layout_entries { };
		for (uint32_t binding = 0; binding < layout_entries.size(); ++binding) { layout_entries[binding] = make_layout_entry(binding, WGPUShaderStage_Compute); }
		layout_entries[0].buffer.type = WGPUBufferBindingType_Uniform;
		layout_entries[1].buffer.type = WGPUBufferBindingType_Uniform;
		layout_entries[2].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
		for (uint32_t binding = 3; binding < layout_entries.size(); ++binding) { layout_entries[binding].buffer.type = WGPUBufferBindingType_Storage; }
		WGPUBindGroupLayoutDescriptor layout_descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		layout_descriptor.entryCount = layout_entries.size();
		layout_descriptor.entries = layout_entries.data();
		state.cull_group_layout = wgpuDeviceCreateBindGroupLayout(state.device->device, &layout_descriptor);
		if (state.cull_group_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroupLayout failed"); }

		WGPUPipelineLayoutDescriptor pipeline_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		pipeline_descriptor.bindGroupLayoutCount = 1;
		pipeline_descriptor.bindGroupLayouts = &state.cull_group_layout;
		state.cull_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &pipeline_descriptor);
		if (state.cull_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreatePipelineLayout failed"); }

		const std::array<WGPUBuffer, 6> cull_buffers = {
			state.constants,
			state.cull_params,
			state.cull_draws,
			state.shadow_args,
			state.opaque_args,
			state.masked_args,
		};
		std::array<WGPUBindGroupEntry, 6> group_entries { };
		for (uint32_t binding = 0; binding < group_entries.size(); ++binding) {
			group_entries[binding] = make_group_entry(binding);
			group_entries[binding].buffer = cull_buffers[binding];
			group_entries[binding].size = binding == 0 ? constants_size_bytes : wgpuBufferGetSize(cull_buffers[binding]);
		}
		WGPUBindGroupDescriptor group_descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		group_descriptor.layout = state.cull_group_layout;
		group_descriptor.entryCount = group_entries.size();
		group_descriptor.entries = group_entries.data();
		state.cull_group = wgpuDeviceCreateBindGroup(state.device->device, &group_descriptor);
		if (state.cull_group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }

		NAB_ASSERT(state.cull_group != nullptr, "created GPU-driven cull bind group must be non-null");
	}

	static void create_gpu_driven_pipelines(Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.cull_layout != nullptr, "cull pipeline layout must exist");
		NAB_ASSERT(state.gd_layout != nullptr, "GPU-driven draw pipeline layout must exist");

		const WGPUShaderModule cull_shader = create_shader(*state.device, wgsl_text(bistro_cs_cull));
		NAB_DEFER(wgpuShaderModuleRelease(cull_shader));
		const WGPUShaderModule vertex_shader = create_shader(*state.device, wgsl_text(bistro_vs));
		NAB_DEFER(wgpuShaderModuleRelease(vertex_shader));
		const WGPUShaderModule opaque_shader = create_shader(*state.device, wgsl_text(bistro_fs_opaque));
		NAB_DEFER(wgpuShaderModuleRelease(opaque_shader));
		const WGPUShaderModule masked_shader = create_shader(*state.device, wgsl_text(bistro_fs_masked));
		NAB_DEFER(wgpuShaderModuleRelease(masked_shader));

		WGPUComputePipelineDescriptor compute_descriptor = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
		compute_descriptor.layout = state.cull_layout;
		compute_descriptor.compute.module = cull_shader;
		state.cull_pipeline = wgpuDeviceCreateComputePipeline(state.device->device, &compute_descriptor);
		if (state.cull_pipeline == nullptr) { throw std::runtime_error("creating the GPU-driven pipelines failed"); }
		state.gd_opaque_pipeline = create_scene_pipeline(*state.device,
			{
				.layout = state.gd_layout,
				.vertex_shader = vertex_shader,
				.fragment_shader = opaque_shader,
				.color_format = kHdrFormat,
				.sample_count = state.config.samples,
				.color_target_count = 2,
				.vertex_layout = VertexLayout::FULL,
				.depth_mode = DepthMode::WRITE,
			});
		state.gd_masked_pipeline = create_scene_pipeline(*state.device,
			{
				.layout = state.gd_layout,
				.vertex_shader = vertex_shader,
				.fragment_shader = masked_shader,
				.color_format = kHdrFormat,
				.sample_count = state.config.samples,
				.color_target_count = 2,
				.vertex_layout = VertexLayout::FULL,
				.depth_mode = DepthMode::WRITE,
			});

		NAB_ASSERT(state.cull_pipeline != nullptr, "created GPU culling pipeline must be non-null");
		NAB_ASSERT(state.gd_opaque_pipeline != nullptr, "created GPU-driven opaque pipeline must be non-null");
		NAB_ASSERT(state.gd_masked_pipeline != nullptr, "created GPU-driven masked pipeline must be non-null");
	}

	static void record_indirect_draws(WGPURenderBundleEncoder bundle, WGPUBuffer arguments_buffer, uint32_t draw_count) {
		NAB_ASSERT(bundle != nullptr, "render bundle encoder must be non-null");
		NAB_ASSERT(arguments_buffer != nullptr, "indirect arguments buffer must be non-null");

		for (uint32_t i = 0; i < draw_count; ++i) { wgpuRenderBundleEncoderDrawIndexedIndirect(bundle, arguments_buffer, static_cast<uint64_t>(i) * sizeof(bistro::DrawArgs)); }
	}

	static void create_gpu_driven_bundles(Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		NAB_ASSERT(state.gd_opaque_pipeline != nullptr, "GPU-driven pipelines must exist before bundle recording");
		NAB_ASSERT(state.sky_pipeline != nullptr, "sky pipeline must exist before bundle recording");

		const auto draw_count = static_cast<uint32_t>(state.draws.size());
		// Pre-record invariant indirect draw loops so frames replay them via ExecuteBundles.
		{
			const WGPUTextureFormat shadow_format = kColorFormat;
			WGPURenderBundleEncoderDescriptor descriptor = WGPU_RENDER_BUNDLE_ENCODER_DESCRIPTOR_INIT;
			descriptor.colorFormatCount = 1;
			descriptor.colorFormats = &shadow_format;
			descriptor.depthStencilFormat = kDepthFormat;
			descriptor.sampleCount = 1;
			const WGPURenderBundleEncoder bundle = wgpuDeviceCreateRenderBundleEncoder(state.device->device, &descriptor);
			if (bundle == nullptr) { throw std::runtime_error("creating the GPU-driven render bundles failed"); }
			NAB_DEFER(wgpuRenderBundleEncoderRelease(bundle));
			wgpuRenderBundleEncoderSetPipeline(bundle, state.shadow_pipeline);
			wgpuRenderBundleEncoderSetBindGroup(bundle, 0, state.shadow_group, 0, nullptr);
			wgpuRenderBundleEncoderSetVertexBuffer(bundle, 0, state.vertices, 0, WGPU_WHOLE_SIZE);
			wgpuRenderBundleEncoderSetIndexBuffer(bundle, state.indices, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
			record_indirect_draws(bundle, state.shadow_args, draw_count);
			state.shadow_bundle = wgpuRenderBundleEncoderFinish(bundle, nullptr);
		}
		{
			const std::array<WGPUTextureFormat, 2> main_formats = { kHdrFormat, kHdrFormat };
			WGPURenderBundleEncoderDescriptor descriptor = WGPU_RENDER_BUNDLE_ENCODER_DESCRIPTOR_INIT;
			descriptor.colorFormatCount = main_formats.size();
			descriptor.colorFormats = main_formats.data();
			descriptor.depthStencilFormat = kDepthFormat;
			descriptor.sampleCount = state.config.samples;
			const WGPURenderBundleEncoder bundle = wgpuDeviceCreateRenderBundleEncoder(state.device->device, &descriptor);
			if (bundle == nullptr) { throw std::runtime_error("creating the GPU-driven render bundles failed"); }
			NAB_DEFER(wgpuRenderBundleEncoderRelease(bundle));
			wgpuRenderBundleEncoderSetPipeline(bundle, state.gd_opaque_pipeline);
			wgpuRenderBundleEncoderSetBindGroup(bundle, 0, state.gd_group, 0, nullptr);
			wgpuRenderBundleEncoderSetVertexBuffer(bundle, 0, state.vertices, 0, WGPU_WHOLE_SIZE);
			wgpuRenderBundleEncoderSetIndexBuffer(bundle, state.indices, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
			record_indirect_draws(bundle, state.opaque_args, state.opaque_draws);
			wgpuRenderBundleEncoderSetPipeline(bundle, state.gd_masked_pipeline);
			record_indirect_draws(bundle, state.masked_args, draw_count - state.opaque_draws);
			wgpuRenderBundleEncoderSetPipeline(bundle, state.sky_pipeline);
			wgpuRenderBundleEncoderSetBindGroup(bundle, 0, state.frame_group, 0, nullptr);
			wgpuRenderBundleEncoderDraw(bundle, 3, 1, 0, 0);
			state.main_bundle = wgpuRenderBundleEncoderFinish(bundle, nullptr);
		}
		if (state.shadow_bundle == nullptr || state.main_bundle == nullptr) { throw std::runtime_error("creating the GPU-driven render bundles failed"); }

		NAB_ASSERT(state.shadow_bundle != nullptr, "created shadow render bundle must be non-null");
		NAB_ASSERT(state.main_bundle != nullptr, "created main render bundle must be non-null");
	}

	static void record_cull_pass(const Sponza& state, WGPUCommandEncoder encoder) {
		NAB_ASSERT(state.mode == SceneMode::GPU_DRIVEN, "cull pass only runs in GPU-driven mode");
		NAB_ASSERT(encoder != nullptr, "command encoder must be non-null");

		const WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
		if (pass == nullptr) { throw std::runtime_error("wgpuCommandEncoderBeginComputePass failed"); }
		wgpuComputePassEncoderSetPipeline(pass, state.cull_pipeline);
		wgpuComputePassEncoderSetBindGroup(pass, 0, state.cull_group, 0, nullptr);
		wgpuComputePassEncoderDispatchWorkgroups(pass, state.cull_groups, 1, 1);
		wgpuComputePassEncoderEnd(pass);
		wgpuComputePassEncoderRelease(pass);
	}

	static void record_shadow_pass(const Sponza& state, WGPUCommandEncoder encoder) {
		NAB_ASSERT(encoder != nullptr, "command encoder must be non-null");
		NAB_ASSERT(state.shadow_color.view != nullptr, "shadow color view must be non-null");

		const WGPURenderPassEncoder pass = begin_scene_pass(encoder,
			{
				.color_view = state.shadow_color.view,
				.depth_view = state.shadow_depth.view,
				.clear_color = { 1.0, 1.0, 1.0, 1.0 },
			});
		if (state.mode == SceneMode::GPU_DRIVEN) {
			wgpuRenderPassEncoderExecuteBundles(pass, 1, &state.shadow_bundle);
		} else {
			wgpuRenderPassEncoderSetPipeline(pass, state.shadow_pipeline);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, state.shadow_group, 0, nullptr);
			wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.vertices, 0, WGPU_WHOLE_SIZE);
			wgpuRenderPassEncoderSetIndexBuffer(pass, state.indices, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
			for (const uint32_t draw_index : state.shadow_list) {
				const scene::Draw& draw = state.draws[draw_index];
				wgpuRenderPassEncoderDrawIndexed(pass, draw.index_count, 1, draw.first_index, draw.vertex_offset, 0);
			}
		}
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);
	}

	static void record_main_pass(const Sponza& state, WGPUCommandEncoder encoder) {
		NAB_ASSERT(encoder != nullptr, "command encoder must be non-null");
		NAB_ASSERT(state.hdr.view != nullptr, "HDR target view must be non-null");

		const bool use_msaa = state.config.samples > 1;
		const RenderPassSpec pass_spec {
			.color_view = use_msaa ? state.hdr_msaa.view : state.hdr.view,
			.depth_view = state.depth.view,
			.resolve_view = use_msaa ? state.hdr.view : nullptr,
			.secondary_color_view = use_msaa ? state.ambient_msaa.view : state.ambient.view,
			.secondary_resolve_view = use_msaa ? state.ambient.view : nullptr,
			.clear_color = { 0.0, 0.0, 0.0, 1.0 },
		};
		const WGPURenderPassEncoder pass = begin_scene_pass(encoder, pass_spec);
		if (state.mode == SceneMode::GPU_DRIVEN) {
			wgpuRenderPassEncoderExecuteBundles(pass, 1, &state.main_bundle);
		} else {
			wgpuRenderPassEncoderSetPipeline(pass, state.opaque_pipeline);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, state.frame_group, 0, nullptr);
			wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.vertices, 0, WGPU_WHOLE_SIZE);
			wgpuRenderPassEncoderSetIndexBuffer(pass, state.indices, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
			uint32_t bound_material = UINT32_MAX;
			bool masked_bound = false;
			for (const uint32_t draw_index : state.main_list) {
				const scene::Draw& draw = state.draws[draw_index];
				if (!masked_bound && draw_index >= state.opaque_draws) {
					wgpuRenderPassEncoderSetPipeline(pass, state.masked_pipeline);
					masked_bound = true;
				}
				if (draw.material != bound_material) {
					wgpuRenderPassEncoderSetBindGroup(pass, 1, state.material_bind_groups[draw.material], 0, nullptr);
					bound_material = draw.material;
				}
				wgpuRenderPassEncoderDrawIndexed(pass, draw.index_count, 1, draw.first_index, draw.vertex_offset, 0);
			}
			// Draw the sky behind all scene geometry.
			wgpuRenderPassEncoderSetPipeline(pass, state.sky_pipeline);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, state.frame_group, 0, nullptr);
			wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
		}
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);
	}

	static void record_post_passes(const Sponza& state, WGPUCommandEncoder encoder) {
		NAB_ASSERT(encoder != nullptr, "command encoder must be non-null");
		NAB_ASSERT(!state.post_passes.empty(), "post pass list must be non-empty");

		// Record GTAO, bloom down/up chains, and final composite fullscreen passes.
		for (const PostPass& post_pass : state.post_passes) {
			const WGPURenderPassEncoder pass = begin_scene_pass(encoder, { .color_view = post_pass.target_view, .clear_color = { 0.0, 0.0, 0.0, 1.0 } });
			wgpuRenderPassEncoderSetPipeline(pass, post_pass.pipeline);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, post_pass.bind_group, 0, nullptr);
			wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
			wgpuRenderPassEncoderEnd(pass);
			wgpuRenderPassEncoderRelease(pass);
		}
	}

	static void release_gpu_driven_resources(Sponza& state) {
		for (WGPURenderBundle* bundle : { &state.shadow_bundle, &state.main_bundle }) {
			if (*bundle != nullptr) {
				wgpuRenderBundleRelease(*bundle);
				*bundle = nullptr;
			}
		}
		for (WGPURenderPipeline* pipeline : { &state.gd_opaque_pipeline, &state.gd_masked_pipeline }) {
			if (*pipeline != nullptr) {
				wgpuRenderPipelineRelease(*pipeline);
				*pipeline = nullptr;
			}
		}
		if (state.cull_pipeline != nullptr) {
			wgpuComputePipelineRelease(state.cull_pipeline);
			state.cull_pipeline = nullptr;
		}
		for (WGPUBindGroup* group : { &state.gd_group, &state.cull_group }) {
			if (*group != nullptr) {
				wgpuBindGroupRelease(*group);
				*group = nullptr;
			}
		}
		for (WGPUPipelineLayout* layout : { &state.gd_layout, &state.cull_layout }) {
			if (*layout != nullptr) {
				wgpuPipelineLayoutRelease(*layout);
				*layout = nullptr;
			}
		}
		for (WGPUBindGroupLayout* layout : { &state.gd_group_layout, &state.cull_group_layout }) {
			if (*layout != nullptr) {
				wgpuBindGroupLayoutRelease(*layout);
				*layout = nullptr;
			}
		}
		for (Target& bucket : state.buckets) { release_target(bucket); }
		state.buckets.clear();
		for (WGPUBuffer* buffer : {
				 &state.gd_materials,
				 &state.draw_materials,
				 &state.texture_slots,
				 &state.cull_params,
				 &state.cull_draws,
				 &state.shadow_args,
				 &state.opaque_args,
				 &state.masked_args,
			 }) {
			if (*buffer != nullptr) {
				wgpuBufferDestroy(*buffer);
				wgpuBufferRelease(*buffer);
				*buffer = nullptr;
			}
		}

		NAB_ASSERT(state.shadow_bundle == nullptr, "released shadow render bundle must be null");
		NAB_ASSERT(state.cull_pipeline == nullptr, "released cull compute pipeline must be null");
	}

	static void release_post_resources(Sponza& state) {
		for (WGPURenderPipeline* pipeline : {
				 &state.sky_pipeline,
				 &state.gtao_pipeline,
				 &state.down_pipeline,
				 &state.up_pipeline,
				 &state.composite_pipeline,
			 }) {
			if (*pipeline != nullptr) {
				wgpuRenderPipelineRelease(*pipeline);
				*pipeline = nullptr;
			}
		}
		for (const PostPass& post_pass : state.post_passes) {
			if (post_pass.bind_group != nullptr) { wgpuBindGroupRelease(post_pass.bind_group); }
		}
		state.post_passes.clear();
		if (state.post_params != nullptr) {
			wgpuBufferDestroy(state.post_params);
			wgpuBufferRelease(state.post_params);
			state.post_params = nullptr;
		}
		if (state.post_sampler != nullptr) {
			wgpuSamplerRelease(state.post_sampler);
			state.post_sampler = nullptr;
		}
		for (Target* target : { &state.ambient, &state.ambient_msaa, &state.ao, &state.sky, &state.hdr, &state.hdr_msaa }) { release_target(*target); }
		for (Target& target : state.bloom_down) { release_target(target); }
		for (Target& target : state.bloom_up) { release_target(target); }
		for (WGPUPipelineLayout* layout : { &state.sky_layout, &state.post_layout }) {
			if (*layout != nullptr) {
				wgpuPipelineLayoutRelease(*layout);
				*layout = nullptr;
			}
		}
		if (state.post_group_layout != nullptr) {
			wgpuBindGroupLayoutRelease(state.post_group_layout);
			state.post_group_layout = nullptr;
		}

		NAB_ASSERT(state.post_passes.empty(), "released post pass list must be empty");
		NAB_ASSERT(state.composite_pipeline == nullptr, "released composite pipeline must be null");
	}

	static void release_scene_bindings(Sponza& state) {
		for (const WGPUBindGroup group : state.material_bind_groups) { wgpuBindGroupRelease(group); }
		state.material_bind_groups.clear();
		for (WGPUBindGroup* group : { &state.frame_group, &state.shadow_group }) {
			if (*group != nullptr) {
				wgpuBindGroupRelease(*group);
				*group = nullptr;
			}
		}
		for (WGPUPipelineLayout* layout : { &state.pipeline_layout, &state.shadow_layout }) {
			if (*layout != nullptr) {
				wgpuPipelineLayoutRelease(*layout);
				*layout = nullptr;
			}
		}
		for (WGPUBindGroupLayout& layout : state.group_layouts) {
			if (layout != nullptr) {
				wgpuBindGroupLayoutRelease(layout);
				layout = nullptr;
			}
		}
		for (WGPUBindGroupLayout* layout : { &state.shadow_group_layout, &state.mipgen_layout }) {
			if (*layout != nullptr) {
				wgpuBindGroupLayoutRelease(*layout);
				*layout = nullptr;
			}
		}

		NAB_ASSERT(state.frame_group == nullptr, "released frame bind group must be null");
		NAB_ASSERT(state.pipeline_layout == nullptr, "released main pipeline layout must be null");
	}

	static void release_sponza(Sponza& state) {
		if (state.device != nullptr) { wait_idle(*state.device); }
		destroy_frames(state.frames);
		release_gpu_driven_resources(state);
		release_post_resources(state);

		for (WGPURenderPipeline* pipeline : {
				 &state.shadow_pipeline,
				 &state.opaque_pipeline,
				 &state.masked_pipeline,
				 &state.mipgen_pipeline,
			 }) {
			if (*pipeline != nullptr) {
				wgpuRenderPipelineRelease(*pipeline);
				*pipeline = nullptr;
			}
		}
		release_scene_bindings(state);
		for (WGPUSampler* sampler : { &state.shadow_sampler, &state.material_sampler, &state.mipgen_sampler }) {
			if (*sampler != nullptr) {
				wgpuSamplerRelease(*sampler);
				*sampler = nullptr;
			}
		}
		for (Target& texture : state.textures) { release_target(texture); }
		state.textures.clear();
		for (Target* target : { &state.shadow_color, &state.shadow_depth, &state.depth }) { release_target(*target); }
		destroy_texture(state.color);
		for (WGPUBuffer* buffer : { &state.vertices, &state.indices, &state.constants, &state.materials }) {
			if (*buffer != nullptr) {
				wgpuBufferDestroy(*buffer);
				wgpuBufferRelease(*buffer);
				*buffer = nullptr;
			}
		}

		NAB_ASSERT(state.opaque_pipeline == nullptr, "released opaque pipeline must be null");
		NAB_ASSERT(state.vertices == nullptr, "released scene vertex buffer must be null");
	}

	static void validate_invariants(const Sponza& state) {
		NAB_ASSERT(state.device != nullptr, "scene state must reference a live device");
		wgpudev::validate_invariants(*state.device);
		dawn::validate_invariants(state.frames);
		dawn::validate_invariants(state.color);
		NAB_ASSERT(!state.draws.empty(), "scene draw list must be non-empty");
		NAB_ASSERT(state.opaque_draws <= state.draws.size(), "opaque draw count cannot exceed total draws");
		NAB_ASSERT(state.vertices != nullptr, "scene vertex buffer must be allocated");
		NAB_ASSERT(state.indices != nullptr, "scene index buffer must be allocated");
		NAB_ASSERT(state.constants != nullptr, "scene constants buffer must be allocated");
		NAB_ASSERT(state.materials != nullptr, "scene materials buffer must be allocated");
		NAB_ASSERT(state.material_stride_bytes >= sizeof(scene::Material), "material stride must fit one material");
		NAB_ASSERT(state.shadow_pipeline != nullptr, "shadow pipeline must be allocated");
		NAB_ASSERT(state.opaque_pipeline != nullptr, "opaque pipeline must be allocated");
		NAB_ASSERT(state.masked_pipeline != nullptr, "masked pipeline must be allocated");
		NAB_ASSERT(state.sky_pipeline != nullptr, "sky pipeline must be allocated");
		NAB_ASSERT(state.composite_pipeline != nullptr, "composite pipeline must be allocated");
		NAB_ASSERT(state.post_passes.size() == (2 * kBloomLevels) + 1, "post pass count must match chain length");
		NAB_ASSERT(state.bloom_up[kBloomLevels - 1].texture == nullptr, "last bloom_up slot must stay empty");
		if (state.config.samples > 1) {
			NAB_ASSERT(state.hdr_msaa.texture != nullptr, "MSAA scene must allocate HDR MSAA target");
			NAB_ASSERT(state.ambient_msaa.texture != nullptr, "MSAA scene must allocate ambient MSAA target");
		} else {
			NAB_ASSERT(state.hdr_msaa.texture == nullptr, "non-MSAA scene must not allocate HDR MSAA target");
			NAB_ASSERT(state.ambient_msaa.texture == nullptr, "non-MSAA scene must not allocate ambient MSAA target");
		}
		if (state.mode == SceneMode::GPU_DRIVEN) {
			NAB_ASSERT(state.buckets.size() == kBuckets, "GPU-driven mode must allocate all texture buckets");
			NAB_ASSERT(state.cull_pipeline != nullptr, "GPU-driven mode requires cull pipeline");
			NAB_ASSERT(state.shadow_bundle != nullptr, "GPU-driven mode requires shadow render bundle");
			NAB_ASSERT(state.main_bundle != nullptr, "GPU-driven mode requires main render bundle");
		} else {
			NAB_ASSERT(state.cull_pipeline == nullptr, "non-GPU-driven mode must not allocate cull pipeline");
			NAB_ASSERT(state.shadow_bundle == nullptr, "non-GPU-driven mode must not allocate shadow bundle");
			NAB_ASSERT(state.main_bundle == nullptr, "non-GPU-driven mode must not allocate main bundle");
		}
	}

} // namespace nab::dawn
