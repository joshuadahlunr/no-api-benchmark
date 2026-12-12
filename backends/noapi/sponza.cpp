/// Sponza and Bistro PBR scene renderer for no-api, shared by no-api/Vulkan and no-api/WebGPU.
///
/// Static geometry, materials, and textures live in MEMORY_GPU with all textures in one descriptor heap.
/// Sponza and Bistro's `cpu` variant pass one SponzaRoot pointer per draw and generate mips with gpuGenerateMipmapsEXT or upload KTX2 mips directly.
/// Bistro's `gpu` variant dispatches a compute culling shader into three indirect argument allocations and draws each with gpuDrawIndexedInstancedIndirect.

#include "common.h"

#include <nab/tests/bistro.h>
#include <nab/tests/sponza.h>

#include <bistro_common_src.h>
#include <bistro_cull_noapi_src.h>
#include <bistro_noapi_src.h>
#include <nab_common_src.h>
#include <post_common_src.h>
#include <post_noapi_src.h>
#include <scene_common_src.h>
#include <scene_noapi_src.h>
#include <sponza_noapi_src.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::noapi {

	static constexpr uint32_t kBloomLevels = 6;
	static constexpr size_t kDrawArgsAlignmentBytes = 16;
	static constexpr uint32_t kUnusedPostInput = UINT32_MAX;

	static constexpr uint32_t kVkFormatRgba16Float = 97;
	static constexpr uint32_t kVkFormatCompressedFirst = 133;
	static constexpr uint32_t kVkFormatCompressedLast = 184;
	static constexpr size_t kCompressedFormatCount = kVkFormatCompressedLast - kVkFormatCompressedFirst + 1;

	static constexpr std::array<FORMAT, kCompressedFormatCount> kCompressedFormats = {
		FORMAT_BC1_RGBA_UNORM,
		FORMAT_BC1_RGBA_SRGB,
		FORMAT_BC2_RGBA_UNORM,
		FORMAT_BC2_RGBA_SRGB,
		FORMAT_BC3_RGBA_UNORM,
		FORMAT_BC3_RGBA_SRGB,
		FORMAT_BC4_R_UNORM,
		FORMAT_BC4_R_SNORM,
		FORMAT_BC5_RG_UNORM,
		FORMAT_BC5_RG_SNORM,
		FORMAT_BC6H_RGB_UFLOAT,
		FORMAT_BC6H_RGB_FLOAT,
		FORMAT_BC7_RGBA_UNORM,
		FORMAT_BC7_RGBA_SRGB,
		FORMAT_ETC2_RGB8_UNORM,
		FORMAT_ETC2_RGB8_SRGB,
		FORMAT_ETC2_RGB8A1_UNORM,
		FORMAT_ETC2_RGB8A1_SRGB,
		FORMAT_ETC2_RGBA8_UNORM,
		FORMAT_ETC2_RGBA8_SRGB,
		FORMAT_EAC_R11_UNORM,
		FORMAT_EAC_R11_SNORM,
		FORMAT_EAC_RG11_UNORM,
		FORMAT_EAC_RG11_SNORM,
		FORMAT_ASTC_4X4_UNORM,
		FORMAT_ASTC_4X4_SRGB,
		FORMAT_ASTC_5X4_UNORM,
		FORMAT_ASTC_5X4_SRGB,
		FORMAT_ASTC_5X5_UNORM,
		FORMAT_ASTC_5X5_SRGB,
		FORMAT_ASTC_6X5_UNORM,
		FORMAT_ASTC_6X5_SRGB,
		FORMAT_ASTC_6X6_UNORM,
		FORMAT_ASTC_6X6_SRGB,
		FORMAT_ASTC_8X5_UNORM,
		FORMAT_ASTC_8X5_SRGB,
		FORMAT_ASTC_8X6_UNORM,
		FORMAT_ASTC_8X6_SRGB,
		FORMAT_ASTC_8X8_UNORM,
		FORMAT_ASTC_8X8_SRGB,
		FORMAT_ASTC_10X5_UNORM,
		FORMAT_ASTC_10X5_SRGB,
		FORMAT_ASTC_10X6_UNORM,
		FORMAT_ASTC_10X6_SRGB,
		FORMAT_ASTC_10X8_UNORM,
		FORMAT_ASTC_10X8_SRGB,
		FORMAT_ASTC_10X10_UNORM,
		FORMAT_ASTC_10X10_SRGB,
		FORMAT_ASTC_12X10_UNORM,
		FORMAT_ASTC_12X10_SRGB,
		FORMAT_ASTC_12X12_UNORM,
		FORMAT_ASTC_12X12_SRGB,
	};
	static_assert(kCompressedFormats.size() == kCompressedFormatCount);
	static_assert(kCompressedFormats[0] == FORMAT_BC1_RGBA_UNORM);
	static_assert(kCompressedFormats[145 - kVkFormatCompressedFirst] == FORMAT_BC7_RGBA_UNORM);
	static_assert(kCompressedFormats[147 - kVkFormatCompressedFirst] == FORMAT_ETC2_RGB8_UNORM);
	static_assert(kCompressedFormats[157 - kVkFormatCompressedFirst] == FORMAT_ASTC_4X4_UNORM);
	static_assert(kCompressedFormats[kCompressedFormatCount - 1] == FORMAT_ASTC_12X12_SRGB);

	static constexpr const char* kVertex = R"slang(
import noapi;
import sponza_noapi;
[shader("vertex")]
SceneVaryings vertexMain(uint vertex : SV_VertexID) { return sponzaVertex(vertex); }
)slang";

	static constexpr const char* kShadowVertex = R"slang(
import noapi;
import sponza_noapi;
[shader("vertex")]
float4 vertexMain(uint vertex : SV_VertexID) : SV_Position { return sponzaShadowVertex(vertex); }
)slang";

	static constexpr const char* kShadowFragment = R"slang(
import noapi;
import sponza_noapi;
[shader("fragment")]
float4 fragmentMain(float4 position : SV_Position) : SV_Target { return scenePackDepth(position.z); }
)slang";

	static constexpr const char* kOpaqueFragment = R"slang(
import noapi;
import sponza_noapi;
[shader("fragment")]
SceneOutput fragmentMain(SceneVaryings v) { return sponzaFragment(v, false); }
)slang";

	static constexpr const char* kMaskedFragment = R"slang(
import noapi;
import sponza_noapi;
[shader("fragment")]
SceneOutput fragmentMain(SceneVaryings v) { return sponzaFragment(v, true); }
)slang";

	static constexpr const char* kFullscreenVertex = R"slang(
import noapi;
import sponza_noapi;
[shader("vertex")]
SceneFullscreen vertexMain(uint vertex : SV_VertexID) { return sceneFullscreenVertex(vertex); }
)slang";

	static constexpr const char* kSkyFragment = R"slang(
import noapi;
import sponza_noapi;
[shader("fragment")]
SceneOutput fragmentMain(SceneFullscreen v) { return sponzaSky(v.ndc); }
)slang";

	static constexpr const char* kPostVertex = R"slang(
import noapi;
import post_noapi;
[shader("vertex")]
SceneFullscreen vertexMain(uint vertex : SV_VertexID) { return sceneFullscreenVertex(vertex); }
)slang";

	static constexpr const char* kGtaoFragment = R"slang(
import noapi;
import post_noapi;
[shader("fragment")]
float4 fragmentMain(SceneFullscreen v) : SV_Target { return postGtaoPass(v.ndc); }
)slang";

	static constexpr const char* kBloomDownFragment = R"slang(
import noapi;
import post_noapi;
[shader("fragment")]
float4 fragmentMain(SceneFullscreen v) : SV_Target { return postBloomDownPass(v.ndc); }
)slang";

	static constexpr const char* kBloomUpFragment = R"slang(
import noapi;
import post_noapi;
[shader("fragment")]
float4 fragmentMain(SceneFullscreen v) : SV_Target { return postBloomUpPass(v.ndc); }
)slang";

	static constexpr const char* kCompositeFragment = R"slang(
import noapi;
import post_noapi;
[shader("fragment")]
float4 fragmentMain(SceneFullscreen v) : SV_Target { return postCompositePass(v.ndc); }
)slang";

	static constexpr const char* kCull = R"slang(
import noapi;
import bistro_cull_noapi;
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { bistroCull(id.x); }
)slang";

	static constexpr const char* kBistroVertex = R"slang(
import noapi;
import bistro_noapi;
[shader("vertex")]
BistroVaryings vertexMain(uint vertex : SV_VulkanVertexID, uint instance : SV_VulkanInstanceID) { return bistroDrawVertex(vertex, instance); }
)slang";

	static constexpr const char* kBistroShadowVertex = R"slang(
import noapi;
import bistro_noapi;
[shader("vertex")]
float4 vertexMain(uint vertex : SV_VulkanVertexID) : SV_Position { return bistroShadowDrawVertex(vertex); }
)slang";

	static constexpr const char* kBistroOpaqueFragment = R"slang(
import noapi;
import bistro_noapi;
[shader("fragment")]
SceneOutput fragmentMain(float4 position : SV_Position, float3 world : WORLDPOS, float3 normal : NORMAL, float4 tangent : TANGENT, float2 uv : TEXCOORD0,
	nointerpolation uint draw : TEXCOORD1) { return bistroFragment(bistroPoint(position, world, normal, tangent, uv), draw, false); }
)slang";

	static constexpr const char* kBistroMaskedFragment = R"slang(
import noapi;
import bistro_noapi;
[shader("fragment")]
SceneOutput fragmentMain(float4 position : SV_Position, float3 world : WORLDPOS, float3 normal : NORMAL, float4 tangent : TANGENT, float2 uv : TEXCOORD0,
	nointerpolation uint draw : TEXCOORD1) { return bistroFragment(bistroPoint(position, world, normal, tangent, uv), draw, true); }
)slang";

	static constexpr GpuSamplerDesc kLinearClamp {
		.address_mode_u = ADDRESS_MODE_CLAMP,
		.address_mode_v = ADDRESS_MODE_CLAMP,
		.address_mode_w = ADDRESS_MODE_CLAMP,
		.mag_filter = FILTER_LINEAR,
		.min_filter = FILTER_LINEAR,
		.mip_filter = FILTER_NEAREST,
	};

	static constexpr GpuSamplerDesc kMaterialSampler {
		.address_mode_u = ADDRESS_MODE_REPEAT,
		.address_mode_v = ADDRESS_MODE_REPEAT,
		.address_mode_w = ADDRESS_MODE_REPEAT,
		.mag_filter = FILTER_LINEAR,
		.min_filter = FILTER_LINEAR,
		.mip_filter = FILTER_LINEAR,
		.max_anisotropy = sponza::kMaxAnisotropy,
	};

	namespace {

		// Must match SponzaRoot in shaders/sponza_noapi.slang.
		struct SponzaRoot {
			gpu* vertices;
			gpu* frame;
			gpu* material;
			uint32_t shadow_map; // radiance target for composite
			uint32_t sky;
		};
		static_assert(sizeof(SponzaRoot) == 32);

		// Must match PostRoot in shaders/post_noapi.slang.
		struct PostRoot {
			gpu* frame;
			uint32_t padding[2];
			uint32_t inputs[4]; // descriptor heap indices
			float params[4];
		};
		static_assert(sizeof(PostRoot) == 48);

		// Must match CullRoot in shaders/bistro_cull_noapi.slang.
		struct CullRoot {
			gpu* frame;
			gpu* draws;
			gpu* shadow_args;
			gpu* opaque_args;
			gpu* masked_args;
			uint32_t draw_count;
			uint32_t padding;
		};
		static_assert(sizeof(CullRoot) == 48);

		// Must match BistroRoot in shaders/bistro_noapi.slang.
		struct BistroRoot {
			gpu* vertices;
			gpu* frame;
			gpu* materials;
			gpu* draw_materials;
			uint32_t shadow_map;
			uint32_t sky;
			uint32_t padding[2];
		};
		static_assert(sizeof(BistroRoot) == 48);

		struct PostPass {
			GpuPipeline* pipeline = nullptr;
			const Texture* target = nullptr;
			uint32_t mip = 0;
		};

		struct Sponza final : Test {
			Context& context;
			GpuQueue* queue = nullptr;
			sponza::Config config;
			Frames frames;
			std::vector<scene::Draw> draws;
			uint32_t opaque_draws = 0;
			std::vector<void*> owned;

			gpu* vertices = nullptr;
			gpu* indices = nullptr;
			gpu* constants = nullptr;
			gpu* materials = nullptr;
			gpu* roots = nullptr;
			gpu* heap = nullptr;

			std::vector<Texture> textures;
			Texture shadow_color;
			Texture shadow_depth;
			Texture color;
			Texture depth;
			Texture sky;
			Texture hdr;
			Texture hdr_msaa;
			Texture ambient;
			Texture ambient_msaa;
			Texture ao;
			Texture bloom_down;
			std::array<Texture, 2> bloom_up { }; // ping-pong mip chains for upsampling

			GpuPipeline* shadow_pipeline = nullptr;
			GpuPipeline* opaque_pipeline = nullptr;
			GpuPipeline* masked_pipeline = nullptr;

			bool cpu_culled = false;
			sponza::FrameConstants frame_constants { };
			std::vector<uint32_t> shadow_list;
			std::vector<uint32_t> main_list;

			bool gpu_driven = false;
			gpu* cull_draws = nullptr;
			gpu* draw_materials = nullptr;
			gpu* cull_root = nullptr;
			gpu* draw_root = nullptr;
			gpu* shadow_args = nullptr;
			gpu* opaque_args = nullptr;
			gpu* masked_args = nullptr;
			uint32_t cull_groups = 0;
			GpuPipeline* cull_pipeline = nullptr;
			GpuPipeline* gpu_shadow_pipeline = nullptr;
			GpuPipeline* gpu_opaque_pipeline = nullptr;
			GpuPipeline* gpu_masked_pipeline = nullptr;

			GpuDepthStencilState* depth_state = nullptr;
			GpuDepthStencilState* sky_depth_state = nullptr;

			uint32_t shadow_index = 0;
			uint32_t sky_index = 0;
			uint32_t hdr_index = 0;
			uint32_t ambient_index = 0;
			uint32_t ao_index = 0;
			std::array<uint32_t, kBloomLevels> bloom_down_index { };
			std::array<uint32_t, kBloomLevels - 1> bloom_up_index { };

			std::vector<PostPass> post_passes;
			gpu* pass_roots = nullptr;
			gpu* post_roots = nullptr;
			gpu* fullscreen_indices = nullptr;
			GpuPipeline* sky_pipeline = nullptr;
			GpuPipeline* gtao_pipeline = nullptr;
			GpuPipeline* down_pipeline = nullptr;
			GpuPipeline* up_pipeline = nullptr;
			GpuPipeline* composite_pipeline = nullptr;

			Sponza(Context& owner_context, const Params& params, sponza::RasterScene which);
			~Sponza() override;

			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			Image readback() override;
		};

	} // namespace

	[[nodiscard]] static FORMAT noapi_format(uint32_t vk_format);
	[[nodiscard]] static Texture create_scene_texture(GpuQueue* queue, uint32_t width, uint32_t height, FORMAT format, TEXTURE_USAGE_FLAGS usage, uint32_t mips = 1, uint32_t samples = 1);
	[[nodiscard]] static Texture queue_texture(GpuQueue* queue, UploadBatch& batch, const scene::Texture& source);
	[[nodiscard]] static gpu* allocate_draw_args(GpuQueue* queue, uint32_t count);
	static void upload_scene_resources(Sponza& state, const scene::Scene& scene, const sponza::FrameConstants& constants, const scene::Texture& sky);
	static void create_render_targets(Sponza& state);
	static void build_descriptor_heap(Sponza& state);
	static void upload_draw_roots(Sponza& state, const scene::Scene& scene);
	static void upload_gpu_driven_roots(Sponza& state, const scene::Scene& scene);
	static void register_scene_modules(const Sponza& state);
	static void create_scene_pipelines(Sponza& state);
	static void make_post_passes(Sponza& state);
	static void record_cpu_driven(const Sponza& state, GpuCommandBuffer* command_buffer);
	static void record_gpu_driven(const Sponza& state, GpuCommandBuffer* command_buffer);
	static void begin_shadow_pass(const Sponza& state, GpuCommandBuffer* command_buffer);
	static void begin_main_pass(const Sponza& state, GpuCommandBuffer* command_buffer);
	static void finish_main_pass(const Sponza& state, GpuCommandBuffer* command_buffer);
	static void draw_mesh(const Sponza& state, GpuCommandBuffer* command_buffer, uint32_t draw_index);
	static void release_sponza_resources(Sponza& state);
	static void release_sponza_buffers(Sponza& state);
	static void validate_invariants(const Sponza& state);

	std::unique_ptr<Test> create_sponza(Context& context, const Params& params) {
		validate_invariants(context);

		auto instance = std::make_unique<Sponza>(context, params, sponza::RasterScene::sponza);

		NAB_ASSERT(instance != nullptr, "created sponza test must be non-null");
		return instance;
	}

	std::unique_ptr<Test> create_bistro(Context& context, const Params& params) {
		validate_invariants(context);

		auto instance = std::make_unique<Sponza>(context, params, sponza::RasterScene::bistro);

		NAB_ASSERT(instance != nullptr, "created bistro test must be non-null");
		return instance;
	}

	Sponza::Sponza(Context& owner_context, const Params& params, sponza::RasterScene which) : context(owner_context), queue(owner_context.queue), config(sponza::parse(params, which)), frames(owner_context) {
		validate_invariants(context);

		const bool is_bistro = which == sponza::RasterScene::bistro;
		gpu_driven = is_bistro && bistro::parse_variant(params) == bistro::Variant::gpu;
		cpu_culled = is_bistro && !gpu_driven;
		if (gpu_driven) { require_indirect(context); }
		const auto [scene, constants_host, sky_host] = sponza::load(which, config);
		draws = scene.draws;
		opaque_draws = scene.opaque_draws;
		frame_constants = constants_host;
		if (!gpu_driven) {
			shadow_list.reserve(draws.size());
			main_list.reserve(draws.size());
			for (uint32_t i = 0; i < draws.size(); ++i) {
				shadow_list.push_back(i);
				main_list.push_back(i);
			}
		}

		bool committed = false;
		NAB_DEFER(if (!committed) { release_sponza_resources(*this); });

		upload_scene_resources(*this, scene, constants_host, sky_host);
		create_render_targets(*this);
		build_descriptor_heap(*this);
		upload_draw_roots(*this, scene);
		register_scene_modules(*this);
		create_scene_pipelines(*this);
		make_post_passes(*this);

		depth_state = gpuCreateDepthStencilState(queue, { .depthMode = DEPTH_READ | DEPTH_WRITE, .depthTest = OP_LESS });
		sky_depth_state = gpuCreateDepthStencilState(queue, { .depthMode = DEPTH_READ, .depthTest = OP_LESS_EQUAL });
		if (depth_state == nullptr || sky_depth_state == nullptr) { throw std::runtime_error("gpuCreateDepthStencilState failed"); }
		check_errors(context);
		committed = true;

		validate_invariants(*this);
	}

	Sponza::~Sponza() {
		validate_invariants(*this);

		release_sponza_resources(*this);
	}

	FrameResult Sponza::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		result.gpu = acquire_frame(frames, index);
		const auto start_time = std::chrono::steady_clock::now();

		if (cpu_culled) { bistro::cull_cpu(frame_constants, draws, shadow_list, main_list); }
		GpuCommandBuffer* command_buffer = begin_frame(frames);
		gpuSetActiveTextureHeapPtr(command_buffer, heap);
		const std::array<GpuSamplerDesc, 3> samplers = { kMaterialSampler, kNearest, kLinearClamp };
		gpuSetEnabledSamplersEXT(command_buffer, { samplers.data(), samplers.size() });
		gpuSetDepthStencilState(command_buffer, depth_state);

		if (gpu_driven) {
			record_gpu_driven(*this, command_buffer);
		} else {
			record_cpu_driven(*this, command_buffer);
		}

		submit_frame(frames);
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();
		mark_frame_submitted(frames);

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Sponza::drain() {
		validate_invariants(*this);

		return drain_frames(frames);
	}

	Image Sponza::readback() {
		validate_invariants(*this);

		return read_texture(context, color);
	}

	// --- helpers ---

	// Maps KTX2 VkFormat values to no-api FORMAT enums.
	static FORMAT noapi_format(uint32_t vk_format) {
		NAB_ASSERT(vk_format > 0, "KTX2 VkFormat must be non-zero");

		if (vk_format == kVkFormatRgba16Float) { return FORMAT_RGBA16_FLOAT; }
		if (vk_format >= kVkFormatCompressedFirst && vk_format <= kVkFormatCompressedLast) { return kCompressedFormats[vk_format - kVkFormatCompressedFirst]; }
		throw std::runtime_error(std::format("no-api has no FORMAT for VkFormat {}", vk_format));
	}

	static Texture create_scene_texture(GpuQueue* queue, uint32_t width, uint32_t height, FORMAT format, TEXTURE_USAGE_FLAGS usage, uint32_t mips, uint32_t samples) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null");
		NAB_ASSERT(width > 0, "scene texture width must be positive");
		NAB_ASSERT(height > 0, "scene texture height must be positive");
		NAB_ASSERT(mips > 0, "scene texture mip count must be positive");
		NAB_ASSERT(samples > 0, "scene texture sample count must be positive");

		Texture texture;
		texture.width = width;
		texture.height = height;
		const GpuTextureDesc descriptor {
			.type = TEXTURE_2D,
			.dimensions = { width, height, 1 },
			.mipCount = mips,
			.sampleCount = samples,
			.format = format,
			.usage = usage,
		};
		texture.memory = static_cast<gpu*>(gpuMalloc(queue, gpuTextureSizeAlign(queue, descriptor), MEMORY_TEXTURE));
		bool committed = false;
		NAB_DEFER(if (!committed && texture.memory != nullptr) { gpuFree(queue, texture.memory); });

		texture.texture = texture.memory != nullptr ? gpuCreateTexture(queue, descriptor, texture.memory) : nullptr;
		if (texture.texture == nullptr) { throw std::runtime_error(std::format("gpuCreateTexture failed for a {}x{} texture of format {} with {} mips and usage {:#x}", width, height, static_cast<int>(format), mips, static_cast<unsigned>(usage))); }
		committed = true;

		validate_invariants(texture);
		return texture;
	}

	static Texture queue_texture(GpuQueue* queue, UploadBatch& batch, const scene::Texture& source) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null");
		validate_invariants(batch);
		NAB_ASSERT(source.width > 0, "source texture width must be positive");
		NAB_ASSERT(source.height > 0, "source texture height must be positive");

		if (source.compressed()) {
			const auto mips = static_cast<uint32_t>(source.levels.size());
			const FORMAT format = noapi_format(source.vk_format);
			const GpuTextureDesc probe {
				.type = TEXTURE_2D,
				.dimensions = { source.width, source.height, 1 },
				.mipCount = mips,
				.format = format,
				.usage = USAGE_SAMPLED,
			};
			if (gpuTextureSizeAlign(queue, probe).size == 0) { throw Unsupported(std::format("device can't sample VkFormat {} textures", source.vk_format)); }
			const Texture texture = create_scene_texture(queue, source.width, source.height, format, USAGE_SAMPLED | USAGE_TRANSFER_DST, mips);
			for (uint32_t mip = 0; mip < mips; ++mip) { batch_add_texture(batch, texture, mip, source.levels[mip].data(), source.levels[mip].size()); }

			validate_invariants(texture);
			return texture;
		}

		const uint32_t mips = scene::mip_count(source.width, source.height);
		const Texture texture = create_scene_texture(queue, source.width, source.height, FORMAT_RGBA8_UNORM, USAGE_SAMPLED | USAGE_TRANSFER_DST, mips);
		const MipMode mip_mode = mips > 1 ? MipMode::GENERATE : MipMode::PRESERVE;
		batch_add_texture(batch, texture, 0, source.rgba.data(), source.rgba.size(), mip_mode);

		validate_invariants(texture);
		return texture;
	}

	static gpu* allocate_draw_args(GpuQueue* queue, uint32_t count) {
		NAB_ASSERT(queue != nullptr, "queue must be non-null");

		if (count == 0) { return nullptr; }
		gpu* allocation = static_cast<gpu*>(gpuMalloc(queue, static_cast<size_t>(count) * sizeof(bistro::DrawArgs), kDrawArgsAlignmentBytes, MEMORY_GPU));
		if (allocation == nullptr) { throw std::runtime_error("gpuMalloc(DrawArgs) failed"); }

		NAB_ASSERT(allocation != nullptr, "allocated indirect draw arguments pointer must be non-null");
		return allocation;
	}

	static void upload_scene_resources(Sponza& state, const scene::Scene& scene, const sponza::FrameConstants& constants, const scene::Texture& sky) {
		NAB_ASSERT(state.queue != nullptr, "scene queue must be non-null");
		NAB_ASSERT(!scene.vertices.empty(), "scene vertex buffer must be non-empty");
		NAB_ASSERT(!scene.indices.empty(), "scene index buffer must be non-empty");
		NAB_ASSERT(!scene.materials.empty(), "scene material buffer must be non-empty");

		UploadBatch batch { .queue = state.queue };
		state.vertices = batch_add_buffer(batch, scene.vertices.data(), scene.vertices.size() * sizeof(scene::Vertex));
		state.indices = batch_add_buffer(batch, scene.indices.data(), scene.indices.size() * sizeof(uint32_t));
		state.constants = batch_add_buffer(batch, &constants, sizeof(constants));
		state.materials = batch_add_buffer(batch, scene.materials.data(), scene.materials.size() * sizeof(scene::Material));

		state.textures.reserve(scene.textures.size());
		for (const scene::Texture& texture : scene.textures) { state.textures.push_back(queue_texture(state.queue, batch, texture)); }
		state.sky = queue_texture(state.queue, batch, sky);
		batch_flush(batch);

		NAB_ASSERT(state.textures.size() == scene.textures.size(), "uploaded scene texture count must match scene");
		validate_invariants(state.sky);
	}

	static void create_render_targets(Sponza& state) {
		NAB_ASSERT(state.queue != nullptr, "scene queue must be non-null");
		NAB_ASSERT(state.config.width > 0, "scene render width must be positive");
		NAB_ASSERT(state.config.height > 0, "scene render height must be positive");
		NAB_ASSERT(state.config.shadow_size > 0, "shadow map size must be positive");

		const TEXTURE_USAGE_FLAGS post_usage = USAGE_COLOR_ATTACHMENT | USAGE_SAMPLED;
		state.shadow_color = create_scene_texture(state.queue, state.config.shadow_size, state.config.shadow_size, FORMAT_RGBA8_UNORM, post_usage);
		state.shadow_depth = create_scene_texture(state.queue, state.config.shadow_size, state.config.shadow_size, FORMAT_D32_FLOAT, USAGE_DEPTH_STENCIL_ATTACHMENT);
		state.color = create_texture(state.queue, state.config.width, state.config.height, USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC);
		state.depth = create_scene_texture(state.queue, state.config.width, state.config.height, FORMAT_D32_FLOAT, USAGE_DEPTH_STENCIL_ATTACHMENT, 1, state.config.samples);
		if (state.config.samples > 1) {
			// At 1x MSAA the main pass renders directly into hdr and ambient.
			state.hdr_msaa = create_scene_texture(state.queue, state.config.width, state.config.height, FORMAT_RGBA16_FLOAT, USAGE_COLOR_ATTACHMENT, 1, state.config.samples);
			state.ambient_msaa = create_scene_texture(state.queue, state.config.width, state.config.height, FORMAT_RGBA16_FLOAT, USAGE_COLOR_ATTACHMENT, 1, state.config.samples);
		}
		state.hdr = create_scene_texture(state.queue, state.config.width, state.config.height, FORMAT_RGBA16_FLOAT, post_usage);
		state.ambient = create_scene_texture(state.queue, state.config.width, state.config.height, FORMAT_RGBA16_FLOAT, post_usage);
		state.ao = create_scene_texture(state.queue, state.config.width, state.config.height, FORMAT_RGBA8_UNORM, post_usage);
		const uint32_t bloom_width = std::max(state.config.width >> 1, 1u);
		const uint32_t bloom_height = std::max(state.config.height >> 1, 1u);
		state.bloom_down = create_scene_texture(state.queue, bloom_width, bloom_height, FORMAT_RGBA16_FLOAT, post_usage, kBloomLevels);
		for (Texture& target : state.bloom_up) { target = create_scene_texture(state.queue, bloom_width, bloom_height, FORMAT_RGBA16_FLOAT, post_usage, kBloomLevels - 1); }

		validate_invariants(state.color);
		validate_invariants(state.bloom_down);
	}

	static void build_descriptor_heap(Sponza& state) {
		NAB_ASSERT(state.queue != nullptr, "scene queue must be non-null");
		validate_invariants(state.shadow_color);
		validate_invariants(state.sky);

		// Layout: scene textures, shadow map, sky, then single-mip postprocess inputs.
		const auto shadow_index = static_cast<uint32_t>(state.textures.size());
		const uint32_t sky_index = shadow_index + 1;
		const uint32_t post_count = 3 + kBloomLevels + (kBloomLevels - 1);
		GpuTextureDescriptor* host_heap = alloc_descriptor_heap(state.context, static_cast<size_t>(sky_index) + 1 + post_count);
		state.owned.push_back(host_heap);

		for (uint32_t i = 0; i < shadow_index; ++i) { host_heap[i] = gpuTextureViewDescriptor(state.queue, state.textures[i].texture, GpuViewDesc { }); }
		host_heap[shadow_index] = gpuTextureViewDescriptor(state.queue, state.shadow_color.texture, GpuViewDesc { });
		host_heap[sky_index] = gpuTextureViewDescriptor(state.queue, state.sky.texture, GpuViewDesc { });

		uint32_t slot = sky_index + 1;
		const auto add_view = [&](const Texture& texture, uint32_t mip) {
			host_heap[slot] = gpuTextureViewDescriptor(state.queue, texture.texture, GpuViewDesc { .baseMip = static_cast<uint8_t>(mip), .mipCount = 1 });
			return slot++;
		};
		state.shadow_index = shadow_index;
		state.sky_index = sky_index;
		state.hdr_index = add_view(state.hdr, 0);
		state.ambient_index = add_view(state.ambient, 0);
		state.ao_index = add_view(state.ao, 0);
		for (uint32_t i = 0; i < kBloomLevels; ++i) { state.bloom_down_index[i] = add_view(state.bloom_down, i); }
		for (uint32_t i = 0; i + 1 < kBloomLevels; ++i) { state.bloom_up_index[i] = add_view(state.bloom_up[i & 1], i); }
		state.heap = gpuHostToDevicePointer(state.queue, host_heap);
		gpuSyncMemoryEXT(state.queue, state.heap);

		NAB_ASSERT(slot == sky_index + 1 + post_count, "descriptor heap view count must match reservation");
		NAB_ASSERT(state.heap != nullptr, "scene descriptor heap device pointer must be non-null");
	}

	static void upload_draw_roots(Sponza& state, const scene::Scene& scene) {
		NAB_ASSERT(state.queue != nullptr, "scene queue must be non-null");
		NAB_ASSERT(state.vertices != nullptr, "scene vertex buffer must be uploaded before roots");
		NAB_ASSERT(state.constants != nullptr, "scene constants buffer must be uploaded before roots");
		NAB_ASSERT(state.materials != nullptr, "scene materials buffer must be uploaded before roots");

		UploadBatch batch { .queue = state.queue };
		std::vector<SponzaRoot> host_roots;
		if (!state.gpu_driven) {
			host_roots.resize(state.draws.size());
			for (size_t i = 0; i < state.draws.size(); ++i) {
				host_roots[i] = {
					state.vertices + static_cast<size_t>(state.draws[i].vertex_offset) * sizeof(scene::Vertex),
					state.constants,
					state.materials + static_cast<size_t>(state.draws[i].material) * sizeof(scene::Material),
					state.shadow_index,
					state.sky_index,
				};
			}
			state.roots = batch_add_buffer(batch, host_roots.data(), host_roots.size() * sizeof(SponzaRoot));
		}

		const SponzaRoot sky_root { nullptr, state.constants, nullptr, 0, state.sky_index };
		state.pass_roots = batch_add_buffer(batch, &sky_root, sizeof(sky_root));
		const std::array<uint32_t, 3> fullscreen = { 0, 1, 2 };
		state.fullscreen_indices = batch_add_buffer(batch, fullscreen.data(), sizeof(fullscreen));
		batch_flush(batch);

		if (state.gpu_driven) { upload_gpu_driven_roots(state, scene); }

		NAB_ASSERT(state.pass_roots != nullptr, "uploaded sky root buffer must be non-null");
		NAB_ASSERT(state.fullscreen_indices != nullptr, "uploaded fullscreen index buffer must be non-null");
	}

	static void upload_gpu_driven_roots(Sponza& state, const scene::Scene& scene) {
		NAB_ASSERT(state.queue != nullptr, "scene queue must be non-null");
		NAB_ASSERT(state.gpu_driven, "GPU-driven root upload requires GPU-driven mode");

		const std::vector<bistro::CullDraw> host_cull_draws = bistro::cull_draws(scene);
		const auto draw_count = static_cast<uint32_t>(host_cull_draws.size());
		const uint32_t opaque_count = scene.opaque_draws;
		const uint32_t masked_count = draw_count - opaque_count;
		std::vector<uint32_t> host_draw_materials;
		host_draw_materials.reserve(host_cull_draws.size());
		for (const bistro::CullDraw& draw : host_cull_draws) { host_draw_materials.push_back(draw.material); }

		UploadBatch batch { .queue = state.queue };
		state.cull_draws = batch_add_buffer(batch, host_cull_draws.data(), host_cull_draws.size() * sizeof(bistro::CullDraw));
		state.shadow_args = allocate_draw_args(state.queue, draw_count);
		state.opaque_args = allocate_draw_args(state.queue, opaque_count);
		state.masked_args = allocate_draw_args(state.queue, masked_count);
		gpu* fallback_masked_args = state.masked_args != nullptr ? state.masked_args : state.opaque_args;
		const CullRoot cull_root_host {
			state.constants,
			state.cull_draws,
			state.shadow_args,
			state.opaque_args,
			fallback_masked_args,
			draw_count,
			0,
		};
		state.cull_root = batch_add_buffer(batch, &cull_root_host, sizeof(cull_root_host));
		state.draw_materials = batch_add_buffer(batch, host_draw_materials.data(), host_draw_materials.size() * sizeof(uint32_t));
		const BistroRoot draw_root_host {
			state.vertices,
			state.constants,
			state.materials,
			state.draw_materials,
			state.shadow_index,
			state.sky_index,
			{ },
		};
		state.draw_root = batch_add_buffer(batch, &draw_root_host, sizeof(draw_root_host));
		state.cull_groups = (draw_count + bistro::kCullGroupSize - 1) / bistro::kCullGroupSize;
		batch_flush(batch);

		NAB_ASSERT(state.cull_root != nullptr, "uploaded GPU-driven cull root must be non-null");
		NAB_ASSERT(state.draw_root != nullptr, "uploaded GPU-driven draw root must be non-null");
	}

	static void register_scene_modules(const Sponza& state) {
		NAB_ASSERT(state.queue != nullptr, "scene queue must be non-null");

		// Register all Slang modules up front so the session cache builds once.
		add_module("nab_common", embedded(nab_common_src));
		add_module("scene_common", embedded(scene_common_src));
		add_module("scene_noapi", embedded(scene_noapi_src));
		add_module("sponza_noapi", embedded(sponza_noapi_src));
		add_module("post_common", embedded(post_common_src));
		add_module("post_noapi", embedded(post_noapi_src));
		if (state.gpu_driven) {
			add_module("bistro_common", embedded(bistro_common_src));
			add_module("bistro_cull_noapi", embedded(bistro_cull_noapi_src));
			add_module("bistro_noapi", embedded(bistro_noapi_src));
		}
	}

	static void create_scene_pipelines(Sponza& state) {
		NAB_ASSERT(state.queue != nullptr, "scene queue must be non-null");
		NAB_ASSERT(state.config.samples > 0, "scene sample count must be positive");

		const GpuColorTarget color_target { .format = FORMAT_RGBA8_UNORM };
		const GpuColorTarget radiance_target { .format = FORMAT_RGBA16_FLOAT };
		const GpuRasterDesc shadow_descriptor {
			.topology = TOPOLOGY_TRIANGLE_LIST,
			.cull = CULL_NONE,
			.depthFormat = FORMAT_D32_FLOAT,
			.colorTargets = { &color_target, 1 },
		};
		const std::array<GpuColorTarget, 2> main_targets = { radiance_target, radiance_target };
		GpuRasterDesc main_descriptor = shadow_descriptor;
		main_descriptor.colorTargets = { main_targets.data(), main_targets.size() };
		main_descriptor.sampleCount = static_cast<uint8_t>(state.config.samples);
		GpuRasterDesc composite_descriptor = shadow_descriptor;
		composite_descriptor.depthFormat = FORMAT_NONE;
		GpuRasterDesc bloom_descriptor = composite_descriptor;
		bloom_descriptor.colorTargets = { &radiance_target, 1 };

		if (!state.gpu_driven) {
			state.shadow_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kShadowVertex), slang_bytes(kShadowFragment), shadow_descriptor);
			state.opaque_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kVertex), slang_bytes(kOpaqueFragment), main_descriptor);
			state.masked_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kVertex), slang_bytes(kMaskedFragment), main_descriptor);
			if (state.shadow_pipeline == nullptr || state.opaque_pipeline == nullptr || state.masked_pipeline == nullptr) { throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)"); }
		} else {
			state.cull_pipeline = gpuCreateComputePipeline(state.queue, slang_bytes(kCull));
			state.gpu_shadow_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kBistroShadowVertex), slang_bytes(kShadowFragment), shadow_descriptor);
			state.gpu_opaque_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kBistroVertex), slang_bytes(kBistroOpaqueFragment), main_descriptor);
			state.gpu_masked_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kBistroVertex), slang_bytes(kBistroMaskedFragment), main_descriptor);
			if (state.cull_pipeline == nullptr || state.gpu_shadow_pipeline == nullptr || state.gpu_opaque_pipeline == nullptr || state.gpu_masked_pipeline == nullptr) { throw std::runtime_error(std::format("creating the GPU-driven pipelines failed (cull {}, shadow {}, opaque {}, masked {}; see the compiler diagnostics above)", state.cull_pipeline != nullptr, state.gpu_shadow_pipeline != nullptr, state.gpu_opaque_pipeline != nullptr, state.gpu_masked_pipeline != nullptr)); }
		}

		state.sky_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kFullscreenVertex), slang_bytes(kSkyFragment), main_descriptor);
		state.gtao_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kPostVertex), slang_bytes(kGtaoFragment), composite_descriptor);
		state.down_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kPostVertex), slang_bytes(kBloomDownFragment), bloom_descriptor);
		state.up_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kPostVertex), slang_bytes(kBloomUpFragment), bloom_descriptor);
		state.composite_pipeline = gpuCreateGraphicsPipeline(state.queue, slang_bytes(kPostVertex), slang_bytes(kCompositeFragment), composite_descriptor);
		if (state.sky_pipeline == nullptr || state.gtao_pipeline == nullptr || state.down_pipeline == nullptr || state.up_pipeline == nullptr || state.composite_pipeline == nullptr) { throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)"); }

		NAB_ASSERT(state.sky_pipeline != nullptr, "sky pipeline must be created");
		NAB_ASSERT(state.composite_pipeline != nullptr, "composite pipeline must be created");
	}

	static void make_post_passes(Sponza& state) {
		NAB_ASSERT(state.queue != nullptr, "scene queue must be non-null");
		NAB_ASSERT(state.constants != nullptr, "scene constants buffer must be allocated");
		NAB_ASSERT(state.gtao_pipeline != nullptr, "GTAO pipeline must be created");
		NAB_ASSERT(state.composite_pipeline != nullptr, "composite pipeline must be created");

		// Order: GTAO, bloom downsample chain, bloom upsample chain, then final composite.
		std::vector<PostRoot> roots;
		const auto append_pass = [&](GpuPipeline* pipeline, const std::array<uint32_t, 4>& inputs, const Texture* target, uint32_t mip, float texel_x, float texel_y) {
			const uint32_t width = std::max(target->width >> mip, 1u);
			const uint32_t height = std::max(target->height >> mip, 1u);
			PostRoot root {
				state.constants,
				{ },
				{ },
				{ texel_x, texel_y, static_cast<float>(width), static_cast<float>(height) },
			};
			for (uint32_t k = 0; k < 4; ++k) { root.inputs[k] = inputs[k] == kUnusedPostInput ? state.sky_index : inputs[k]; }
			roots.push_back(root);
			state.post_passes.push_back({ pipeline, target, mip });
		};

		append_pass(state.gtao_pipeline, { state.ambient_index, kUnusedPostInput, kUnusedPostInput, kUnusedPostInput }, &state.ao, 0, 0.0f, 0.0f);
		for (uint32_t i = 0; i < kBloomLevels; ++i) {
			const uint32_t above = i > 0 ? state.bloom_down_index[i - 1] : state.hdr_index;
			const uint32_t above_width = i > 0 ? std::max(state.bloom_down.width >> (i - 1), 1u) : state.hdr.width;
			const uint32_t above_height = i > 0 ? std::max(state.bloom_down.height >> (i - 1), 1u) : state.hdr.height;
			append_pass(state.down_pipeline, { above, kUnusedPostInput, kUnusedPostInput, kUnusedPostInput }, &state.bloom_down, i, 1.0f / static_cast<float>(above_width), 1.0f / static_cast<float>(above_height));
		}
		for (uint32_t i = kBloomLevels - 1; i-- > 0;) {
			const uint32_t below = i + 2 < kBloomLevels ? state.bloom_up_index[i + 1] : state.bloom_down_index[i + 1];
			const uint32_t below_width = std::max(state.bloom_down.width >> (i + 1), 1u);
			const uint32_t below_height = std::max(state.bloom_down.height >> (i + 1), 1u);
			append_pass(state.up_pipeline, { state.bloom_down_index[i], below, kUnusedPostInput, kUnusedPostInput }, &state.bloom_up[i & 1], i, 1.0f / static_cast<float>(below_width), 1.0f / static_cast<float>(below_height));
		}
		append_pass(state.composite_pipeline, { state.hdr_index, state.ambient_index, state.ao_index, state.bloom_up_index[0] }, &state.color, 0, 0.0f, 0.0f);
		state.post_roots = upload_gpu(state.queue, roots.data(), roots.size() * sizeof(PostRoot));

		NAB_ASSERT(!state.post_passes.empty(), "postprocess pass list must be non-empty");
		NAB_ASSERT(state.post_roots != nullptr, "uploaded postprocess roots buffer must be non-null");
	}

	static void record_cpu_driven(const Sponza& state, GpuCommandBuffer* command_buffer) {
		validate_invariants(state);
		NAB_ASSERT(!state.gpu_driven, "CPU-driven recording requires non-GPU-driven mode");
		NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");

		// Wait for last frame's shadow reads and depth writes before rendering the shadow map.
		gpuBarrier(command_buffer, STAGE_PIXEL_SHADER | STAGE_RASTER_DEPTH_OUT, STAGE_RASTER_COLOR_OUT | STAGE_RASTER_DEPTH_OUT);
		begin_shadow_pass(state, command_buffer);
		gpuSetPipeline(command_buffer, state.shadow_pipeline);
		for (const uint32_t draw_index : state.shadow_list) { draw_mesh(state, command_buffer, draw_index); }
		gpuEndRenderPass(command_buffer);

		// Render opaque geometry first, then switch to alpha-masked pipeline.
		gpuBarrier(command_buffer, STAGE_RASTER_COLOR_OUT, STAGE_PIXEL_SHADER);
		begin_main_pass(state, command_buffer);
		gpuSetPipeline(command_buffer, state.opaque_pipeline);
		bool masked = false;
		for (const uint32_t draw_index : state.main_list) {
			if (!masked && draw_index >= state.opaque_draws) {
				gpuSetPipeline(command_buffer, state.masked_pipeline);
				masked = true;
			}
			draw_mesh(state, command_buffer, draw_index);
		}
		finish_main_pass(state, command_buffer);
	}

	static void record_gpu_driven(const Sponza& state, GpuCommandBuffer* command_buffer) {
		validate_invariants(state);
		NAB_ASSERT(state.gpu_driven, "GPU-driven recording requires GPU-driven mode");
		NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");

		// Wait for last frame's draws before overwriting indirect argument buffers.
		gpuBarrier(command_buffer, STAGE_VERTEX_SHADER, STAGE_COMPUTE);
		gpuSetPipeline(command_buffer, state.cull_pipeline);
		gpuDispatch(command_buffer, state.cull_root, { state.cull_groups, 1, 1 });
		// STAGE_ALL preserves VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT in no-api/vulkan.
		gpuBarrier(command_buffer, STAGE_COMPUTE, STAGE_ALL, HAZARD_DRAW_ARGUMENTS);

		gpuBarrier(command_buffer, STAGE_PIXEL_SHADER | STAGE_RASTER_DEPTH_OUT, STAGE_RASTER_COLOR_OUT | STAGE_RASTER_DEPTH_OUT);
		begin_shadow_pass(state, command_buffer);
		gpuSetPipeline(command_buffer, state.gpu_shadow_pipeline);
		gpuDrawIndexedInstancedIndirect(command_buffer, state.draw_root, state.draw_root, state.indices, state.shadow_args);
		gpuEndRenderPass(command_buffer);

		gpuBarrier(command_buffer, STAGE_RASTER_COLOR_OUT, STAGE_PIXEL_SHADER);
		begin_main_pass(state, command_buffer);
		gpuSetPipeline(command_buffer, state.gpu_opaque_pipeline);
		if (state.opaque_args != nullptr) { gpuDrawIndexedInstancedIndirect(command_buffer, state.draw_root, state.draw_root, state.indices, state.opaque_args); }
		gpuSetPipeline(command_buffer, state.gpu_masked_pipeline);
		if (state.masked_args != nullptr) { gpuDrawIndexedInstancedIndirect(command_buffer, state.draw_root, state.draw_root, state.indices, state.masked_args); }
		finish_main_pass(state, command_buffer);
	}

	static void begin_shadow_pass(const Sponza& state, GpuCommandBuffer* command_buffer) {
		NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");
		validate_invariants(state.shadow_color);
		validate_invariants(state.shadow_depth);

		const GpuColorAttachment color_attachment {
			.texture = state.shadow_color.texture,
			.loadOp = LOAD_OP_CLEAR,
			.storeOp = STORE_OP_STORE,
			.clearValue = { 1, 1, 1, 1 },
		};
		GpuRenderPassDesc descriptor { .colorAttachments = { &color_attachment, 1 } };
		descriptor.depthAttachment = {
			true,
			{
				.texture = state.shadow_depth.texture,
				.loadOp = LOAD_OP_CLEAR,
				.storeOp = STORE_OP_DONT_CARE,
				.clearValue = 1.0f,
			},
		};
		gpuBeginRenderPass(command_buffer, descriptor);
	}

	static void begin_main_pass(const Sponza& state, GpuCommandBuffer* command_buffer) {
		NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");
		validate_invariants(state.hdr);
		validate_invariants(state.ambient);
		validate_invariants(state.depth);

		// Resolve multisampled radiance and ambient targets, or write directly at 1x MSAA.
		const bool use_msaa = state.config.samples > 1;
		const STORE_OP store_op = use_msaa ? STORE_OP_DONT_CARE : STORE_OP_STORE;
		GpuTexture* hdr_target = use_msaa ? state.hdr_msaa.texture : state.hdr.texture;
		GpuTexture* hdr_resolve = use_msaa ? state.hdr.texture : nullptr;
		GpuTexture* ambient_target = use_msaa ? state.ambient_msaa.texture : state.ambient.texture;
		GpuTexture* ambient_resolve = use_msaa ? state.ambient.texture : nullptr;
		const std::array<GpuColorAttachment, 2> color_attachments = { {
			{
				.texture = hdr_target,
				.resolveTexture = hdr_resolve,
				.loadOp = LOAD_OP_CLEAR,
				.storeOp = store_op,
				.clearValue = { 0, 0, 0, 1 },
			},
			{
				.texture = ambient_target,
				.resolveTexture = ambient_resolve,
				.loadOp = LOAD_OP_CLEAR,
				.storeOp = store_op,
				.clearValue = { 0, 0, 0, 1 },
			},
		} };
		GpuRenderPassDesc descriptor { .colorAttachments = { color_attachments.data(), color_attachments.size() } };
		descriptor.depthAttachment = {
			true,
			{
				.texture = state.depth.texture,
				.loadOp = LOAD_OP_CLEAR,
				.storeOp = STORE_OP_DONT_CARE,
				.clearValue = 1.0f,
			},
		};
		gpuBeginRenderPass(command_buffer, descriptor);
	}

	static void finish_main_pass(const Sponza& state, GpuCommandBuffer* command_buffer) {
		NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");
		NAB_ASSERT(!state.post_passes.empty(), "postprocess pass list must be non-empty");

		// Draw the sky behind geometry, end the main pass, then run all postprocess passes.
		gpuSetPipeline(command_buffer, state.sky_pipeline);
		gpuSetDepthStencilState(command_buffer, state.sky_depth_state);
		gpuDrawIndexedInstanced(command_buffer, state.pass_roots, state.pass_roots, state.fullscreen_indices, 3, 1);
		gpuEndRenderPass(command_buffer);

		for (size_t i = 0; i < state.post_passes.size(); ++i) {
			gpuBarrier(command_buffer, STAGE_RASTER_COLOR_OUT | STAGE_PIXEL_SHADER, STAGE_PIXEL_SHADER | STAGE_RASTER_COLOR_OUT);
			const GpuColorAttachment color_attachment {
				.texture = state.post_passes[i].target->texture,
				.mipLevel = state.post_passes[i].mip,
				.loadOp = LOAD_OP_DONT_CARE,
				.storeOp = STORE_OP_STORE,
			};
			gpuBeginRenderPass(command_buffer, GpuRenderPassDesc { .colorAttachments = { &color_attachment, 1 } });
			gpuSetPipeline(command_buffer, state.post_passes[i].pipeline);
			gpu* root = state.post_roots + i * sizeof(PostRoot);
			gpuDrawIndexedInstanced(command_buffer, root, root, state.fullscreen_indices, 3, 1);
			gpuEndRenderPass(command_buffer);
		}
	}

	static void draw_mesh(const Sponza& state, GpuCommandBuffer* command_buffer, uint32_t draw_index) {
		NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");
		NAB_ASSERT(draw_index < state.draws.size(), "scene draw index out of range");
		NAB_ASSERT(state.roots != nullptr, "CPU-driven draw requires per-draw roots");

		gpu* root = state.roots + static_cast<size_t>(draw_index) * sizeof(SponzaRoot);
		gpu* index_pointer = state.indices + static_cast<size_t>(state.draws[draw_index].first_index) * sizeof(uint32_t);
		gpuDrawIndexedInstanced(command_buffer, root, root, index_pointer, state.draws[draw_index].index_count, 1);
	}

	static void release_sponza_resources(Sponza& state) {
		NAB_ASSERT(state.queue != nullptr, "scene queue must be non-null during teardown");

		gpuWaitIdleEXT(state.queue);
		const std::array<GpuPipeline**, 12> pipelines = {
			&state.shadow_pipeline,
			&state.opaque_pipeline,
			&state.masked_pipeline,
			&state.sky_pipeline,
			&state.gtao_pipeline,
			&state.down_pipeline,
			&state.up_pipeline,
			&state.composite_pipeline,
			&state.cull_pipeline,
			&state.gpu_shadow_pipeline,
			&state.gpu_opaque_pipeline,
			&state.gpu_masked_pipeline,
		};
		for (GpuPipeline** pipeline : pipelines) {
			if (*pipeline != nullptr) {
				gpuFreePipeline(state.queue, *pipeline);
				*pipeline = nullptr;
			}
		}
		for (GpuDepthStencilState** depth_state : { &state.depth_state, &state.sky_depth_state }) {
			if (*depth_state != nullptr) {
				gpuFreeDepthStencilState(state.queue, *depth_state);
				*depth_state = nullptr;
			}
		}
		const std::array<Texture*, 13> single_textures = {
			&state.sky,
			&state.hdr,
			&state.hdr_msaa,
			&state.ambient,
			&state.ambient_msaa,
			&state.ao,
			&state.bloom_down,
			&state.bloom_up[0],
			&state.bloom_up[1],
			&state.shadow_color,
			&state.shadow_depth,
			&state.color,
			&state.depth,
		};
		for (Texture* texture : single_textures) { free_texture(state.queue, *texture); }
		for (Texture& texture : state.textures) { free_texture(state.queue, texture); }
		state.textures.clear();
		release_sponza_buffers(state);

		NAB_ASSERT(state.textures.empty(), "released scene texture list must be empty");
		NAB_ASSERT(state.vertices == nullptr, "released scene vertex buffer must be null");
	}

	static void release_sponza_buffers(Sponza& state) {
		NAB_ASSERT(state.queue != nullptr, "scene queue must be non-null during buffer teardown");

		const std::array<gpu**, 15> buffers = {
			&state.vertices,
			&state.indices,
			&state.constants,
			&state.materials,
			&state.roots,
			&state.pass_roots,
			&state.post_roots,
			&state.fullscreen_indices,
			&state.cull_draws,
			&state.draw_materials,
			&state.cull_root,
			&state.draw_root,
			&state.shadow_args,
			&state.opaque_args,
			&state.masked_args,
		};
		for (gpu** allocation : buffers) {
			if (*allocation != nullptr) {
				gpuFree(state.queue, *allocation);
				*allocation = nullptr;
			}
		}
		for (void* pointer : state.owned) {
			if (pointer != nullptr) { gpuFree(state.queue, pointer); }
		}
		state.owned.clear();
		state.heap = nullptr;

		NAB_ASSERT(state.owned.empty(), "released scene owned host allocations must be empty");
		NAB_ASSERT(state.heap == nullptr, "released scene descriptor heap pointer must be null");
	}

	static void validate_invariants(const Sponza& state) {
		noapi::validate_invariants(state.context);
		noapi::validate_invariants(state.frames);
		noapi::validate_invariants(state.color);
		noapi::validate_invariants(state.depth);
		noapi::validate_invariants(state.shadow_color);
		noapi::validate_invariants(state.shadow_depth);
		NAB_ASSERT(state.queue == state.context.queue, "scene queue must match context queue");
		NAB_ASSERT(state.vertices != nullptr, "scene vertex buffer must be allocated");
		NAB_ASSERT(state.indices != nullptr, "scene index buffer must be allocated");
		NAB_ASSERT(state.heap != nullptr, "scene descriptor heap must be allocated");
		NAB_ASSERT(state.depth_state != nullptr, "scene depth stencil state must be created");
		NAB_ASSERT(state.sky_depth_state != nullptr, "sky depth stencil state must be created");
		NAB_ASSERT(!state.post_passes.empty(), "postprocess pass list must be populated");
		NAB_ASSERT(state.gpu_driven || state.shadow_pipeline != nullptr, "CPU-driven mode requires shadow pipeline");
		NAB_ASSERT(!state.gpu_driven || state.cull_pipeline != nullptr, "GPU-driven mode requires cull pipeline");
	}

} // namespace nab::noapi
