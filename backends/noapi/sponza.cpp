// no-api sponza (harness/include/nab/tests/sponza.h), shared by no-api/Vulkan and no-api/WebGPU,
// written the way no-api's samples draw meshes: vertices and indices in MEMORY_GPU, every texture in
// one heap, and per draw a root pointer to a small struct of pointers (its first vertex, the frame's
// constants, its material) passed as both vertex and fragment data, with the index pointer offset
// to its first index. Mips are made with gpuGenerateMipmapsEXT; Bistro's compressed textures have
// every level copied in with gpuCopyToTexture instead.
//
// Bistro's gpu variant (nab/tests/bistro.h) is the same frame recorded no-api's GPU-driven way: a
// gpuDispatch culls every draw into three argument arrays, each its own allocation, since
// gpuDrawIndexedInstancedIndirect draws every struct to the end of one; then a single
// gpuDrawIndexedInstancedIndirect per array, all sharing one root pointer. Textures were in the
// heap already, so the fragment shader only has to look up its draw's material.

#include "common.h"

#include <nab/ktx2.h>
#include <nab/tests/bistro.h>
#include <nab/tests/sponza.h>

#include <nab_common_src.h>
#include <scene_common_src.h>
#include <scene_noapi_src.h>
#include <sponza_noapi_src.h>
#include <bistro_cull_noapi_src.h>
#include <bistro_common_src.h>
#include <bistro_noapi_src.h>
#include <post_common_src.h>
#include <post_noapi_src.h>

#include <chrono>
#include <cstring>
#include <format>
#include <map>
#include <stdexcept>

namespace nab::noapi {

namespace {

// Must match SponzaRoot in shaders/sponza_noapi.slang
struct SponzaRoot {
	gpu* vertices;
	gpu* frame;
	gpu* material;
	uint32_t shadow_map;  // the radiance target, for the composite
	uint32_t sky;
};
static_assert(sizeof(SponzaRoot) == 32);

constexpr const char* kVertex = R"slang(
import noapi;
import sponza_noapi;
[shader("vertex")]
SceneVaryings vertexMain(uint vertex : SV_VertexID) { return sponzaVertex(vertex); }
)slang";

constexpr const char* kShadowVertex = R"slang(
import noapi;
import sponza_noapi;
[shader("vertex")]
float4 vertexMain(uint vertex : SV_VertexID) : SV_Position { return sponzaShadowVertex(vertex); }
)slang";

constexpr const char* kShadowFragment = R"slang(
import noapi;
import sponza_noapi;
[shader("fragment")]
float4 fragmentMain(float4 position : SV_Position) : SV_Target { return scenePackDepth(position.z); }
)slang";

constexpr const char* kOpaqueFragment = R"slang(
import noapi;
import sponza_noapi;
[shader("fragment")]
SceneOutput fragmentMain(SceneVaryings v) { return sponzaFragment(v, false); }
)slang";

constexpr const char* kFullscreenVertex = R"slang(
import noapi;
import sponza_noapi;
[shader("vertex")]
SceneFullscreen vertexMain(uint vertex : SV_VertexID) { return sceneFullscreenVertex(vertex); }
)slang";

constexpr const char* kSkyFragment = R"slang(
import noapi;
import sponza_noapi;
[shader("fragment")]
SceneOutput fragmentMain(SceneFullscreen v) { return sponzaSky(v.ndc); }
)slang";

// The passes after the main one (shaders/post_noapi.slang), each a fullscreen triangle with its own root
constexpr const char* kPostVertex = R"slang(
import noapi;
import post_noapi;
[shader("vertex")]
SceneFullscreen vertexMain(uint vertex : SV_VertexID) { return sceneFullscreenVertex(vertex); }
)slang";

constexpr const char* kGtaoFragment = R"slang(
import noapi;
import post_noapi;
[shader("fragment")]
float4 fragmentMain(SceneFullscreen v) : SV_Target { return postGtaoPass(v.ndc); }
)slang";

constexpr const char* kBloomDownFragment = R"slang(
import noapi;
import post_noapi;
[shader("fragment")]
float4 fragmentMain(SceneFullscreen v) : SV_Target { return postBloomDownPass(v.ndc); }
)slang";

constexpr const char* kBloomUpFragment = R"slang(
import noapi;
import post_noapi;
[shader("fragment")]
float4 fragmentMain(SceneFullscreen v) : SV_Target { return postBloomUpPass(v.ndc); }
)slang";

constexpr const char* kCompositeFragment = R"slang(
import noapi;
import post_noapi;
[shader("fragment")]
float4 fragmentMain(SceneFullscreen v) : SV_Target { return postCompositePass(v.ndc); }
)slang";

constexpr uint32_t kBloomLevels = 6;

// Must match PostRoot in shaders/post_noapi.slang
struct PostRoot {
	gpu* frame;
	uint32_t padding[2];
	uint32_t inputs[4];  // heap indices
	float params[4];
};
static_assert(sizeof(PostRoot) == 48);

constexpr GpuSamplerDesc kLinearClamp{
	.address_mode_u = ADDRESS_MODE_CLAMP,
	.address_mode_v = ADDRESS_MODE_CLAMP,
	.address_mode_w = ADDRESS_MODE_CLAMP,
	.mag_filter = FILTER_LINEAR,
	.min_filter = FILTER_LINEAR,
	.mip_filter = FILTER_NEAREST,
};

constexpr const char* kMaskedFragment = R"slang(
import noapi;
import sponza_noapi;
[shader("fragment")]
SceneOutput fragmentMain(SceneVaryings v) { return sponzaFragment(v, true); }
)slang";

// Must match CullRoot and BistroRoot in shaders/bistro_noapi.slang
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

constexpr const char* kCull = R"slang(
import noapi;
import bistro_cull_noapi;
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { bistroCull(id.x); }
)slang";

constexpr const char* kBistroVertex = R"slang(
import noapi;
import bistro_noapi;
[shader("vertex")]
BistroVaryings vertexMain(uint vertex : SV_VulkanVertexID, uint instance : SV_VulkanInstanceID) { return bistroDrawVertex(vertex, instance); }
)slang";

constexpr const char* kBistroShadowVertex = R"slang(
import noapi;
import bistro_noapi;
[shader("vertex")]
float4 vertexMain(uint vertex : SV_VulkanVertexID) : SV_Position { return bistroShadowDrawVertex(vertex); }
)slang";

constexpr const char* kBistroOpaqueFragment = R"slang(
import noapi;
import bistro_noapi;
[shader("fragment")]
SceneOutput fragmentMain(float4 position : SV_Position, float3 world : WORLDPOS, float3 normal : NORMAL, float4 tangent : TANGENT, float2 uv : TEXCOORD0,
	nointerpolation uint draw : TEXCOORD1) { return bistroFragment(bistroPoint(position, world, normal, tangent, uv), draw, false); }
)slang";

constexpr const char* kBistroMaskedFragment = R"slang(
import noapi;
import bistro_noapi;
[shader("fragment")]
SceneOutput fragmentMain(float4 position : SV_Position, float3 world : WORLDPOS, float3 normal : NORMAL, float4 tangent : TANGENT, float2 uv : TEXCOORD0,
	nointerpolation uint draw : TEXCOORD1) { return bistroFragment(bistroPoint(position, world, normal, tangent, uv), draw, true); }
)slang";

constexpr GpuSamplerDesc kMaterialSampler{
	.address_mode_u = ADDRESS_MODE_REPEAT,
	.address_mode_v = ADDRESS_MODE_REPEAT,
	.address_mode_w = ADDRESS_MODE_REPEAT,
	.mag_filter = FILTER_LINEAR,
	.min_filter = FILTER_LINEAR,
	.mip_filter = FILTER_LINEAR,
	.max_anisotropy = sponza::kMaxAnisotropy,
};

// KTX2 names its formats by VkFormat; mapped explicitly to no-api FORMATs
FORMAT noapi_format(uint32_t vk_format) {
	switch(vk_format) {
	case 97: return FORMAT_RGBA16_FLOAT;  // VK_FORMAT_R16G16B16A16_SFLOAT, the sky
	case 133: return FORMAT_BC1_RGBA_UNORM;
	case 134: return FORMAT_BC1_RGBA_SRGB;
	case 135: return FORMAT_BC2_RGBA_UNORM;
	case 136: return FORMAT_BC2_RGBA_SRGB;
	case 137: return FORMAT_BC3_RGBA_UNORM;
	case 138: return FORMAT_BC3_RGBA_SRGB;
	case 139: return FORMAT_BC4_R_UNORM;
	case 140: return FORMAT_BC4_R_SNORM;
	case 141: return FORMAT_BC5_RG_UNORM;
	case 142: return FORMAT_BC5_RG_SNORM;
	case 143: return FORMAT_BC6H_RGB_UFLOAT;
	case 144: return FORMAT_BC6H_RGB_FLOAT;
	case 145: return FORMAT_BC7_RGBA_UNORM;
	case 146: return FORMAT_BC7_RGBA_SRGB;
	case 147: return FORMAT_ETC2_RGB8_UNORM;
	case 148: return FORMAT_ETC2_RGB8_SRGB;
	case 149: return FORMAT_ETC2_RGB8A1_UNORM;
	case 150: return FORMAT_ETC2_RGB8A1_SRGB;
	case 151: return FORMAT_ETC2_RGBA8_UNORM;
	case 152: return FORMAT_ETC2_RGBA8_SRGB;
	case 153: return FORMAT_EAC_R11_UNORM;
	case 154: return FORMAT_EAC_R11_SNORM;
	case 155: return FORMAT_EAC_RG11_UNORM;
	case 156: return FORMAT_EAC_RG11_SNORM;
	case 157: return FORMAT_ASTC_4X4_UNORM;
	case 158: return FORMAT_ASTC_4X4_SRGB;
	case 159: return FORMAT_ASTC_5X4_UNORM;
	case 160: return FORMAT_ASTC_5X4_SRGB;
	case 161: return FORMAT_ASTC_5X5_UNORM;
	case 162: return FORMAT_ASTC_5X5_SRGB;
	case 163: return FORMAT_ASTC_6X5_UNORM;
	case 164: return FORMAT_ASTC_6X5_SRGB;
	case 165: return FORMAT_ASTC_6X6_UNORM;
	case 166: return FORMAT_ASTC_6X6_SRGB;
	case 167: return FORMAT_ASTC_8X5_UNORM;
	case 168: return FORMAT_ASTC_8X5_SRGB;
	case 169: return FORMAT_ASTC_8X6_UNORM;
	case 170: return FORMAT_ASTC_8X6_SRGB;
	case 171: return FORMAT_ASTC_8X8_UNORM;
	case 172: return FORMAT_ASTC_8X8_SRGB;
	case 173: return FORMAT_ASTC_10X5_UNORM;
	case 174: return FORMAT_ASTC_10X5_SRGB;
	case 175: return FORMAT_ASTC_10X6_UNORM;
	case 176: return FORMAT_ASTC_10X6_SRGB;
	case 177: return FORMAT_ASTC_10X8_UNORM;
	case 178: return FORMAT_ASTC_10X8_SRGB;
	case 179: return FORMAT_ASTC_10X10_UNORM;
	case 180: return FORMAT_ASTC_10X10_SRGB;
	case 181: return FORMAT_ASTC_12X10_UNORM;
	case 182: return FORMAT_ASTC_12X10_SRGB;
	case 183: return FORMAT_ASTC_12X12_UNORM;
	case 184: return FORMAT_ASTC_12X12_SRGB;
	default: break;
	}
	throw std::runtime_error(std::format("no-api has no FORMAT for VkFormat {}", vk_format));
}

class Sponza final : public Test {
public:
	Sponza(Context& ctx, const Params& params, sponza::RasterScene which) : ctx_(ctx), q_(ctx.queue), cfg_(sponza::parse(params, which)), frames_(ctx) {
		gpu_driven_ = which == sponza::RasterScene::bistro && bistro::parse_variant(params) == bistro::Variant::gpu;
		cpu_culled_ = which == sponza::RasterScene::bistro && !gpu_driven_;
		if(gpu_driven_) require_indirect(ctx_);
		auto [scene, constants, sky] = sponza::load(which, cfg_);
		draws_ = scene.draws;
		opaque_ = scene.opaque_draws;
		frame_constants_ = constants;
		if(!gpu_driven_)
			for(uint32_t i = 0; i < draws_.size(); ++i) shadow_list_.push_back(i), main_list_.push_back(i);

		UploadBatch batch(q_);
		vertices_ = batch.add_buffer(scene.vertices.data(), scene.vertices.size() * sizeof(scene::Vertex));
		indices_ = batch.add_buffer(scene.indices.data(), scene.indices.size() * sizeof(uint32_t));
		constants_ = batch.add_buffer(&constants, sizeof constants);
		materials_ = batch.add_buffer(scene.materials.data(), scene.materials.size() * sizeof(scene::Material));

		for(auto& t: scene.textures) textures_.push_back(queue_texture(batch, t));
		sky_ = queue_texture(batch, sky);
		shadow_color_ = create(cfg_.shadow_size, cfg_.shadow_size, FORMAT_RGBA8_UNORM, (TEXTURE_USAGE_FLAGS)(USAGE_COLOR_ATTACHMENT | USAGE_SAMPLED));
		shadow_depth_ = create(cfg_.shadow_size, cfg_.shadow_size, FORMAT_D32_FLOAT, USAGE_DEPTH_STENCIL_ATTACHMENT);
		color_ = create_texture(q_, cfg_.width, cfg_.height, (TEXTURE_USAGE_FLAGS)(USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC));
		depth_ = create(cfg_.width, cfg_.height, FORMAT_D32_FLOAT, USAGE_DEPTH_STENCIL_ATTACHMENT, 1, cfg_.samples);
		if(cfg_.samples > 1) {  // at 1x the main pass renders straight into hdr_ and ambient_
			hdr_msaa_ = create(cfg_.width, cfg_.height, FORMAT_RGBA16_FLOAT, USAGE_COLOR_ATTACHMENT, 1, cfg_.samples);
			ambient_msaa_ = create(cfg_.width, cfg_.height, FORMAT_RGBA16_FLOAT, USAGE_COLOR_ATTACHMENT, 1, cfg_.samples);
		}
		const auto post_usage = (TEXTURE_USAGE_FLAGS)(USAGE_COLOR_ATTACHMENT | USAGE_SAMPLED);
		hdr_ = create(cfg_.width, cfg_.height, FORMAT_RGBA16_FLOAT, post_usage);
		ambient_ = create(cfg_.width, cfg_.height, FORMAT_RGBA16_FLOAT, post_usage);
		ao_ = create(cfg_.width, cfg_.height, FORMAT_RGBA8_UNORM, post_usage);
		const uint32_t bloom_w = std::max(cfg_.width >> 1, 1u), bloom_h = std::max(cfg_.height >> 1, 1u);
		bloom_down_ = create(bloom_w, bloom_h, FORMAT_RGBA16_FLOAT, post_usage, kBloomLevels);
		for(auto& t: bloom_up_) t = create(bloom_w, bloom_h, FORMAT_RGBA16_FLOAT, post_usage, kBloomLevels - 1);

		// The heap: the scene's textures at their scene index, then the shadow map, the sky, and what the passes after the main one read
		const uint32_t shadow_index = (uint32_t)textures_.size(), sky_index = shadow_index + 1;
		const uint32_t post_count = 3 + kBloomLevels + (kBloomLevels - 1);
		auto* heap = alloc_descriptor_heap(ctx_, sky_index + 1 + post_count);
		owned_.push_back(heap);
		for(uint32_t i = 0; i < shadow_index; ++i) heap[i] = gpuTextureViewDescriptor(q_, textures_[i].texture, GpuViewDesc{});
		heap[shadow_index] = gpuTextureViewDescriptor(q_, shadow_color_.texture, GpuViewDesc{});
		heap[sky_index] = gpuTextureViewDescriptor(q_, sky_.texture, GpuViewDesc{});
		uint32_t slot = sky_index + 1;
		auto add_view = [&](const Texture& tex, uint32_t mip = 0) {
			heap[slot] = gpuTextureViewDescriptor(q_, tex.texture, GpuViewDesc{.baseMip = static_cast<uint8_t>(mip), .mipCount = 1});
			return slot++;
		};
		sky_index_ = sky_index;
		hdr_index_ = add_view(hdr_);
		ambient_index_ = add_view(ambient_);
		ao_index_ = add_view(ao_);
		for(uint32_t i = 0; i < kBloomLevels; ++i) bloom_down_index_[i] = add_view(bloom_down_, i);
		for(uint32_t i = 0; i + 1 < kBloomLevels; ++i) bloom_up_index_[i] = add_view(bloom_up_[i & 1], i);
		heap_ = gpuHostToDevicePointer(q_, heap);
		gpuSyncMemoryEXT(q_, heap_);

		std::vector<SponzaRoot> roots;
		if(!gpu_driven_) {
			roots.resize(draws_.size());
			for(size_t i = 0; i < draws_.size(); ++i)
				roots[i] = {vertices_ + (size_t)draws_[i].vertex_offset * sizeof(scene::Vertex), constants_,
					materials_ + (size_t)draws_[i].material * sizeof(scene::Material), shadow_index, sky_index};
			roots_ = batch.add_buffer(roots.data(), roots.size() * sizeof(SponzaRoot));
		}
		const SponzaRoot sky_root{nullptr, constants_, nullptr, 0, sky_index};
		pass_roots_ = batch.add_buffer(&sky_root, sizeof sky_root);
		const uint32_t fullscreen[3] = {0, 1, 2};
		fullscreen_indices_ = batch.add_buffer(fullscreen, sizeof fullscreen);

		std::vector<bistro::CullDraw> cull_draws;
		std::vector<uint32_t> draw_materials;
		CullRoot cull_root_host{};
		BistroRoot draw_root_host{};
		if(gpu_driven_) {
			cull_draws = bistro::cull_draws(scene);
			const uint32_t n = (uint32_t)cull_draws.size(), opaque = scene.opaque_draws, masked = n - opaque;
			cull_draws_ = batch.add_buffer(cull_draws.data(), cull_draws.size() * sizeof(bistro::CullDraw));
			auto args = [&](uint32_t count) {
				if(!count) return (gpu*)nullptr;
				gpu* p = static_cast<gpu*>(gpuMalloc(q_, count * sizeof(bistro::DrawArgs), 16, MEMORY_GPU));
				if(!p) throw std::runtime_error("gpuMalloc(DrawArgs) failed");
				return p;
			};
			shadow_args_ = args(n), opaque_args_ = args(opaque), masked_args_ = args(masked);
			cull_root_host = {constants_, cull_draws_, shadow_args_, opaque_args_, masked_args_ ? masked_args_ : opaque_args_, n, 0};
			cull_root_ = batch.add_buffer(&cull_root_host, sizeof cull_root_host);
			draw_materials.reserve(cull_draws.size());
			for(auto& d: cull_draws) draw_materials.push_back(d.material);
			draw_materials_ = batch.add_buffer(draw_materials.data(), draw_materials.size() * sizeof(uint32_t));
			draw_root_host = {vertices_, constants_, materials_, draw_materials_, shadow_index, sky_index, {}};
			draw_root_ = batch.add_buffer(&draw_root_host, sizeof draw_root_host);
			cull_groups_ = (n + bistro::kCullGroupSize - 1) / bistro::kCullGroupSize;
		}
		batch.flush();

		// Register every Slang module up front before the first gpuCreate*Pipeline call so Slang's
		// session cache is built once instead of invalidated mid-setup
		add_module("nab_common", embedded(nab_common_src));
		add_module("scene_common", embedded(scene_common_src));
		add_module("scene_noapi", embedded(scene_noapi_src));
		add_module("sponza_noapi", embedded(sponza_noapi_src));
		add_module("post_common", embedded(post_common_src));
		add_module("post_noapi", embedded(post_noapi_src));
		if(gpu_driven_) {
			add_module("bistro_common", embedded(bistro_common_src));
			add_module("bistro_cull_noapi", embedded(bistro_cull_noapi_src));
			add_module("bistro_noapi", embedded(bistro_noapi_src));
		}

		GpuColorTarget color{.format = FORMAT_RGBA8_UNORM}, radiance{.format = FORMAT_RGBA16_FLOAT};
		GpuRasterDesc desc{.topology = TOPOLOGY_TRIANGLE_LIST, .cull = CULL_NONE, .depthFormat = FORMAT_D32_FLOAT, .colorTargets = {&color, 1}};
		GpuRasterDesc main_desc = desc;
		GpuColorTarget main_targets[2] = {radiance, radiance};  // the radiance, the ambient light and depth
		main_desc.colorTargets = {main_targets, 2};
		main_desc.sampleCount = (uint8_t)cfg_.samples;
		GpuRasterDesc composite_desc = desc;
		composite_desc.depthFormat = FORMAT_NONE;
		GpuRasterDesc bloom_desc = composite_desc;
		bloom_desc.colorTargets = {&radiance, 1};
		if(!gpu_driven_) {
			shadow_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kShadowVertex), slang_bytes(kShadowFragment), desc);
			opaque_pipeline_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kVertex), slang_bytes(kOpaqueFragment), main_desc);
			masked_pipeline_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kVertex), slang_bytes(kMaskedFragment), main_desc);
			if(!shadow_ || !opaque_pipeline_ || !masked_pipeline_)
				throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)");
		} else {
			cull_ = gpuCreateComputePipeline(q_, slang_bytes(kCull));
			gd_shadow_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kBistroShadowVertex), slang_bytes(kShadowFragment), desc);
			gd_opaque_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kBistroVertex), slang_bytes(kBistroOpaqueFragment), main_desc);
			gd_masked_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kBistroVertex), slang_bytes(kBistroMaskedFragment), main_desc);
			if(!cull_ || !gd_shadow_ || !gd_opaque_ || !gd_masked_)
				throw std::runtime_error(std::format("creating the GPU-driven pipelines failed (cull {}, shadow {}, opaque {}, masked {}; see the compiler diagnostics above)", !!cull_, !!gd_shadow_, !!gd_opaque_, !!gd_masked_));
		}
		sky_pipeline_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kFullscreenVertex), slang_bytes(kSkyFragment), main_desc);
		gtao_pipeline_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kPostVertex), slang_bytes(kGtaoFragment), composite_desc);
		down_pipeline_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kPostVertex), slang_bytes(kBloomDownFragment), bloom_desc);
		up_pipeline_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kPostVertex), slang_bytes(kBloomUpFragment), bloom_desc);
		composite_pipeline_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kPostVertex), slang_bytes(kCompositeFragment), composite_desc);
		if(!sky_pipeline_ || !gtao_pipeline_ || !down_pipeline_ || !up_pipeline_ || !composite_pipeline_)
			throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)");
		make_post_passes();
		depth_state_ = gpuCreateDepthStencilState(q_, {.depthMode = DEPTH_FLAGS(DEPTH_READ | DEPTH_WRITE), .depthTest = OP_LESS});
		sky_depth_state_ = gpuCreateDepthStencilState(q_, {.depthMode = DEPTH_READ, .depthTest = OP_LESS_EQUAL});
		check_errors(ctx_);
	}

	~Sponza() override {
		gpuWaitIdleEXT(q_);
		for(auto p: {shadow_, opaque_pipeline_, masked_pipeline_, sky_pipeline_, gtao_pipeline_, down_pipeline_, up_pipeline_, composite_pipeline_, cull_, gd_shadow_, gd_opaque_, gd_masked_})
			if(p) gpuFreePipeline(q_, p);
		for(auto d: {depth_state_, sky_depth_state_})
			if(d) gpuFreeDepthStencilState(q_, d);
		for(auto* t: {&sky_, &hdr_, &hdr_msaa_, &ambient_, &ambient_msaa_, &ao_, &bloom_down_, &bloom_up_[0], &bloom_up_[1]}) free_texture(q_, *t);
		for(auto& t: textures_) free_texture(q_, t);
		for(auto* t: {&shadow_color_, &shadow_depth_, &color_, &depth_}) free_texture(q_, *t);
		for(gpu* b: {vertices_, indices_, constants_, materials_, roots_, pass_roots_, post_roots_, fullscreen_indices_, cull_draws_, draw_materials_, cull_root_, draw_root_, shadow_args_, opaque_args_, masked_args_})
			if(b) gpuFree(q_, b);
		for(void* p: owned_) gpuFree(q_, p);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		if(cpu_culled_) bistro::cull_cpu(frame_constants_, draws_, shadow_list_, main_list_);
		GpuCommandBuffer* cmd = frames_.begin();
		gpuSetActiveTextureHeapPtr(cmd, heap_);
		const GpuSamplerDesc samplers[3] = {kMaterialSampler, kNearest, kLinearClamp};
		gpuSetEnabledSamplersEXT(cmd, {samplers, 3});
		gpuSetDepthStencilState(cmd, depth_state_);

		if(gpu_driven_) {
			record_gpu_driven(cmd);
			frames_.submit();
			result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
			frames_.submitted();
			return result;
		}

		// Shadow pass, after last frame's main pass read the shadow map and its depth buffer was last written
		gpuBarrier(cmd, (STAGE)(STAGE_PIXEL_SHADER | STAGE_RASTER_DEPTH_OUT), (STAGE)(STAGE_RASTER_COLOR_OUT | STAGE_RASTER_DEPTH_OUT));
		pass(cmd, shadow_color_, shadow_depth_, {1, 1, 1, 1});
		gpuSetPipeline(cmd, shadow_);
		for(uint32_t i: shadow_list_) draw(cmd, i);
		gpuEndRenderPass(cmd);

		// Main pass: opaque draws, then the alpha-masked ones
		gpuBarrier(cmd, STAGE_RASTER_COLOR_OUT, STAGE_PIXEL_SHADER);
		main_pass(cmd);
		gpuSetPipeline(cmd, opaque_pipeline_);
		bool masked = false;
		for(uint32_t i: main_list_) {
			if(!masked && i >= opaque_) gpuSetPipeline(cmd, masked_pipeline_), masked = true;
			draw(cmd, i);
		}
		finish_main_pass(cmd);
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		frames_.submitted();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }
	nab::Image readback() override { return read_texture(ctx_, color_); }

private:
	void record_gpu_driven(GpuCommandBuffer* cmd) {
		// Cull, once last frame's draws have read the arguments this overwrites
		gpuBarrier(cmd, STAGE_VERTEX_SHADER, STAGE_COMPUTE);
		gpuSetPipeline(cmd, cull_);
		gpuDispatch(cmd, cull_root_, {cull_groups_, 1, 1});
		// STAGE_ALL preserves VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT in no-api/vulkan (STAGE_VERTEX_SHADER strips it)
		gpuBarrier(cmd, STAGE_COMPUTE, STAGE_ALL, HAZARD_DRAW_ARGUMENTS);

		gpuBarrier(cmd, (STAGE)(STAGE_PIXEL_SHADER | STAGE_RASTER_DEPTH_OUT), (STAGE)(STAGE_RASTER_COLOR_OUT | STAGE_RASTER_DEPTH_OUT));
		pass(cmd, shadow_color_, shadow_depth_, {1, 1, 1, 1});
		gpuSetPipeline(cmd, gd_shadow_);
		gpuDrawIndexedInstancedIndirect(cmd, draw_root_, draw_root_, indices_, shadow_args_);
		gpuEndRenderPass(cmd);

		gpuBarrier(cmd, STAGE_RASTER_COLOR_OUT, STAGE_PIXEL_SHADER);
		main_pass(cmd);
		gpuSetPipeline(cmd, gd_opaque_);
		if(opaque_args_) gpuDrawIndexedInstancedIndirect(cmd, draw_root_, draw_root_, indices_, opaque_args_);
		gpuSetPipeline(cmd, gd_masked_);
		if(masked_args_) gpuDrawIndexedInstancedIndirect(cmd, draw_root_, draw_root_, indices_, masked_args_);
		finish_main_pass(cmd);
	}

	// Both targets multisampled and resolved (or at 1x written directly): the radiance, and the ambient light and depth
	void main_pass(GpuCommandBuffer* cmd) {
		const bool msaa = cfg_.samples > 1;
		GpuColorAttachment c[2] = {
			{.texture = msaa ? hdr_msaa_.texture : hdr_.texture, .resolveTexture = msaa ? hdr_.texture : nullptr, .loadOp = LOAD_OP_CLEAR,
				.storeOp = msaa ? STORE_OP_DONT_CARE : STORE_OP_STORE, .clearValue = {0, 0, 0, 1}},
			{.texture = msaa ? ambient_msaa_.texture : ambient_.texture, .resolveTexture = msaa ? ambient_.texture : nullptr, .loadOp = LOAD_OP_CLEAR,
				.storeOp = msaa ? STORE_OP_DONT_CARE : STORE_OP_STORE, .clearValue = {0, 0, 0, 1}},
		};
		GpuRenderPassDesc desc{.colorAttachments = {c, 2}};
		desc.depthAttachment = {true, {.texture = depth_.texture, .loadOp = LOAD_OP_CLEAR, .storeOp = STORE_OP_DONT_CARE, .clearValue = 1.0f}};
		gpuBeginRenderPass(cmd, desc);
	}

	// The passes after the main one, in order: GTAO, the bloom down chain, back up, the composite. An
	// input a pass doesn't read names the sky, which no pass renders to.
	void make_post_passes() {
		std::vector<PostRoot> roots;
		auto pass = [&](GpuPipeline* pipeline, std::array<uint32_t, 4> inputs, const Texture* target, uint32_t mip = 0, float tx = 0, float ty = 0) {
			const uint32_t w = std::max(target->width >> mip, 1u), h = std::max(target->height >> mip, 1u);
			PostRoot r{constants_, {}, {}, {tx, ty, float(w), float(h)}};
			for(uint32_t k = 0; k < 4; ++k) r.inputs[k] = inputs[k] == UINT32_MAX ? sky_index_ : inputs[k];
			roots.push_back(r);
			post_passes_.push_back({pipeline, target, mip});
		};
		pass(gtao_pipeline_, {ambient_index_, UINT32_MAX, UINT32_MAX, UINT32_MAX}, &ao_);
		for(uint32_t i = 0; i < kBloomLevels; ++i) {
			const uint32_t above = i ? bloom_down_index_[i - 1] : hdr_index_;
			const uint32_t aw = i ? std::max(bloom_down_.width >> (i - 1), 1u) : hdr_.width;
			const uint32_t ah = i ? std::max(bloom_down_.height >> (i - 1), 1u) : hdr_.height;
			pass(down_pipeline_, {above, UINT32_MAX, UINT32_MAX, UINT32_MAX}, &bloom_down_, i, 1.0f / aw, 1.0f / ah);
		}
		for(uint32_t i = kBloomLevels - 1; i-- > 0;) {
			const uint32_t below = i + 2 < kBloomLevels ? bloom_up_index_[i + 1] : bloom_down_index_[i + 1];
			const uint32_t bw = std::max(bloom_down_.width >> (i + 1), 1u), bh = std::max(bloom_down_.height >> (i + 1), 1u);
			pass(up_pipeline_, {bloom_down_index_[i], below, UINT32_MAX, UINT32_MAX}, &bloom_up_[i & 1], i, 1.0f / bw, 1.0f / bh);
		}
		pass(composite_pipeline_, {hdr_index_, ambient_index_, ao_index_, bloom_up_index_[0]}, &color_);
		post_roots_ = upload_gpu(q_, roots.data(), roots.size() * sizeof(PostRoot));
	}

	// The sky behind everything, then the passes after the main one
	void finish_main_pass(GpuCommandBuffer* cmd) {
		gpuSetPipeline(cmd, sky_pipeline_);
		gpuSetDepthStencilState(cmd, sky_depth_state_);
		gpuDrawIndexedInstanced(cmd, pass_roots_, pass_roots_, fullscreen_indices_, 3, 1);
		gpuEndRenderPass(cmd);

		for(size_t i = 0; i < post_passes_.size(); ++i) {
			gpuBarrier(cmd, (STAGE)(STAGE_RASTER_COLOR_OUT | STAGE_PIXEL_SHADER), (STAGE)(STAGE_PIXEL_SHADER | STAGE_RASTER_COLOR_OUT));
			GpuColorAttachment c{.texture = post_passes_[i].target->texture, .mipLevel = post_passes_[i].mip, .loadOp = LOAD_OP_DONT_CARE, .storeOp = STORE_OP_STORE};
			gpuBeginRenderPass(cmd, GpuRenderPassDesc{.colorAttachments = {&c, 1}});
			gpuSetPipeline(cmd, post_passes_[i].pipeline);
			gpu* root = post_roots_ + i * sizeof(PostRoot);
			gpuDrawIndexedInstanced(cmd, root, root, fullscreen_indices_, 3, 1);
			gpuEndRenderPass(cmd);
		}
	}

	void draw(GpuCommandBuffer* cmd, uint32_t i) {
		gpu* root = roots_ + (size_t)i * sizeof(SponzaRoot);
		gpuDrawIndexedInstanced(cmd, root, root, indices_ + (size_t)draws_[i].first_index * sizeof(uint32_t), draws_[i].index_count, 1);
	}

	// With `resolve`, the color is multisampled and averaged into it at the end
	static void pass(GpuCommandBuffer* cmd, const Texture& color, const Texture& depth, std::array<float, 4> clear, const Texture* resolve = nullptr) {
		GpuColorAttachment c{.texture = color.texture, .resolveTexture = resolve ? resolve->texture : nullptr, .loadOp = LOAD_OP_CLEAR,
			.storeOp = resolve ? STORE_OP_DONT_CARE : STORE_OP_STORE, .clearValue = {clear[0], clear[1], clear[2], clear[3]}};
		GpuRenderPassDesc desc{.colorAttachments = {&c, 1}};
		desc.depthAttachment = {true, {.texture = depth.texture, .loadOp = LOAD_OP_CLEAR, .storeOp = STORE_OP_DONT_CARE, .clearValue = 1.0f}};
		gpuBeginRenderPass(cmd, desc);
	}

	Texture create(uint32_t width, uint32_t height, FORMAT format, TEXTURE_USAGE_FLAGS usage, uint32_t mips = 1, uint32_t samples = 1) {
		Texture t;
		t.width = width;
		t.height = height;
		GpuTextureDesc desc{.type = TEXTURE_2D, .dimensions = {width, height, 1}, .mipCount = mips, .sampleCount = samples, .format = format, .usage = usage};
		t.memory = static_cast<gpu*>(gpuMalloc(q_, gpuTextureSizeAlign(q_, desc), MEMORY_TEXTURE));
		t.texture = t.memory ? gpuCreateTexture(q_, desc, t.memory) : nullptr;
		if(!t.texture) throw std::runtime_error(std::format("gpuCreateTexture failed for a {}x{} texture of format {} with {} mips and usage {:#x}", width, height, (int)format, mips, (unsigned)usage));
		return t;
	}

	// Creates a scene texture and queues its mip data onto the batched staging uploader
	Texture queue_texture(UploadBatch& batch, const scene::Texture& tex) {
		if(tex.compressed()) {
			const uint32_t mips = (uint32_t)tex.levels.size();
			const FORMAT format = noapi_format(tex.vk_format);
			GpuTextureDesc probe{.type = TEXTURE_2D, .dimensions = {tex.width, tex.height, 1}, .mipCount = mips, .format = format, .usage = USAGE_SAMPLED};
			if(gpuTextureSizeAlign(q_, probe).size == 0) throw Unsupported(std::format("device can't sample VkFormat {} textures", tex.vk_format));
			Texture t = create(tex.width, tex.height, format, (TEXTURE_USAGE_FLAGS)(USAGE_SAMPLED | USAGE_TRANSFER_DST), mips);
			for(uint32_t m = 0; m < mips; ++m)
				batch.add_texture(t, m, tex.levels[m].data(), tex.levels[m].size());
			return t;
		}
		const uint32_t mips = scene::mip_count(tex.width, tex.height);
		Texture t = create(tex.width, tex.height, FORMAT_RGBA8_UNORM, (TEXTURE_USAGE_FLAGS)(USAGE_SAMPLED | USAGE_TRANSFER_DST), mips);
		batch.add_texture(t, 0, tex.rgba.data(), tex.rgba.size(), mips > 1);
		return t;
	}

	Context& ctx_;
	GpuQueue* q_;
	sponza::Config cfg_;
	Frames frames_;
	std::vector<scene::Draw> draws_;
	uint32_t opaque_ = 0;
	std::vector<void*> owned_;
	gpu *vertices_ = nullptr, *indices_ = nullptr, *constants_ = nullptr, *materials_ = nullptr, *roots_ = nullptr, *heap_ = nullptr;
	std::vector<Texture> textures_;
	Texture shadow_color_, shadow_depth_, color_, depth_;
	GpuPipeline *shadow_ = nullptr, *opaque_pipeline_ = nullptr, *masked_pipeline_ = nullptr;
	// Every draw, or bistro's cpu variant's culled each frame
	bool cpu_culled_ = false;
	sponza::FrameConstants frame_constants_{};
	std::vector<uint32_t> shadow_list_, main_list_;
	// The gpu variant's
	bool gpu_driven_ = false;
	gpu *cull_draws_ = nullptr, *draw_materials_ = nullptr, *cull_root_ = nullptr, *draw_root_ = nullptr, *shadow_args_ = nullptr, *opaque_args_ = nullptr, *masked_args_ = nullptr;
	uint32_t cull_groups_ = 0;
	GpuPipeline *cull_ = nullptr, *gd_shadow_ = nullptr, *gd_opaque_ = nullptr, *gd_masked_ = nullptr;
	GpuDepthStencilState* depth_state_ = nullptr;
	Texture sky_, hdr_, hdr_msaa_, ambient_, ambient_msaa_, ao_;
	Texture bloom_down_, bloom_up_[2];  // one mip chain down; two ping-pong chains up so a pass never samples the texture it renders to
	uint32_t sky_index_ = 0, hdr_index_ = 0, ambient_index_ = 0, ao_index_ = 0;
	std::array<uint32_t, kBloomLevels> bloom_down_index_{};
	std::array<uint32_t, kBloomLevels - 1> bloom_up_index_{};
	struct PostPass {
		GpuPipeline* pipeline;
		const Texture* target;
		uint32_t mip;
	};
	std::vector<PostPass> post_passes_;
	gpu *pass_roots_ = nullptr, *post_roots_ = nullptr, *fullscreen_indices_ = nullptr;  // the sky's root, the post passes', in order
	GpuPipeline *sky_pipeline_ = nullptr, *gtao_pipeline_ = nullptr, *down_pipeline_ = nullptr, *up_pipeline_ = nullptr, *composite_pipeline_ = nullptr;
	GpuDepthStencilState* sky_depth_state_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_sponza(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params, sponza::RasterScene::sponza); }
std::unique_ptr<Test> create_bistro(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params, sponza::RasterScene::bistro); }

}  // namespace nab::noapi
