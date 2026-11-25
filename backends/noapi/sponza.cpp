// no-api sponza (harness/include/nab/tests/sponza.h), shared by no-api/Vulkan and no-api/WebGPU,
// written the way no-api's samples draw meshes: vertices and indices in MEMORY_GPU, every texture in
// one heap, and per draw a root pointer to a small struct of pointers (its first vertex, the frame's
// constants, its material) passed as both vertex and fragment data, with the index pointer offset
// to its first index. Mips are made with gpuGenerateMipmapsEXT.

#include "common.h"

#include <nab/tests/sponza.h>

#include <nab_common_src.h>
#include <scene_common_src.h>
#include <sponza_noapi_src.h>

#include <chrono>
#include <cstring>
#include <format>
#include <stdexcept>

namespace nab::noapi {

namespace {

// Must match SponzaRoot in shaders/sponza_noapi.slang
struct SponzaRoot {
	gpu* vertices;
	gpu* frame;
	gpu* material;
	uint32_t shadow_map;
	uint32_t padding;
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
float4 fragmentMain(SceneVaryings v) : SV_Target { return sponzaFragment(v, false); }
)slang";

constexpr const char* kMaskedFragment = R"slang(
import noapi;
import sponza_noapi;
[shader("fragment")]
float4 fragmentMain(SceneVaryings v) : SV_Target { return sponzaFragment(v, true); }
)slang";

constexpr GpuSamplerDesc kMaterialSampler{
	.address_mode_u = ADDRESS_MODE_REPEAT,
	.address_mode_v = ADDRESS_MODE_REPEAT,
	.address_mode_w = ADDRESS_MODE_REPEAT,
	.mag_filter = FILTER_LINEAR,
	.min_filter = FILTER_LINEAR,
	.mip_filter = FILTER_LINEAR,
};

class Sponza final : public Test {
public:
	Sponza(Context& ctx, const Params& params) : ctx_(ctx), q_(ctx.queue), cfg_(sponza::parse(params)), frames_(ctx) {
		auto scene = sponza::load();
		draws_ = scene.draws;
		opaque_ = scene.opaque_draws;
		auto constants = sponza::frame_constants(scene, cfg_);

		vertices_ = upload_gpu(q_, scene.vertices.data(), scene.vertices.size() * sizeof(scene::Vertex));
		indices_ = upload_gpu(q_, scene.indices.data(), scene.indices.size() * sizeof(uint32_t));
		constants_ = upload_gpu(q_, &constants, sizeof constants);
		materials_ = upload_gpu(q_, scene.materials.data(), scene.materials.size() * sizeof(scene::Material));

		for(auto& t: scene.textures) textures_.push_back(upload_texture(t));
		shadow_color_ = create(sponza::kShadowSize, sponza::kShadowSize, FORMAT_RGBA8_UNORM, (TEXTURE_USAGE_FLAGS)(USAGE_COLOR_ATTACHMENT | USAGE_SAMPLED));
		shadow_depth_ = create(sponza::kShadowSize, sponza::kShadowSize, FORMAT_D32_FLOAT, USAGE_DEPTH_STENCIL_ATTACHMENT);
		color_ = create_texture(q_, cfg_.width, cfg_.height, (TEXTURE_USAGE_FLAGS)(USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC));
		depth_ = create(cfg_.width, cfg_.height, FORMAT_D32_FLOAT, USAGE_DEPTH_STENCIL_ATTACHMENT);

		// The heap: the scene's textures at their scene index, then the shadow map
		const uint32_t shadow_index = (uint32_t)textures_.size();
		auto* heap = gpuMalloc<GpuTextureDescriptor>(q_, shadow_index + 1, MEMORY_DESCRIPTOR_HEAP);
		owned_.push_back(heap);
		for(uint32_t i = 0; i < shadow_index; ++i) heap[i] = gpuTextureViewDescriptor(q_, textures_[i].texture, GpuViewDesc{});
		heap[shadow_index] = gpuTextureViewDescriptor(q_, shadow_color_.texture, GpuViewDesc{});
		heap_ = gpuHostToDevicePointer(q_, heap);
		gpuSyncMemoryEXT(q_, heap_);

		std::vector<SponzaRoot> roots(draws_.size());
		for(size_t i = 0; i < draws_.size(); ++i)
			roots[i] = {vertices_ + (size_t)draws_[i].vertex_offset * sizeof(scene::Vertex), constants_,
				materials_ + (size_t)draws_[i].material * sizeof(scene::Material), shadow_index, 0};
		roots_ = upload_gpu(q_, roots.data(), roots.size() * sizeof(SponzaRoot));

		add_module("nab_common", embedded(nab_common_src));
		add_module("scene_common", embedded(scene_common_src));
		add_module("sponza_noapi", embedded(sponza_noapi_src));
		GpuColorTarget color{.format = FORMAT_RGBA8_UNORM};
		GpuRasterDesc desc{.topology = TOPOLOGY_TRIANGLE_LIST, .cull = CULL_NONE, .depthFormat = FORMAT_D32_FLOAT, .colorTargets = {&color, 1}};
		shadow_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kShadowVertex), slang_bytes(kShadowFragment), desc);
		opaque_pipeline_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kVertex), slang_bytes(kOpaqueFragment), desc);
		masked_pipeline_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kVertex), slang_bytes(kMaskedFragment), desc);
		if(!shadow_ || !opaque_pipeline_ || !masked_pipeline_) throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)");
		depth_state_ = gpuCreateDepthStencilState(q_, {.depthMode = DEPTH_FLAGS(DEPTH_READ | DEPTH_WRITE), .depthTest = OP_LESS});
		check_errors(ctx_);
	}

	~Sponza() override {
		gpuWaitIdleEXT(q_);
		for(auto p: {shadow_, opaque_pipeline_, masked_pipeline_})
			if(p) gpuFreePipeline(q_, p);
		if(depth_state_) gpuFreeDepthStencilState(q_, depth_state_);
		for(auto& t: textures_) free_texture(q_, t);
		for(auto* t: {&shadow_color_, &shadow_depth_, &color_, &depth_}) free_texture(q_, *t);
		for(gpu* b: {vertices_, indices_, constants_, materials_, roots_}) gpuFree(q_, b);
		for(void* p: owned_) gpuFree(q_, p);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		GpuCommandBuffer* cmd = frames_.begin();
		gpuSetActiveTextureHeapPtr(cmd, heap_);
		const GpuSamplerDesc samplers[2] = {kMaterialSampler, kNearest};
		gpuSetEnabledSamplersEXT(cmd, {samplers, 2});
		gpuSetDepthStencilState(cmd, depth_state_);

		// Shadow pass, after last frame's main pass read the shadow map and its depth buffer was last written
		gpuBarrier(cmd, (STAGE)(STAGE_PIXEL_SHADER | STAGE_RASTER_DEPTH_OUT), (STAGE)(STAGE_RASTER_COLOR_OUT | STAGE_RASTER_DEPTH_OUT));
		pass(cmd, shadow_color_, shadow_depth_, {1, 1, 1, 1});
		gpuSetPipeline(cmd, shadow_);
		for(uint32_t i = 0; i < draws_.size(); ++i) draw(cmd, i);
		gpuEndRenderPass(cmd);

		// Main pass: opaque draws, then the alpha-masked ones
		gpuBarrier(cmd, STAGE_RASTER_COLOR_OUT, STAGE_PIXEL_SHADER);
		pass(cmd, color_, depth_, {0.5f, 0.6f, 0.75f, 1});
		gpuSetPipeline(cmd, opaque_pipeline_);
		for(uint32_t i = 0; i < draws_.size(); ++i) {
			if(i == opaque_) gpuSetPipeline(cmd, masked_pipeline_);
			draw(cmd, i);
		}
		gpuEndRenderPass(cmd);
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		frames_.submitted();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }
	nab::Image readback() override { return read_texture(ctx_, color_); }

private:
	void draw(GpuCommandBuffer* cmd, uint32_t i) {
		gpu* root = roots_ + (size_t)i * sizeof(SponzaRoot);
		gpuDrawIndexedInstanced(cmd, root, root, indices_ + (size_t)draws_[i].first_index * sizeof(uint32_t), draws_[i].index_count, 1);
	}

	static void pass(GpuCommandBuffer* cmd, const Texture& color, const Texture& depth, std::array<float, 4> clear) {
		GpuColorAttachment c{.texture = color.texture, .loadOp = LOAD_OP_CLEAR, .storeOp = STORE_OP_STORE,
			.clearValue = {clear[0], clear[1], clear[2], clear[3]}};
		GpuRenderPassDesc desc{.colorAttachments = {&c, 1}};
		desc.depthAttachment = {true, {.texture = depth.texture, .loadOp = LOAD_OP_CLEAR, .storeOp = STORE_OP_DONT_CARE, .clearValue = 1.0f}};
		gpuBeginRenderPass(cmd, desc);
	}

	Texture create(uint32_t width, uint32_t height, FORMAT format, TEXTURE_USAGE_FLAGS usage, uint32_t mips = 1) {
		Texture t;
		t.width = width;
		t.height = height;
		GpuTextureDesc desc{.type = TEXTURE_2D, .dimensions = {width, height, 1}, .mipCount = mips, .format = format, .usage = usage};
		t.memory = static_cast<gpu*>(gpuMalloc(q_, gpuTextureSizeAlign(q_, desc), MEMORY_TEXTURE));
		t.texture = t.memory ? gpuCreateTexture(q_, desc, t.memory) : nullptr;
		if(!t.texture) throw std::runtime_error(std::format("gpuCreateTexture failed for a {}x{} texture of format {} with {} mips and usage {:#x}", width, height, (int)format, mips, (unsigned)usage));
		return t;
	}

	// Mip 0 with gpuCopyToTexture, then the rest with gpuGenerateMipmapsEXT
	Texture upload_texture(const scene::Texture& tex) {
		const uint32_t mips = scene::mip_count(tex.width, tex.height);
		Texture t = create(tex.width, tex.height, FORMAT_RGBA8_UNORM, (TEXTURE_USAGE_FLAGS)(USAGE_SAMPLED | USAGE_TRANSFER_DST), mips);
		void* staging = gpuMalloc(q_, tex.rgba.size(), 256, MEMORY_DEFAULT);
		std::memcpy(staging, tex.rgba.data(), tex.rgba.size());
		gpu* staging_gpu = gpuHostToDevicePointer(q_, staging);
		GpuCommandBuffer* cmd = gpuStartCommandRecording(q_);
		gpuSyncMemoryEXT(cmd, staging_gpu);
		gpuCopyToTexture(cmd, t.memory, staging_gpu, t.texture);
		gpuBarrier(cmd, STAGE_TRANSFER, STAGE_ALL);
		gpuGenerateMipmapsEXT(cmd, t.texture);
		gpuBarrier(cmd, STAGE_ALL, STAGE_ALL);
		wait(q_, gpuSubmit(q_, {&cmd, 1}));
		gpuFree(q_, staging);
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
	GpuDepthStencilState* depth_state_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_sponza(Context& ctx, const Params& params) { return std::make_unique<Sponza>(ctx, params); }

}  // namespace nab::noapi
