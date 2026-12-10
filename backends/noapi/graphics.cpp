// no-api binding_changes and postprocess, shared by no-api/Vulkan and no-api/WebGPU.
//
// binding_changes: drawcalls' native path (a root pointer per draw) whose root data also carries the
// draw's texture as a heap index, so a texture switch costs nothing to record; a pipeline switch is
// gpuSetPipeline. The textures live in one heap set once per frame.
// postprocess: a render pass per pass; the pass's fragment root data names the target it samples by
// heap index, and a stage-only gpuBarrier separates passes.

#include "common.h"

#include <nab/tests/binding_changes.h>
#include <nab/tests/postprocess.h>

#include <binding_changes_noapi_src.h>
#include <drawcalls_common_src.h>
#include <drawcalls_noapi_src.h>
#include <nab_common_src.h>
#include <postprocess_common_src.h>
#include <postprocess_noapi_src.h>

#include <chrono>
#include <format>
#include <stdexcept>

namespace nab::noapi {

namespace {

// Must match BindingRoot in shaders/binding_changes_noapi.slang
struct BindingRoot {
	gpu* vertices;
	gpu* objects;
	uint32_t texture;
	uint32_t padding;
};
static_assert(sizeof(BindingRoot) == 24);

constexpr const char* kBindingVertex = R"slang(
import noapi;
import binding_changes_noapi;
[shader("vertex")]
DrawcallsVaryings vertexMain(uint vertex : SV_VertexID) {
	let root = *gpuVertexData<BindingRoot>();
	return drawcallsVertex(*root.objects, root.vertices[int(vertex)]);
}
)slang";

constexpr const char* kBindingFragment = R"slang(
import noapi;
import binding_changes_noapi;
static const uint kPipeline = {}u;
[shader("fragment")]
float4 fragmentMain(DrawcallsVaryings v) : SV_Target {{
	return bindingChangesColor(v.color, gpuFragmentData<BindingRoot>()[0].texture, kPipeline);
}}
)slang";

class BindingChanges final : public Test {
public:
	BindingChanges(Context& ctx, const Params& params) : ctx_(ctx), q_(ctx.queue), cfg_(binding_changes::parse(params)), frames_(ctx) {
		const auto& g = cfg_.grid;
		auto vertices_host = drawcalls::make_vertices(g);
		auto indices_host = drawcalls::make_indices();
		auto objects_host = drawcalls::make_objects(g);
		std::vector<std::vector<uint32_t>> texels(cfg_.distinct);
		std::vector<BindingRoot> roots(g.draws);

		auto* heap = alloc_descriptor_heap(ctx_, cfg_.distinct);
		owned_.push_back(heap);

		UploadBatch batch(q_);
		vertices_ = batch.add_buffer(vertices_host.data(), vertices_host.size() * sizeof(float));
		indices_ = batch.add_buffer(indices_host.data(), indices_host.size() * sizeof(uint32_t));
		objects_ = batch.add_buffer(objects_host.data(), objects_host.size() * sizeof(drawcalls::Object));
		for(uint32_t i = 0; i < g.draws; ++i)
			roots[i] = {vertices_ + (size_t)i * drawcalls::kVerticesPerDraw * 2 * sizeof(float), objects_ + (size_t)i * sizeof(drawcalls::Object),
				binding_changes::texture_of(cfg_, i), 0};
		roots_ = batch.add_buffer(roots.data(), roots.size() * sizeof(BindingRoot));

		for(uint32_t t = 0; t < cfg_.distinct; ++t) {
			auto texture = create_texture(q_, binding_changes::kTextureSize, binding_changes::kTextureSize, (TEXTURE_USAGE_FLAGS)(USAGE_SAMPLED | USAGE_TRANSFER_DST));
			texels[t] = binding_changes::make_texture(t);
			batch.add_texture(texture, 0, texels[t].data(), texels[t].size() * sizeof(uint32_t));
			heap[t] = gpuTextureViewDescriptor(q_, texture.texture, GpuViewDesc{});
			textures_.push_back(texture);
		}
		batch.flush();
		heap_ = gpuHostToDevicePointer(q_, heap);
		gpuSyncMemoryEXT(q_, heap_);
		target_ = create_texture(q_, g.width, g.height, (TEXTURE_USAGE_FLAGS)(USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC));

		add_module("nab_common", embedded(nab_common_src));
		add_module("drawcalls_common", embedded(drawcalls_common_src));
		add_module("drawcalls_noapi", embedded(drawcalls_noapi_src));
		add_module("binding_changes_noapi", embedded(binding_changes_noapi_src));
		GpuColorTarget color{.format = FORMAT_RGBA8_UNORM};
		GpuRasterDesc desc{.topology = TOPOLOGY_TRIANGLE_LIST, .cull = CULL_NONE, .colorTargets = {&color, 1}};
		for(uint32_t p = 0; p < cfg_.distinct; ++p) {
			auto fragment = std::vformat(kBindingFragment, std::make_format_args(p));
			GpuPipeline* pipeline = gpuCreateGraphicsPipeline(q_, slang_bytes(kBindingVertex), slang_bytes(fragment), desc);
			if(!pipeline) throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)");
			pipelines_.push_back(pipeline);
		}
		check_errors(ctx_);
	}

	~BindingChanges() override {
		gpuWaitIdleEXT(q_);
		for(auto p: pipelines_) gpuFreePipeline(q_, p);
		for(auto& t: textures_) free_texture(q_, t);
		free_texture(q_, target_);
		for(gpu* b: {vertices_, indices_, objects_, roots_})
			if(b) gpuFree(q_, b);
		for(void* p: owned_) gpuFree(q_, p);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		GpuCommandBuffer* cmd = frames_.begin();
		gpuSetActiveTextureHeapPtr(cmd, heap_);
		gpuSetEnabledSamplersEXT(cmd, {&kNearest, 1});
		GpuColorAttachment color{.texture = target_.texture, .loadOp = LOAD_OP_CLEAR, .storeOp = STORE_OP_STORE, .clearValue = {0, 0, 0, 0}};
		GpuRenderPassDesc pass{.colorAttachments = {&color, 1}};
		gpuBeginRenderPass(cmd, pass);
		uint32_t bound = UINT32_MAX;
		for(uint32_t i = 0; i < cfg_.grid.draws; ++i) {
			uint32_t p = binding_changes::pipeline_of(cfg_, i);
			if(p != bound) {
				gpuSetPipeline(cmd, pipelines_[p]);
				bound = p;
			}
			gpu* root = roots_ + (size_t)i * sizeof(BindingRoot);
			gpuDrawIndexedInstanced(cmd, root, root, indices_, drawcalls::kIndicesPerDraw, 1);
		}
		gpuEndRenderPass(cmd);
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		frames_.submitted();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }
	nab::Image readback() override { return read_texture(ctx_, target_); }

private:
	Context& ctx_;
	GpuQueue* q_;
	binding_changes::Config cfg_;
	Frames frames_;
	std::vector<void*> owned_;
	gpu* vertices_ = nullptr;
	gpu* indices_ = nullptr;
	gpu* objects_ = nullptr;
	gpu* roots_ = nullptr;
	gpu* heap_ = nullptr;
	std::vector<Texture> textures_;
	Texture target_;
	std::vector<GpuPipeline*> pipelines_;
};

// Must match PostRoot in shaders/postprocess_noapi.slang
struct PostRoot {
	uint32_t source, width, height, padding;
};

constexpr const char* kPostVertex = R"slang(
import noapi;
import postprocess_noapi;
[shader("vertex")]
FullscreenVaryings vertexMain(uint vertex : SV_VertexID) { return fullscreenVertex(vertex); }
)slang";

constexpr const char* kPostPattern = R"slang(
import noapi;
import postprocess_noapi;
[shader("fragment")]
float4 fragmentMain(FullscreenVaryings v) : SV_Target { return postPattern(v.position); }
)slang";

constexpr const char* kPostStep = R"slang(
import noapi;
import postprocess_noapi;
[shader("fragment")]
float4 fragmentMain(FullscreenVaryings v) : SV_Target { return postSampleStep(v.position); }
)slang";

class Postprocess final : public Test {
public:
	Postprocess(Context& ctx, const Params& params) : ctx_(ctx), q_(ctx.queue), cfg_(postprocess::parse(params)), frames_(ctx) {
		for(auto& t: targets_)
			t = create_texture(q_, cfg_.width, cfg_.height, (TEXTURE_USAGE_FLAGS)(USAGE_COLOR_ATTACHMENT | USAGE_SAMPLED | USAGE_TRANSFER_SRC));
		auto* heap = alloc_descriptor_heap(ctx_, 2);
		owned_.push_back(heap);
		for(uint32_t i = 0; i < 2; ++i) heap[i] = gpuTextureViewDescriptor(q_, targets_[i].texture, GpuViewDesc{});
		heap_ = gpuHostToDevicePointer(q_, heap);
		gpuSyncMemoryEXT(q_, heap_);
		const uint32_t indices[3] = {0, 1, 2};
		// Pass p samples target (p + 1) % 2, the one pass p - 1 wrote
		PostRoot roots[2] = {{1, cfg_.width, cfg_.height, 0}, {0, cfg_.width, cfg_.height, 0}};
		UploadBatch batch(q_);
		indices_ = batch.add_buffer(indices, sizeof indices);
		roots_ = batch.add_buffer(roots, sizeof roots);
		batch.flush();

		add_module("nab_common", embedded(nab_common_src));
		add_module("postprocess_common", embedded(postprocess_common_src));
		add_module("postprocess_noapi", embedded(postprocess_noapi_src));
		GpuColorTarget color{.format = FORMAT_RGBA8_UNORM};
		GpuRasterDesc desc{.topology = TOPOLOGY_TRIANGLE_LIST, .cull = CULL_NONE, .colorTargets = {&color, 1}};
		pattern_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kPostVertex), slang_bytes(kPostPattern), desc);
		step_ = gpuCreateGraphicsPipeline(q_, slang_bytes(kPostVertex), slang_bytes(kPostStep), desc);
		if(!pattern_ || !step_) throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)");
		check_errors(ctx_);
	}

	~Postprocess() override {
		gpuWaitIdleEXT(q_);
		if(pattern_) gpuFreePipeline(q_, pattern_);
		if(step_) gpuFreePipeline(q_, step_);
		for(auto& t: targets_) free_texture(q_, t);
		for(gpu* b: {indices_, roots_})
			if(b) gpuFree(q_, b);
		for(void* p: owned_) gpuFree(q_, p);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		GpuCommandBuffer* cmd = frames_.begin();
		gpuSetActiveTextureHeapPtr(cmd, heap_);
		gpuSetEnabledSamplersEXT(cmd, {&kNearest, 1});
		for(uint32_t p = 0; p < cfg_.passes; ++p) {
			const uint32_t dst = p % 2;
			// The pass reads what the last one wrote and overwrites what the one before that read
			gpuBarrier(cmd, (STAGE)(STAGE_RASTER_COLOR_OUT | STAGE_PIXEL_SHADER), (STAGE)(STAGE_PIXEL_SHADER | STAGE_RASTER_COLOR_OUT));
			GpuColorAttachment color{.texture = targets_[dst].texture, .loadOp = LOAD_OP_DONT_CARE, .storeOp = STORE_OP_STORE};
			GpuRenderPassDesc pass{.colorAttachments = {&color, 1}};
			gpuBeginRenderPass(cmd, pass);
			gpuSetPipeline(cmd, p == 0 ? pattern_ : step_);
			gpu* root = roots_ + dst * sizeof(PostRoot);
			gpuDrawIndexedInstanced(cmd, root, root, indices_, 3, 1);
			gpuEndRenderPass(cmd);
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		frames_.submitted();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }
	nab::Image readback() override { return read_texture(ctx_, targets_[postprocess::final_target(cfg_)]); }

private:
	Context& ctx_;
	GpuQueue* q_;
	postprocess::Config cfg_;
	Frames frames_;
	std::vector<void*> owned_;
	Texture targets_[2];
	gpu* heap_ = nullptr;
	gpu* indices_ = nullptr;
	gpu* roots_ = nullptr;
	GpuPipeline* pattern_ = nullptr;
	GpuPipeline* step_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_binding_changes(Context& ctx, const Params& params) {
	return std::make_unique<BindingChanges>(ctx, params);
}

std::unique_ptr<Test> create_postprocess(Context& ctx, const Params& params) {
	return std::make_unique<Postprocess>(ctx, params);
}

}  // namespace nab::noapi
