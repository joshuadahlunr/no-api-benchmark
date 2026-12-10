// no-api drawcalls, shared by no-api/Vulkan and no-api/WebGPU, so both rows run the same no-api
// code and differ only in the backend underneath. Each backend directory supplies noapi_backend.h:
// its Context (the GpuQueue), a FrameTimer for GPU timestamps, require_indirect() and check_errors().
//
// Written idiomatically for no-api: static geometry/objects/roots in MEMORY_GPU, one root pointer
// per draw, gpuDrawIndexedInstanced, one-shot command buffers from gpuStartCommandRecording, and
// frame pacing on the queue's submission timeline. Two frames in flight, like the raw baselines.
//
// Variants (see nab/tests/drawcalls.h):
//   native        a root pointer per draw, pointing at that draw's vertices and object
//   indirect      one gpuDrawIndexedInstancedIndirect over every draw, firstInstance as the object
//   push          unsupported: no-api has no push constants, the root pointer is its per-draw data
//   baseinstance  unsupported: no-api's direct draws take no firstInstance

#include "common.h"

#include <nab/tests/drawcalls.h>

#include <drawcalls_common_src.h>
#include <drawcalls_fs_src.h>
#include <drawcalls_noapi_src.h>
#include <drawcalls_vs_indirect_src.h>
#include <drawcalls_vs_native_src.h>

#include <chrono>
#include <stdexcept>
#include <vector>

namespace nab::noapi {

namespace {

// What a draw's root pointer points at; must match DrawRoot in shaders/drawcalls_noapi.slang
struct DrawRoot {
	gpu* vertices;
	gpu* objects;
};
static_assert(sizeof(DrawRoot) == 16);

class Drawcalls final : public Test {
public:
	Drawcalls(Context& ctx, const Params& params) : ctx_(ctx), q_(ctx.queue), cfg_(drawcalls::parse(params)), frames_(ctx) {
		if(cfg_.variant == "push")
			throw Unsupported("no-api has no push constants; its per-draw data is the root pointer (variant native)");
		if(cfg_.variant == "baseinstance")
			throw Unsupported("no-api's direct draws take no firstInstance");
		indirect_ = cfg_.variant == "indirect";
		if(indirect_) require_indirect(ctx_);

		create_buffers();
		create_pipeline();
		target_ = create_texture(q_, cfg_.width, cfg_.height, (TEXTURE_USAGE_FLAGS)(USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC));
		check_errors(ctx_);
	}

	~Drawcalls() override {
		gpuWaitIdleEXT(q_);
		if(pipeline_) gpuFreePipeline(q_, pipeline_);
		free_texture(q_, target_);
		for(gpu* b: {vertices_, indices_, objects_, roots_, root_, args_})
			if(b) gpuFree(q_, b);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);

		auto t0 = std::chrono::steady_clock::now();

		GpuCommandBuffer* cmd = frames_.begin();
		GpuColorAttachment color{
			.texture = target_.texture,
			.loadOp = LOAD_OP_CLEAR,
			.storeOp = STORE_OP_STORE,
			.clearValue = {0, 0, 0, 0},  // drawcalls::kClearColor
		};
		GpuRenderPassDesc pass{.colorAttachments = {&color, 1}};
		gpuBeginRenderPass(cmd, pass);  // also sets the viewport and scissor to the whole target
		gpuSetPipeline(cmd, pipeline_);

		if(indirect_) {
			gpuDrawIndexedInstancedIndirect(cmd, root_, root_, indices_, args_);
		} else {
			const uint32_t n = cfg_.draws;
			for(uint32_t i = 0; i < n; ++i) {
				gpu* root = roots_ + (size_t)i * sizeof(DrawRoot);
				gpuDrawIndexedInstanced(cmd, root, root, indices_, drawcalls::kIndicesPerDraw, 1);
			}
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
	void create_buffers() {
		auto vertices = drawcalls::make_vertices(cfg_);
		auto indices = drawcalls::make_indices();
		auto objects = drawcalls::make_objects(cfg_);
		std::vector<drawcalls::DrawIndexedIndirect> indirect_cmds;
		std::vector<DrawRoot> roots;
		DrawRoot single_root{};

		UploadBatch batch(q_);
		vertices_ = batch.add_buffer(vertices.data(), vertices.size() * sizeof(float));
		indices_ = batch.add_buffer(indices.data(), indices.size() * sizeof(uint32_t));
		objects_ = batch.add_buffer(objects.data(), objects.size() * sizeof(drawcalls::Object));
		if(indirect_) {
			single_root = {vertices_, objects_};
			root_ = batch.add_buffer(&single_root, sizeof single_root);
			indirect_cmds = drawcalls::make_indirect(cfg_);
			// Every argument struct from this pointer to the end of its allocation is drawn, so the
			// allocation holds exactly one per draw
			args_ = batch.add_buffer(indirect_cmds.data(), indirect_cmds.size() * sizeof(drawcalls::DrawIndexedIndirect));
		} else {
			roots.resize(cfg_.draws);
			for(uint32_t i = 0; i < cfg_.draws; ++i)
				roots[i] = {
					vertices_ + (size_t)i * drawcalls::kVerticesPerDraw * 2 * sizeof(float),
					objects_ + (size_t)i * sizeof(drawcalls::Object),
				};
			roots_ = batch.add_buffer(roots.data(), roots.size() * sizeof(DrawRoot));
		}
		batch.flush();
	}

	void create_pipeline() {
		// Registering a module that is already registered replaces it, so this is safe per test
		add_module("drawcalls_common", embedded(drawcalls_common_src));
		add_module("drawcalls_noapi", embedded(drawcalls_noapi_src));

		GpuColorTarget target{.format = FORMAT_RGBA8_UNORM};
		GpuRasterDesc desc{
			.topology = TOPOLOGY_TRIANGLE_LIST,
			.cull = CULL_NONE,
			.colorTargets = {&target, 1},
		};
		pipeline_ = indirect_
			? gpuCreateGraphicsPipeline(q_, slang_bytes(embedded(drawcalls_vs_indirect_src)), slang_bytes(embedded(drawcalls_fs_src)), desc)
			: gpuCreateGraphicsPipeline(q_, slang_bytes(embedded(drawcalls_vs_native_src)), slang_bytes(embedded(drawcalls_fs_src)), desc);
		if(!pipeline_) throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)");
	}

	Context& ctx_;
	GpuQueue* q_;
	drawcalls::Config cfg_;
	Frames frames_;
	bool indirect_ = false;

	gpu* vertices_ = nullptr;
	gpu* indices_ = nullptr;
	gpu* objects_ = nullptr;
	gpu* roots_ = nullptr;  // native: one DrawRoot per draw
	gpu* root_ = nullptr;   // indirect: the one DrawRoot every draw shares
	gpu* args_ = nullptr;   // indirect: one DrawIndexedIndirect per draw

	GpuPipeline* pipeline_ = nullptr;
	Texture target_;
};

}  // namespace

std::unique_ptr<Test> create_drawcalls(Context& ctx, const Params& params) {
	return std::make_unique<Drawcalls>(ctx, params);
}

}  // namespace nab::noapi
