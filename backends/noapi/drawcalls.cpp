// no-api drawcalls, shared by no-api/Vulkan and no-api/WebGPU, so both rows run the same no-api
// code and differ only in the backend underneath. Each backend directory supplies noapi_backend.h:
// its Context (the GpuQueue), a FrameTimer for GPU timestamps, require_indirect() and check_errors().
//
// Written the way no-api's samples draw (test/0_basic.cpp): MEMORY_DEFAULT allocations written in
// place, one root pointer per draw, gpuDrawIndexedInstanced, one-shot command buffers from
// gpuStartCommandRecording, and frame pacing on the queue's submission timeline. Two frames in
// flight, like the raw baselines.
//
// Variants (see nab/tests/drawcalls.h):
//   native        a root pointer per draw, pointing at that draw's vertices and object
//   indirect      one gpuDrawIndexedInstancedIndirect over every draw, firstInstance as the object
//   push          unsupported: no-api has no push constants, the root pointer is its per-draw data
//   baseinstance  unsupported: no-api's direct draws take no firstInstance

#include "noapi_backend.h"

#include <nab/tests/drawcalls.h>

#include <drawcalls_common_src.h>
#include <drawcalls_fs_src.h>
#include <drawcalls_noapi_src.h>
#include <drawcalls_vs_indirect_src.h>
#include <drawcalls_vs_native_src.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace nab::noapi {

namespace {

constexpr uint32_t kFramesInFlight = 2;

template<size_t N>
GpuByteSpan source(const unsigned char (&text)[N]) { return {text, N}; }

template<size_t N>
GpuStringView source_view(const unsigned char (&text)[N]) { return {reinterpret_cast<const char*>(text), N}; }

// What a draw's root pointer points at; must match DrawRoot in shaders/drawcalls_noapi.slang
struct DrawRoot {
	gpu* vertices;
	gpu* objects;
};
static_assert(sizeof(DrawRoot) == 16);

class Drawcalls final : public Test {
public:
	Drawcalls(Context& ctx, const Params& params) : ctx_(ctx), q_(ctx.queue), cfg_(drawcalls::parse(params)) {
		if(cfg_.variant == "push")
			throw Unsupported("no-api has no push constants; its per-draw data is the root pointer (variant native)");
		if(cfg_.variant == "baseinstance")
			throw Unsupported("no-api's direct draws take no firstInstance");
		indirect_ = cfg_.variant == "indirect";
		if(indirect_) require_indirect(ctx_);

		create_buffers();
		create_pipeline();
		create_target();
		for(auto& f: frames_) f.timer = std::make_unique<FrameTimer>(ctx_);
		check_errors(ctx_);
	}

	~Drawcalls() override {
		gpuWaitIdleEXT(q_);
		frames_ = {};
		if(pipeline_) gpuFreePipeline(q_, pipeline_);
		// no-api has no call to destroy a GpuTexture; freeing its memory is all the samples do
		if(target_memory_) gpuFree(q_, target_memory_);
		for(void* p: allocations_) gpuFree(q_, p);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		auto& f = frames_[index % kFramesInFlight];
		if(f.pending) collect(f, result.gpu);

		auto t0 = std::chrono::steady_clock::now();

		GpuCommandBuffer* cmd = gpuStartCommandRecording(q_);
		f.timer->begin(cmd);  // timing only, see noapi_backend.h

		GpuColorAttachment color{
			.texture = target_,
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
		f.timer->end(cmd);
		f.submission = gpuSubmit(q_, {&cmd, 1});

		auto t1 = std::chrono::steady_clock::now();
		result.cpu_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
		f.timer->submitted();
		f.pending = true;
		f.frame = index;
		return result;
	}

	std::vector<GpuSample> drain() override {
		std::vector<GpuSample> out;
		std::array<FrameSlot*, kFramesInFlight> order{};
		for(uint32_t i = 0; i < kFramesInFlight; ++i) order[i] = &frames_[i];
		std::sort(order.begin(), order.end(), [](auto* a, auto* b) { return a->frame < b->frame; });
		for(auto* f: order)
			if(f->pending) collect(*f, out);
		return out;
	}

	nab::Image readback() override {
		gpuWaitIdleEXT(q_);
		const size_t size = (size_t)cfg_.width * cfg_.height * 4;
		auto* host = static_cast<uint8_t*>(gpuMalloc(q_, size, 16, MEMORY_READBACK));
		gpu* dest = gpuHostToDevicePointer(q_, host);

		GpuCommandBuffer* cmd = gpuStartCommandRecording(q_);
		gpuCopyFromTexture(cmd, dest, target_memory_, target_);
		gpuSyncMemoryEXT(cmd, dest);
		uint64_t submission = gpuSubmit(q_, {&cmd, 1});
		gpuWaitSemaphore(q_, gpuGetSubmissionSemaphoreEXT(q_), submission);

		nab::Image out;
		out.width = cfg_.width;
		out.height = cfg_.height;
		out.rgba.assign(host, host + size);
		gpuFree(q_, host);
		check_errors(ctx_);
		return out;
	}

private:
	struct FrameSlot {
		std::unique_ptr<FrameTimer> timer;
		uint64_t submission = 0;
		bool pending = false;
		uint64_t frame = 0;
	};

	void collect(FrameSlot& f, std::vector<GpuSample>& out) {
		gpuWaitSemaphore(q_, gpuGetSubmissionSemaphoreEXT(q_), f.submission);
		out.push_back({f.frame, f.timer->read_ns()});
		f.pending = false;
	}

	// CPU-mapped memory, written in place: what gpuMalloc hands out by default and what the samples use
	template<typename T>
	gpu* upload(const std::vector<T>& data) {
		T* host = gpuMalloc<T>(q_, data.size());
		std::memcpy(host, data.data(), data.size() * sizeof(T));
		allocations_.push_back(host);
		gpu* device = gpuHostToDevicePointer(q_, host);
		gpuSyncMemoryEXT(q_, device);
		return device;
	}

	void create_buffers() {
		vertices_ = upload(drawcalls::make_vertices(cfg_));
		indices_ = upload(drawcalls::make_indices());
		objects_ = upload(drawcalls::make_objects(cfg_));

		if(indirect_) {
			root_ = upload(std::vector<DrawRoot>{{vertices_, objects_}});
			// Every argument struct from this pointer to the end of its allocation is drawn, so the
			// allocation holds exactly one per draw
			args_ = upload(drawcalls::make_indirect(cfg_));
		} else {
			std::vector<DrawRoot> roots(cfg_.draws);
			for(uint32_t i = 0; i < cfg_.draws; ++i)
				roots[i] = {
					vertices_ + (size_t)i * drawcalls::kVerticesPerDraw * 2 * sizeof(float),
					objects_ + (size_t)i * sizeof(drawcalls::Object),
				};
			roots_ = upload(roots);
		}
	}

	void create_pipeline() {
		// Registering a module that is already registered replaces it, so this is safe per test
		gpuAddShaderModuleEXT("drawcalls_common", source_view(drawcalls_common_src));
		gpuAddShaderModuleEXT("drawcalls_noapi", source_view(drawcalls_noapi_src));

		GpuColorTarget target{.format = FORMAT_RGBA8_UNORM};
		GpuRasterDesc desc{
			.topology = TOPOLOGY_TRIANGLE_LIST,
			.cull = CULL_NONE,
			.colorTargets = {&target, 1},
		};
		pipeline_ = indirect_
			? gpuCreateGraphicsPipeline(q_, source(drawcalls_vs_indirect_src), source(drawcalls_fs_src), desc)
			: gpuCreateGraphicsPipeline(q_, source(drawcalls_vs_native_src), source(drawcalls_fs_src), desc);
		if(!pipeline_) throw std::runtime_error("gpuCreateGraphicsPipeline failed (see the compiler diagnostics above)");
	}

	void create_target() {
		GpuTextureDesc desc{
			.type = TEXTURE_2D,
			.dimensions = {cfg_.width, cfg_.height, 1},
			.format = FORMAT_RGBA8_UNORM,
			.usage = (TEXTURE_USAGE_FLAGS)(USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC),
		};
		target_memory_ = static_cast<gpu*>(gpuMalloc(q_, gpuTextureSizeAlign(q_, desc), MEMORY_TEXTURE));
		target_ = gpuCreateTexture(q_, desc, target_memory_);
		if(!target_) throw std::runtime_error("gpuCreateTexture failed");
	}

	Context& ctx_;
	GpuQueue* q_;
	drawcalls::Config cfg_;
	bool indirect_ = false;

	std::vector<void*> allocations_;  // host pointers of every MEMORY_DEFAULT allocation
	gpu* vertices_ = nullptr;
	gpu* indices_ = nullptr;
	gpu* objects_ = nullptr;
	gpu* roots_ = nullptr;  // native: one DrawRoot per draw
	gpu* root_ = nullptr;   // indirect: the one DrawRoot every draw shares
	gpu* args_ = nullptr;   // indirect: one DrawIndexedIndirect per draw

	GpuPipeline* pipeline_ = nullptr;
	GpuTexture* target_ = nullptr;
	gpu* target_memory_ = nullptr;
	std::array<FrameSlot, kFramesInFlight> frames_{};
};

}  // namespace

std::unique_ptr<Test> create_drawcalls(Context& ctx, const Params& params) {
	return std::make_unique<Drawcalls>(ctx, params);
}

}  // namespace nab::noapi
