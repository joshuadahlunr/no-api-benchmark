// no-api create_destroy, transfer and pipeline_create, shared by no-api/Vulkan and no-api/WebGPU.
//
// create_destroy: a buffer is gpuMalloc(MEMORY_GPU) / gpuFree; a texture is gpuMalloc(MEMORY_TEXTURE)
// + gpuCreateTexture + a heap descriptor written with gpuTextureViewDescriptor (what sampling it
// takes, as a view does elsewhere), freed by gpuFree of its memory -- no-api has no other call.
// transfer: a persistent MEMORY_DEFAULT (upload) or MEMORY_READBACK (readback) allocation and
// gpuMemCpy to or from the MEMORY_GPU buffer, waited on through the submission semaphore.
// pipeline_create: gpuCreate*Pipeline from Slang source, which no-api compiles at runtime, and
// gpuFreePipeline. A cold frame's source differs by its salt constant; no-api keeps compiled code
// per source in memory, which a warm frame hits.

#include "common.h"

#include <nab/tests/common.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/pipeline_create.h>
#include <nab/tests/transfer.h>

#include <nab_common_src.h>
#include <postprocess_common_src.h>
#include <salted_common_src.h>

#include <chrono>
#include <cstring>
#include <format>
#include <stdexcept>

namespace nab::noapi {

namespace {

class CreateDestroy final : public Test {
public:
	CreateDestroy(Context& ctx, const Params& params) : ctx_(ctx), q_(ctx.queue), cfg_(create_destroy::parse(params)) {
		buffers_.resize(cfg_.count);
		textures_.resize(cfg_.count);
		if(cfg_.texture) {
			desc_ = {.type = TEXTURE_2D, .dimensions = {cfg_.edge, cfg_.edge, 1}, .format = FORMAT_RGBA8_UNORM,
				.usage = (TEXTURE_USAGE_FLAGS)(USAGE_SAMPLED | USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST)};
			desc_size_ = gpuTextureSizeAlign(q_, desc_);
			heap_ = alloc_descriptor_heap(ctx_, cfg_.count);
		}
	}

	~CreateDestroy() override {
		gpuWaitIdleEXT(q_);
		if(heap_) gpuFree(q_, heap_);
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		if(cfg_.texture) {
			for(uint32_t i = 0; i < cfg_.count; ++i) {
				auto& t = textures_[i];
				t.memory = static_cast<gpu*>(gpuMalloc(q_, desc_size_, MEMORY_TEXTURE));
				if(!t.memory) throw std::runtime_error("gpuMalloc(MEMORY_TEXTURE) failed");
				t.texture = gpuCreateTexture(q_, desc_, t.memory);
				if(!t.texture) throw std::runtime_error("gpuCreateTexture failed");
				heap_[i] = gpuTextureViewDescriptor(q_, t.texture, GpuViewDesc{});
			}
			// Reverse (LIFO) order avoids O(N^2) vector erase on textures_pending_initial_layout
			for(size_t i = textures_.size(); i-- > 0;) gpuFree(q_, textures_[i].memory);
		} else {
			for(auto& b: buffers_) {
				b = static_cast<gpu*>(gpuMalloc(q_, cfg_.bytes, 16, MEMORY_GPU));
				if(!b) throw std::runtime_error("gpuMalloc(MEMORY_GPU) failed");
			}
			for(size_t i = buffers_.size(); i-- > 0;) gpuFree(q_, buffers_[i]);
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		auto data = create_destroy::pattern(cfg_);
		if(cfg_.texture) {
			auto t = create_texture(q_, cfg_.edge, cfg_.edge, desc_.usage);
			upload_texture(q_, t, data.data());
			auto out = read_texture(ctx_, t);
			free_texture(q_, t);
			return words_image(out.rgba.data(), out.rgba.size());
		}
		gpu* b = upload_gpu(q_, data.data(), cfg_.bytes);
		auto out = read_memory(ctx_, b, cfg_.bytes);
		gpuFree(q_, b);
		return words_image(out.data(), out.size());
	}

private:
	Context& ctx_;
	GpuQueue* q_;
	create_destroy::Config cfg_;
	std::vector<gpu*> buffers_;
	std::vector<Texture> textures_;
	GpuTextureDescriptor* heap_ = nullptr;
	GpuTextureDesc desc_{};
	GpuTextureSizeAlign desc_size_{};
};

class Transfer final : public Test {
public:
	Transfer(Context& ctx, const Params& params) : ctx_(ctx), q_(ctx.queue), cfg_(transfer::parse(params)), host_(transfer::pattern(cfg_)) {
		if(cfg_.upload) {
			device_ = upload_gpu(q_, nullptr, cfg_.bytes);
			staging_ = gpuMalloc(q_, cfg_.bytes, 256, MEMORY_DEFAULT);
		} else {
			device_ = upload_gpu(q_, host_.data(), cfg_.bytes);
			std::fill(host_.begin(), host_.end(), 0u);
			staging_ = gpuMalloc(q_, cfg_.bytes, 256, MEMORY_READBACK);
		}
		if(!staging_) throw std::runtime_error("gpuMalloc failed");
		staging_gpu_ = gpuHostToDevicePointer(q_, staging_);
	}

	~Transfer() override {
		gpuWaitIdleEXT(q_);
		gpuFree(q_, staging_);
		gpuFree(q_, device_);
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		GpuCommandBuffer* cmd = gpuStartCommandRecording(q_);
		if(cfg_.upload) {
			std::memcpy(staging_, host_.data(), cfg_.bytes);
			gpuSyncMemoryEXT(cmd, staging_gpu_);  // a no-op except on WebGPU
			gpuMemCpy(cmd, device_, staging_gpu_, cfg_.bytes);
			gpuBarrier(cmd, STAGE_TRANSFER, STAGE_ALL);
		} else {
			gpuMemCpy(cmd, staging_gpu_, device_, cfg_.bytes);
			gpuSyncMemoryEXT(cmd, staging_gpu_);
		}
		wait(q_, submit_checked(q_, cmd));
		if(!cfg_.upload) std::memcpy(host_.data(), staging_, cfg_.bytes);
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		check_errors(ctx_);
		if(!cfg_.upload) return words_image(host_.data(), cfg_.bytes);
		auto out = read_memory(ctx_, device_, cfg_.bytes);
		return words_image(out.data(), out.size());
	}

private:
	Context& ctx_;
	GpuQueue* q_;
	transfer::Config cfg_;
	std::vector<uint32_t> host_;
	gpu* device_ = nullptr;
	void* staging_ = nullptr;
	gpu* staging_gpu_ = nullptr;
};

constexpr const char* kSaltedCompute = R"slang(
import noapi;
import salted_common;
static const uint kSalt = {}u;
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 t : SV_GroupThreadID) {{ gpuComputeData<uint>()[int(t.x)] = saltedComputeValue(t.x, kSalt); }}
)slang";

constexpr const char* kFullscreenVertex = R"slang(
import noapi;
import postprocess_common;
[shader("vertex")]
FullscreenVaryings vertexMain(uint vertex : SV_VertexID) { return fullscreenVertex(vertex); }
)slang";

constexpr const char* kSaltedFragment = R"slang(
import noapi;
import salted_common;
import postprocess_common;
static const uint kSalt = {}u;
[shader("fragment")]
float4 fragmentMain(FullscreenVaryings v) : SV_Target {{ return saltedColor(v.position, kSalt); }}
)slang";

class PipelineCreate final : public Test {
public:
	PipelineCreate(Context& ctx, const Params& params) : ctx_(ctx), q_(ctx.queue), cfg_(pipeline_create::parse(params)) {
		add_module("nab_common", embedded(nab_common_src));
		add_module("salted_common", embedded(salted_common_src));
		add_module("postprocess_common", embedded(postprocess_common_src));
		if constexpr(Context::kLazyGraphicsPipeline) {
			if(cfg_.graphics) {
				dummy_target_ = create_texture(q_, 1, 1, USAGE_COLOR_ATTACHMENT);
				const uint32_t indices[3] = {0, 1, 2};
				dummy_indices_ = upload_gpu(q_, indices, sizeof indices);
			}
		}
	}

	~PipelineCreate() override {
		if constexpr(Context::kLazyGraphicsPipeline) {
			if(dummy_target_.memory || dummy_indices_) {
				gpuWaitIdleEXT(q_);
				free_texture(q_, dummy_target_);
				if(dummy_indices_) gpuFree(q_, dummy_indices_);
			}
		}
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		// Writing the source is the application's business, as building a specialization constant is
		// for the other APIs, so it is done before the clock starts
		auto source = shader_source(pipeline_create::salt(cfg_, index));
		auto t0 = std::chrono::steady_clock::now();
		GpuPipeline* pipeline = create(source);
		if constexpr(Context::kLazyGraphicsPipeline) {
			if(cfg_.graphics) {
				// no-api/webgpu defers wgpuDeviceCreateRenderPipeline until the first draw; recording
				// a pass + draw and freeing the command buffer forces actual pipeline creation synchronously.
				GpuCommandBuffer* cmd = gpuStartCommandRecording(q_);
				GpuColorAttachment color{.texture = dummy_target_.texture, .loadOp = LOAD_OP_DONT_CARE, .storeOp = STORE_OP_DONT_CARE};
				GpuRenderPassDesc pass{.colorAttachments = {&color, 1}};
				gpuBeginRenderPass(cmd, pass);
				gpuSetPipeline(cmd, pipeline);
				gpuDrawIndexedInstanced(cmd, dummy_indices_, dummy_indices_, dummy_indices_, 3, 1);
				gpuEndRenderPass(cmd);
				gpuFreeCommandBuffer(cmd);
			}
		}
		gpuFreePipeline(q_, pipeline);
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		GpuPipeline* pipeline = create(shader_source(0));
		nab::Image out;
		GpuCommandBuffer* cmd = gpuStartCommandRecording(q_);
		if(cfg_.graphics) {
			const uint32_t edge = pipeline_create::kGraphicsEdge;
			auto target = create_texture(q_, edge, edge, (TEXTURE_USAGE_FLAGS)(USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_SRC));
			std::vector<void*> owned;
			const uint32_t indices[3] = {0, 1, 2};
			gpu* index_gpu = upload_default(q_, indices, sizeof indices, owned);
			GpuColorAttachment color{.texture = target.texture, .loadOp = LOAD_OP_CLEAR, .storeOp = STORE_OP_STORE, .clearValue = {0, 0, 0, 0}};
			GpuRenderPassDesc pass{.colorAttachments = {&color, 1}};
			gpuBeginRenderPass(cmd, pass);
			gpuSetPipeline(cmd, pipeline);
			gpuDrawIndexedInstanced(cmd, index_gpu, index_gpu, index_gpu, 3, 1);
			gpuEndRenderPass(cmd);
			wait(q_, submit_checked(q_, cmd));
			out = read_texture(ctx_, target);
			free_texture(q_, target);
			for(void* p: owned) gpuFree(q_, p);
		} else {
			gpu* output = upload_gpu(q_, nullptr, pipeline_create::kComputeWords * 4);
			gpuSetPipeline(cmd, pipeline);
			gpuDispatch(cmd, output, {1, 1, 1});
			wait(q_, submit_checked(q_, cmd));
			auto bytes = read_memory(ctx_, output, pipeline_create::kComputeWords * 4);
			out = words_image(bytes.data(), bytes.size());
			gpuFree(q_, output);
		}
		gpuFreePipeline(q_, pipeline);
		return out;
	}

private:
	std::string shader_source(uint32_t salt) {
		return std::vformat(cfg_.graphics ? kSaltedFragment : kSaltedCompute, std::make_format_args(salt));
	}

	GpuPipeline* create(const std::string& source) {
		GpuPipeline* pipeline;
		if(cfg_.graphics) {
			GpuColorTarget color{.format = FORMAT_RGBA8_UNORM};
			GpuRasterDesc desc{.topology = TOPOLOGY_TRIANGLE_LIST, .cull = CULL_NONE, .colorTargets = {&color, 1}};
			pipeline = gpuCreateGraphicsPipeline(q_, slang_bytes(kFullscreenVertex), slang_bytes(source), desc);
		} else {
			pipeline = gpuCreateComputePipeline(q_, slang_bytes(source));
		}
		if(!pipeline) throw std::runtime_error("pipeline creation failed (see the compiler diagnostics above)");
		return pipeline;
	}

	Context& ctx_;
	GpuQueue* q_;
	pipeline_create::Config cfg_;
	Texture dummy_target_{};
	gpu* dummy_indices_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_create_destroy(Context& ctx, const Params& params) {
	return std::make_unique<CreateDestroy>(ctx, params);
}

std::unique_ptr<Test> create_transfer(Context& ctx, const Params& params) {
	return std::make_unique<Transfer>(ctx, params);
}

std::unique_ptr<Test> create_pipeline_create(Context& ctx, const Params& params) {
	return std::make_unique<PipelineCreate>(ctx, params);
}

}  // namespace nab::noapi
