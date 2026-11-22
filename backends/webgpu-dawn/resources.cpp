// Raw WebGPU (Dawn) create_destroy, transfer and pipeline_create.
//
// create_destroy: wgpuDeviceCreateBuffer / wgpuDeviceCreateTexture + wgpuTextureCreateView, then
// destroy and release.
// transfer: WebGPU's own paths -- wgpuQueueWriteBuffer for an upload (Dawn stages it internally), a
// copy into a MapRead buffer and wgpuBufferMapAsync for a readback -- waited on in full.
// pipeline_create: wgpuDeviceCreateShaderModule from WGSL and wgpuDeviceCreate*Pipeline with the salt
// as override constant 0, then release. Dawn deduplicates identical shader modules and pipelines,
// which the warm case hits and the cold case, with a new constant each frame, cannot.

#include "context.h"

#include <nab/tests/common.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/pipeline_create.h>
#include <nab/tests/transfer.h>

#include <pipeline_create_cs.h>
#include <pipeline_create_fs.h>
#include <pipeline_create_vs.h>

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace nab::dawn {

namespace {

constexpr WGPUBufferUsage kStorage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc;
constexpr WGPUTextureUsage kTexture = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;

class CreateDestroy final : public Test {
public:
	CreateDestroy(wgpudev::Device& device, const Params& params) : dev_(device), cfg_(create_destroy::parse(params)) {
		buffers_.resize(cfg_.count);
		textures_.resize(cfg_.count);
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		if(cfg_.texture) {
			for(auto& t: textures_) t = create_texture(dev_, cfg_.edge, cfg_.edge, kTexture);
			for(auto& t: textures_) destroy(t);
		} else {
			WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
			desc.usage = kStorage | WGPUBufferUsage_CopyDst;
			desc.size = cfg_.bytes;
			for(auto& b: buffers_) b = wgpuDeviceCreateBuffer(dev_.device, &desc);
			for(auto& b: buffers_) {
				wgpuBufferDestroy(b);
				wgpuBufferRelease(b);
			}
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		auto data = create_destroy::pattern(cfg_);
		if(cfg_.texture) {
			auto t = create_texture(dev_, cfg_.edge, cfg_.edge, kTexture);
			write_texture(dev_, t, data.data());
			auto out = read_texture(dev_, t);
			destroy(t);
			return words_image(out.rgba.data(), out.rgba.size());
		}
		WGPUBuffer b = create_buffer(dev_, cfg_.bytes, kStorage, data.data());
		auto out = read_buffer(dev_, b, cfg_.bytes);
		wgpuBufferRelease(b);
		return words_image(out.data(), out.size());
	}

private:
	wgpudev::Device& dev_;
	create_destroy::Config cfg_;
	std::vector<WGPUBuffer> buffers_;
	std::vector<Texture> textures_;
};

class Transfer final : public Test {
public:
	Transfer(wgpudev::Device& device, const Params& params) : dev_(device), cfg_(transfer::parse(params)), host_(transfer::pattern(cfg_)) {
		if(cfg_.upload) {
			device_ = create_buffer(dev_, cfg_.bytes, kStorage);
		} else {
			device_ = create_buffer(dev_, cfg_.bytes, kStorage, host_.data());
			std::fill(host_.begin(), host_.end(), 0u);
			WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
			desc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
			desc.size = cfg_.bytes;
			readback_ = wgpuDeviceCreateBuffer(dev_.device, &desc);
		}
		wait_idle(dev_);
	}

	~Transfer() override {
		wait_idle(dev_);
		wgpuBufferRelease(device_);
		if(readback_) wgpuBufferRelease(readback_);
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		if(cfg_.upload) {
			wgpuQueueWriteBuffer(dev_.queue, device_, 0, host_.data(), cfg_.bytes);
			wait_idle(dev_);
		} else {
			WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(dev_.device, nullptr);
			wgpuCommandEncoderCopyBufferToBuffer(encoder, device_, 0, readback_, 0, cfg_.bytes);
			WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
			wgpuCommandEncoderRelease(encoder);
			wgpuQueueSubmit(dev_.queue, 1, &commands);
			wgpuCommandBufferRelease(commands);
			map_read(dev_, readback_, host_.data(), cfg_.bytes);
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		wgpudev::check_errors(dev_);
		if(!cfg_.upload) return words_image(host_.data(), cfg_.bytes);
		auto out = read_buffer(dev_, device_, cfg_.bytes);
		return words_image(out.data(), out.size());
	}

private:
	wgpudev::Device& dev_;
	transfer::Config cfg_;
	std::vector<uint32_t> host_;
	WGPUBuffer device_ = nullptr, readback_ = nullptr;
};

class PipelineCreate final : public Test {
public:
	PipelineCreate(wgpudev::Device& device, const Params& params) : dev_(device), cfg_(pipeline_create::parse(params)) {
		WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
		entry.binding = 0;
		entry.visibility = WGPUShaderStage_Compute;
		entry.buffer.type = WGPUBufferBindingType_Storage;
		WGPUBindGroupLayoutDescriptor group_desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		group_desc.entryCount = cfg_.graphics ? 0 : 1;
		group_desc.entries = &entry;
		group_layout_ = wgpuDeviceCreateBindGroupLayout(dev_.device, &group_desc);
		WGPUPipelineLayoutDescriptor layout_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layout_desc.bindGroupLayoutCount = 1;
		layout_desc.bindGroupLayouts = &group_layout_;
		layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &layout_desc);
	}

	~PipelineCreate() override {
		wait_idle(dev_);
		wgpuPipelineLayoutRelease(layout_);
		wgpuBindGroupLayoutRelease(group_layout_);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		uint32_t salt = pipeline_create::salt(cfg_, index);
		auto t0 = std::chrono::steady_clock::now();
		if(cfg_.graphics) wgpuRenderPipelineRelease(create_graphics(salt));
		else wgpuComputePipelineRelease(create_compute(salt));
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		nab::Image out;
		WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(dev_.device, nullptr);
		if(cfg_.graphics) {
			auto pipeline = create_graphics(0);
			auto target = create_texture(dev_, pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge,
				WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc);
			WGPURenderPassEncoder pass = begin_pass(encoder, target.view);
			wgpuRenderPassEncoderSetPipeline(pass, pipeline);
			wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
			wgpuRenderPassEncoderEnd(pass);
			wgpuRenderPassEncoderRelease(pass);
			submit(encoder);
			out = read_texture(dev_, target);
			destroy(target);
			wgpuRenderPipelineRelease(pipeline);
		} else {
			auto pipeline = create_compute(0);
			WGPUBuffer buffer = create_buffer(dev_, pipeline_create::kComputeWords * 4, kStorage);
			WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
			entry.binding = 0;
			entry.buffer = buffer;
			WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			desc.layout = group_layout_;
			desc.entryCount = 1;
			desc.entries = &entry;
			WGPUBindGroup group = wgpuDeviceCreateBindGroup(dev_.device, &desc);
			WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
			wgpuComputePassEncoderSetPipeline(pass, pipeline);
			wgpuComputePassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
			wgpuComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1);
			wgpuComputePassEncoderEnd(pass);
			wgpuComputePassEncoderRelease(pass);
			submit(encoder);
			auto bytes = read_buffer(dev_, buffer, pipeline_create::kComputeWords * 4);
			out = words_image(bytes.data(), bytes.size());
			wgpuBindGroupRelease(group);
			wgpuBufferRelease(buffer);
			wgpuComputePipelineRelease(pipeline);
		}
		return out;
	}

private:
	void submit(WGPUCommandEncoder encoder) {
		WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		wgpuCommandEncoderRelease(encoder);
		wgpuQueueSubmit(dev_.queue, 1, &commands);
		wgpuCommandBufferRelease(commands);
	}

	WGPUComputePipeline create_compute(uint32_t salt) {
		WGPUShaderModule module = create_shader(dev_, text(pipeline_create_cs));
		WGPUConstantEntry constant = WGPU_CONSTANT_ENTRY_INIT;
		constant.key = {"0", 1};
		constant.value = (double)salt;
		WGPUComputePipelineDescriptor desc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
		desc.layout = layout_;
		desc.compute.module = module;
		desc.compute.constantCount = 1;
		desc.compute.constants = &constant;
		WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(dev_.device, &desc);
		wgpuShaderModuleRelease(module);
		if(!pipeline) throw std::runtime_error("wgpuDeviceCreateComputePipeline failed");
		return pipeline;
	}

	WGPURenderPipeline create_graphics(uint32_t salt) {
		WGPUShaderModule vs = create_shader(dev_, text(pipeline_create_vs));
		WGPUShaderModule fs = create_shader(dev_, text(pipeline_create_fs));
		WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
		target.format = WGPUTextureFormat_RGBA8Unorm;
		WGPUConstantEntry constant = WGPU_CONSTANT_ENTRY_INIT;
		constant.key = {"0", 1};
		constant.value = (double)salt;
		WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
		fragment.module = fs;
		fragment.targetCount = 1;
		fragment.targets = &target;
		fragment.constantCount = 1;
		fragment.constants = &constant;
		WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		desc.layout = layout_;
		desc.vertex.module = vs;
		desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
		desc.fragment = &fragment;
		WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(dev_.device, &desc);
		wgpuShaderModuleRelease(vs);
		wgpuShaderModuleRelease(fs);
		if(!pipeline) throw std::runtime_error("wgpuDeviceCreateRenderPipeline failed");
		return pipeline;
	}

	wgpudev::Device& dev_;
	pipeline_create::Config cfg_;
	WGPUBindGroupLayout group_layout_ = nullptr;
	WGPUPipelineLayout layout_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_create_destroy(wgpudev::Device& device, const Params& params) {
	return std::make_unique<CreateDestroy>(device, params);
}

std::unique_ptr<Test> create_transfer(wgpudev::Device& device, const Params& params) {
	return std::make_unique<Transfer>(device, params);
}

std::unique_ptr<Test> create_pipeline_create(wgpudev::Device& device, const Params& params) {
	return std::make_unique<PipelineCreate>(device, params);
}

}  // namespace nab::dawn
