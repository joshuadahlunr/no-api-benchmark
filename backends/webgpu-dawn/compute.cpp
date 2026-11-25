// Raw WebGPU (Dawn) compute tests: dispatch_chain and the kernels, from the shared dispatch list in
// nab/tests/compute_plan.h.
//
// Written the way a WebGPU compute pipeline usually is: an explicit layout of four storage buffers
// (group 0) and a uniform at a dynamic offset for the parameters (group 1), a bind group per distinct
// binding configuration built at setup, and one compute pass per frame. WebGPU has no barriers: Dawn
// synchronizes between every pair of dispatches that touch the same writable buffer on its own, so
// a step's barrier_before has nothing to map to, and the independent dispatch_chain gets the same
// barriers the dependent one does.

#include "context.h"

#include <nab/tests/common.h>
#include <nab/tests/compute_plan.h>

#include <kernel_chainDependent.h>
#include <kernel_chainIndependent.h>
#include <kernel_reduceFinal.h>
#include <kernel_reducePartial.h>
#include <kernel_scanAdd.h>
#include <kernel_scanBlock.h>
#include <kernel_scanBlockInPlace.h>
#include <kernel_scanSums.h>
#include <kernel_sgemm.h>
#include <kernel_pathTrace.h>
#include <kernel_gptEmbed.h>
#include <kernel_gptLayerNorm.h>
#include <kernel_gptMatmul.h>
#include <kernel_gptMatvec.h>
#include <kernel_gptAttention.h>
#include <kernel_gptLogits.h>
#include <kernel_sortHistogram.h>
#include <kernel_sortScatter.h>

#include <chrono>
#include <cstring>
#include <map>
#include <stdexcept>

namespace nab::dawn {

namespace {

WGPUStringView kernel_wgsl(compute::Kernel k) {
	using K = compute::Kernel;
	switch(k) {
	case K::ChainDependent: return text(kernel_chainDependent);
	case K::ChainIndependent: return text(kernel_chainIndependent);
	case K::ReducePartial: return text(kernel_reducePartial);
	case K::ReduceFinal: return text(kernel_reduceFinal);
	case K::ScanBlock: return text(kernel_scanBlock);
	case K::ScanBlockInPlace: return text(kernel_scanBlockInPlace);
	case K::ScanSums: return text(kernel_scanSums);
	case K::ScanAdd: return text(kernel_scanAdd);
	case K::SortHistogram: return text(kernel_sortHistogram);
	case K::SortScatter: return text(kernel_sortScatter);
	case K::Sgemm: return text(kernel_sgemm);
	case K::PathTrace: return text(kernel_pathTrace);
	case K::GptEmbed: return text(kernel_gptEmbed);
	case K::GptLayerNorm: return text(kernel_gptLayerNorm);
	case K::GptMatmul: return text(kernel_gptMatmul);
	case K::GptMatvec: return text(kernel_gptMatvec);
	case K::GptAttention: return text(kernel_gptAttention);
	case K::GptLogits: return text(kernel_gptLogits);
	}
	throw std::logic_error("unknown kernel");
}

constexpr WGPUBufferUsage kStorage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc;

class Compute final : public Test {
public:
	Compute(wgpudev::Device& device, const std::string& test, const Params& params)
		: dev_(device), plan_(compute::plan(test, params)), frames_(device) {
		for(auto& b: plan_.buffers) buffers_.push_back(create_buffer(dev_, b.bytes, kStorage, b.init.empty() ? nullptr : b.init.data()));
		for(auto& d: dummies_) d = create_buffer(dev_, 256, kStorage);

		WGPUBindGroupLayoutEntry storage[compute::kSlots];
		for(uint32_t i = 0; i < compute::kSlots; ++i) {
			storage[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
			storage[i].binding = i;
			storage[i].visibility = WGPUShaderStage_Compute;
			storage[i].buffer.type = WGPUBufferBindingType_Storage;
		}
		WGPUBindGroupLayoutDescriptor storage_desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		storage_desc.entryCount = compute::kSlots;
		storage_desc.entries = storage;
		layouts_[0] = wgpuDeviceCreateBindGroupLayout(dev_.device, &storage_desc);

		WGPUBindGroupLayoutEntry uniform = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
		uniform.binding = 0;
		uniform.visibility = WGPUShaderStage_Compute;
		uniform.buffer.type = WGPUBufferBindingType_Uniform;
		uniform.buffer.hasDynamicOffset = true;
		uniform.buffer.minBindingSize = 16;
		WGPUBindGroupLayoutDescriptor uniform_desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		uniform_desc.entryCount = 1;
		uniform_desc.entries = &uniform;
		layouts_[1] = wgpuDeviceCreateBindGroupLayout(dev_.device, &uniform_desc);

		WGPUPipelineLayoutDescriptor layout_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layout_desc.bindGroupLayoutCount = 2;
		layout_desc.bindGroupLayouts = layouts_;
		layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &layout_desc);

		for(auto k: plan_.kernels) {
			WGPUShaderModule module = create_shader(dev_, kernel_wgsl(k));
			WGPUComputePipelineDescriptor desc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
			desc.layout = layout_;
			desc.compute.module = module;
			pipelines_[(int)k] = wgpuDeviceCreateComputePipeline(dev_.device, &desc);
			wgpuShaderModuleRelease(module);
			if(!pipelines_[(int)k]) throw std::runtime_error("wgpuDeviceCreateComputePipeline failed");
		}

		// Parameters: one 16-byte block per step at the uniform offset alignment
		stride_ = align_up(16, dev_.limits.minUniformBufferOffsetAlignment);
		std::vector<uint8_t> params_data(stride_ * plan_.steps.size());
		for(size_t i = 0; i < plan_.steps.size(); ++i) std::memcpy(params_data.data() + i * stride_, plan_.steps[i].params.data(), 16);
		params_ = create_buffer(dev_, params_data.size(), WGPUBufferUsage_Uniform, params_data.data());
		WGPUBindGroupEntry params_entry = WGPU_BIND_GROUP_ENTRY_INIT;
		params_entry.binding = 0;
		params_entry.buffer = params_;
		params_entry.size = 16;
		WGPUBindGroupDescriptor params_desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		params_desc.layout = layouts_[1];
		params_desc.entryCount = 1;
		params_desc.entries = &params_entry;
		params_group_ = wgpuDeviceCreateBindGroup(dev_.device, &params_desc);

		std::map<std::array<int, compute::kSlots>, WGPUBindGroup> groups;
		for(auto& s: plan_.steps) {
			auto& group = groups[s.slots];
			if(!group) {
				WGPUBindGroupEntry entries[compute::kSlots];
				for(uint32_t i = 0; i < compute::kSlots; ++i) {
					entries[i] = WGPU_BIND_GROUP_ENTRY_INIT;
					entries[i].binding = i;
					entries[i].buffer = s.slots[i] >= 0 ? buffers_[s.slots[i]] : dummies_[i];
				}
				WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
				desc.layout = layouts_[0];
				desc.entryCount = compute::kSlots;
				desc.entries = entries;
				group = wgpuDeviceCreateBindGroup(dev_.device, &desc);
				owned_groups_.push_back(group);
			}
			step_groups_.push_back(group);
		}
		wgpudev::check_errors(dev_);
	}

	~Compute() override {
		wait_idle(dev_);
		for(auto g: owned_groups_) wgpuBindGroupRelease(g);
		if(params_group_) wgpuBindGroupRelease(params_group_);
		for(auto p: pipelines_)
			if(p) wgpuComputePipelineRelease(p);
		wgpuPipelineLayoutRelease(layout_);
		for(auto l: layouts_) wgpuBindGroupLayoutRelease(l);
		wgpuBufferRelease(params_);
		for(auto b: buffers_) wgpuBufferRelease(b);
		for(auto b: dummies_) wgpuBufferRelease(b);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		WGPUCommandEncoder encoder = frames_.begin();
		WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
		WGPUComputePipeline bound_pipeline = nullptr;
		WGPUBindGroup bound_group = nullptr;
		for(size_t i = 0; i < plan_.steps.size(); ++i) {
			const auto& s = plan_.steps[i];
			WGPUComputePipeline p = pipelines_[(int)s.kernel];
			if(p != bound_pipeline) {
				wgpuComputePassEncoderSetPipeline(pass, p);
				bound_pipeline = p;
			}
			if(step_groups_[i] != bound_group) {
				wgpuComputePassEncoderSetBindGroup(pass, 0, step_groups_[i], 0, nullptr);
				bound_group = step_groups_[i];
			}
			uint32_t offset = (uint32_t)(i * stride_);
			wgpuComputePassEncoderSetBindGroup(pass, 1, params_group_, 1, &offset);
			wgpuComputePassEncoderDispatchWorkgroups(pass, s.groups_x, s.groups_y, 1);
		}
		wgpuComputePassEncoderEnd(pass);
		wgpuComputePassEncoderRelease(pass);
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		frames_.submitted();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override {
		auto bytes = read_buffer(dev_, buffers_[plan_.result], plan_.result_bytes);
		return words_image(bytes.data(), bytes.size());
	}

private:
	wgpudev::Device& dev_;
	compute::Plan plan_;
	Frames frames_;
	std::vector<WGPUBuffer> buffers_;
	std::array<WGPUBuffer, compute::kSlots> dummies_{};
	WGPUBindGroupLayout layouts_[2]{};
	WGPUPipelineLayout layout_ = nullptr;
	std::array<WGPUComputePipeline, compute::kKernelCount> pipelines_{};
	WGPUBuffer params_ = nullptr;
	uint64_t stride_ = 256;
	WGPUBindGroup params_group_ = nullptr;
	std::vector<WGPUBindGroup> owned_groups_, step_groups_;
};

}  // namespace

std::unique_ptr<Test> create_compute(wgpudev::Device& device, const std::string& test, const Params& params) {
	return std::make_unique<Compute>(device, test, params);
}

}  // namespace nab::dawn
