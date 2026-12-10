// Raw WebGPU (Dawn) compute tests: dispatch_chain and the kernels, from the shared dispatch list in
// nab/tests/compute_plan.h.
//
// Written the way a WebGPU compute pipeline usually is: per-kernel explicit bind group layouts with
// only the storage buffers the kernel reads (ReadOnlyStorage) or writes (Storage) in group 0 -- no
// dummy bindings or spurious read-write hazards -- a dynamic-offset uniform buffer for parameters in
// group 1, a bind group per distinct (layout, buffer assignment) built at setup, and one compute
// pass per frame.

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
#include <utility>

namespace nab::dawn {

namespace {

enum class Access : uint8_t { None, Read, ReadWrite };
using SlotLayout = std::array<Access, compute::kSlots>;

SlotLayout kernel_slots(compute::Kernel k) {
	using K = compute::Kernel;
	using A = Access;
	switch(k) {
	case K::ChainDependent:
	case K::ChainIndependent: return {A::ReadWrite, A::None, A::None, A::None};
	case K::ReducePartial:
	case K::SortHistogram: return {A::Read, A::ReadWrite, A::None, A::None};
	case K::ReduceFinal: return {A::None, A::Read, A::ReadWrite, A::None};
	case K::ScanBlock: return {A::Read, A::ReadWrite, A::ReadWrite, A::None};
	case K::ScanBlockInPlace: return {A::None, A::ReadWrite, A::ReadWrite, A::None};
	case K::ScanSums: return {A::None, A::None, A::ReadWrite, A::None};
	case K::ScanAdd: return {A::None, A::ReadWrite, A::Read, A::None};
	case K::SortScatter: return {A::Read, A::Read, A::None, A::ReadWrite};
	case K::Sgemm:
	case K::PathTrace:
	case K::GptLogits: return {A::Read, A::Read, A::ReadWrite, A::None};
	case K::GptEmbed:
	case K::GptLayerNorm:
	case K::GptMatmul:
	case K::GptMatvec: return {A::Read, A::Read, A::Read, A::ReadWrite};
	case K::GptAttention: return {A::Read, A::ReadWrite, A::None, A::None};
	}
	throw std::logic_error("unknown kernel");
}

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

		WGPUBindGroupLayoutEntry uniform = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
		uniform.binding = 0;
		uniform.visibility = WGPUShaderStage_Compute;
		uniform.buffer.type = WGPUBufferBindingType_Uniform;
		uniform.buffer.hasDynamicOffset = true;
		uniform.buffer.minBindingSize = 16;
		WGPUBindGroupLayoutDescriptor uniform_desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		uniform_desc.entryCount = 1;
		uniform_desc.entries = &uniform;
		params_layout_ = wgpuDeviceCreateBindGroupLayout(dev_.device, &uniform_desc);

		std::map<SlotLayout, std::pair<WGPUBindGroupLayout, WGPUPipelineLayout>> layouts;
		auto layout_for = [&](const SlotLayout& slots) {
			auto& pair = layouts[slots];
			if(pair.first) return pair;
			WGPUBindGroupLayoutEntry entries[compute::kSlots];
			uint32_t count = 0;
			for(uint32_t i = 0; i < compute::kSlots; ++i) {
				if(slots[i] == Access::None) continue;
				entries[count] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
				entries[count].binding = i;
				entries[count].visibility = WGPUShaderStage_Compute;
				entries[count].buffer.type = slots[i] == Access::Read ? WGPUBufferBindingType_ReadOnlyStorage : WGPUBufferBindingType_Storage;
				++count;
			}
			WGPUBindGroupLayoutDescriptor storage_desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
			storage_desc.entryCount = count;
			storage_desc.entries = entries;
			pair.first = wgpuDeviceCreateBindGroupLayout(dev_.device, &storage_desc);
			WGPUBindGroupLayout bgls[2] = {pair.first, params_layout_};
			WGPUPipelineLayoutDescriptor pl_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
			pl_desc.bindGroupLayoutCount = 2;
			pl_desc.bindGroupLayouts = bgls;
			pair.second = wgpuDeviceCreatePipelineLayout(dev_.device, &pl_desc);
			owned_bgls_.push_back(pair.first);
			owned_layouts_.push_back(pair.second);
			return pair;
		};

		for(auto k: plan_.kernels) {
			auto [bgl, pl] = layout_for(kernel_slots(k));
			WGPUShaderModule module = create_shader(dev_, kernel_wgsl(k));
			WGPUComputePipelineDescriptor desc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
			desc.layout = pl;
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
		params_desc.layout = params_layout_;
		params_desc.entryCount = 1;
		params_desc.entries = &params_entry;
		params_group_ = wgpuDeviceCreateBindGroup(dev_.device, &params_desc);

		std::map<std::pair<SlotLayout, std::array<int, compute::kSlots>>, WGPUBindGroup> groups;
		for(auto& s: plan_.steps) {
			const SlotLayout access = kernel_slots(s.kernel);
			auto& group = groups[{access, s.slots}];
			if(!group) {
				WGPUBindGroupEntry entries[compute::kSlots];
				uint32_t count = 0;
				for(uint32_t i = 0; i < compute::kSlots; ++i) {
					if(access[i] == Access::None) continue;
					entries[count] = WGPU_BIND_GROUP_ENTRY_INIT;
					entries[count].binding = i;
					entries[count].buffer = buffers_[s.slots[i]];
					++count;
				}
				WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
				desc.layout = layouts.at(access).first;
				desc.entryCount = count;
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
		for(auto l: owned_layouts_) wgpuPipelineLayoutRelease(l);
		for(auto l: owned_bgls_) wgpuBindGroupLayoutRelease(l);
		wgpuBindGroupLayoutRelease(params_layout_);
		wgpuBufferRelease(params_);
		for(auto b: buffers_) wgpuBufferRelease(b);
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
	WGPUBindGroupLayout params_layout_ = nullptr;
	std::vector<WGPUBindGroupLayout> owned_bgls_;
	std::vector<WGPUPipelineLayout> owned_layouts_;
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
