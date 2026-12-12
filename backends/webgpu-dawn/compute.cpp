/// Raw WebGPU (Dawn) compute tests (dispatch_chain and kernels) built from nab/tests/compute_plan.h.
/// Each kernel uses an explicit bind group layout containing only its read or read-write storage buffers in group 0.
/// Step parameters live in a dynamic-offset uniform buffer bound in group 1, and every frame executes inside a single compute pass.

#include "context.h"

#include <nab/tests/common.h>
#include <nab/tests/compute_plan.h>

#include <kernel_chainDependent.h>
#include <kernel_chainIndependent.h>
#include <kernel_gptAttention.h>
#include <kernel_gptEmbed.h>
#include <kernel_gptLayerNorm.h>
#include <kernel_gptLogits.h>
#include <kernel_gptMatmul.h>
#include <kernel_gptMatvec.h>
#include <kernel_pathTrace.h>
#include <kernel_reduceFinal.h>
#include <kernel_reducePartial.h>
#include <kernel_scanAdd.h>
#include <kernel_scanBlock.h>
#include <kernel_scanBlockInPlace.h>
#include <kernel_scanSums.h>
#include <kernel_sgemm.h>
#include <kernel_sortHistogram.h>
#include <kernel_sortScatter.h>

#include <array>
#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::dawn {

	namespace {

		enum class SlotAccess : uint8_t {
			NONE,
			READ,
			READ_WRITE,
		};

		using SlotLayout = std::array<SlotAccess, compute::kSlots>;

		struct KernelSpec {
			const unsigned char* wgsl_bytes = nullptr;
			size_t wgsl_length = 0;
			SlotLayout slots { };
			compute::Kernel kernel = compute::Kernel::ChainDependent;
		};

		struct LayoutBundle {
			WGPUBindGroupLayout bind_group_layout = nullptr;
			WGPUPipelineLayout pipeline_layout = nullptr;
		};

		struct BindGroupKey {
			SlotLayout access { };
			std::array<int, compute::kSlots> buffer_slots { };

			auto operator<=>(const BindGroupKey&) const = default;
		};

		constexpr WGPUBufferUsage kStorageUsage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc;
		constexpr uint64_t kStepParamsBytes = 16;

		struct Compute final : Test {
			wgpudev::Device* device = nullptr;
			compute::Plan plan { };
			Frames frames { };
			std::vector<WGPUBuffer> buffers;
			std::vector<WGPUBindGroupLayout> owned_bind_group_layouts;
			std::vector<WGPUPipelineLayout> owned_pipeline_layouts;
			std::array<WGPUComputePipeline, compute::kKernelCount> pipelines { };
			std::vector<WGPUBindGroup> owned_bind_groups;
			std::vector<WGPUBindGroup> step_bind_groups;
			WGPUBindGroupLayout params_layout = nullptr;
			WGPUBuffer params_buffer = nullptr;
			WGPUBindGroup params_bind_group = nullptr;
			uint64_t params_stride_bytes = 256;

			~Compute() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static const KernelSpec& kernel_spec(compute::Kernel kernel);
	[[nodiscard]] static WGPUBindGroupLayout create_params_layout(wgpudev::Device& device);
	[[nodiscard]] static LayoutBundle get_or_create_layout_bundle(Compute& state, std::map<SlotLayout, LayoutBundle>& layout_cache, const SlotLayout& slots);
	static void create_compute_pipelines(Compute& state, std::map<SlotLayout, LayoutBundle>& layout_cache);
	static void create_params_resources(Compute& state);
	static void create_step_bind_groups(Compute& state, const std::map<SlotLayout, LayoutBundle>& layout_cache);
	static void release_compute(Compute& state);
	static void validate_invariants(const Compute& state);

	std::unique_ptr<Test> create_compute(wgpudev::Device& device, const std::string& test, const Params& params) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(!test.empty(), "compute test name must be non-empty");

		auto instance = std::make_unique<Compute>();
		instance->device = &device;
		instance->plan = compute::plan(test, params);
		instance->frames = create_frames(device);

		for (const compute::Buffer& buffer_spec : instance->plan.buffers) {
			const void* initial_data = buffer_spec.init.empty() ? nullptr : buffer_spec.init.data();
			instance->buffers.push_back(create_buffer(device, buffer_spec.bytes, kStorageUsage, initial_data));
		}
		instance->params_layout = create_params_layout(device);

		std::map<SlotLayout, LayoutBundle> layout_cache;
		create_compute_pipelines(*instance, layout_cache);
		create_params_resources(*instance);
		create_step_bind_groups(*instance, layout_cache);
		wgpudev::check_errors(device);

		validate_invariants(*instance);
		return instance;
	}

	Compute::~Compute() {
		release_compute(*this);

		NAB_ASSERT(params_bind_group == nullptr, "destroyed compute params bind group must be null");
		NAB_ASSERT(params_buffer == nullptr, "destroyed compute params buffer must be null");
	}

	FrameResult Compute::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> completed = acquire_frame(frames, index)) { result.gpu.push_back(*completed); }
		const auto start_time = std::chrono::steady_clock::now();

		const WGPUCommandEncoder encoder = begin_frame(frames);
		const WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
		if (pass == nullptr) { throw std::runtime_error("wgpuCommandEncoderBeginComputePass failed"); }
		WGPUComputePipeline bound_pipeline = nullptr;
		WGPUBindGroup bound_group = nullptr;
		for (size_t i = 0; i < plan.steps.size(); ++i) {
			const compute::Step& step = plan.steps[i];
			const WGPUComputePipeline pipeline = pipelines[static_cast<size_t>(step.kernel)];
			if (pipeline != bound_pipeline) {
				wgpuComputePassEncoderSetPipeline(pass, pipeline);
				bound_pipeline = pipeline;
			}
			if (step_bind_groups[i] != bound_group) {
				wgpuComputePassEncoderSetBindGroup(pass, 0, step_bind_groups[i], 0, nullptr);
				bound_group = step_bind_groups[i];
			}
			const uint32_t offset = static_cast<uint32_t>(i * params_stride_bytes);
			wgpuComputePassEncoderSetBindGroup(pass, 1, params_bind_group, 1, &offset);
			wgpuComputePassEncoderDispatchWorkgroups(pass, step.groups_x, step.groups_y, 1);
		}
		wgpuComputePassEncoderEnd(pass);
		wgpuComputePassEncoderRelease(pass);
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();
		mark_frame_submitted(frames);

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Compute::drain() {
		validate_invariants(*this);

		std::vector<GpuSample> samples = drain_frames(frames);

		NAB_ASSERT(samples.size() <= Frames::kInFlight, "drained sample count cannot exceed frames in flight");
		return samples;
	}

	nab::Image Compute::readback() {
		validate_invariants(*this);

		const std::vector<uint8_t> bytes = read_buffer(*device, buffers[static_cast<size_t>(plan.result)], plan.result_bytes);

		NAB_ASSERT(bytes.size() == plan.result_bytes, "compute readback size must match plan result bytes");
		return words_image(bytes.data(), bytes.size());
	}

	// --- helpers ---

	static constexpr std::array<KernelSpec, compute::kKernelCount> kKernelSpecs = { {
		{ kernel_chainDependent, sizeof(kernel_chainDependent), { SlotAccess::READ_WRITE, SlotAccess::NONE, SlotAccess::NONE, SlotAccess::NONE }, compute::Kernel::ChainDependent },
		{ kernel_chainIndependent, sizeof(kernel_chainIndependent), { SlotAccess::READ_WRITE, SlotAccess::NONE, SlotAccess::NONE, SlotAccess::NONE }, compute::Kernel::ChainIndependent },
		{ kernel_reducePartial, sizeof(kernel_reducePartial), { SlotAccess::READ, SlotAccess::READ_WRITE, SlotAccess::NONE, SlotAccess::NONE }, compute::Kernel::ReducePartial },
		{ kernel_reduceFinal, sizeof(kernel_reduceFinal), { SlotAccess::NONE, SlotAccess::READ, SlotAccess::READ_WRITE, SlotAccess::NONE }, compute::Kernel::ReduceFinal },
		{ kernel_scanBlock, sizeof(kernel_scanBlock), { SlotAccess::READ, SlotAccess::READ_WRITE, SlotAccess::READ_WRITE, SlotAccess::NONE }, compute::Kernel::ScanBlock },
		{ kernel_scanBlockInPlace, sizeof(kernel_scanBlockInPlace), { SlotAccess::NONE, SlotAccess::READ_WRITE, SlotAccess::READ_WRITE, SlotAccess::NONE }, compute::Kernel::ScanBlockInPlace },
		{ kernel_scanSums, sizeof(kernel_scanSums), { SlotAccess::NONE, SlotAccess::NONE, SlotAccess::READ_WRITE, SlotAccess::NONE }, compute::Kernel::ScanSums },
		{ kernel_scanAdd, sizeof(kernel_scanAdd), { SlotAccess::NONE, SlotAccess::READ_WRITE, SlotAccess::READ, SlotAccess::NONE }, compute::Kernel::ScanAdd },
		{ kernel_sortHistogram, sizeof(kernel_sortHistogram), { SlotAccess::READ, SlotAccess::READ_WRITE, SlotAccess::NONE, SlotAccess::NONE }, compute::Kernel::SortHistogram },
		{ kernel_sortScatter, sizeof(kernel_sortScatter), { SlotAccess::READ, SlotAccess::READ, SlotAccess::NONE, SlotAccess::READ_WRITE }, compute::Kernel::SortScatter },
		{ kernel_sgemm, sizeof(kernel_sgemm), { SlotAccess::READ, SlotAccess::READ, SlotAccess::READ_WRITE, SlotAccess::NONE }, compute::Kernel::Sgemm },
		{ kernel_pathTrace, sizeof(kernel_pathTrace), { SlotAccess::READ, SlotAccess::READ, SlotAccess::READ_WRITE, SlotAccess::NONE }, compute::Kernel::PathTrace },
		{ kernel_gptEmbed, sizeof(kernel_gptEmbed), { SlotAccess::READ, SlotAccess::READ, SlotAccess::READ, SlotAccess::READ_WRITE }, compute::Kernel::GptEmbed },
		{ kernel_gptLayerNorm, sizeof(kernel_gptLayerNorm), { SlotAccess::READ, SlotAccess::READ, SlotAccess::READ, SlotAccess::READ_WRITE }, compute::Kernel::GptLayerNorm },
		{ kernel_gptMatmul, sizeof(kernel_gptMatmul), { SlotAccess::READ, SlotAccess::READ, SlotAccess::READ, SlotAccess::READ_WRITE }, compute::Kernel::GptMatmul },
		{ kernel_gptMatvec, sizeof(kernel_gptMatvec), { SlotAccess::READ, SlotAccess::READ, SlotAccess::READ, SlotAccess::READ_WRITE }, compute::Kernel::GptMatvec },
		{ kernel_gptAttention, sizeof(kernel_gptAttention), { SlotAccess::READ, SlotAccess::READ_WRITE, SlotAccess::NONE, SlotAccess::NONE }, compute::Kernel::GptAttention },
		{ kernel_gptLogits, sizeof(kernel_gptLogits), { SlotAccess::READ, SlotAccess::READ, SlotAccess::READ_WRITE, SlotAccess::NONE }, compute::Kernel::GptLogits },
	} };
	static_assert(kKernelSpecs.size() == compute::kKernelCount);

	static const KernelSpec& kernel_spec(compute::Kernel kernel) {
		const auto index = static_cast<size_t>(kernel);
		NAB_ASSERT(index < kKernelSpecs.size(), "kernel enum index must be in range");

		if (index >= kKernelSpecs.size()) { throw std::logic_error("unknown kernel"); }
		const KernelSpec& spec = kKernelSpecs[index];

		NAB_ASSERT(spec.kernel == kernel, "kernel spec table entry must match enum value");
		NAB_ASSERT(spec.wgsl_bytes != nullptr, "kernel spec WGSL source must be non-null");
		return spec;
	}

	static WGPUBindGroupLayout create_params_layout(wgpudev::Device& device) {
		wgpudev::validate_invariants(device);

		WGPUBindGroupLayoutEntry uniform = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
		uniform.binding = 0;
		uniform.visibility = WGPUShaderStage_Compute;
		uniform.buffer.type = WGPUBufferBindingType_Uniform;
		uniform.buffer.hasDynamicOffset = WGPU_TRUE;
		uniform.buffer.minBindingSize = kStepParamsBytes;
		WGPUBindGroupLayoutDescriptor descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		descriptor.entryCount = 1;
		descriptor.entries = &uniform;
		const WGPUBindGroupLayout layout = wgpuDeviceCreateBindGroupLayout(device.device, &descriptor);
		if (layout == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroupLayout failed"); }

		NAB_ASSERT(layout != nullptr, "created params bind group layout must be non-null");
		return layout;
	}

	static LayoutBundle get_or_create_layout_bundle(Compute& state, std::map<SlotLayout, LayoutBundle>& layout_cache, const SlotLayout& slots) {
		NAB_ASSERT(state.device != nullptr, "compute state must reference a live device");
		NAB_ASSERT(state.params_layout != nullptr, "compute params layout must exist before storage layouts");

		LayoutBundle& bundle = layout_cache[slots];
		if (bundle.bind_group_layout != nullptr) { return bundle; }
		std::array<WGPUBindGroupLayoutEntry, compute::kSlots> entries { };
		uint32_t count = 0;
		for (uint32_t i = 0; i < compute::kSlots; ++i) {
			if (slots[i] == SlotAccess::NONE) { continue; }
			entries[count] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
			entries[count].binding = i;
			entries[count].visibility = WGPUShaderStage_Compute;
			entries[count].buffer.type = slots[i] == SlotAccess::READ ? WGPUBufferBindingType_ReadOnlyStorage : WGPUBufferBindingType_Storage;
			++count;
		}
		WGPUBindGroupLayoutDescriptor storage_descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		storage_descriptor.entryCount = count;
		storage_descriptor.entries = entries.data();
		bundle.bind_group_layout = wgpuDeviceCreateBindGroupLayout(state.device->device, &storage_descriptor);
		if (bundle.bind_group_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroupLayout failed"); }
		state.owned_bind_group_layouts.push_back(bundle.bind_group_layout);

		const std::array<WGPUBindGroupLayout, 2> group_layouts = { bundle.bind_group_layout, state.params_layout };
		WGPUPipelineLayoutDescriptor pipeline_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		pipeline_descriptor.bindGroupLayoutCount = group_layouts.size();
		pipeline_descriptor.bindGroupLayouts = group_layouts.data();
		bundle.pipeline_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &pipeline_descriptor);
		if (bundle.pipeline_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreatePipelineLayout failed"); }
		state.owned_pipeline_layouts.push_back(bundle.pipeline_layout);

		NAB_ASSERT(bundle.bind_group_layout != nullptr, "cached storage bind group layout must be non-null");
		NAB_ASSERT(bundle.pipeline_layout != nullptr, "cached compute pipeline layout must be non-null");
		return bundle;
	}

	static void create_compute_pipelines(Compute& state, std::map<SlotLayout, LayoutBundle>& layout_cache) {
		NAB_ASSERT(state.device != nullptr, "compute state must reference a live device");
		NAB_ASSERT(!state.plan.kernels.empty(), "compute plan must include at least one kernel");

		for (const compute::Kernel kernel : state.plan.kernels) {
			const KernelSpec& spec = kernel_spec(kernel);
			const LayoutBundle bundle = get_or_create_layout_bundle(state, layout_cache, spec.slots);
			const WGPUStringView wgsl { reinterpret_cast<const char*>(spec.wgsl_bytes), spec.wgsl_length };
			const WGPUShaderModule shader_module = create_shader(*state.device, wgsl);
			NAB_DEFER(wgpuShaderModuleRelease(shader_module));

			WGPUComputePipelineDescriptor descriptor = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
			descriptor.layout = bundle.pipeline_layout;
			descriptor.compute.module = shader_module;
			const WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(state.device->device, &descriptor);
			if (pipeline == nullptr) { throw std::runtime_error("wgpuDeviceCreateComputePipeline failed"); }
			state.pipelines[static_cast<size_t>(kernel)] = pipeline;
		}
	}

	static void create_params_resources(Compute& state) {
		NAB_ASSERT(state.device != nullptr, "compute state must reference a live device");
		NAB_ASSERT(state.params_layout != nullptr, "params bind group layout must exist before buffer creation");
		NAB_ASSERT(!state.plan.steps.empty(), "compute plan must contain at least one dispatch step");

		// Pack one 16-byte parameter block per step at the minimum uniform offset alignment.
		state.params_stride_bytes = align_up(kStepParamsBytes, state.device->limits.minUniformBufferOffsetAlignment);
		std::vector<uint8_t> params_data(state.params_stride_bytes * state.plan.steps.size());
		for (size_t i = 0; i < state.plan.steps.size(); ++i) { std::memcpy(params_data.data() + (i * state.params_stride_bytes), state.plan.steps[i].params.data(), kStepParamsBytes); }
		state.params_buffer = create_buffer(*state.device, params_data.size(), WGPUBufferUsage_Uniform, params_data.data());

		WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
		entry.binding = 0;
		entry.buffer = state.params_buffer;
		entry.size = kStepParamsBytes;
		WGPUBindGroupDescriptor descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		descriptor.layout = state.params_layout;
		descriptor.entryCount = 1;
		descriptor.entries = &entry;
		state.params_bind_group = wgpuDeviceCreateBindGroup(state.device->device, &descriptor);
		if (state.params_bind_group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }

		NAB_ASSERT(state.params_buffer != nullptr, "created params buffer must be non-null");
		NAB_ASSERT(state.params_bind_group != nullptr, "created params bind group must be non-null");
	}

	static void create_step_bind_groups(Compute& state, const std::map<SlotLayout, LayoutBundle>& layout_cache) {
		NAB_ASSERT(state.device != nullptr, "compute state must reference a live device");
		NAB_ASSERT(!state.plan.steps.empty(), "compute plan must contain at least one step");

		std::map<BindGroupKey, WGPUBindGroup> group_cache;
		state.step_bind_groups.reserve(state.plan.steps.size());
		for (const compute::Step& step : state.plan.steps) {
			const SlotLayout access = kernel_spec(step.kernel).slots;
			WGPUBindGroup& bind_group = group_cache[{ access, step.slots }];
			if (bind_group == nullptr) {
				std::array<WGPUBindGroupEntry, compute::kSlots> entries { };
				uint32_t count = 0;
				for (uint32_t i = 0; i < compute::kSlots; ++i) {
					if (access[i] == SlotAccess::NONE) { continue; }
					const int buffer_index = step.slots[i];
					NAB_ASSERT(buffer_index >= 0, "active compute step slot must reference a valid buffer");
					entries[count] = WGPU_BIND_GROUP_ENTRY_INIT;
					entries[count].binding = i;
					entries[count].buffer = state.buffers[static_cast<size_t>(buffer_index)];
					++count;
				}
				WGPUBindGroupDescriptor descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
				descriptor.layout = layout_cache.at(access).bind_group_layout;
				descriptor.entryCount = count;
				descriptor.entries = entries.data();
				bind_group = wgpuDeviceCreateBindGroup(state.device->device, &descriptor);
				if (bind_group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }
				state.owned_bind_groups.push_back(bind_group);
			}
			state.step_bind_groups.push_back(bind_group);
		}

		NAB_ASSERT(state.step_bind_groups.size() == state.plan.steps.size(), "every compute step must have a bind group");
	}

	static void release_compute(Compute& state) {
		if (state.device != nullptr) { wait_idle(*state.device); }
		destroy_frames(state.frames);
		for (const WGPUBindGroup group : state.owned_bind_groups) { wgpuBindGroupRelease(group); }
		state.owned_bind_groups.clear();
		state.step_bind_groups.clear();
		if (state.params_bind_group != nullptr) {
			wgpuBindGroupRelease(state.params_bind_group);
			state.params_bind_group = nullptr;
		}
		for (WGPUComputePipeline& pipeline : state.pipelines) {
			if (pipeline != nullptr) {
				wgpuComputePipelineRelease(pipeline);
				pipeline = nullptr;
			}
		}
		for (const WGPUPipelineLayout layout : state.owned_pipeline_layouts) { wgpuPipelineLayoutRelease(layout); }
		state.owned_pipeline_layouts.clear();
		for (const WGPUBindGroupLayout layout : state.owned_bind_group_layouts) { wgpuBindGroupLayoutRelease(layout); }
		state.owned_bind_group_layouts.clear();
		if (state.params_layout != nullptr) {
			wgpuBindGroupLayoutRelease(state.params_layout);
			state.params_layout = nullptr;
		}
		if (state.params_buffer != nullptr) {
			wgpuBufferRelease(state.params_buffer);
			state.params_buffer = nullptr;
		}
		for (const WGPUBuffer buffer : state.buffers) { wgpuBufferRelease(buffer); }
		state.buffers.clear();

		NAB_ASSERT(state.buffers.empty(), "released compute buffer list must be empty");
		NAB_ASSERT(state.params_layout == nullptr, "released compute params layout must be null");
	}

	static void validate_invariants(const Compute& state) {
		NAB_ASSERT(state.device != nullptr, "compute state must reference a live device");
		wgpudev::validate_invariants(*state.device);
		dawn::validate_invariants(state.frames);
		NAB_ASSERT(state.buffers.size() == state.plan.buffers.size(), "allocated buffer count must match compute plan");
		NAB_ASSERT(state.step_bind_groups.size() == state.plan.steps.size(), "step bind group count must match compute plan");
		NAB_ASSERT(state.params_layout != nullptr, "compute params layout must be allocated");
		NAB_ASSERT(state.params_buffer != nullptr, "compute params buffer must be allocated");
		NAB_ASSERT(state.params_bind_group != nullptr, "compute params bind group must be allocated");
		NAB_ASSERT(state.params_stride_bytes >= kStepParamsBytes, "params stride must cover one parameter block");
		NAB_ASSERT(state.plan.result >= 0, "compute result buffer index must be non-negative");
		NAB_ASSERT(static_cast<size_t>(state.plan.result) < state.buffers.size(), "compute result buffer index must be within buffer array");
	}

} // namespace nab::dawn
