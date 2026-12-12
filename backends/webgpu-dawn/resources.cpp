/// Raw WebGPU (Dawn) create_destroy, transfer, and pipeline_create benchmarks.
/// create_destroy creates and releases buffers or textures plus views, then submits an empty queue so Dawn's fenced deleter reclaims suballocations across two retirement slots.
/// transfer reuses a MapWrite|CopySrc or MapRead|CopyDst staging buffer with CopyBufferToBuffer and waits for completion to avoid Dawn's passive WriteBuffer deferral and per-frame staging allocations.
/// pipeline_create creates a WGSL shader module and compute or render pipeline with the frame salt as override constant 0, then releases both; warm runs hit Dawn's blob cache or Chrome's built-in cache.

#include "context.h"

#include <nab/tests/common.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/pipeline_create.h>
#include <nab/tests/transfer.h>

#include <pipeline_create_cs.h>
#include <pipeline_create_fs.h>
#include <pipeline_create_vs.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nab::dawn {

	namespace {

		constexpr WGPUBufferUsage kStorageUsage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc;
		constexpr WGPUTextureUsage kTextureUsage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;

		struct RetirementSlot {
			WGPUFuture done { };
			bool pending = false;
		};

		struct CreateDestroy final : Test {
			wgpudev::Device* device = nullptr;
			create_destroy::Config config { };
			std::vector<WGPUBuffer> buffers;
			std::vector<Texture> textures;
			std::array<RetirementSlot, Frames::kInFlight> slots { };

			~CreateDestroy() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

		struct Transfer final : Test {
			wgpudev::Device* device = nullptr;
			transfer::Config config { };
			std::vector<uint32_t> host_words;
			WGPUBuffer device_buffer = nullptr;
			WGPUBuffer staging_buffer = nullptr;

			~Transfer() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

		struct PipelineCreate final : Test {
			wgpudev::Device* device = nullptr;
			pipeline_create::Config config { };
			WGPUBindGroupLayout bind_group_layout = nullptr;
			WGPUPipelineLayout pipeline_layout = nullptr;

			~PipelineCreate() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	static void churn_textures(CreateDestroy& state);
	static void churn_buffers(CreateDestroy& state);
	static void validate_invariants(const CreateDestroy& state);
	static void record_upload_frame(Transfer& state);
	static void record_readback_frame(Transfer& state);
	static void release_transfer(Transfer& state);
	static void validate_invariants(const Transfer& state);
	static void submit_command_encoder(wgpudev::Device& device, WGPUCommandEncoder encoder);
	[[nodiscard]] static WGPUComputePipeline create_salted_compute_pipeline(const PipelineCreate& state, uint32_t salt);
	[[nodiscard]] static WGPURenderPipeline create_salted_graphics_pipeline(const PipelineCreate& state, uint32_t salt);
	[[nodiscard]] static nab::Image readback_graphics_pipeline(const PipelineCreate& state);
	[[nodiscard]] static nab::Image readback_compute_pipeline(const PipelineCreate& state);
	static void release_pipeline_create(PipelineCreate& state);
	static void validate_invariants(const PipelineCreate& state);

	std::unique_ptr<Test> create_create_destroy(wgpudev::Device& device, const Params& params) {
		wgpudev::validate_invariants(device);

		auto test = std::make_unique<CreateDestroy>();
		test->device = &device;
		test->config = create_destroy::parse(params);
		test->buffers.resize(test->config.count);
		test->textures.resize(test->config.count);

		validate_invariants(*test);
		return test;
	}

	CreateDestroy::~CreateDestroy() {
		if (device != nullptr) { (void)drain(); }

		for (const RetirementSlot& slot : slots) { NAB_ASSERT(!slot.pending, "all retirement slots must be drained on destruction"); }
	}

	FrameResult CreateDestroy::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		RetirementSlot& slot = slots[index % Frames::kInFlight];
		if (slot.pending) {
			wgpudev::wait(*device, slot.done);
			slot.pending = false;
		}

		const auto start_time = std::chrono::steady_clock::now();
		if (config.texture) {
			churn_textures(*this);
		} else {
			churn_buffers(*this);
		}
		wgpuQueueSubmit(device->queue, 0, nullptr);
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		WGPUQueueWorkDoneCallbackInfo callback = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
		callback.mode = WGPUCallbackMode_WaitAnyOnly;
		callback.callback = [](WGPUQueueWorkDoneStatus, WGPUStringView, void*, void*) { };
		slot.done = wgpuQueueOnSubmittedWorkDone(device->queue, callback);
		slot.pending = true;

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		NAB_ASSERT(slot.done.id != 0, "retirement queue work-done future must be non-zero");
		return result;
	}

	std::vector<GpuSample> CreateDestroy::drain() {
		validate_invariants(*this);

		for (RetirementSlot& slot : slots) {
			if (slot.pending) {
				wgpudev::wait(*device, slot.done);
				slot.pending = false;
			}
		}

		for (const RetirementSlot& slot : slots) { NAB_ASSERT(!slot.pending, "retirement slot must be idle after drain"); }
		return { };
	}

	nab::Image CreateDestroy::readback() {
		validate_invariants(*this);

		const std::vector<uint32_t> data = create_destroy::pattern(config);
		if (config.texture) {
			Texture texture = create_texture(*device, config.edge, config.edge, kTextureUsage);
			NAB_DEFER(destroy_texture(texture));
			write_texture(*device, texture, data.data());
			const nab::Image image = read_texture(*device, texture);

			NAB_ASSERT(image.rgba.size() == data.size() * sizeof(uint32_t), "texture readback bytes must match pattern");
			return words_image(image.rgba.data(), image.rgba.size());
		}
		const WGPUBuffer buffer = create_buffer(*device, config.bytes, kStorageUsage, data.data());
		NAB_DEFER(wgpuBufferRelease(buffer));
		const std::vector<uint8_t> bytes = read_buffer(*device, buffer, config.bytes);

		NAB_ASSERT(bytes.size() == config.bytes, "buffer readback bytes must match config");
		return words_image(bytes.data(), bytes.size());
	}

	std::unique_ptr<Test> create_transfer(wgpudev::Device& device, const Params& params) {
		wgpudev::validate_invariants(device);

		auto test = std::make_unique<Transfer>();
		test->device = &device;
		test->config = transfer::parse(params);
		test->host_words = transfer::pattern(test->config);

		WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
		descriptor.size = test->config.bytes;
		if (test->config.upload) {
			test->device_buffer = create_buffer(device, test->config.bytes, kStorageUsage);
			descriptor.usage = WGPUBufferUsage_MapWrite | WGPUBufferUsage_CopySrc;
		} else {
			test->device_buffer = create_buffer(device, test->config.bytes, kStorageUsage, test->host_words.data());
			std::fill(test->host_words.begin(), test->host_words.end(), 0u);
			descriptor.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
		}
		test->staging_buffer = wgpuDeviceCreateBuffer(device.device, &descriptor);
		if (test->staging_buffer == nullptr) { throw std::runtime_error("wgpuDeviceCreateBuffer failed"); }
		wgpuQueueSubmit(device.queue, 0, nullptr);
		wait_idle(device);

		validate_invariants(*test);
		return test;
	}

	Transfer::~Transfer() {
		release_transfer(*this);

		NAB_ASSERT(device_buffer == nullptr, "destroyed transfer device buffer must be null");
		NAB_ASSERT(staging_buffer == nullptr, "destroyed transfer staging buffer must be null");
	}

	FrameResult Transfer::frame(uint64_t /*index*/) {
		validate_invariants(*this);

		FrameResult result;
		const auto start_time = std::chrono::steady_clock::now();
		if (config.upload) {
			record_upload_frame(*this);
		} else {
			record_readback_frame(*this);
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Transfer::drain() {
		validate_invariants(*this);

		NAB_ASSERT(staging_buffer != nullptr, "transfer staging buffer must remain live until destruction");
		return { };
	}

	nab::Image Transfer::readback() {
		validate_invariants(*this);

		wgpudev::check_errors(*device);
		if (!config.upload) { return words_image(host_words.data(), config.bytes); }
		const std::vector<uint8_t> bytes = read_buffer(*device, device_buffer, config.bytes);

		NAB_ASSERT(bytes.size() == config.bytes, "transfer readback byte count must match config");
		return words_image(bytes.data(), bytes.size());
	}

	std::unique_ptr<Test> create_pipeline_create(wgpudev::Device& device, const Params& params) {
		wgpudev::validate_invariants(device);

		auto test = std::make_unique<PipelineCreate>();
		test->device = &device;
		test->config = pipeline_create::parse(params);

		WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
		entry.binding = 0;
		entry.visibility = WGPUShaderStage_Compute;
		entry.buffer.type = WGPUBufferBindingType_Storage;
		WGPUBindGroupLayoutDescriptor group_descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		group_descriptor.entryCount = test->config.graphics ? 0 : 1;
		group_descriptor.entries = test->config.graphics ? nullptr : &entry;
		test->bind_group_layout = wgpuDeviceCreateBindGroupLayout(device.device, &group_descriptor);
		if (test->bind_group_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroupLayout failed"); }

		WGPUPipelineLayoutDescriptor layout_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layout_descriptor.bindGroupLayoutCount = 1;
		layout_descriptor.bindGroupLayouts = &test->bind_group_layout;
		test->pipeline_layout = wgpuDeviceCreatePipelineLayout(device.device, &layout_descriptor);
		if (test->pipeline_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreatePipelineLayout failed"); }

		validate_invariants(*test);
		return test;
	}

	PipelineCreate::~PipelineCreate() {
		release_pipeline_create(*this);

		NAB_ASSERT(pipeline_layout == nullptr, "destroyed pipeline_create pipeline layout must be null");
		NAB_ASSERT(bind_group_layout == nullptr, "destroyed pipeline_create bind group layout must be null");
	}

	FrameResult PipelineCreate::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		const uint32_t salt = pipeline_create::salt(config, index);
		const auto start_time = std::chrono::steady_clock::now();
		if (config.graphics) {
			wgpuRenderPipelineRelease(create_salted_graphics_pipeline(*this, salt));
		} else {
			wgpuComputePipelineRelease(create_salted_compute_pipeline(*this, salt));
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> PipelineCreate::drain() {
		validate_invariants(*this);

		NAB_ASSERT(pipeline_layout != nullptr, "pipeline_create layout must remain live until destruction");
		return { };
	}

	nab::Image PipelineCreate::readback() {
		validate_invariants(*this);

		nab::Image image = config.graphics ? readback_graphics_pipeline(*this) : readback_compute_pipeline(*this);

		NAB_ASSERT(!image.rgba.empty(), "pipeline_create verification readback must be non-empty");
		return image;
	}

	// --- helpers ---

	static void churn_textures(CreateDestroy& state) {
		NAB_ASSERT(state.device != nullptr, "create_destroy state must reference a live device");
		NAB_ASSERT(state.config.texture, "texture churn requires texture mode");

		for (Texture& texture : state.textures) { texture = create_texture(*state.device, state.config.edge, state.config.edge, kTextureUsage); }
		for (Texture& texture : state.textures) { destroy_texture(texture); }

		NAB_ASSERT(state.textures.empty() || state.textures.front().texture == nullptr, "churned textures must be destroyed");
	}

	static void churn_buffers(CreateDestroy& state) {
		NAB_ASSERT(state.device != nullptr, "create_destroy state must reference a live device");
		NAB_ASSERT(!state.config.texture, "buffer churn requires buffer mode");

		WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
		descriptor.usage = kStorageUsage | WGPUBufferUsage_CopyDst;
		descriptor.size = state.config.bytes;
		for (WGPUBuffer& buffer : state.buffers) {
			buffer = wgpuDeviceCreateBuffer(state.device->device, &descriptor);
			if (buffer == nullptr) {
				for (WGPUBuffer& allocated : state.buffers) {
					if (allocated != nullptr) {
						wgpuBufferDestroy(allocated);
						wgpuBufferRelease(allocated);
						allocated = nullptr;
					}
				}
				throw std::runtime_error("wgpuDeviceCreateBuffer failed");
			}
		}
		for (WGPUBuffer& buffer : state.buffers) {
			wgpuBufferDestroy(buffer);
			wgpuBufferRelease(buffer);
			buffer = nullptr;
		}

		NAB_ASSERT(state.buffers.empty() || state.buffers.front() == nullptr, "churned buffers must be released");
	}

	static void validate_invariants(const CreateDestroy& state) {
		NAB_ASSERT(state.device != nullptr, "create_destroy state must reference a live device");
		wgpudev::validate_invariants(*state.device);
		NAB_ASSERT(state.config.count > 0, "create_destroy resource count must be positive");
		NAB_ASSERT(state.buffers.size() == state.config.count, "buffer scratch array must match count");
		NAB_ASSERT(state.textures.size() == state.config.count, "texture scratch array must match count");
	}

	static void record_upload_frame(Transfer& state) {
		validate_invariants(state);
		NAB_ASSERT(state.config.upload, "upload frame recording requires upload mode");

		WGPUMapAsyncStatus status = WGPUMapAsyncStatus_Error;
		WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
		callback.mode = WGPUCallbackMode_WaitAnyOnly;
		callback.callback = [](WGPUMapAsyncStatus map_status, WGPUStringView, void* userdata, void*) { *static_cast<WGPUMapAsyncStatus*>(userdata) = map_status; };
		callback.userdata1 = &status;
		wgpudev::wait(*state.device, wgpuBufferMapAsync(state.staging_buffer, WGPUMapMode_Write, 0, state.config.bytes, callback));
		if (status != WGPUMapAsyncStatus_Success) { throw std::runtime_error("mapping the upload staging buffer failed"); }
		{
			NAB_DEFER(wgpuBufferUnmap(state.staging_buffer));
			void* mapped = wgpuBufferGetMappedRange(state.staging_buffer, 0, state.config.bytes);
			if (mapped == nullptr) { throw std::runtime_error("mapping the upload staging buffer failed"); }
			std::memcpy(mapped, state.host_words.data(), state.config.bytes);
		}

		const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(state.device->device, nullptr);
		if (encoder == nullptr) { throw std::runtime_error("wgpuDeviceCreateCommandEncoder failed"); }
		wgpuCommandEncoderCopyBufferToBuffer(encoder, state.staging_buffer, 0, state.device_buffer, 0, state.config.bytes);
		submit_command_encoder(*state.device, encoder);
		wait_idle(*state.device);
	}

	static void record_readback_frame(Transfer& state) {
		validate_invariants(state);
		NAB_ASSERT(!state.config.upload, "readback frame recording requires readback mode");

		const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(state.device->device, nullptr);
		if (encoder == nullptr) { throw std::runtime_error("wgpuDeviceCreateCommandEncoder failed"); }
		wgpuCommandEncoderCopyBufferToBuffer(encoder, state.device_buffer, 0, state.staging_buffer, 0, state.config.bytes);
		submit_command_encoder(*state.device, encoder);
		map_read(*state.device, state.staging_buffer, state.host_words.data(), state.config.bytes);
	}

	static void release_transfer(Transfer& state) {
		if (state.device != nullptr) { wait_idle(*state.device); }
		if (state.device_buffer != nullptr) {
			wgpuBufferRelease(state.device_buffer);
			state.device_buffer = nullptr;
		}
		if (state.staging_buffer != nullptr) {
			wgpuBufferRelease(state.staging_buffer);
			state.staging_buffer = nullptr;
		}

		NAB_ASSERT(state.device_buffer == nullptr, "released transfer device buffer must be null");
		NAB_ASSERT(state.staging_buffer == nullptr, "released transfer staging buffer must be null");
	}

	static void validate_invariants(const Transfer& state) {
		NAB_ASSERT(state.device != nullptr, "transfer state must reference a live device");
		wgpudev::validate_invariants(*state.device);
		NAB_ASSERT(state.config.bytes > 0, "transfer byte size must be positive");
		NAB_ASSERT(state.host_words.size() * sizeof(uint32_t) == state.config.bytes, "host buffer size must match transfer bytes");
		NAB_ASSERT(state.device_buffer != nullptr, "transfer device buffer must be allocated");
		NAB_ASSERT(state.staging_buffer != nullptr, "transfer staging buffer must be allocated");
	}

	static void submit_command_encoder(wgpudev::Device& device, WGPUCommandEncoder encoder) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(encoder != nullptr, "command encoder to submit must be non-null");

		NAB_DEFER(wgpuCommandEncoderRelease(encoder));
		const WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		if (commands == nullptr) { throw std::runtime_error("wgpuCommandEncoderFinish failed"); }
		NAB_DEFER(wgpuCommandBufferRelease(commands));
		wgpuQueueSubmit(device.queue, 1, &commands);

		NAB_ASSERT(commands != nullptr, "finished command buffer must be non-null");
	}

	static WGPUComputePipeline create_salted_compute_pipeline(const PipelineCreate& state, uint32_t salt) {
		validate_invariants(state);
		NAB_ASSERT(!state.config.graphics, "salted compute pipeline requires compute mode");

		const WGPUShaderModule shader_module = create_shader(*state.device, wgsl_text(pipeline_create_cs));
		NAB_DEFER(wgpuShaderModuleRelease(shader_module));

		WGPUConstantEntry constant = WGPU_CONSTANT_ENTRY_INIT;
		constant.key = { "0", 1 };
		constant.value = static_cast<double>(salt);
		WGPUComputePipelineDescriptor descriptor = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
		descriptor.layout = state.pipeline_layout;
		descriptor.compute.module = shader_module;
		descriptor.compute.constantCount = 1;
		descriptor.compute.constants = &constant;
		const WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(state.device->device, &descriptor);
		if (pipeline == nullptr) { throw std::runtime_error("wgpuDeviceCreateComputePipeline failed"); }

		NAB_ASSERT(pipeline != nullptr, "created salted compute pipeline must be non-null");
		return pipeline;
	}

	static WGPURenderPipeline create_salted_graphics_pipeline(const PipelineCreate& state, uint32_t salt) {
		validate_invariants(state);
		NAB_ASSERT(state.config.graphics, "salted graphics pipeline requires graphics mode");

		const WGPUShaderModule vertex_shader = create_shader(*state.device, wgsl_text(pipeline_create_vs));
		NAB_DEFER(wgpuShaderModuleRelease(vertex_shader));
		const WGPUShaderModule fragment_shader = create_shader(*state.device, wgsl_text(pipeline_create_fs));
		NAB_DEFER(wgpuShaderModuleRelease(fragment_shader));

		WGPUColorTargetState target_state = WGPU_COLOR_TARGET_STATE_INIT;
		target_state.format = WGPUTextureFormat_RGBA8Unorm;
		WGPUConstantEntry constant = WGPU_CONSTANT_ENTRY_INIT;
		constant.key = { "0", 1 };
		constant.value = static_cast<double>(salt);
		WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
		fragment.module = fragment_shader;
		fragment.targetCount = 1;
		fragment.targets = &target_state;
		fragment.constantCount = 1;
		fragment.constants = &constant;
		WGPURenderPipelineDescriptor descriptor = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		descriptor.layout = state.pipeline_layout;
		descriptor.vertex.module = vertex_shader;
		descriptor.primitive.topology = WGPUPrimitiveTopology_TriangleList;
		descriptor.fragment = &fragment;
		const WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(state.device->device, &descriptor);
		if (pipeline == nullptr) { throw std::runtime_error("wgpuDeviceCreateRenderPipeline failed"); }

		NAB_ASSERT(pipeline != nullptr, "created salted graphics pipeline must be non-null");
		return pipeline;
	}

	static nab::Image readback_graphics_pipeline(const PipelineCreate& state) {
		validate_invariants(state);
		NAB_ASSERT(state.config.graphics, "graphics pipeline readback requires graphics mode");

		const WGPURenderPipeline pipeline = create_salted_graphics_pipeline(state, 0);
		NAB_DEFER(wgpuRenderPipelineRelease(pipeline));
		Texture target = create_texture(*state.device, pipeline_create::kGraphicsEdge, pipeline_create::kGraphicsEdge, WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc);
		NAB_DEFER(destroy_texture(target));

		const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(state.device->device, nullptr);
		if (encoder == nullptr) { throw std::runtime_error("wgpuDeviceCreateCommandEncoder failed"); }
		const WGPURenderPassEncoder pass = begin_pass(encoder, target.view);
		wgpuRenderPassEncoderSetPipeline(pass, pipeline);
		wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);
		submit_command_encoder(*state.device, encoder);

		nab::Image image = read_texture(*state.device, target);

		NAB_ASSERT(image.width == pipeline_create::kGraphicsEdge, "graphics verification image width must match edge");
		NAB_ASSERT(image.height == pipeline_create::kGraphicsEdge, "graphics verification image height must match edge");
		return image;
	}

	static nab::Image readback_compute_pipeline(const PipelineCreate& state) {
		validate_invariants(state);
		NAB_ASSERT(!state.config.graphics, "compute pipeline readback requires compute mode");

		const WGPUComputePipeline pipeline = create_salted_compute_pipeline(state, 0);
		NAB_DEFER(wgpuComputePipelineRelease(pipeline));
		const uint64_t buffer_bytes = static_cast<uint64_t>(pipeline_create::kComputeWords) * sizeof(uint32_t);
		const WGPUBuffer buffer = create_buffer(*state.device, buffer_bytes, kStorageUsage);
		NAB_DEFER(wgpuBufferRelease(buffer));

		WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
		entry.binding = 0;
		entry.buffer = buffer;
		WGPUBindGroupDescriptor descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		descriptor.layout = state.bind_group_layout;
		descriptor.entryCount = 1;
		descriptor.entries = &entry;
		const WGPUBindGroup bind_group = wgpuDeviceCreateBindGroup(state.device->device, &descriptor);
		if (bind_group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }
		NAB_DEFER(wgpuBindGroupRelease(bind_group));

		const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(state.device->device, nullptr);
		if (encoder == nullptr) { throw std::runtime_error("wgpuDeviceCreateCommandEncoder failed"); }
		const WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
		if (pass == nullptr) {
			wgpuCommandEncoderRelease(encoder);
			throw std::runtime_error("wgpuCommandEncoderBeginComputePass failed");
		}
		wgpuComputePassEncoderSetPipeline(pass, pipeline);
		wgpuComputePassEncoderSetBindGroup(pass, 0, bind_group, 0, nullptr);
		wgpuComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1);
		wgpuComputePassEncoderEnd(pass);
		wgpuComputePassEncoderRelease(pass);
		submit_command_encoder(*state.device, encoder);

		const std::vector<uint8_t> bytes = read_buffer(*state.device, buffer, buffer_bytes);

		NAB_ASSERT(bytes.size() == buffer_bytes, "compute verification byte count must match expected words");
		return words_image(bytes.data(), bytes.size());
	}

	static void release_pipeline_create(PipelineCreate& state) {
		if (state.device != nullptr) { wait_idle(*state.device); }
		if (state.pipeline_layout != nullptr) {
			wgpuPipelineLayoutRelease(state.pipeline_layout);
			state.pipeline_layout = nullptr;
		}
		if (state.bind_group_layout != nullptr) {
			wgpuBindGroupLayoutRelease(state.bind_group_layout);
			state.bind_group_layout = nullptr;
		}

		NAB_ASSERT(state.pipeline_layout == nullptr, "released pipeline_create layout must be null");
		NAB_ASSERT(state.bind_group_layout == nullptr, "released pipeline_create bind group layout must be null");
	}

	static void validate_invariants(const PipelineCreate& state) {
		NAB_ASSERT(state.device != nullptr, "pipeline_create state must reference a live device");
		wgpudev::validate_invariants(*state.device);
		NAB_ASSERT(state.bind_group_layout != nullptr, "pipeline_create bind group layout must be allocated");
		NAB_ASSERT(state.pipeline_layout != nullptr, "pipeline_create pipeline layout must be allocated");
	}

} // namespace nab::dawn
