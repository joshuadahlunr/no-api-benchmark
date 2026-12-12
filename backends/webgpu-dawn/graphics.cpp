/// Raw WebGPU (Dawn) binding_changes and postprocess graphics benchmarks.
/// binding_changes binds the object array once in group 0 (indexed by firstInstance) and switches per-texture group 1 and per-index pipelines only when a draw changes state.
/// postprocess runs a render pass per pass with the previous target bound in its own bind group, relying on WebGPU's automatic texture usage tracking.

#include "context.h"

#include <nab/tests/binding_changes.h>
#include <nab/tests/postprocess.h>

#include <binding_changes_fs.h>
#include <binding_changes_vs.h>
#include <postprocess_fs_pattern.h>
#include <postprocess_fs_step.h>
#include <postprocess_vs.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace nab::dawn {

	namespace {

		enum class VertexInput : uint8_t {
			NONE,
			FLOAT2,
		};

		struct RenderPipelineConfig {
			WGPUPipelineLayout layout = nullptr;
			WGPUShaderModule vertex_shader = nullptr;
			WGPUShaderModule fragment_shader = nullptr;
			std::optional<uint32_t> fragment_constant; // override constant 0
			VertexInput vertex_input = VertexInput::NONE;
		};

		struct BindingChanges final : Test {
			wgpudev::Device* device = nullptr;
			binding_changes::Config config { };
			Frames frames { };
			Texture target { };
			std::vector<Texture> textures;
			std::vector<WGPUBindGroup> texture_bind_groups;
			std::vector<WGPURenderPipeline> pipelines;
			WGPUBuffer vertices = nullptr;
			WGPUBuffer indices = nullptr;
			WGPUBuffer objects = nullptr;
			WGPUSampler sampler = nullptr;
			std::array<WGPUBindGroupLayout, 2> bind_group_layouts { };
			WGPUPipelineLayout pipeline_layout = nullptr;
			WGPUBindGroup object_bind_group = nullptr;

			~BindingChanges() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

		struct Postprocess final : Test {
			wgpudev::Device* device = nullptr;
			postprocess::Config config { };
			Frames frames { };
			std::array<Texture, 2> targets { };
			std::array<WGPUBindGroup, 2> bind_groups { };
			WGPUSampler sampler = nullptr;
			WGPUBindGroupLayout bind_group_layout = nullptr;
			WGPUPipelineLayout pipeline_layout = nullptr;
			WGPUPipelineLayout empty_pipeline_layout = nullptr;
			WGPURenderPipeline pattern_pipeline = nullptr;
			WGPURenderPipeline step_pipeline = nullptr;

			~Postprocess() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static WGPUBindGroupLayout create_texture_bind_group_layout(wgpudev::Device& device);
	[[nodiscard]] static WGPUBindGroup create_texture_bind_group(wgpudev::Device& device, WGPUBindGroupLayout layout, WGPUTextureView view, WGPUSampler sampler);
	[[nodiscard]] static WGPURenderPipeline create_render_pipeline(wgpudev::Device& device, const RenderPipelineConfig& config);
	static void create_binding_changes_layouts(BindingChanges& state);
	static void create_binding_changes_textures(BindingChanges& state);
	static void create_binding_changes_pipelines(BindingChanges& state);
	static void release_binding_changes(BindingChanges& state);
	static void validate_invariants(const BindingChanges& state);
	static void create_postprocess_layouts(Postprocess& state);
	static void create_postprocess_pipelines(Postprocess& state);
	static void release_postprocess(Postprocess& state);
	static void validate_invariants(const Postprocess& state);

	std::unique_ptr<Test> create_binding_changes(wgpudev::Device& device, const Params& params) {
		wgpudev::validate_invariants(device);

		auto test = std::make_unique<BindingChanges>();
		test->device = &device;
		test->config = binding_changes::parse(params);
		test->frames = create_frames(device);

		const drawcalls::Config& grid = test->config.grid;
		const std::vector<float> vertices = drawcalls::make_vertices(grid);
		const std::vector<uint32_t> indices = drawcalls::make_indices();
		const std::vector<drawcalls::Object> objects = drawcalls::make_objects(grid);
		test->vertices = create_buffer(device, vertices.size() * sizeof(float), WGPUBufferUsage_Vertex, vertices.data());
		test->indices = create_buffer(device, indices.size() * sizeof(uint32_t), WGPUBufferUsage_Index, indices.data());
		test->objects = create_buffer(device, objects.size() * sizeof(drawcalls::Object), WGPUBufferUsage_Storage, objects.data());
		test->sampler = create_nearest_sampler(device);
		test->target = create_texture(device, grid.width, grid.height, WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc);

		create_binding_changes_layouts(*test);
		create_binding_changes_textures(*test);
		create_binding_changes_pipelines(*test);
		wgpudev::check_errors(device);

		validate_invariants(*test);
		return test;
	}

	BindingChanges::~BindingChanges() {
		release_binding_changes(*this);

		NAB_ASSERT(pipelines.empty(), "destroyed binding_changes pipeline list must be empty");
		NAB_ASSERT(target.texture == nullptr, "destroyed binding_changes target must be null");
	}

	FrameResult BindingChanges::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> completed = acquire_frame(frames, index)) { result.gpu.push_back(*completed); }
		const auto start_time = std::chrono::steady_clock::now();

		const WGPUCommandEncoder encoder = begin_frame(frames);
		const WGPURenderPassEncoder pass = begin_pass(encoder, target.view);
		wgpuRenderPassEncoderSetBindGroup(pass, 0, object_bind_group, 0, nullptr);
		wgpuRenderPassEncoderSetVertexBuffer(pass, 0, vertices, 0, WGPU_WHOLE_SIZE);
		wgpuRenderPassEncoderSetIndexBuffer(pass, indices, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);

		uint32_t bound_pipeline = UINT32_MAX;
		uint32_t bound_texture = UINT32_MAX;
		for (uint32_t i = 0; i < config.grid.draws; ++i) {
			const uint32_t pipeline_index = binding_changes::pipeline_of(config, i);
			const uint32_t texture_index = binding_changes::texture_of(config, i);
			if (pipeline_index != bound_pipeline) {
				wgpuRenderPassEncoderSetPipeline(pass, pipelines[pipeline_index]);
				bound_pipeline = pipeline_index;
			}
			if (texture_index != bound_texture) {
				wgpuRenderPassEncoderSetBindGroup(pass, 1, texture_bind_groups[texture_index], 0, nullptr);
				bound_texture = texture_index;
			}
			wgpuRenderPassEncoderDrawIndexed(pass, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), i);
		}
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();
		mark_frame_submitted(frames);

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> BindingChanges::drain() {
		validate_invariants(*this);

		std::vector<GpuSample> samples = drain_frames(frames);

		NAB_ASSERT(samples.size() <= Frames::kInFlight, "drained sample count cannot exceed frames in flight");
		return samples;
	}

	nab::Image BindingChanges::readback() {
		validate_invariants(*this);

		nab::Image image = read_texture(*device, target);

		NAB_ASSERT(image.width == config.grid.width, "binding_changes readback width must match config");
		NAB_ASSERT(image.height == config.grid.height, "binding_changes readback height must match config");
		return image;
	}

	std::unique_ptr<Test> create_postprocess(wgpudev::Device& device, const Params& params) {
		wgpudev::validate_invariants(device);

		auto test = std::make_unique<Postprocess>();
		test->device = &device;
		test->config = postprocess::parse(params);
		test->frames = create_frames(device);

		const WGPUTextureUsage target_usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopySrc;
		for (Texture& target : test->targets) { target = create_texture(device, test->config.width, test->config.height, target_usage); }
		test->sampler = create_nearest_sampler(device);
		create_postprocess_layouts(*test);
		create_postprocess_pipelines(*test);
		wgpudev::check_errors(device);

		validate_invariants(*test);
		return test;
	}

	Postprocess::~Postprocess() {
		release_postprocess(*this);

		NAB_ASSERT(pattern_pipeline == nullptr, "destroyed postprocess pattern pipeline must be null");
		NAB_ASSERT(step_pipeline == nullptr, "destroyed postprocess step pipeline must be null");
	}

	FrameResult Postprocess::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> completed = acquire_frame(frames, index)) { result.gpu.push_back(*completed); }
		const auto start_time = std::chrono::steady_clock::now();

		const WGPUCommandEncoder encoder = begin_frame(frames);
		for (uint32_t pass_index = 0; pass_index < config.passes; ++pass_index) {
			const uint32_t destination_index = pass_index % 2;
			const uint32_t source_index = 1 - destination_index;
			const WGPURenderPassEncoder pass = begin_pass(encoder, targets[destination_index].view);
			if (pass_index == 0) {
				wgpuRenderPassEncoderSetPipeline(pass, pattern_pipeline);
			} else {
				wgpuRenderPassEncoderSetPipeline(pass, step_pipeline);
				wgpuRenderPassEncoderSetBindGroup(pass, 0, bind_groups[source_index], 0, nullptr);
			}
			wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
			wgpuRenderPassEncoderEnd(pass);
			wgpuRenderPassEncoderRelease(pass);
		}
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();
		mark_frame_submitted(frames);

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Postprocess::drain() {
		validate_invariants(*this);

		std::vector<GpuSample> samples = drain_frames(frames);

		NAB_ASSERT(samples.size() <= Frames::kInFlight, "drained sample count cannot exceed frames in flight");
		return samples;
	}

	nab::Image Postprocess::readback() {
		validate_invariants(*this);

		const uint32_t final_index = postprocess::final_target(config);
		nab::Image image = read_texture(*device, targets[final_index]);

		NAB_ASSERT(image.width == config.width, "postprocess readback width must match config");
		NAB_ASSERT(image.height == config.height, "postprocess readback height must match config");
		return image;
	}

	// --- helpers ---

	static WGPUBindGroupLayout create_texture_bind_group_layout(wgpudev::Device& device) {
		wgpudev::validate_invariants(device);

		std::array<WGPUBindGroupLayoutEntry, 2> entries = {
			WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
			WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
		};
		entries[0].binding = 0;
		entries[0].visibility = WGPUShaderStage_Fragment;
		entries[0].texture.sampleType = WGPUTextureSampleType_Float;
		entries[0].texture.viewDimension = WGPUTextureViewDimension_2D;
		entries[1].binding = 1;
		entries[1].visibility = WGPUShaderStage_Fragment;
		entries[1].sampler.type = WGPUSamplerBindingType_Filtering;
		WGPUBindGroupLayoutDescriptor descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		descriptor.entryCount = entries.size();
		descriptor.entries = entries.data();
		const WGPUBindGroupLayout layout = wgpuDeviceCreateBindGroupLayout(device.device, &descriptor);
		if (layout == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroupLayout failed"); }

		NAB_ASSERT(layout != nullptr, "created texture bind group layout must be non-null");
		return layout;
	}

	static WGPUBindGroup create_texture_bind_group(wgpudev::Device& device, WGPUBindGroupLayout layout, WGPUTextureView view, WGPUSampler sampler) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(layout != nullptr, "texture bind group layout must be non-null");
		NAB_ASSERT(view != nullptr, "texture view must be non-null");
		NAB_ASSERT(sampler != nullptr, "sampler handle must be non-null");

		std::array<WGPUBindGroupEntry, 2> entries = {
			WGPU_BIND_GROUP_ENTRY_INIT,
			WGPU_BIND_GROUP_ENTRY_INIT,
		};
		entries[0].binding = 0;
		entries[0].textureView = view;
		entries[1].binding = 1;
		entries[1].sampler = sampler;
		WGPUBindGroupDescriptor descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		descriptor.layout = layout;
		descriptor.entryCount = entries.size();
		descriptor.entries = entries.data();
		const WGPUBindGroup bind_group = wgpuDeviceCreateBindGroup(device.device, &descriptor);
		if (bind_group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }

		NAB_ASSERT(bind_group != nullptr, "created texture bind group must be non-null");
		return bind_group;
	}

	static WGPURenderPipeline create_render_pipeline(wgpudev::Device& device, const RenderPipelineConfig& config) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(config.layout != nullptr, "pipeline layout must be non-null");
		NAB_ASSERT(config.vertex_shader != nullptr, "vertex shader module must be non-null");
		NAB_ASSERT(config.fragment_shader != nullptr, "fragment shader module must be non-null");

		WGPUVertexAttribute attribute = WGPU_VERTEX_ATTRIBUTE_INIT;
		attribute.format = WGPUVertexFormat_Float32x2;
		attribute.shaderLocation = 0;
		WGPUVertexBufferLayout vertex_layout = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
		vertex_layout.stepMode = WGPUVertexStepMode_Vertex;
		vertex_layout.arrayStride = 2 * sizeof(float);
		vertex_layout.attributeCount = 1;
		vertex_layout.attributes = &attribute;

		WGPUColorTargetState target_state = WGPU_COLOR_TARGET_STATE_INIT;
		target_state.format = WGPUTextureFormat_RGBA8Unorm;
		WGPUConstantEntry constant = WGPU_CONSTANT_ENTRY_INIT;
		constant.key = { "0", 1 };
		constant.value = config.fragment_constant.has_value() ? static_cast<double>(*config.fragment_constant) : 0.0;

		WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
		fragment.module = config.fragment_shader;
		fragment.targetCount = 1;
		fragment.targets = &target_state;
		fragment.constantCount = config.fragment_constant.has_value() ? 1 : 0;
		fragment.constants = config.fragment_constant.has_value() ? &constant : nullptr;

		WGPURenderPipelineDescriptor descriptor = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		descriptor.layout = config.layout;
		descriptor.vertex.module = config.vertex_shader;
		descriptor.vertex.bufferCount = config.vertex_input == VertexInput::FLOAT2 ? 1 : 0;
		descriptor.vertex.buffers = config.vertex_input == VertexInput::FLOAT2 ? &vertex_layout : nullptr;
		descriptor.primitive.topology = WGPUPrimitiveTopology_TriangleList;
		descriptor.primitive.cullMode = WGPUCullMode_None;
		descriptor.fragment = &fragment;
		const WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(device.device, &descriptor);
		if (pipeline == nullptr) { throw std::runtime_error("wgpuDeviceCreateRenderPipeline failed"); }

		NAB_ASSERT(pipeline != nullptr, "created graphics render pipeline must be non-null");
		return pipeline;
	}

	static void create_binding_changes_layouts(BindingChanges& state) {
		NAB_ASSERT(state.device != nullptr, "binding_changes state must reference a live device");
		NAB_ASSERT(state.objects != nullptr, "object buffer must exist before creating layouts");

		WGPUBindGroupLayoutEntry object_entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
		object_entry.binding = 0;
		object_entry.visibility = WGPUShaderStage_Vertex;
		object_entry.buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
		WGPUBindGroupLayoutDescriptor object_layout = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		object_layout.entryCount = 1;
		object_layout.entries = &object_entry;
		state.bind_group_layouts[0] = wgpuDeviceCreateBindGroupLayout(state.device->device, &object_layout);
		if (state.bind_group_layouts[0] == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroupLayout failed"); }
		state.bind_group_layouts[1] = create_texture_bind_group_layout(*state.device);

		WGPUPipelineLayoutDescriptor layout_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layout_descriptor.bindGroupLayoutCount = state.bind_group_layouts.size();
		layout_descriptor.bindGroupLayouts = state.bind_group_layouts.data();
		state.pipeline_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &layout_descriptor);
		if (state.pipeline_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreatePipelineLayout failed"); }

		WGPUBindGroupEntry object_binding = WGPU_BIND_GROUP_ENTRY_INIT;
		object_binding.binding = 0;
		object_binding.buffer = state.objects;
		object_binding.size = WGPU_WHOLE_SIZE;
		WGPUBindGroupDescriptor object_group = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		object_group.layout = state.bind_group_layouts[0];
		object_group.entryCount = 1;
		object_group.entries = &object_binding;
		state.object_bind_group = wgpuDeviceCreateBindGroup(state.device->device, &object_group);
		if (state.object_bind_group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }

		NAB_ASSERT(state.pipeline_layout != nullptr, "created binding_changes pipeline layout must be non-null");
		NAB_ASSERT(state.object_bind_group != nullptr, "created object bind group must be non-null");
	}

	static void create_binding_changes_textures(BindingChanges& state) {
		NAB_ASSERT(state.device != nullptr, "binding_changes state must reference a live device");
		NAB_ASSERT(state.bind_group_layouts[1] != nullptr, "texture bind group layout must exist");
		NAB_ASSERT(state.sampler != nullptr, "nearest sampler must exist");

		const WGPUTextureUsage texture_usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
		for (uint32_t texture_index = 0; texture_index < state.config.distinct; ++texture_index) {
			const Texture texture = create_texture(*state.device, binding_changes::kTextureSize, binding_changes::kTextureSize, texture_usage);
			state.textures.push_back(texture);
			const std::vector<uint32_t> pixels = binding_changes::make_texture(texture_index);
			write_texture(*state.device, texture, pixels.data());
			state.texture_bind_groups.push_back(create_texture_bind_group(*state.device, state.bind_group_layouts[1], texture.view, state.sampler));
		}

		NAB_ASSERT(state.textures.size() == state.config.distinct, "distinct texture count must match config");
		NAB_ASSERT(state.texture_bind_groups.size() == state.config.distinct, "texture bind group count must match config");
	}

	static void create_binding_changes_pipelines(BindingChanges& state) {
		NAB_ASSERT(state.device != nullptr, "binding_changes state must reference a live device");
		NAB_ASSERT(state.pipeline_layout != nullptr, "pipeline layout must exist before creating pipelines");

		const WGPUShaderModule vertex_shader = create_shader(*state.device, wgsl_text(binding_changes_vs));
		NAB_DEFER(wgpuShaderModuleRelease(vertex_shader));
		const WGPUShaderModule fragment_shader = create_shader(*state.device, wgsl_text(binding_changes_fs));
		NAB_DEFER(wgpuShaderModuleRelease(fragment_shader));

		for (uint32_t pipeline_index = 0; pipeline_index < state.config.distinct; ++pipeline_index) {
			const RenderPipelineConfig pipeline_config {
				.layout = state.pipeline_layout,
				.vertex_shader = vertex_shader,
				.fragment_shader = fragment_shader,
				.fragment_constant = pipeline_index,
				.vertex_input = VertexInput::FLOAT2,
			};
			state.pipelines.push_back(create_render_pipeline(*state.device, pipeline_config));
		}

		NAB_ASSERT(state.pipelines.size() == state.config.distinct, "distinct pipeline count must match config");
	}

	static void release_binding_changes(BindingChanges& state) {
		if (state.device != nullptr) { wait_idle(*state.device); }
		destroy_frames(state.frames);
		for (const WGPURenderPipeline pipeline : state.pipelines) { wgpuRenderPipelineRelease(pipeline); }
		state.pipelines.clear();
		for (const WGPUBindGroup bind_group : state.texture_bind_groups) { wgpuBindGroupRelease(bind_group); }
		state.texture_bind_groups.clear();
		for (Texture& texture : state.textures) { destroy_texture(texture); }
		state.textures.clear();
		if (state.object_bind_group != nullptr) {
			wgpuBindGroupRelease(state.object_bind_group);
			state.object_bind_group = nullptr;
		}
		if (state.pipeline_layout != nullptr) {
			wgpuPipelineLayoutRelease(state.pipeline_layout);
			state.pipeline_layout = nullptr;
		}
		for (WGPUBindGroupLayout& layout : state.bind_group_layouts) {
			if (layout != nullptr) {
				wgpuBindGroupLayoutRelease(layout);
				layout = nullptr;
			}
		}
		if (state.sampler != nullptr) {
			wgpuSamplerRelease(state.sampler);
			state.sampler = nullptr;
		}
		destroy_texture(state.target);
		for (WGPUBuffer* buffer : { &state.vertices, &state.indices, &state.objects }) {
			if (*buffer != nullptr) {
				wgpuBufferRelease(*buffer);
				*buffer = nullptr;
			}
		}

		NAB_ASSERT(state.object_bind_group == nullptr, "released object bind group must be null");
		NAB_ASSERT(state.pipeline_layout == nullptr, "released pipeline layout must be null");
	}

	static void validate_invariants(const BindingChanges& state) {
		NAB_ASSERT(state.device != nullptr, "binding_changes state must reference a live device");
		wgpudev::validate_invariants(*state.device);
		dawn::validate_invariants(state.frames);
		dawn::validate_invariants(state.target);
		NAB_ASSERT(state.config.distinct > 0, "binding_changes distinct count must be positive");
		NAB_ASSERT(state.textures.size() == state.config.distinct, "binding_changes texture count must match distinct");
		NAB_ASSERT(state.texture_bind_groups.size() == state.config.distinct, "texture bind group count must match distinct");
		NAB_ASSERT(state.pipelines.size() == state.config.distinct, "binding_changes pipeline count must match distinct");
		NAB_ASSERT(state.vertices != nullptr, "binding_changes vertex buffer must be allocated");
		NAB_ASSERT(state.indices != nullptr, "binding_changes index buffer must be allocated");
		NAB_ASSERT(state.objects != nullptr, "binding_changes object buffer must be allocated");
		NAB_ASSERT(state.object_bind_group != nullptr, "binding_changes object bind group must be allocated");
	}

	static void create_postprocess_layouts(Postprocess& state) {
		NAB_ASSERT(state.device != nullptr, "postprocess state must reference a live device");
		NAB_ASSERT(state.sampler != nullptr, "postprocess sampler must exist before creating bindings");

		state.bind_group_layout = create_texture_bind_group_layout(*state.device);
		WGPUPipelineLayoutDescriptor layout_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layout_descriptor.bindGroupLayoutCount = 1;
		layout_descriptor.bindGroupLayouts = &state.bind_group_layout;
		state.pipeline_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &layout_descriptor);
		if (state.pipeline_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreatePipelineLayout failed"); }

		// Pass 0 samples nothing, so its pipeline uses an empty pipeline layout.
		const WGPUPipelineLayoutDescriptor empty_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		state.empty_pipeline_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &empty_descriptor);
		if (state.empty_pipeline_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreatePipelineLayout failed"); }
		for (uint32_t i = 0; i < state.bind_groups.size(); ++i) { state.bind_groups[i] = create_texture_bind_group(*state.device, state.bind_group_layout, state.targets[i].view, state.sampler); }

		NAB_ASSERT(state.pipeline_layout != nullptr, "created postprocess pipeline layout must be non-null");
		NAB_ASSERT(state.empty_pipeline_layout != nullptr, "created empty pipeline layout must be non-null");
	}

	static void create_postprocess_pipelines(Postprocess& state) {
		NAB_ASSERT(state.device != nullptr, "postprocess state must reference a live device");
		NAB_ASSERT(state.pipeline_layout != nullptr, "postprocess pipeline layout must exist");
		NAB_ASSERT(state.empty_pipeline_layout != nullptr, "postprocess empty pipeline layout must exist");

		const WGPUShaderModule vertex_shader = create_shader(*state.device, wgsl_text(postprocess_vs));
		NAB_DEFER(wgpuShaderModuleRelease(vertex_shader));
		const WGPUShaderModule pattern_shader = create_shader(*state.device, wgsl_text(postprocess_fs_pattern));
		NAB_DEFER(wgpuShaderModuleRelease(pattern_shader));
		const WGPUShaderModule step_shader = create_shader(*state.device, wgsl_text(postprocess_fs_step));
		NAB_DEFER(wgpuShaderModuleRelease(step_shader));

		state.pattern_pipeline = create_render_pipeline(*state.device, { .layout = state.empty_pipeline_layout, .vertex_shader = vertex_shader, .fragment_shader = pattern_shader });
		state.step_pipeline = create_render_pipeline(*state.device, { .layout = state.pipeline_layout, .vertex_shader = vertex_shader, .fragment_shader = step_shader });

		NAB_ASSERT(state.pattern_pipeline != nullptr, "created pattern pipeline must be non-null");
		NAB_ASSERT(state.step_pipeline != nullptr, "created step pipeline must be non-null");
	}

	static void release_postprocess(Postprocess& state) {
		if (state.device != nullptr) { wait_idle(*state.device); }
		destroy_frames(state.frames);
		if (state.pattern_pipeline != nullptr) {
			wgpuRenderPipelineRelease(state.pattern_pipeline);
			state.pattern_pipeline = nullptr;
		}
		if (state.step_pipeline != nullptr) {
			wgpuRenderPipelineRelease(state.step_pipeline);
			state.step_pipeline = nullptr;
		}
		for (WGPUBindGroup& bind_group : state.bind_groups) {
			if (bind_group != nullptr) {
				wgpuBindGroupRelease(bind_group);
				bind_group = nullptr;
			}
		}
		if (state.pipeline_layout != nullptr) {
			wgpuPipelineLayoutRelease(state.pipeline_layout);
			state.pipeline_layout = nullptr;
		}
		if (state.empty_pipeline_layout != nullptr) {
			wgpuPipelineLayoutRelease(state.empty_pipeline_layout);
			state.empty_pipeline_layout = nullptr;
		}
		if (state.bind_group_layout != nullptr) {
			wgpuBindGroupLayoutRelease(state.bind_group_layout);
			state.bind_group_layout = nullptr;
		}
		if (state.sampler != nullptr) {
			wgpuSamplerRelease(state.sampler);
			state.sampler = nullptr;
		}
		for (Texture& target : state.targets) { destroy_texture(target); }

		NAB_ASSERT(state.pattern_pipeline == nullptr, "released pattern pipeline must be null");
		NAB_ASSERT(state.step_pipeline == nullptr, "released step pipeline must be null");
	}

	static void validate_invariants(const Postprocess& state) {
		NAB_ASSERT(state.device != nullptr, "postprocess state must reference a live device");
		wgpudev::validate_invariants(*state.device);
		dawn::validate_invariants(state.frames);
		NAB_ASSERT(state.config.passes > 0, "postprocess pass count must be positive");
		for (const Texture& target : state.targets) { dawn::validate_invariants(target); }
		for (const WGPUBindGroup bind_group : state.bind_groups) { NAB_ASSERT(bind_group != nullptr, "postprocess target bind group must be allocated"); }
		NAB_ASSERT(state.pattern_pipeline != nullptr, "postprocess pattern pipeline must be allocated");
		NAB_ASSERT(state.step_pipeline != nullptr, "postprocess step pipeline must be allocated");
	}

} // namespace nab::dawn
