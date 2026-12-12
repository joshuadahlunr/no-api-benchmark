/// Raw WebGPU (Dawn) drawcalls benchmark serving as the baseline for WebGPU draw overhead.
/// Uses explicit pipeline and bind group layouts, one bind group, vertex and index buffers bound once per pass, and two frames in flight.
///
/// Variants (see nab/tests/drawcalls.h):
/// - `native`: dynamic-offset uniform binding per draw, WebGPU's idiomatic per-draw data path.
/// - `baseinstance`: object index passed as firstInstance on each indexed draw call.
/// - `indirect`: one drawIndexedIndirect per draw requiring indirect-first-instance because core WebGPU has no multi-draw-indirect.
/// - `push`: unsupported because core WebGPU has no push constants.

#include "context.h"

#include <nab/tests/drawcalls.h>

#include <drawcalls_fs.h>
#include <drawcalls_vs_dynamic.h>
#include <drawcalls_vs_instance.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace nab::dawn {

	namespace {

		enum class DrawVariant : uint8_t {
			DYNAMIC,
			BASE_INSTANCE,
			INDIRECT,
		};

		struct Drawcalls final : Test {
			wgpudev::Device* device = nullptr;
			drawcalls::Config config { };
			Frames frames { };
			Texture target { };
			WGPUBuffer vertices = nullptr;
			WGPUBuffer indices = nullptr;
			WGPUBuffer objects = nullptr;
			WGPUBuffer indirect = nullptr;
			WGPUBindGroupLayout bind_group_layout = nullptr;
			WGPUBindGroup bind_group = nullptr;
			WGPUPipelineLayout pipeline_layout = nullptr;
			WGPURenderPipeline pipeline = nullptr;
			uint64_t object_stride_bytes = sizeof(drawcalls::Object);
			DrawVariant variant = DrawVariant::DYNAMIC;

			~Drawcalls() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static DrawVariant parse_variant(const wgpudev::Device& device, const drawcalls::Config& config);
	static void create_drawcall_buffers(Drawcalls& state);
	static void create_drawcall_bindings(Drawcalls& state);
	static void create_drawcall_pipeline(Drawcalls& state);
	static void record_drawcalls(const Drawcalls& state, WGPURenderPassEncoder pass);
	static void release_drawcalls(Drawcalls& state);
	static void validate_invariants(const Drawcalls& state);

	std::unique_ptr<Test> create_drawcalls(wgpudev::Device& device, const Params& params) {
		wgpudev::validate_invariants(device);

		const drawcalls::Config config = drawcalls::parse(params);
		const DrawVariant variant = parse_variant(device, config);

		auto test = std::make_unique<Drawcalls>();
		test->device = &device;
		test->config = config;
		test->variant = variant;
		test->frames = create_frames(device);
		create_drawcall_buffers(*test);
		create_drawcall_bindings(*test);
		create_drawcall_pipeline(*test);
		test->target = create_texture(device, test->config.width, test->config.height, WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc);
		wgpudev::check_errors(device);

		validate_invariants(*test);
		return test;
	}

	Drawcalls::~Drawcalls() {
		release_drawcalls(*this);

		NAB_ASSERT(pipeline == nullptr, "destroyed drawcalls pipeline must be null");
		NAB_ASSERT(target.texture == nullptr, "destroyed drawcalls target must be null");
	}

	FrameResult Drawcalls::frame(uint64_t index) {
		validate_invariants(*this);

		FrameResult result;
		if (const std::optional<GpuSample> completed = acquire_frame(frames, index)) { result.gpu.push_back(*completed); }
		const auto start_time = std::chrono::steady_clock::now();

		const WGPUCommandEncoder encoder = begin_frame(frames);
		const WGPURenderPassEncoder pass = begin_pass(encoder, target.view);
		record_drawcalls(*this, pass);
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);
		submit_frame(frames);

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();
		mark_frame_submitted(frames);

		NAB_ASSERT(result.cpu_ns >= 0.0, "measured CPU frame time must be non-negative");
		return result;
	}

	std::vector<GpuSample> Drawcalls::drain() {
		validate_invariants(*this);

		std::vector<GpuSample> samples = drain_frames(frames);

		NAB_ASSERT(samples.size() <= Frames::kInFlight, "drained sample count cannot exceed frames in flight");
		return samples;
	}

	nab::Image Drawcalls::readback() {
		validate_invariants(*this);

		nab::Image image = read_texture(*device, target);

		NAB_ASSERT(image.width == config.width, "drawcalls readback width must match config");
		NAB_ASSERT(image.height == config.height, "drawcalls readback height must match config");
		return image;
	}

	// --- helpers ---

	static DrawVariant parse_variant(const wgpudev::Device& device, const drawcalls::Config& config) {
		wgpudev::validate_invariants(device);
		NAB_ASSERT(!config.variant.empty(), "drawcalls variant name must be non-empty");

		if (config.variant == "push") { throw Unsupported("core WebGPU has no push constants; its per-draw data is a dynamic offset (variant native)"); }
		if (config.variant == "native") { return DrawVariant::DYNAMIC; }
		if (config.variant == "baseinstance") { return DrawVariant::BASE_INSTANCE; }
		if (wgpuDeviceHasFeature(device.device, WGPUFeatureName_IndirectFirstInstance) == WGPU_FALSE) { throw Unsupported("device lacks indirect-first-instance"); }

		NAB_ASSERT(config.variant == "indirect", "unrecognized drawcalls variant must not reach indirect path");
		return DrawVariant::INDIRECT;
	}

	static void create_drawcall_buffers(Drawcalls& state) {
		NAB_ASSERT(state.device != nullptr, "drawcalls state must reference a live device");
		NAB_ASSERT(state.config.draws > 0, "drawcalls count must be positive");

		const std::vector<float> vertices = drawcalls::make_vertices(state.config);
		const std::vector<uint32_t> indices = drawcalls::make_indices();
		const std::vector<drawcalls::Object> objects = drawcalls::make_objects(state.config);
		state.vertices = create_buffer(*state.device, vertices.size() * sizeof(float), WGPUBufferUsage_Vertex, vertices.data());
		state.indices = create_buffer(*state.device, indices.size() * sizeof(uint32_t), WGPUBufferUsage_Index, indices.data());

		if (state.variant == DrawVariant::DYNAMIC) {
			// Space objects to the minimum uniform buffer offset alignment for dynamic offsets.
			state.object_stride_bytes = align_up(sizeof(drawcalls::Object), state.device->limits.minUniformBufferOffsetAlignment);
			std::vector<uint8_t> spaced(state.object_stride_bytes * objects.size());
			for (size_t i = 0; i < objects.size(); ++i) { std::memcpy(spaced.data() + (i * state.object_stride_bytes), &objects[i], sizeof(drawcalls::Object)); }
			state.objects = create_buffer(*state.device, spaced.size(), WGPUBufferUsage_Uniform, spaced.data());
		} else {
			state.objects = create_buffer(*state.device, objects.size() * sizeof(drawcalls::Object), WGPUBufferUsage_Storage, objects.data());
		}

		if (state.variant == DrawVariant::INDIRECT) {
			const std::vector<drawcalls::DrawIndexedIndirect> commands = drawcalls::make_indirect(state.config);
			state.indirect = create_buffer(*state.device, commands.size() * sizeof(drawcalls::DrawIndexedIndirect), WGPUBufferUsage_Indirect, commands.data());
		}

		NAB_ASSERT(state.vertices != nullptr, "created drawcalls vertex buffer must be non-null");
		NAB_ASSERT(state.indices != nullptr, "created drawcalls index buffer must be non-null");
		NAB_ASSERT(state.objects != nullptr, "created drawcalls object buffer must be non-null");
	}

	static void create_drawcall_bindings(Drawcalls& state) {
		NAB_ASSERT(state.device != nullptr, "drawcalls state must reference a live device");
		NAB_ASSERT(state.objects != nullptr, "drawcalls object buffer must exist before binding creation");

		WGPUBindGroupLayoutEntry layout_entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
		layout_entry.visibility = WGPUShaderStage_Vertex;
		if (state.variant == DrawVariant::DYNAMIC) {
			layout_entry.binding = 1;
			layout_entry.buffer.type = WGPUBufferBindingType_Uniform;
			layout_entry.buffer.hasDynamicOffset = WGPU_TRUE;
			layout_entry.buffer.minBindingSize = sizeof(drawcalls::Object);
		} else {
			layout_entry.binding = 0;
			layout_entry.buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
		}
		WGPUBindGroupLayoutDescriptor layout_descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		layout_descriptor.entryCount = 1;
		layout_descriptor.entries = &layout_entry;
		state.bind_group_layout = wgpuDeviceCreateBindGroupLayout(state.device->device, &layout_descriptor);
		if (state.bind_group_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroupLayout failed"); }

		WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
		entry.binding = layout_entry.binding;
		entry.buffer = state.objects;
		entry.size = state.variant == DrawVariant::DYNAMIC ? sizeof(drawcalls::Object) : WGPU_WHOLE_SIZE;
		WGPUBindGroupDescriptor group_descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		group_descriptor.layout = state.bind_group_layout;
		group_descriptor.entryCount = 1;
		group_descriptor.entries = &entry;
		state.bind_group = wgpuDeviceCreateBindGroup(state.device->device, &group_descriptor);
		if (state.bind_group == nullptr) { throw std::runtime_error("wgpuDeviceCreateBindGroup failed"); }

		WGPUPipelineLayoutDescriptor pipeline_layout_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		pipeline_layout_descriptor.bindGroupLayoutCount = 1;
		pipeline_layout_descriptor.bindGroupLayouts = &state.bind_group_layout;
		state.pipeline_layout = wgpuDeviceCreatePipelineLayout(state.device->device, &pipeline_layout_descriptor);
		if (state.pipeline_layout == nullptr) { throw std::runtime_error("wgpuDeviceCreatePipelineLayout failed"); }

		NAB_ASSERT(state.bind_group_layout != nullptr, "created drawcalls bind group layout must be non-null");
		NAB_ASSERT(state.bind_group != nullptr, "created drawcalls bind group must be non-null");
		NAB_ASSERT(state.pipeline_layout != nullptr, "created drawcalls pipeline layout must be non-null");
	}

	static void create_drawcall_pipeline(Drawcalls& state) {
		NAB_ASSERT(state.device != nullptr, "drawcalls state must reference a live device");
		NAB_ASSERT(state.pipeline_layout != nullptr, "drawcalls pipeline layout must exist before pipeline creation");

		const WGPUStringView vertex_source = state.variant == DrawVariant::DYNAMIC ? wgsl_text(drawcalls_vs_dynamic) : wgsl_text(drawcalls_vs_instance);
		const WGPUShaderModule vertex_shader = create_shader(*state.device, vertex_source);
		NAB_DEFER(wgpuShaderModuleRelease(vertex_shader));
		const WGPUShaderModule fragment_shader = create_shader(*state.device, wgsl_text(drawcalls_fs));
		NAB_DEFER(wgpuShaderModuleRelease(fragment_shader));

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
		WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
		fragment.module = fragment_shader;
		fragment.targetCount = 1;
		fragment.targets = &target_state;

		WGPURenderPipelineDescriptor descriptor = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		descriptor.layout = state.pipeline_layout;
		descriptor.vertex.module = vertex_shader;
		descriptor.vertex.bufferCount = 1;
		descriptor.vertex.buffers = &vertex_layout;
		descriptor.primitive.topology = WGPUPrimitiveTopology_TriangleList;
		descriptor.primitive.cullMode = WGPUCullMode_None;
		descriptor.fragment = &fragment;
		state.pipeline = wgpuDeviceCreateRenderPipeline(state.device->device, &descriptor);
		if (state.pipeline == nullptr) { throw std::runtime_error("wgpuDeviceCreateRenderPipeline failed"); }

		NAB_ASSERT(state.pipeline != nullptr, "created drawcalls render pipeline must be non-null");
	}

	static void record_drawcalls(const Drawcalls& state, WGPURenderPassEncoder pass) {
		validate_invariants(state);
		NAB_ASSERT(pass != nullptr, "render pass encoder must be non-null");

		wgpuRenderPassEncoderSetPipeline(pass, state.pipeline);
		wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.vertices, 0, WGPU_WHOLE_SIZE);
		wgpuRenderPassEncoderSetIndexBuffer(pass, state.indices, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);

		const uint32_t draw_count = state.config.draws;
		// clang-format off
		switch (state.variant) {
		break; case DrawVariant::DYNAMIC:
			for (uint32_t i = 0; i < draw_count; ++i) {
				const uint32_t offset = static_cast<uint32_t>(i * state.object_stride_bytes);
				wgpuRenderPassEncoderSetBindGroup(pass, 0, state.bind_group, 1, &offset);
				wgpuRenderPassEncoderDrawIndexed(pass, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), 0);
			}
		break; case DrawVariant::BASE_INSTANCE:
			wgpuRenderPassEncoderSetBindGroup(pass, 0, state.bind_group, 0, nullptr);
			for (uint32_t i = 0; i < draw_count; ++i) { wgpuRenderPassEncoderDrawIndexed(pass, drawcalls::kIndicesPerDraw, 1, 0, static_cast<int32_t>(i * drawcalls::kVerticesPerDraw), i); }
		break; case DrawVariant::INDIRECT:
			wgpuRenderPassEncoderSetBindGroup(pass, 0, state.bind_group, 0, nullptr);
			for (uint32_t i = 0; i < draw_count; ++i) { wgpuRenderPassEncoderDrawIndexedIndirect(pass, state.indirect, static_cast<uint64_t>(i) * sizeof(drawcalls::DrawIndexedIndirect)); }
		}
		// clang-format on
	}

	static void release_drawcalls(Drawcalls& state) {
		if (state.device != nullptr) { wait_idle(*state.device); }
		destroy_frames(state.frames);
		if (state.bind_group != nullptr) {
			wgpuBindGroupRelease(state.bind_group);
			state.bind_group = nullptr;
		}
		if (state.bind_group_layout != nullptr) {
			wgpuBindGroupLayoutRelease(state.bind_group_layout);
			state.bind_group_layout = nullptr;
		}
		if (state.pipeline_layout != nullptr) {
			wgpuPipelineLayoutRelease(state.pipeline_layout);
			state.pipeline_layout = nullptr;
		}
		if (state.pipeline != nullptr) {
			wgpuRenderPipelineRelease(state.pipeline);
			state.pipeline = nullptr;
		}
		destroy_texture(state.target);
		for (WGPUBuffer* buffer : { &state.vertices, &state.indices, &state.objects, &state.indirect }) {
			if (*buffer != nullptr) {
				wgpuBufferRelease(*buffer);
				*buffer = nullptr;
			}
		}

		NAB_ASSERT(state.pipeline == nullptr, "released drawcalls pipeline must be null");
		NAB_ASSERT(state.bind_group == nullptr, "released drawcalls bind group must be null");
		NAB_ASSERT(state.vertices == nullptr, "released drawcalls vertex buffer must be null");
	}

	static void validate_invariants(const Drawcalls& state) {
		NAB_ASSERT(state.device != nullptr, "drawcalls state must reference a live device");
		wgpudev::validate_invariants(*state.device);
		dawn::validate_invariants(state.frames);
		dawn::validate_invariants(state.target);
		NAB_ASSERT(state.config.draws > 0, "drawcalls count must be positive");
		NAB_ASSERT(state.vertices != nullptr, "drawcalls vertex buffer must be allocated");
		NAB_ASSERT(state.indices != nullptr, "drawcalls index buffer must be allocated");
		NAB_ASSERT(state.objects != nullptr, "drawcalls object buffer must be allocated");
		NAB_ASSERT(state.variant != DrawVariant::INDIRECT || state.indirect != nullptr, "indirect variant requires indirect buffer");
		NAB_ASSERT(state.variant == DrawVariant::INDIRECT || state.indirect == nullptr, "non-indirect variant must not allocate indirect buffer");
		NAB_ASSERT(state.bind_group_layout != nullptr, "drawcalls bind group layout must be allocated");
		NAB_ASSERT(state.bind_group != nullptr, "drawcalls bind group must be allocated");
		NAB_ASSERT(state.pipeline_layout != nullptr, "drawcalls pipeline layout must be allocated");
		NAB_ASSERT(state.pipeline != nullptr, "drawcalls render pipeline must be allocated");
	}

} // namespace nab::dawn
