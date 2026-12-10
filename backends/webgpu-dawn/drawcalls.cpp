// Raw WebGPU (Dawn) drawcalls: the WebGPU reference row, against which no-api/WebGPU's overhead is
// read, as raw Vulkan is for no-api/Vulkan.
//
// Written the way a performance-minded WebGPU renderer would: explicit pipeline and bind group
// layouts, one bind group, the vertex and index buffers bound once per pass, two frames in flight.
//
// Variants (see nab/tests/drawcalls.h):
//   native        a dynamic-offset uniform binding per draw, WebGPU's idiomatic per-draw data
//   baseinstance  the object index as firstInstance of each drawIndexed
//   indirect      one drawIndexedIndirect per draw: core WebGPU has no multi-draw-indirect, and a
//                 non-zero firstInstance in the arguments needs the indirect-first-instance feature
//   push          unsupported: core WebGPU has no push constants

#include "context.h"

#include <nab/tests/drawcalls.h>

#include <drawcalls_fs.h>
#include <drawcalls_vs_dynamic.h>
#include <drawcalls_vs_instance.h>

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace nab::dawn {

namespace {

class Drawcalls final : public Test {
public:
	Drawcalls(wgpudev::Device& device, const Params& params) : dev_(device), cfg_(drawcalls::parse(params)), frames_(device) {
		if(cfg_.variant == "push")
			throw Unsupported("core WebGPU has no push constants; its per-draw data is a dynamic offset (variant native)");
		if(cfg_.variant == "native") variant_ = Variant::Dynamic;
		else if(cfg_.variant == "baseinstance") variant_ = Variant::BaseInstance;
		else variant_ = Variant::Indirect;
		if(variant_ == Variant::Indirect && !wgpuDeviceHasFeature(dev_.device, WGPUFeatureName_IndirectFirstInstance))
			throw Unsupported("device lacks indirect-first-instance");

		create_buffers();
		create_pipeline();
		target_ = create_texture(dev_, cfg_.width, cfg_.height, WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc);
		wgpudev::check_errors(dev_);
	}

	~Drawcalls() override {
		wait_idle(dev_);
		if(bind_group_) wgpuBindGroupRelease(bind_group_);
		if(bind_group_layout_) wgpuBindGroupLayoutRelease(bind_group_layout_);
		if(pipeline_layout_) wgpuPipelineLayoutRelease(pipeline_layout_);
		if(pipeline_) wgpuRenderPipelineRelease(pipeline_);
		destroy(target_);
		for(WGPUBuffer b: {vertices_, indices_, objects_, indirect_})
			if(b) wgpuBufferRelease(b);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		WGPUCommandEncoder encoder = frames_.begin();
		WGPURenderPassEncoder pass = begin_pass(encoder, target_.view);
		wgpuRenderPassEncoderSetPipeline(pass, pipeline_);
		wgpuRenderPassEncoderSetVertexBuffer(pass, 0, vertices_, 0, WGPU_WHOLE_SIZE);
		wgpuRenderPassEncoderSetIndexBuffer(pass, indices_, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);

		const uint32_t n = cfg_.draws;
		switch(variant_) {
		case Variant::Dynamic:
			for(uint32_t i = 0; i < n; ++i) {
				uint32_t offset = (uint32_t)(i * object_stride_);
				wgpuRenderPassEncoderSetBindGroup(pass, 0, bind_group_, 1, &offset);
				wgpuRenderPassEncoderDrawIndexed(pass, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), 0);
			}
			break;
		case Variant::BaseInstance:
			wgpuRenderPassEncoderSetBindGroup(pass, 0, bind_group_, 0, nullptr);
			for(uint32_t i = 0; i < n; ++i)
				wgpuRenderPassEncoderDrawIndexed(pass, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), i);
			break;
		case Variant::Indirect:
			wgpuRenderPassEncoderSetBindGroup(pass, 0, bind_group_, 0, nullptr);
			for(uint32_t i = 0; i < n; ++i)
				wgpuRenderPassEncoderDrawIndexedIndirect(pass, indirect_, (uint64_t)i * sizeof(drawcalls::DrawIndexedIndirect));
			break;
		}

		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		frames_.submitted();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }
	nab::Image readback() override { return read_texture(dev_, target_); }

private:
	enum class Variant { Dynamic, BaseInstance, Indirect };

	void create_buffers() {
		auto vertices = drawcalls::make_vertices(cfg_);
		auto indices = drawcalls::make_indices();
		auto objects = drawcalls::make_objects(cfg_);
		vertices_ = create_buffer(dev_, vertices.size() * sizeof(float), WGPUBufferUsage_Vertex, vertices.data());
		indices_ = create_buffer(dev_, indices.size() * sizeof(uint32_t), WGPUBufferUsage_Index, indices.data());

		if(variant_ == Variant::Dynamic) {
			// Each object at its own dynamic offset, so spaced out to the offset alignment
			object_stride_ = align_up(sizeof(drawcalls::Object), dev_.limits.minUniformBufferOffsetAlignment);
			std::vector<uint8_t> spaced(object_stride_ * objects.size());
			for(size_t i = 0; i < objects.size(); ++i)
				std::memcpy(spaced.data() + i * object_stride_, &objects[i], sizeof(drawcalls::Object));
			objects_ = create_buffer(dev_, spaced.size(), WGPUBufferUsage_Uniform, spaced.data());
		} else {
			objects_ = create_buffer(dev_, objects.size() * sizeof(drawcalls::Object), WGPUBufferUsage_Storage, objects.data());
		}

		if(variant_ == Variant::Indirect) {
			auto cmds = drawcalls::make_indirect(cfg_);
			indirect_ = create_buffer(dev_, cmds.size() * sizeof(drawcalls::DrawIndexedIndirect), WGPUBufferUsage_Indirect, cmds.data());
		}
	}

	void create_pipeline() {
		WGPUBindGroupLayoutEntry layout_entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
		layout_entry.visibility = WGPUShaderStage_Vertex;
		if(variant_ == Variant::Dynamic) {
			layout_entry.binding = 1;
			layout_entry.buffer.type = WGPUBufferBindingType_Uniform;
			layout_entry.buffer.hasDynamicOffset = true;
			layout_entry.buffer.minBindingSize = sizeof(drawcalls::Object);
		} else {
			layout_entry.binding = 0;
			layout_entry.buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
		}
		WGPUBindGroupLayoutDescriptor layout_desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		layout_desc.entryCount = 1;
		layout_desc.entries = &layout_entry;
		bind_group_layout_ = wgpuDeviceCreateBindGroupLayout(dev_.device, &layout_desc);

		WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
		entry.binding = layout_entry.binding;
		entry.buffer = objects_;
		entry.size = variant_ == Variant::Dynamic ? sizeof(drawcalls::Object) : WGPU_WHOLE_SIZE;
		WGPUBindGroupDescriptor group_desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		group_desc.layout = bind_group_layout_;
		group_desc.entryCount = 1;
		group_desc.entries = &entry;
		bind_group_ = wgpuDeviceCreateBindGroup(dev_.device, &group_desc);

		WGPUPipelineLayoutDescriptor pipeline_layout_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		pipeline_layout_desc.bindGroupLayoutCount = 1;
		pipeline_layout_desc.bindGroupLayouts = &bind_group_layout_;
		pipeline_layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &pipeline_layout_desc);

		WGPUShaderModule vs = create_shader(dev_, variant_ == Variant::Dynamic ? text(drawcalls_vs_dynamic) : text(drawcalls_vs_instance));
		WGPUShaderModule fs = create_shader(dev_, text(drawcalls_fs));

		WGPUVertexAttribute attribute = WGPU_VERTEX_ATTRIBUTE_INIT;
		attribute.format = WGPUVertexFormat_Float32x2;
		attribute.shaderLocation = 0;
		WGPUVertexBufferLayout vertex_layout = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
		vertex_layout.stepMode = WGPUVertexStepMode_Vertex;
		vertex_layout.arrayStride = 2 * sizeof(float);
		vertex_layout.attributeCount = 1;
		vertex_layout.attributes = &attribute;

		WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
		target.format = WGPUTextureFormat_RGBA8Unorm;
		WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
		fragment.module = fs;
		fragment.targetCount = 1;
		fragment.targets = &target;

		WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		desc.layout = pipeline_layout_;
		desc.vertex.module = vs;
		desc.vertex.bufferCount = 1;
		desc.vertex.buffers = &vertex_layout;
		desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
		desc.primitive.cullMode = WGPUCullMode_None;
		desc.fragment = &fragment;
		pipeline_ = wgpuDeviceCreateRenderPipeline(dev_.device, &desc);
		wgpuShaderModuleRelease(vs);
		wgpuShaderModuleRelease(fs);
		if(!pipeline_) throw std::runtime_error("wgpuDeviceCreateRenderPipeline failed");
	}

	wgpudev::Device& dev_;
	drawcalls::Config cfg_;
	Frames frames_;
	Variant variant_ = Variant::Dynamic;
	uint64_t object_stride_ = sizeof(drawcalls::Object);

	WGPUBuffer vertices_ = nullptr, indices_ = nullptr, objects_ = nullptr, indirect_ = nullptr;
	WGPUBindGroupLayout bind_group_layout_ = nullptr;
	WGPUBindGroup bind_group_ = nullptr;
	WGPUPipelineLayout pipeline_layout_ = nullptr;
	WGPURenderPipeline pipeline_ = nullptr;
	Texture target_;
};

}  // namespace

std::unique_ptr<Test> create_drawcalls(wgpudev::Device& device, const Params& params) {
	return std::make_unique<Drawcalls>(device, params);
}

}  // namespace nab::dawn
