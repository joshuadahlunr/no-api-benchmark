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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace nab::dawn {

namespace {

constexpr uint32_t kFramesInFlight = 2;

template<size_t N>
WGPUStringView text(const unsigned char (&source)[N]) { return {reinterpret_cast<const char*>(source), N}; }

uint64_t align_up(uint64_t value, uint64_t alignment) { return (value + alignment - 1) / alignment * alignment; }

class Drawcalls final : public Test {
public:
	Drawcalls(wgpudev::Device& device, const Params& params) : dev_(device), cfg_(drawcalls::parse(params)) {
		if(cfg_.variant == "push")
			throw Unsupported("core WebGPU has no push constants; its per-draw data is a dynamic offset (variant native)");
		if(cfg_.variant == "native") variant_ = Variant::Dynamic;
		else if(cfg_.variant == "baseinstance") variant_ = Variant::BaseInstance;
		else variant_ = Variant::Indirect;
		if(variant_ == Variant::Indirect && !wgpuDeviceHasFeature(dev_.device, WGPUFeatureName_IndirectFirstInstance))
			throw Unsupported("device lacks indirect-first-instance");

		create_buffers();
		create_pipeline();
		create_target();
		for(auto& f: frames_) f.timestamps = std::make_unique<wgpudev::FrameTimestamps>(dev_);
		wgpudev::check_errors(dev_);
	}

	~Drawcalls() override {
		for(auto& f: frames_)
			if(f.pending) (void)f.timestamps->read_ns();
		frames_ = {};
		if(bind_group_) wgpuBindGroupRelease(bind_group_);
		if(bind_group_layout_) wgpuBindGroupLayoutRelease(bind_group_layout_);
		if(pipeline_layout_) wgpuPipelineLayoutRelease(pipeline_layout_);
		if(pipeline_) wgpuRenderPipelineRelease(pipeline_);
		if(target_view_) wgpuTextureViewRelease(target_view_);
		if(target_) wgpuTextureRelease(target_);
		for(WGPUBuffer b: {vertices_, indices_, objects_, indirect_})
			if(b) wgpuBufferRelease(b);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		auto& f = frames_[index % kFramesInFlight];
		if(f.pending) collect(f, result.gpu);

		auto t0 = std::chrono::steady_clock::now();

		WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(dev_.device, nullptr);
		f.timestamps->begin(encoder);

		WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
		color.view = target_view_;
		color.loadOp = WGPULoadOp_Clear;
		color.storeOp = WGPUStoreOp_Store;
		color.clearValue = {0, 0, 0, 0};  // drawcalls::kClearColor
		WGPURenderPassDescriptor pass_desc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
		pass_desc.colorAttachmentCount = 1;
		pass_desc.colorAttachments = &color;
		WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &pass_desc);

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
		f.timestamps->end(encoder);
		WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		wgpuCommandEncoderRelease(encoder);
		wgpuQueueSubmit(dev_.queue, 1, &commands);
		wgpuCommandBufferRelease(commands);

		auto t1 = std::chrono::steady_clock::now();
		result.cpu_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
		// Measurement only, so outside the timed region, as the Vulkan backends' fence is
		f.timestamps->submitted();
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
		const uint32_t row_bytes = cfg_.width * 4;
		const uint32_t padded_row = (uint32_t)align_up(row_bytes, 256);  // copy rows are 256-byte aligned
		WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
		desc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
		desc.size = (uint64_t)padded_row * cfg_.height;
		WGPUBuffer buffer = wgpuDeviceCreateBuffer(dev_.device, &desc);

		WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(dev_.device, nullptr);
		WGPUTexelCopyTextureInfo source = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		source.texture = target_;
		WGPUTexelCopyBufferInfo dest = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
		dest.buffer = buffer;
		dest.layout.bytesPerRow = padded_row;
		dest.layout.rowsPerImage = cfg_.height;
		WGPUExtent3D extent{cfg_.width, cfg_.height, 1};
		wgpuCommandEncoderCopyTextureToBuffer(encoder, &source, &dest, &extent);
		WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		wgpuCommandEncoderRelease(encoder);
		wgpuQueueSubmit(dev_.queue, 1, &commands);
		wgpuCommandBufferRelease(commands);

		WGPUMapAsyncStatus status = WGPUMapAsyncStatus_Error;
		WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
		callback.mode = WGPUCallbackMode_WaitAnyOnly;
		callback.callback = [](WGPUMapAsyncStatus s, WGPUStringView, void* userdata, void*) { *static_cast<WGPUMapAsyncStatus*>(userdata) = s; };
		callback.userdata1 = &status;
		wgpudev::wait(dev_, wgpuBufferMapAsync(buffer, WGPUMapMode_Read, 0, desc.size, callback));
		if(status != WGPUMapAsyncStatus_Success) {
			wgpuBufferRelease(buffer);
			throw std::runtime_error("mapping the readback buffer failed");
		}

		nab::Image out;
		out.width = cfg_.width;
		out.height = cfg_.height;
		out.rgba.resize((size_t)row_bytes * cfg_.height);
		auto* mapped = static_cast<const uint8_t*>(wgpuBufferGetConstMappedRange(buffer, 0, desc.size));
		for(uint32_t y = 0; y < cfg_.height; ++y)
			std::memcpy(out.rgba.data() + (size_t)y * row_bytes, mapped + (size_t)y * padded_row, row_bytes);
		wgpuBufferUnmap(buffer);
		wgpuBufferRelease(buffer);
		wgpudev::check_errors(dev_);
		return out;
	}

private:
	enum class Variant { Dynamic, BaseInstance, Indirect };

	struct FrameSlot {
		std::unique_ptr<wgpudev::FrameTimestamps> timestamps;
		bool pending = false;
		uint64_t frame = 0;
	};

	void collect(FrameSlot& f, std::vector<GpuSample>& out) {
		out.push_back({f.frame, f.timestamps->read_ns()});
		f.pending = false;
	}

	WGPUBuffer upload(const void* data, uint64_t size, WGPUBufferUsage usage) {
		WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
		desc.usage = usage | WGPUBufferUsage_CopyDst;
		desc.size = align_up(size, 4);
		WGPUBuffer buffer = wgpuDeviceCreateBuffer(dev_.device, &desc);
		if(!buffer) throw std::runtime_error("wgpuDeviceCreateBuffer failed");
		wgpuQueueWriteBuffer(dev_.queue, buffer, 0, data, size);
		return buffer;
	}

	void create_buffers() {
		auto vertices = drawcalls::make_vertices(cfg_);
		auto indices = drawcalls::make_indices();
		auto objects = drawcalls::make_objects(cfg_);
		vertices_ = upload(vertices.data(), vertices.size() * sizeof(float), WGPUBufferUsage_Vertex);
		indices_ = upload(indices.data(), indices.size() * sizeof(uint32_t), WGPUBufferUsage_Index);

		if(variant_ == Variant::Dynamic) {
			// Each object at its own dynamic offset, so spaced out to the offset alignment
			object_stride_ = align_up(sizeof(drawcalls::Object), dev_.limits.minUniformBufferOffsetAlignment);
			std::vector<uint8_t> spaced(object_stride_ * objects.size());
			for(size_t i = 0; i < objects.size(); ++i)
				std::memcpy(spaced.data() + i * object_stride_, &objects[i], sizeof(drawcalls::Object));
			objects_ = upload(spaced.data(), spaced.size(), WGPUBufferUsage_Uniform);
		} else {
			objects_ = upload(objects.data(), objects.size() * sizeof(drawcalls::Object), WGPUBufferUsage_Storage);
		}

		if(variant_ == Variant::Indirect) {
			auto cmds = drawcalls::make_indirect(cfg_);
			indirect_ = upload(cmds.data(), cmds.size() * sizeof(drawcalls::DrawIndexedIndirect), WGPUBufferUsage_Indirect);
		}
	}

	WGPUShaderModule shader(WGPUStringView code) {
		WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
		wgsl.code = code;
		WGPUShaderModuleDescriptor desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
		desc.nextInChain = &wgsl.chain;
		WGPUShaderModule module = wgpuDeviceCreateShaderModule(dev_.device, &desc);
		if(!module) throw std::runtime_error("wgpuDeviceCreateShaderModule failed");
		return module;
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

		WGPUShaderModule vs = shader(variant_ == Variant::Dynamic ? text(drawcalls_vs_dynamic) : text(drawcalls_vs_instance));
		WGPUShaderModule fs = shader(text(drawcalls_fs));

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

	void create_target() {
		WGPUTextureDescriptor desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
		desc.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
		desc.dimension = WGPUTextureDimension_2D;
		desc.size = {cfg_.width, cfg_.height, 1};
		desc.format = WGPUTextureFormat_RGBA8Unorm;
		target_ = wgpuDeviceCreateTexture(dev_.device, &desc);
		target_view_ = wgpuTextureCreateView(target_, nullptr);
		if(!target_ || !target_view_) throw std::runtime_error("creating the render target failed");
	}

	wgpudev::Device& dev_;
	drawcalls::Config cfg_;
	Variant variant_ = Variant::Dynamic;
	uint64_t object_stride_ = sizeof(drawcalls::Object);

	WGPUBuffer vertices_ = nullptr, indices_ = nullptr, objects_ = nullptr, indirect_ = nullptr;
	WGPUBindGroupLayout bind_group_layout_ = nullptr;
	WGPUBindGroup bind_group_ = nullptr;
	WGPUPipelineLayout pipeline_layout_ = nullptr;
	WGPURenderPipeline pipeline_ = nullptr;
	WGPUTexture target_ = nullptr;
	WGPUTextureView target_view_ = nullptr;
	std::array<FrameSlot, kFramesInFlight> frames_{};
};

}  // namespace

std::unique_ptr<Test> create_drawcalls(wgpudev::Device& device, const Params& params) {
	return std::make_unique<Drawcalls>(device, params);
}

}  // namespace nab::dawn
