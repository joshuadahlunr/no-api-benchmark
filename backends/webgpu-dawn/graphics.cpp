// Raw WebGPU (Dawn) binding_changes and postprocess.
//
// binding_changes: drawcalls' native path (the object as a uniform at a dynamic offset, group 0) with
// a bind group per texture in group 1 and a pipeline per index (override constant 0), switched only
// when a draw uses something other than what is bound.
// postprocess: a render pass per pass; the source target is bound through its own bind group. WebGPU
// tracks texture usage itself, so there are no transitions to write.

#include "context.h"

#include <nab/tests/binding_changes.h>
#include <nab/tests/postprocess.h>

#include <binding_changes_fs.h>
#include <binding_changes_vs.h>
#include <postprocess_fs_pattern.h>
#include <postprocess_fs_step.h>
#include <postprocess_vs.h>

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace nab::dawn {

namespace {

WGPUBindGroupLayout texture_layout(wgpudev::Device& d) {
	WGPUBindGroupLayoutEntry entries[2] = {WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT};
	entries[0].binding = 0;
	entries[0].visibility = WGPUShaderStage_Fragment;
	entries[0].texture.sampleType = WGPUTextureSampleType_Float;
	entries[0].texture.viewDimension = WGPUTextureViewDimension_2D;
	entries[1].binding = 1;
	entries[1].visibility = WGPUShaderStage_Fragment;
	entries[1].sampler.type = WGPUSamplerBindingType_Filtering;
	WGPUBindGroupLayoutDescriptor desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
	desc.entryCount = 2;
	desc.entries = entries;
	return wgpuDeviceCreateBindGroupLayout(d.device, &desc);
}

WGPUBindGroup texture_group(wgpudev::Device& d, WGPUBindGroupLayout layout, WGPUTextureView view, WGPUSampler sampler) {
	WGPUBindGroupEntry entries[2] = {WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
	entries[0].binding = 0;
	entries[0].textureView = view;
	entries[1].binding = 1;
	entries[1].sampler = sampler;
	WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
	desc.layout = layout;
	desc.entryCount = 2;
	desc.entries = entries;
	return wgpuDeviceCreateBindGroup(d.device, &desc);
}

struct PipelineDesc {
	WGPUPipelineLayout layout = nullptr;
	WGPUShaderModule vs = nullptr, fs = nullptr;
	bool float2_vertices = false;
	const uint32_t* fs_constant = nullptr;  // override constant 0
};

WGPURenderPipeline render_pipeline(wgpudev::Device& d, const PipelineDesc& p) {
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
	WGPUConstantEntry constant = WGPU_CONSTANT_ENTRY_INIT;
	constant.key = {"0", 1};
	constant.value = p.fs_constant ? (double)*p.fs_constant : 0.0;
	WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
	fragment.module = p.fs;
	fragment.targetCount = 1;
	fragment.targets = &target;
	fragment.constantCount = p.fs_constant ? 1 : 0;
	fragment.constants = &constant;
	WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
	desc.layout = p.layout;
	desc.vertex.module = p.vs;
	desc.vertex.bufferCount = p.float2_vertices ? 1 : 0;
	desc.vertex.buffers = &vertex_layout;
	desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
	desc.primitive.cullMode = WGPUCullMode_None;
	desc.fragment = &fragment;
	WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(d.device, &desc);
	if(!pipeline) throw std::runtime_error("wgpuDeviceCreateRenderPipeline failed");
	return pipeline;
}

class BindingChanges final : public Test {
public:
	BindingChanges(wgpudev::Device& device, const Params& params) : dev_(device), cfg_(binding_changes::parse(params)), frames_(device) {
		const auto& g = cfg_.grid;
		auto vertices = drawcalls::make_vertices(g);
		auto indices = drawcalls::make_indices();
		auto objects = drawcalls::make_objects(g);
		vertices_ = create_buffer(dev_, vertices.size() * sizeof(float), WGPUBufferUsage_Vertex, vertices.data());
		indices_ = create_buffer(dev_, indices.size() * sizeof(uint32_t), WGPUBufferUsage_Index, indices.data());
		stride_ = align_up(sizeof(drawcalls::Object), dev_.limits.minUniformBufferOffsetAlignment);
		std::vector<uint8_t> spaced(stride_ * objects.size());
		for(size_t i = 0; i < objects.size(); ++i) std::memcpy(spaced.data() + i * stride_, &objects[i], sizeof(drawcalls::Object));
		objects_ = create_buffer(dev_, spaced.size(), WGPUBufferUsage_Uniform, spaced.data());
		sampler_ = create_nearest_sampler(dev_);
		target_ = create_texture(dev_, g.width, g.height, WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc);

		WGPUBindGroupLayoutEntry object_entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
		object_entry.binding = 1;
		object_entry.visibility = WGPUShaderStage_Vertex;
		object_entry.buffer.type = WGPUBufferBindingType_Uniform;
		object_entry.buffer.hasDynamicOffset = true;
		object_entry.buffer.minBindingSize = sizeof(drawcalls::Object);
		WGPUBindGroupLayoutDescriptor object_layout = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		object_layout.entryCount = 1;
		object_layout.entries = &object_entry;
		layouts_[0] = wgpuDeviceCreateBindGroupLayout(dev_.device, &object_layout);
		layouts_[1] = texture_layout(dev_);
		WGPUPipelineLayoutDescriptor layout_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layout_desc.bindGroupLayoutCount = 2;
		layout_desc.bindGroupLayouts = layouts_;
		layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &layout_desc);

		WGPUBindGroupEntry object_binding = WGPU_BIND_GROUP_ENTRY_INIT;
		object_binding.binding = 1;
		object_binding.buffer = objects_;
		object_binding.size = sizeof(drawcalls::Object);
		WGPUBindGroupDescriptor object_group = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		object_group.layout = layouts_[0];
		object_group.entryCount = 1;
		object_group.entries = &object_binding;
		object_group_ = wgpuDeviceCreateBindGroup(dev_.device, &object_group);

		for(uint32_t t = 0; t < cfg_.distinct; ++t) {
			auto texture = create_texture(dev_, binding_changes::kTextureSize, binding_changes::kTextureSize,
				WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst);
			write_texture(dev_, texture, binding_changes::make_texture(t).data());
			texture_groups_.push_back(texture_group(dev_, layouts_[1], texture.view, sampler_));
			textures_.push_back(texture);
		}

		WGPUShaderModule vs = create_shader(dev_, text(binding_changes_vs));
		WGPUShaderModule fs = create_shader(dev_, text(binding_changes_fs));
		for(uint32_t p = 0; p < cfg_.distinct; ++p)
			pipelines_.push_back(render_pipeline(dev_, {.layout = layout_, .vs = vs, .fs = fs, .float2_vertices = true, .fs_constant = &p}));
		wgpuShaderModuleRelease(vs);
		wgpuShaderModuleRelease(fs);
		wgpudev::check_errors(dev_);
	}

	~BindingChanges() override {
		wait_idle(dev_);
		for(auto p: pipelines_) wgpuRenderPipelineRelease(p);
		for(auto g: texture_groups_) wgpuBindGroupRelease(g);
		for(auto& t: textures_) destroy(t);
		wgpuBindGroupRelease(object_group_);
		wgpuPipelineLayoutRelease(layout_);
		for(auto l: layouts_) wgpuBindGroupLayoutRelease(l);
		wgpuSamplerRelease(sampler_);
		destroy(target_);
		for(auto b: {vertices_, indices_, objects_}) wgpuBufferRelease(b);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		WGPUCommandEncoder encoder = frames_.begin();
		WGPURenderPassEncoder pass = begin_pass(encoder, target_.view);
		wgpuRenderPassEncoderSetVertexBuffer(pass, 0, vertices_, 0, WGPU_WHOLE_SIZE);
		wgpuRenderPassEncoderSetIndexBuffer(pass, indices_, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
		uint32_t bound_pipeline = UINT32_MAX, bound_texture = UINT32_MAX;
		for(uint32_t i = 0; i < cfg_.grid.draws; ++i) {
			uint32_t p = binding_changes::pipeline_of(cfg_, i), t = binding_changes::texture_of(cfg_, i);
			if(p != bound_pipeline) {
				wgpuRenderPassEncoderSetPipeline(pass, pipelines_[p]);
				bound_pipeline = p;
			}
			if(t != bound_texture) {
				wgpuRenderPassEncoderSetBindGroup(pass, 1, texture_groups_[t], 0, nullptr);
				bound_texture = t;
			}
			uint32_t offset = (uint32_t)(i * stride_);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, object_group_, 1, &offset);
			wgpuRenderPassEncoderDrawIndexed(pass, drawcalls::kIndicesPerDraw, 1, 0, (int32_t)(i * drawcalls::kVerticesPerDraw), 0);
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
	wgpudev::Device& dev_;
	binding_changes::Config cfg_;
	Frames frames_;
	WGPUBuffer vertices_ = nullptr, indices_ = nullptr, objects_ = nullptr;
	uint64_t stride_ = 256;
	WGPUSampler sampler_ = nullptr;
	Texture target_;
	std::vector<Texture> textures_;
	WGPUBindGroupLayout layouts_[2]{};
	WGPUPipelineLayout layout_ = nullptr;
	WGPUBindGroup object_group_ = nullptr;
	std::vector<WGPUBindGroup> texture_groups_;
	std::vector<WGPURenderPipeline> pipelines_;
};

class Postprocess final : public Test {
public:
	Postprocess(wgpudev::Device& device, const Params& params) : dev_(device), cfg_(postprocess::parse(params)), frames_(device) {
		for(auto& t: targets_)
			t = create_texture(dev_, cfg_.width, cfg_.height,
				WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopySrc);
		sampler_ = create_nearest_sampler(dev_);
		group_layout_ = texture_layout(dev_);
		WGPUPipelineLayoutDescriptor layout_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layout_desc.bindGroupLayoutCount = 1;
		layout_desc.bindGroupLayouts = &group_layout_;
		layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &layout_desc);
		// The first pass samples nothing, so its pipeline has no bind groups
		WGPUPipelineLayoutDescriptor empty_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		empty_layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &empty_desc);
		for(uint32_t i = 0; i < 2; ++i) groups_[i] = texture_group(dev_, group_layout_, targets_[i].view, sampler_);

		WGPUShaderModule vs = create_shader(dev_, text(postprocess_vs));
		WGPUShaderModule pattern = create_shader(dev_, text(postprocess_fs_pattern));
		WGPUShaderModule step = create_shader(dev_, text(postprocess_fs_step));
		pattern_ = render_pipeline(dev_, {.layout = empty_layout_, .vs = vs, .fs = pattern});
		step_ = render_pipeline(dev_, {.layout = layout_, .vs = vs, .fs = step});
		for(auto m: {vs, pattern, step}) wgpuShaderModuleRelease(m);
		wgpudev::check_errors(dev_);
	}

	~Postprocess() override {
		wait_idle(dev_);
		wgpuRenderPipelineRelease(pattern_);
		wgpuRenderPipelineRelease(step_);
		for(auto g: groups_) wgpuBindGroupRelease(g);
		wgpuPipelineLayoutRelease(layout_);
		wgpuPipelineLayoutRelease(empty_layout_);
		wgpuBindGroupLayoutRelease(group_layout_);
		wgpuSamplerRelease(sampler_);
		for(auto& t: targets_) destroy(t);
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		WGPUCommandEncoder encoder = frames_.begin();
		for(uint32_t p = 0; p < cfg_.passes; ++p) {
			const uint32_t dst = p % 2, src = 1 - dst;
			WGPURenderPassEncoder pass = begin_pass(encoder, targets_[dst].view);
			if(p == 0) {
				wgpuRenderPassEncoderSetPipeline(pass, pattern_);
			} else {
				wgpuRenderPassEncoderSetPipeline(pass, step_);
				wgpuRenderPassEncoderSetBindGroup(pass, 0, groups_[src], 0, nullptr);
			}
			wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
			wgpuRenderPassEncoderEnd(pass);
			wgpuRenderPassEncoderRelease(pass);
		}
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		frames_.submitted();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }
	nab::Image readback() override { return read_texture(dev_, targets_[postprocess::final_target(cfg_)]); }

private:
	wgpudev::Device& dev_;
	postprocess::Config cfg_;
	Frames frames_;
	Texture targets_[2];
	WGPUSampler sampler_ = nullptr;
	WGPUBindGroupLayout group_layout_ = nullptr;
	WGPUPipelineLayout layout_ = nullptr, empty_layout_ = nullptr;
	WGPUBindGroup groups_[2]{};
	WGPURenderPipeline pattern_ = nullptr, step_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_binding_changes(wgpudev::Device& device, const Params& params) {
	return std::make_unique<BindingChanges>(device, params);
}

std::unique_ptr<Test> create_postprocess(wgpudev::Device& device, const Params& params) {
	return std::make_unique<Postprocess>(device, params);
}

}  // namespace nab::dawn
