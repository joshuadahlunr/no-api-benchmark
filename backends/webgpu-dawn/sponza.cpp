// Raw WebGPU (Dawn) sponza (harness/include/nab/tests/sponza.h), the way a WebGPU renderer usually
// is: interleaved vertices through a vertex buffer, one index buffer, the frame's constants, shadow
// map and samplers in bind group 0, a bind group per material (its constants and three textures) in
// group 1, two render passes, and mips made with a render pass per level, since WebGPU has no blit.

#include "context.h"

#include <nab/tests/sponza.h>

#include <mipgen_fs.h>
#include <mipgen_vs.h>
#include <sponza_fs_masked.h>
#include <sponza_fs_opaque.h>
#include <sponza_fs_shadow.h>
#include <sponza_vs.h>
#include <sponza_vs_shadow.h>

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace nab::dawn {

namespace {

constexpr WGPUTextureFormat kColor = WGPUTextureFormat_RGBA8Unorm, kDepth = WGPUTextureFormat_Depth32Float;

struct Target {
	WGPUTexture texture = nullptr;
	WGPUTextureView view = nullptr;
};

WGPUBindGroupLayoutEntry layout_entry(uint32_t binding, WGPUShaderStage visibility) {
	WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
	e.binding = binding;
	e.visibility = visibility;
	return e;
}

WGPUBindGroupEntry group_entry(uint32_t binding) {
	WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
	e.binding = binding;
	return e;
}

class Sponza final : public Test {
public:
	Sponza(wgpudev::Device& device, const Params& params) : dev_(device), cfg_(sponza::parse(params)), frames_(device) {
		auto scene = sponza::load();
		draws_ = scene.draws;
		opaque_ = scene.opaque_draws;
		auto constants = sponza::frame_constants(scene, cfg_);

		vertices_ = create_buffer(dev_, scene.vertices.size() * sizeof(scene::Vertex), WGPUBufferUsage_Vertex, scene.vertices.data());
		indices_ = create_buffer(dev_, scene.indices.size() * sizeof(uint32_t), WGPUBufferUsage_Index, scene.indices.data());
		constants_ = create_buffer(dev_, sizeof constants, WGPUBufferUsage_Uniform, &constants);
		const uint64_t stride = align_up(sizeof(scene::Material), dev_.limits.minUniformBufferOffsetAlignment);
		std::vector<uint8_t> spaced(stride * scene.materials.size());
		for(size_t i = 0; i < scene.materials.size(); ++i) std::memcpy(spaced.data() + i * stride, &scene.materials[i], sizeof(scene::Material));
		materials_ = create_buffer(dev_, spaced.size(), WGPUBufferUsage_Uniform, spaced.data());

		WGPUSamplerDescriptor nearest = WGPU_SAMPLER_DESCRIPTOR_INIT;
		nearest.magFilter = nearest.minFilter = WGPUFilterMode_Nearest;
		nearest.mipmapFilter = WGPUMipmapFilterMode_Nearest;
		nearest.addressModeU = nearest.addressModeV = nearest.addressModeW = WGPUAddressMode_ClampToEdge;
		shadow_sampler_ = wgpuDeviceCreateSampler(dev_.device, &nearest);
		WGPUSamplerDescriptor linear = WGPU_SAMPLER_DESCRIPTOR_INIT;
		linear.magFilter = linear.minFilter = WGPUFilterMode_Linear;
		linear.mipmapFilter = WGPUMipmapFilterMode_Linear;
		linear.addressModeU = linear.addressModeV = linear.addressModeW = WGPUAddressMode_Repeat;
		linear.lodMaxClamp = 32.0f;
		material_sampler_ = wgpuDeviceCreateSampler(dev_.device, &linear);

		make_mipgen();
		for(auto& t: scene.textures) textures_.push_back(upload_texture(t));

		shadow_color_ = create_target(sponza::kShadowSize, sponza::kShadowSize, kColor, WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding);
		shadow_depth_ = create_target(sponza::kShadowSize, sponza::kShadowSize, kDepth, WGPUTextureUsage_RenderAttachment);
		color_ = create_texture(dev_, cfg_.width, cfg_.height, WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc);
		depth_ = create_target(cfg_.width, cfg_.height, kDepth, WGPUTextureUsage_RenderAttachment);

		const WGPUShaderStage both = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
		WGPUBindGroupLayoutEntry frame_entries[4] = {layout_entry(0, both), layout_entry(1, WGPUShaderStage_Fragment),
			layout_entry(2, WGPUShaderStage_Fragment), layout_entry(3, WGPUShaderStage_Fragment)};
		frame_entries[0].buffer.type = WGPUBufferBindingType_Uniform;
		frame_entries[0].buffer.minBindingSize = sizeof constants;
		frame_entries[1].texture.sampleType = WGPUTextureSampleType_Float;
		frame_entries[1].texture.viewDimension = WGPUTextureViewDimension_2D;
		frame_entries[2].sampler.type = WGPUSamplerBindingType_Filtering;
		frame_entries[3].sampler.type = WGPUSamplerBindingType_Filtering;
		WGPUBindGroupLayoutEntry material_entries[4] = {layout_entry(0, WGPUShaderStage_Fragment), layout_entry(1, WGPUShaderStage_Fragment),
			layout_entry(2, WGPUShaderStage_Fragment), layout_entry(3, WGPUShaderStage_Fragment)};
		material_entries[0].buffer.type = WGPUBufferBindingType_Uniform;
		material_entries[0].buffer.minBindingSize = sizeof(scene::Material);
		for(int k = 1; k < 4; ++k) {
			material_entries[k].texture.sampleType = WGPUTextureSampleType_Float;
			material_entries[k].texture.viewDimension = WGPUTextureViewDimension_2D;
		}
		WGPUBindGroupLayoutDescriptor frame_layout = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		frame_layout.entryCount = 4;
		frame_layout.entries = frame_entries;
		group_layouts_[0] = wgpuDeviceCreateBindGroupLayout(dev_.device, &frame_layout);
		WGPUBindGroupLayoutDescriptor material_layout = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		material_layout.entryCount = 4;
		material_layout.entries = material_entries;
		group_layouts_[1] = wgpuDeviceCreateBindGroupLayout(dev_.device, &material_layout);
		WGPUPipelineLayoutDescriptor layout_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layout_desc.bindGroupLayoutCount = 2;
		layout_desc.bindGroupLayouts = group_layouts_;
		layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &layout_desc);

		{
			WGPUBindGroupEntry entries[4] = {group_entry(0), group_entry(1), group_entry(2), group_entry(3)};
			entries[0].buffer = constants_;
			entries[0].size = sizeof constants;
			entries[1].textureView = shadow_color_.view;
			entries[2].sampler = shadow_sampler_;
			entries[3].sampler = material_sampler_;
			WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			desc.layout = group_layouts_[0];
			desc.entryCount = 4;
			desc.entries = entries;
			frame_group_ = wgpuDeviceCreateBindGroup(dev_.device, &desc);
			// The shadow pass renders to the shadow map, so it can't have it bound: its group 0 holds
			// the constants alone, against a layout of just that
			WGPUBindGroupLayoutDescriptor only_constants = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
			only_constants.entryCount = 1;
			only_constants.entries = frame_entries;
			shadow_group_layout_ = wgpuDeviceCreateBindGroupLayout(dev_.device, &only_constants);
			desc.layout = shadow_group_layout_;
			desc.entryCount = 1;
			shadow_group_ = wgpuDeviceCreateBindGroup(dev_.device, &desc);
		}
		layout_desc.bindGroupLayoutCount = 1;
		layout_desc.bindGroupLayouts = &shadow_group_layout_;
		shadow_layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &layout_desc);

		for(size_t m = 0; m < scene.materials.size(); ++m) {
			const auto& mat = scene.materials[m];
			WGPUBindGroupEntry entries[4] = {group_entry(0), group_entry(1), group_entry(2), group_entry(3)};
			entries[0].buffer = materials_;
			entries[0].offset = m * stride;
			entries[0].size = sizeof(scene::Material);
			entries[1].textureView = textures_[mat.base_color_texture].view;
			entries[2].textureView = textures_[mat.normal_texture].view;
			entries[3].textureView = textures_[mat.metal_rough_texture].view;
			WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			desc.layout = group_layouts_[1];
			desc.entryCount = 4;
			desc.entries = entries;
			material_groups_.push_back(wgpuDeviceCreateBindGroup(dev_.device, &desc));
		}

		WGPUShaderModule vs = create_shader(dev_, text(sponza_vs)), vs_shadow = create_shader(dev_, text(sponza_vs_shadow));
		WGPUShaderModule fs_shadow = create_shader(dev_, text(sponza_fs_shadow)), fs_opaque = create_shader(dev_, text(sponza_fs_opaque)),
			fs_masked = create_shader(dev_, text(sponza_fs_masked));
		shadow_pipeline_ = pipeline(shadow_layout_, vs_shadow, fs_shadow, false);
		opaque_pipeline_ = pipeline(layout_, vs, fs_opaque, true);
		masked_pipeline_ = pipeline(layout_, vs, fs_masked, true);
		for(auto m: {vs, vs_shadow, fs_shadow, fs_opaque, fs_masked}) wgpuShaderModuleRelease(m);
		wgpudev::check_errors(dev_);
	}

	~Sponza() override {
		wait_idle(dev_);
		for(auto p: {shadow_pipeline_, opaque_pipeline_, masked_pipeline_, mipgen_pipeline_}) wgpuRenderPipelineRelease(p);
		for(auto g: material_groups_) wgpuBindGroupRelease(g);
		wgpuBindGroupRelease(frame_group_);
		wgpuBindGroupRelease(shadow_group_);
		wgpuPipelineLayoutRelease(layout_);
		wgpuPipelineLayoutRelease(shadow_layout_);
		for(auto l: group_layouts_) wgpuBindGroupLayoutRelease(l);
		wgpuBindGroupLayoutRelease(shadow_group_layout_);
		wgpuBindGroupLayoutRelease(mipgen_layout_);
		for(auto s: {shadow_sampler_, material_sampler_, mipgen_sampler_}) wgpuSamplerRelease(s);
		for(auto& t: textures_) release(t);
		release(shadow_color_);
		release(shadow_depth_);
		release(depth_);
		destroy(color_);
		for(auto b: {vertices_, indices_, constants_, materials_}) {
			wgpuBufferDestroy(b);
			wgpuBufferRelease(b);
		}
	}

	FrameResult frame(uint64_t index) override {
		FrameResult result;
		frames_.acquire(index, result.gpu);
		auto t0 = std::chrono::steady_clock::now();

		WGPUCommandEncoder encoder = frames_.begin();
		const uint64_t vertex_bytes = wgpuBufferGetSize(vertices_), index_bytes = wgpuBufferGetSize(indices_);

		WGPURenderPassEncoder pass = begin(encoder, shadow_color_.view, shadow_depth_.view, {1, 1, 1, 1});
		wgpuRenderPassEncoderSetPipeline(pass, shadow_pipeline_);
		wgpuRenderPassEncoderSetBindGroup(pass, 0, shadow_group_, 0, nullptr);
		wgpuRenderPassEncoderSetVertexBuffer(pass, 0, vertices_, 0, vertex_bytes);
		wgpuRenderPassEncoderSetIndexBuffer(pass, indices_, WGPUIndexFormat_Uint32, 0, index_bytes);
		for(const auto& d: draws_) wgpuRenderPassEncoderDrawIndexed(pass, d.index_count, 1, d.first_index, d.vertex_offset, 0);
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);

		pass = begin(encoder, color_.view, depth_.view, {0.5, 0.6, 0.75, 1});
		wgpuRenderPassEncoderSetPipeline(pass, opaque_pipeline_);
		wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_group_, 0, nullptr);
		wgpuRenderPassEncoderSetVertexBuffer(pass, 0, vertices_, 0, vertex_bytes);
		wgpuRenderPassEncoderSetIndexBuffer(pass, indices_, WGPUIndexFormat_Uint32, 0, index_bytes);
		uint32_t bound = UINT32_MAX;
		for(uint32_t i = 0; i < draws_.size(); ++i) {
			const auto& d = draws_[i];
			if(i == opaque_) wgpuRenderPassEncoderSetPipeline(pass, masked_pipeline_);
			if(d.material != bound) {
				wgpuRenderPassEncoderSetBindGroup(pass, 1, material_groups_[d.material], 0, nullptr);
				bound = d.material;
			}
			wgpuRenderPassEncoderDrawIndexed(pass, d.index_count, 1, d.first_index, d.vertex_offset, 0);
		}
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);
		frames_.submit();

		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		frames_.submitted();
		return result;
	}

	std::vector<GpuSample> drain() override { return frames_.drain(); }

	nab::Image readback() override {
		wait_idle(dev_);
		return read_texture(dev_, color_);
	}

private:
	Target create_target(uint32_t width, uint32_t height, WGPUTextureFormat format, WGPUTextureUsage usage, uint32_t mips = 1) {
		WGPUTextureDescriptor desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
		desc.usage = usage;
		desc.dimension = WGPUTextureDimension_2D;
		desc.size = {width, height, 1};
		desc.format = format;
		desc.mipLevelCount = mips;
		Target t;
		t.texture = wgpuDeviceCreateTexture(dev_.device, &desc);
		t.view = t.texture ? wgpuTextureCreateView(t.texture, nullptr) : nullptr;
		if(!t.texture || !t.view) throw std::runtime_error("creating a texture failed");
		return t;
	}

	static void release(Target& t) {
		wgpuTextureViewRelease(t.view);
		wgpuTextureDestroy(t.texture);
		wgpuTextureRelease(t.texture);
		t = {};
	}

	void make_mipgen() {
		WGPUBindGroupLayoutEntry entries[2] = {layout_entry(0, WGPUShaderStage_Fragment), layout_entry(1, WGPUShaderStage_Fragment)};
		entries[0].texture.sampleType = WGPUTextureSampleType_Float;
		entries[0].texture.viewDimension = WGPUTextureViewDimension_2D;
		entries[1].sampler.type = WGPUSamplerBindingType_Filtering;
		WGPUBindGroupLayoutDescriptor layout = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		layout.entryCount = 2;
		layout.entries = entries;
		mipgen_layout_ = wgpuDeviceCreateBindGroupLayout(dev_.device, &layout);
		WGPUPipelineLayoutDescriptor pl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		pl.bindGroupLayoutCount = 1;
		pl.bindGroupLayouts = &mipgen_layout_;
		WGPUPipelineLayout pipeline_layout = wgpuDeviceCreatePipelineLayout(dev_.device, &pl);
		WGPUShaderModule vs = create_shader(dev_, text(mipgen_vs)), fs = create_shader(dev_, text(mipgen_fs));
		WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
		target.format = kColor;
		WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
		fragment.module = fs;
		fragment.targetCount = 1;
		fragment.targets = &target;
		WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		desc.layout = pipeline_layout;
		desc.vertex.module = vs;
		desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
		desc.fragment = &fragment;
		mipgen_pipeline_ = wgpuDeviceCreateRenderPipeline(dev_.device, &desc);
		wgpuShaderModuleRelease(vs);
		wgpuShaderModuleRelease(fs);
		wgpuPipelineLayoutRelease(pipeline_layout);
		WGPUSamplerDescriptor s = WGPU_SAMPLER_DESCRIPTOR_INIT;
		s.magFilter = s.minFilter = WGPUFilterMode_Linear;
		s.addressModeU = s.addressModeV = s.addressModeW = WGPUAddressMode_ClampToEdge;
		mipgen_sampler_ = wgpuDeviceCreateSampler(dev_.device, &s);
	}

	// Mip 0 with wgpuQueueWriteTexture, then a render pass per level sampling the one above
	Target upload_texture(const scene::Texture& tex) {
		const uint32_t mips = scene::mip_count(tex.width, tex.height);
		Target t = create_target(tex.width, tex.height, kColor,
			WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst | WGPUTextureUsage_RenderAttachment, mips);
		WGPUTexelCopyTextureInfo dest = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		dest.texture = t.texture;
		WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
		layout.bytesPerRow = tex.width * 4;
		layout.rowsPerImage = tex.height;
		WGPUExtent3D extent{tex.width, tex.height, 1};
		wgpuQueueWriteTexture(dev_.queue, &dest, tex.rgba.data(), tex.rgba.size(), &layout, &extent);

		WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(dev_.device, nullptr);
		std::vector<WGPUTextureView> views;
		std::vector<WGPUBindGroup> groups;
		for(uint32_t m = 0; m < mips; ++m) {
			WGPUTextureViewDescriptor v = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
			v.baseMipLevel = m;
			v.mipLevelCount = 1;
			views.push_back(wgpuTextureCreateView(t.texture, &v));
		}
		for(uint32_t m = 1; m < mips; ++m) {
			WGPUBindGroupEntry entries[2] = {group_entry(0), group_entry(1)};
			entries[0].textureView = views[m - 1];
			entries[1].sampler = mipgen_sampler_;
			WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			desc.layout = mipgen_layout_;
			desc.entryCount = 2;
			desc.entries = entries;
			groups.push_back(wgpuDeviceCreateBindGroup(dev_.device, &desc));
			WGPURenderPassEncoder pass = begin_pass(encoder, views[m]);
			wgpuRenderPassEncoderSetPipeline(pass, mipgen_pipeline_);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, groups.back(), 0, nullptr);
			wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
			wgpuRenderPassEncoderEnd(pass);
			wgpuRenderPassEncoderRelease(pass);
		}
		WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		wgpuQueueSubmit(dev_.queue, 1, &commands);
		wgpuCommandBufferRelease(commands);
		wgpuCommandEncoderRelease(encoder);
		for(auto g: groups) wgpuBindGroupRelease(g);
		for(auto v: views) wgpuTextureViewRelease(v);
		return t;
	}

	WGPURenderPipeline pipeline(WGPUPipelineLayout layout, WGPUShaderModule vs, WGPUShaderModule fs, bool full_vertex) {
		WGPUVertexAttribute attributes[4] = {WGPU_VERTEX_ATTRIBUTE_INIT, WGPU_VERTEX_ATTRIBUTE_INIT, WGPU_VERTEX_ATTRIBUTE_INIT, WGPU_VERTEX_ATTRIBUTE_INIT};
		const WGPUVertexFormat formats[4] = {WGPUVertexFormat_Float32x3, WGPUVertexFormat_Float32x3, WGPUVertexFormat_Float32x4, WGPUVertexFormat_Float32x2};
		const uint64_t offsets[4] = {offsetof(scene::Vertex, position), offsetof(scene::Vertex, normal), offsetof(scene::Vertex, tangent), offsetof(scene::Vertex, uv)};
		for(uint32_t k = 0; k < 4; ++k) {
			attributes[k].format = formats[k];
			attributes[k].offset = offsets[k];
			attributes[k].shaderLocation = k;
		}
		WGPUVertexBufferLayout vertex_layout = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
		vertex_layout.stepMode = WGPUVertexStepMode_Vertex;
		vertex_layout.arrayStride = sizeof(scene::Vertex);
		vertex_layout.attributeCount = full_vertex ? 4 : 1;
		vertex_layout.attributes = attributes;
		WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
		target.format = kColor;
		WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
		fragment.module = fs;
		fragment.targetCount = 1;
		fragment.targets = &target;
		WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
		depth.format = kDepth;
		depth.depthWriteEnabled = WGPUOptionalBool_True;
		depth.depthCompare = WGPUCompareFunction_Less;
		WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		desc.layout = layout;
		desc.vertex.module = vs;
		desc.vertex.bufferCount = 1;
		desc.vertex.buffers = &vertex_layout;
		desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
		desc.primitive.cullMode = WGPUCullMode_None;
		desc.depthStencil = &depth;
		desc.fragment = &fragment;
		WGPURenderPipeline p = wgpuDeviceCreateRenderPipeline(dev_.device, &desc);
		if(!p) throw std::runtime_error("wgpuDeviceCreateRenderPipeline failed");
		return p;
	}

	static WGPURenderPassEncoder begin(WGPUCommandEncoder encoder, WGPUTextureView color, WGPUTextureView depth, WGPUColor clear) {
		WGPURenderPassColorAttachment c = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
		c.view = color;
		c.loadOp = WGPULoadOp_Clear;
		c.storeOp = WGPUStoreOp_Store;
		c.clearValue = clear;
		WGPURenderPassDepthStencilAttachment d = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
		d.view = depth;
		d.depthLoadOp = WGPULoadOp_Clear;
		d.depthStoreOp = WGPUStoreOp_Discard;
		d.depthClearValue = 1.0f;
		WGPURenderPassDescriptor desc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
		desc.colorAttachmentCount = 1;
		desc.colorAttachments = &c;
		desc.depthStencilAttachment = &d;
		return wgpuCommandEncoderBeginRenderPass(encoder, &desc);
	}

	wgpudev::Device& dev_;
	sponza::Config cfg_;
	Frames frames_;
	std::vector<scene::Draw> draws_;
	uint32_t opaque_ = 0;
	WGPUBuffer vertices_ = nullptr, indices_ = nullptr, constants_ = nullptr, materials_ = nullptr;
	std::vector<Target> textures_;
	Target shadow_color_, shadow_depth_, depth_;
	Texture color_;
	WGPUSampler shadow_sampler_ = nullptr, material_sampler_ = nullptr, mipgen_sampler_ = nullptr;
	WGPUBindGroupLayout group_layouts_[2]{}, shadow_group_layout_ = nullptr, mipgen_layout_ = nullptr;
	WGPUPipelineLayout layout_ = nullptr, shadow_layout_ = nullptr;
	WGPUBindGroup frame_group_ = nullptr, shadow_group_ = nullptr;
	std::vector<WGPUBindGroup> material_groups_;
	WGPURenderPipeline shadow_pipeline_ = nullptr, opaque_pipeline_ = nullptr, masked_pipeline_ = nullptr, mipgen_pipeline_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_sponza(wgpudev::Device& device, const Params& params) { return std::make_unique<Sponza>(device, params); }

}  // namespace nab::dawn
