// Raw WebGPU (Dawn) sponza (harness/include/nab/tests/sponza.h), the way a WebGPU renderer usually
// is: interleaved vertices through a vertex buffer, one index buffer, the frame's constants, shadow
// map and samplers in bind group 0, a bind group per material (its constants and three textures) in
// group 1, two render passes, and mips made with a render pass per level, since WebGPU has no blit
// (Bistro's compressed textures come with theirs, each level written in).
//
// Bistro's gpu variant (nab/tests/bistro.h, shaders/bistro.slang) is how a core WebGPU renderer goes
// GPU driven. A compute pass writes the arguments. Core WebGPU has no multi-draw-indirect, so each
// draw is its own drawIndexedIndirect (indirect-first-instance carries its index); because the
// indirect draw list is invariant across camera motion (culling happens on the GPU), it is
// pre-recorded once into a WGPURenderBundle per pass and replayed with ExecuteBundles. Core WebGPU
// also has no bindless textures, so the usual stand-in: the textures copied into one texture_2d_array
// per shape and format, a material's texture named by array and layer, and every binding in one group.

#include "context.h"

#include <nab/ktx2.h>
#include <nab/tests/bistro.h>
#include <nab/tests/sponza.h>

#include <bistro_cs_cull.h>
#include <bistro_fs_masked.h>
#include <bistro_fs_opaque.h>
#include <bistro_vs.h>
#include <mipgen_fs.h>
#include <mipgen_vs.h>
#include <post_fs_bloom_down.h>
#include <post_fs_bloom_up.h>
#include <post_fs_composite.h>
#include <post_fs_gtao.h>
#include <post_vs.h>
#include <sponza_fs_masked.h>
#include <sponza_fs_sky.h>
#include <sponza_vs_fullscreen.h>
#include <sponza_fs_opaque.h>
#include <sponza_fs_shadow.h>
#include <sponza_vs.h>
#include <sponza_vs_shadow.h>

#include <array>
#include <chrono>
#include <cstring>
#include <format>
#include <map>
#include <span>
#include <stdexcept>
#include <tuple>

namespace nab::dawn {

namespace {

constexpr WGPUTextureFormat kColor = WGPUTextureFormat_RGBA8Unorm, kDepth = WGPUTextureFormat_Depth32Float, kHdr = WGPUTextureFormat_RGBA16Float;

// How a pipeline takes its vertices, and its depth: tested and written (less), tested only (less or
// equal, the sky at depth 1), or no depth buffer
enum class Vertices { full, position, none };
enum class DepthMode { write, sky, none };

constexpr uint32_t kBloomLevels = 6;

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

// KTX2 names its formats by VkFormat; WebGPU's BC formats (and the feature they need, or 0 for none) and RGBA16F are the ones mapped
std::pair<WGPUTextureFormat, WGPUFeatureName> wgpu_format(uint32_t vk_format) {
	constexpr WGPUTextureFormat bc[] = {WGPUTextureFormat_BC1RGBAUnorm, WGPUTextureFormat_BC1RGBAUnormSrgb, WGPUTextureFormat_BC2RGBAUnorm,
		WGPUTextureFormat_BC2RGBAUnormSrgb, WGPUTextureFormat_BC3RGBAUnorm, WGPUTextureFormat_BC3RGBAUnormSrgb, WGPUTextureFormat_BC4RUnorm,
		WGPUTextureFormat_BC4RSnorm, WGPUTextureFormat_BC5RGUnorm, WGPUTextureFormat_BC5RGSnorm, WGPUTextureFormat_BC6HRGBUfloat,
		WGPUTextureFormat_BC6HRGBFloat, WGPUTextureFormat_BC7RGBAUnorm, WGPUTextureFormat_BC7RGBAUnormSrgb};
	if(vk_format >= 133 && vk_format <= 146) return {bc[vk_format - 133], WGPUFeatureName_TextureCompressionBC};  // VK_FORMAT_BC1_RGBA_UNORM_BLOCK on
	if(vk_format == 97) return {WGPUTextureFormat_RGBA16Float, WGPUFeatureName(0)};  // VK_FORMAT_R16G16B16A16_SFLOAT, the sky; core
	throw std::runtime_error(std::format("no WebGPU format mapped for VkFormat {}", vk_format));
}

constexpr uint32_t kBuckets = 12;  // shaders/bistro.slang's kBistroBuckets: texture arrays the shaders can name

// The texel extent of a copy of `mip`: a BC level smaller than its 4x4 block is copied as a whole block
WGPUExtent3D mip_copy_extent(WGPUTexture texture, uint32_t mip) {
	const auto f = wgpuTextureGetFormat(texture);
	const uint32_t block = f >= WGPUTextureFormat_BC1RGBAUnorm && f <= WGPUTextureFormat_BC7RGBAUnormSrgb ? 4 : 1;
	auto round = [&](uint32_t texels) { return (std::max(texels, 1u) + block - 1) / block * block; };
	return {round(wgpuTextureGetWidth(texture) >> mip), round(wgpuTextureGetHeight(texture) >> mip), 1};
}

class Sponza final : public Test {
public:
	Sponza(wgpudev::Device& device, const Params& params, sponza::RasterScene which) : dev_(device), cfg_(sponza::parse(params, which)), frames_(device) {
		gpu_driven_ = which == sponza::RasterScene::bistro && bistro::parse_variant(params) == bistro::Variant::gpu;
		cpu_culled_ = which == sponza::RasterScene::bistro && !gpu_driven_;
		if(gpu_driven_ && !wgpuDeviceHasFeature(dev_.device, WGPUFeatureName_IndirectFirstInstance))
			throw Unsupported("device lacks indirect-first-instance");
		auto [scene, constants, sky] = sponza::load(which, cfg_);
		draws_ = scene.draws;
		opaque_ = scene.opaque_draws;
		frame_constants_ = constants;
		for(uint32_t i = 0; i < draws_.size(); ++i) shadow_list_.push_back(i), main_list_.push_back(i);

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
		linear.maxAnisotropy = sponza::kMaxAnisotropy;
		material_sampler_ = wgpuDeviceCreateSampler(dev_.device, &linear);

		make_mipgen();
		for(auto& t: scene.textures) textures_.push_back(upload_texture(t));
		sky_ = upload_texture(sky);

		shadow_color_ = create_target(cfg_.shadow_size, cfg_.shadow_size, kColor, WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding);
		shadow_depth_ = create_target(cfg_.shadow_size, cfg_.shadow_size, kDepth, WGPUTextureUsage_RenderAttachment);
		color_ = create_texture(dev_, cfg_.width, cfg_.height, WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc);
		depth_ = create_target(cfg_.width, cfg_.height, kDepth, WGPUTextureUsage_RenderAttachment, 1, cfg_.samples);
		if(cfg_.samples > 1) {  // at 1x the main pass renders straight into hdr_ and ambient_
			hdr_msaa_ = create_target(cfg_.width, cfg_.height, kHdr, WGPUTextureUsage_RenderAttachment, 1, cfg_.samples);
			ambient_msaa_ = create_target(cfg_.width, cfg_.height, kHdr, WGPUTextureUsage_RenderAttachment, 1, cfg_.samples);
		}
		const WGPUTextureUsage post_usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
		hdr_ = create_target(cfg_.width, cfg_.height, kHdr, post_usage);
		ambient_ = create_target(cfg_.width, cfg_.height, kHdr, post_usage);
		ao_ = create_target(cfg_.width, cfg_.height, kColor, post_usage);
		for(uint32_t i = 0; i < kBloomLevels; ++i) {
			bloom_size_[i] = {std::max(cfg_.width >> (i + 1), 1u), std::max(cfg_.height >> (i + 1), 1u)};
			bloom_down_[i] = create_target(bloom_size_[i][0], bloom_size_[i][1], kHdr, post_usage);
			if(i + 1 < kBloomLevels) bloom_up_[i] = create_target(bloom_size_[i][0], bloom_size_[i][1], kHdr, post_usage);
		}

		const WGPUShaderStage both = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
		WGPUBindGroupLayoutEntry frame_entries[5] = {layout_entry(0, both), layout_entry(1, WGPUShaderStage_Fragment),
			layout_entry(2, WGPUShaderStage_Fragment), layout_entry(3, WGPUShaderStage_Fragment), layout_entry(4, WGPUShaderStage_Fragment)};
		frame_entries[0].buffer.type = WGPUBufferBindingType_Uniform;
		frame_entries[0].buffer.minBindingSize = sizeof constants;
		frame_entries[1].texture.sampleType = WGPUTextureSampleType_Float;
		frame_entries[1].texture.viewDimension = WGPUTextureViewDimension_2D;
		frame_entries[2].sampler.type = WGPUSamplerBindingType_Filtering;
		frame_entries[3].sampler.type = WGPUSamplerBindingType_Filtering;
		frame_entries[4].texture.sampleType = WGPUTextureSampleType_Float;
		frame_entries[4].texture.viewDimension = WGPUTextureViewDimension_2D;
		WGPUBindGroupLayoutEntry material_entries[5] = {layout_entry(0, WGPUShaderStage_Fragment), layout_entry(1, WGPUShaderStage_Fragment),
			layout_entry(2, WGPUShaderStage_Fragment), layout_entry(3, WGPUShaderStage_Fragment), layout_entry(4, WGPUShaderStage_Fragment)};
		material_entries[0].buffer.type = WGPUBufferBindingType_Uniform;
		material_entries[0].buffer.minBindingSize = sizeof(scene::Material);
		for(int k = 1; k < 5; ++k) {
			material_entries[k].texture.sampleType = WGPUTextureSampleType_Float;
			material_entries[k].texture.viewDimension = WGPUTextureViewDimension_2D;
		}
		WGPUBindGroupLayoutDescriptor frame_layout = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		frame_layout.entryCount = 5;
		frame_layout.entries = frame_entries;
		group_layouts_[0] = wgpuDeviceCreateBindGroupLayout(dev_.device, &frame_layout);
		WGPUBindGroupLayoutDescriptor material_layout = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		material_layout.entryCount = 5;
		material_layout.entries = material_entries;
		group_layouts_[1] = wgpuDeviceCreateBindGroupLayout(dev_.device, &material_layout);
		WGPUPipelineLayoutDescriptor layout_desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layout_desc.bindGroupLayoutCount = 2;
		layout_desc.bindGroupLayouts = group_layouts_;
		layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &layout_desc);

		{
			WGPUBindGroupEntry entries[5] = {group_entry(0), group_entry(1), group_entry(2), group_entry(3), group_entry(4)};
			entries[0].buffer = constants_;
			entries[0].size = sizeof constants;
			entries[1].textureView = shadow_color_.view;
			entries[2].sampler = shadow_sampler_;
			entries[3].sampler = material_sampler_;
			entries[4].textureView = sky_.view;
			WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			desc.layout = group_layouts_[0];
			desc.entryCount = 5;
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
			WGPUBindGroupEntry entries[5] = {group_entry(0), group_entry(1), group_entry(2), group_entry(3), group_entry(4)};
			entries[0].buffer = materials_;
			entries[0].offset = m * stride;
			entries[0].size = sizeof(scene::Material);
			entries[1].textureView = textures_[mat.base_color_texture].view;
			entries[2].textureView = textures_[mat.normal_texture].view;
			entries[3].textureView = textures_[mat.metal_rough_texture].view;
			entries[4].textureView = textures_[mat.emissive_texture].view;
			WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			desc.layout = group_layouts_[1];
			desc.entryCount = 5;
			desc.entries = entries;
			material_groups_.push_back(wgpuDeviceCreateBindGroup(dev_.device, &desc));
		}

		WGPUShaderModule vs = create_shader(dev_, text(sponza_vs)), vs_shadow = create_shader(dev_, text(sponza_vs_shadow));
		WGPUShaderModule fs_shadow = create_shader(dev_, text(sponza_fs_shadow)), fs_opaque = create_shader(dev_, text(sponza_fs_opaque)),
			fs_masked = create_shader(dev_, text(sponza_fs_masked));
		shadow_pipeline_ = pipeline(shadow_layout_, vs_shadow, fs_shadow, Vertices::position, kColor);
		opaque_pipeline_ = pipeline(layout_, vs, fs_opaque, Vertices::full, kHdr, DepthMode::write, cfg_.samples, 2);
		masked_pipeline_ = pipeline(layout_, vs, fs_masked, Vertices::full, kHdr, DepthMode::write, cfg_.samples, 2);
		make_sky_and_post(sizeof constants);
		for(auto m: {vs, vs_shadow, fs_shadow, fs_opaque, fs_masked}) wgpuShaderModuleRelease(m);
		if(gpu_driven_) make_gpu_driven(scene, sizeof constants);
		wgpudev::check_errors(dev_);
	}

	~Sponza() override {
		wait_idle(dev_);
		for(auto b: {shadow_bundle_, main_bundle_})
			if(b) wgpuRenderBundleRelease(b);
		for(auto p: {shadow_pipeline_, opaque_pipeline_, masked_pipeline_, mipgen_pipeline_, gd_opaque_, gd_masked_})
			if(p) wgpuRenderPipelineRelease(p);
		if(cull_pipeline_) wgpuComputePipelineRelease(cull_pipeline_);
		for(auto g: {gd_group_, cull_group_})
			if(g) wgpuBindGroupRelease(g);
		for(auto l: {gd_layout_, cull_layout_})
			if(l) wgpuPipelineLayoutRelease(l);
		for(auto l: {gd_group_layout_, cull_group_layout_})
			if(l) wgpuBindGroupLayoutRelease(l);
		for(auto& t: buckets_) release(t);
		for(auto p: {sky_pipeline_, gtao_pipeline_, down_pipeline_, up_pipeline_, composite_pipeline_}) wgpuRenderPipelineRelease(p);
		for(auto& p: post_passes_) wgpuBindGroupRelease(p.group);
		wgpuBufferDestroy(post_params_);
		wgpuBufferRelease(post_params_);
		wgpuSamplerRelease(post_sampler_);
		for(auto* t: {&ambient_, &ambient_msaa_, &ao_}) release(*t);
		for(auto& t: bloom_down_) release(t);
		for(auto& t: bloom_up_)
			if(t.texture) release(t);
		for(auto l: {sky_layout_, post_layout_}) wgpuPipelineLayoutRelease(l);
		wgpuBindGroupLayoutRelease(post_group_layout_);
		release(sky_);
		release(hdr_);
		release(hdr_msaa_);
		for(auto b: {gd_materials_, draw_materials_, texture_slots_, cull_params_, cull_draws_, shadow_args_, opaque_args_, masked_args_})
			if(b) {
				wgpuBufferDestroy(b);
				wgpuBufferRelease(b);
			}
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

		if(cpu_culled_) bistro::cull_cpu(frame_constants_, draws_, shadow_list_, main_list_);
		WGPUCommandEncoder encoder = frames_.begin();
		if(gpu_driven_) {
			WGPUComputePassEncoder cull = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
			wgpuComputePassEncoderSetPipeline(cull, cull_pipeline_);
			wgpuComputePassEncoderSetBindGroup(cull, 0, cull_group_, 0, nullptr);
			wgpuComputePassEncoderDispatchWorkgroups(cull, cull_groups_, 1, 1);
			wgpuComputePassEncoderEnd(cull);
			wgpuComputePassEncoderRelease(cull);
		}

		WGPURenderPassEncoder pass = begin(encoder, shadow_color_.view, shadow_depth_.view, {1, 1, 1, 1});
		if(gpu_driven_) {
			wgpuRenderPassEncoderExecuteBundles(pass, 1, &shadow_bundle_);
		} else {
			wgpuRenderPassEncoderSetPipeline(pass, shadow_pipeline_);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, shadow_group_, 0, nullptr);
			wgpuRenderPassEncoderSetVertexBuffer(pass, 0, vertices_, 0, WGPU_WHOLE_SIZE);
			wgpuRenderPassEncoderSetIndexBuffer(pass, indices_, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
			for(uint32_t i: shadow_list_) wgpuRenderPassEncoderDrawIndexed(pass, draws_[i].index_count, 1, draws_[i].first_index, draws_[i].vertex_offset, 0);
		}
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);

		pass = cfg_.samples > 1 ? begin(encoder, hdr_msaa_.view, depth_.view, {0, 0, 0, 1}, hdr_.view, ambient_msaa_.view, ambient_.view)
			: begin(encoder, hdr_.view, depth_.view, {0, 0, 0, 1}, nullptr, ambient_.view, nullptr);
		if(gpu_driven_) {
			wgpuRenderPassEncoderExecuteBundles(pass, 1, &main_bundle_);
		} else {
			wgpuRenderPassEncoderSetPipeline(pass, opaque_pipeline_);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_group_, 0, nullptr);
			wgpuRenderPassEncoderSetVertexBuffer(pass, 0, vertices_, 0, WGPU_WHOLE_SIZE);
			wgpuRenderPassEncoderSetIndexBuffer(pass, indices_, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
			uint32_t bound = UINT32_MAX;
			bool masked = false;
			for(uint32_t i: main_list_) {
				const auto& d = draws_[i];
				if(!masked && i >= opaque_) wgpuRenderPassEncoderSetPipeline(pass, masked_pipeline_), masked = true;
				if(d.material != bound) {
					wgpuRenderPassEncoderSetBindGroup(pass, 1, material_groups_[d.material], 0, nullptr);
					bound = d.material;
				}
				wgpuRenderPassEncoderDrawIndexed(pass, d.index_count, 1, d.first_index, d.vertex_offset, 0);
			}
			// The sky behind everything
			wgpuRenderPassEncoderSetPipeline(pass, sky_pipeline_);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_group_, 0, nullptr);
			wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
		}
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);

		// GTAO, the bloom chains, the composite: a fullscreen triangle each, with its own bind group
		for(const auto& p: post_passes_) {
			pass = begin(encoder, p.target, nullptr, {0, 0, 0, 1});
			wgpuRenderPassEncoderSetPipeline(pass, p.pipeline);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, p.group, 0, nullptr);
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

	nab::Image readback() override {
		wait_idle(dev_);
		return read_texture(dev_, color_);
	}

private:
	// The gpu variant copies every texture into its array
	WGPUTextureUsage array_source_usage() const { return gpu_driven_ ? WGPUTextureUsage_CopySrc : WGPUTextureUsage_None; }

	static void draw_indirect(WGPURenderBundleEncoder bundle, WGPUBuffer args, uint32_t count) {
		for(uint32_t i = 0; i < count; ++i) wgpuRenderBundleEncoderDrawIndexedIndirect(bundle, args, (uint64_t)i * sizeof(bistro::DrawArgs));
	}

	void make_gpu_driven(const scene::Scene& scene, uint64_t constants_size) {
		// The textures into arrays: one per width, height, mip count and format, each texture a layer
		std::map<std::tuple<uint32_t, uint32_t, uint32_t, WGPUTextureFormat>, std::vector<uint32_t>> shapes;
		for(uint32_t i = 0; i < textures_.size(); ++i) {
			WGPUTexture t = textures_[i].texture;
			shapes[{wgpuTextureGetWidth(t), wgpuTextureGetHeight(t), wgpuTextureGetMipLevelCount(t), wgpuTextureGetFormat(t)}].push_back(i);
		}
		if(shapes.size() > kBuckets) throw Unsupported(std::format("the scene's textures need {} texture arrays; the shaders name {}", shapes.size(), kBuckets));
		std::vector<uint32_t> slots(textures_.size());
		WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(dev_.device, nullptr);
		for(auto& [shape, members]: shapes) {
			auto [width, height, mips, format] = shape;
			const uint32_t bucket = (uint32_t)buckets_.size();
			WGPUTextureDescriptor desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
			desc.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
			desc.dimension = WGPUTextureDimension_2D;
			desc.size = {width, height, (uint32_t)members.size()};
			desc.format = format;
			desc.mipLevelCount = mips;
			Target array;
			array.texture = wgpuDeviceCreateTexture(dev_.device, &desc);
			WGPUTextureViewDescriptor view = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
			view.dimension = WGPUTextureViewDimension_2DArray;
			array.view = wgpuTextureCreateView(array.texture, &view);
			for(uint32_t layer = 0; layer < members.size(); ++layer) {
				slots[members[layer]] = bucket << 16 | layer;
				for(uint32_t m = 0; m < mips; ++m) {
					WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT, to = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
					from.texture = textures_[members[layer]].texture;
					from.mipLevel = m;
					to.texture = array.texture;
					to.mipLevel = m;
					to.origin = {0, 0, layer};
					WGPUExtent3D extent = mip_copy_extent(from.texture, m);
					wgpuCommandEncoderCopyTextureToTexture(encoder, &from, &to, &extent);
				}
			}
			buckets_.push_back(array);
		}
		WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		wgpuQueueSubmit(dev_.queue, 1, &commands);
		wgpuCommandBufferRelease(commands);
		wgpuCommandEncoderRelease(encoder);
		// The arrays the scene doesn't need still have to be bound: a 1x1 one stands in
		while(buckets_.size() < kBuckets) {
			Target filler = create_target(1, 1, kColor, WGPUTextureUsage_TextureBinding);
			wgpuTextureViewRelease(filler.view);
			WGPUTextureViewDescriptor view = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
			view.dimension = WGPUTextureViewDimension_2DArray;
			filler.view = wgpuTextureCreateView(filler.texture, &view);
			buckets_.push_back(filler);
		}

		auto draws = bistro::cull_draws(scene);
		const uint32_t n = (uint32_t)draws.size();
		std::vector<uint32_t> draw_materials;
		for(auto& d: draws) draw_materials.push_back(d.material);
		bistro::CullParams params{n, {}};
		gd_materials_ = create_buffer(dev_, scene.materials.size() * sizeof(scene::Material), WGPUBufferUsage_Storage, scene.materials.data());
		draw_materials_ = create_buffer(dev_, draw_materials.size() * sizeof(uint32_t), WGPUBufferUsage_Storage, draw_materials.data());
		texture_slots_ = create_buffer(dev_, slots.size() * sizeof(uint32_t), WGPUBufferUsage_Storage, slots.data());
		cull_params_ = create_buffer(dev_, sizeof params, WGPUBufferUsage_Uniform, &params);
		cull_draws_ = create_buffer(dev_, draws.size() * sizeof(bistro::CullDraw), WGPUBufferUsage_Storage, draws.data());
		const WGPUBufferUsage args = WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect;
		shadow_args_ = create_buffer(dev_, n * sizeof(bistro::DrawArgs), args);
		opaque_args_ = create_buffer(dev_, std::max(opaque_, 1u) * sizeof(bistro::DrawArgs), args);
		masked_args_ = create_buffer(dev_, std::max(n - opaque_, 1u) * sizeof(bistro::DrawArgs), args);
		cull_groups_ = (n + bistro::kCullGroupSize - 1) / bistro::kCullGroupSize;

		// Draws: the frame's bindings, the storage buffers and the arrays, all in group 0
		const WGPUShaderStage both = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
		std::vector<WGPUBindGroupLayoutEntry> entries;
		for(uint32_t b = 0; b < 8 + kBuckets; ++b) entries.push_back(layout_entry(b, b == 0 ? both : WGPUShaderStage_Fragment));
		entries[0].buffer.type = WGPUBufferBindingType_Uniform;
		entries[0].buffer.minBindingSize = constants_size;
		entries[1].texture.sampleType = WGPUTextureSampleType_Float;
		entries[1].texture.viewDimension = WGPUTextureViewDimension_2D;
		entries[2].sampler.type = entries[3].sampler.type = WGPUSamplerBindingType_Filtering;
		for(uint32_t b = 4; b < 7; ++b) entries[b].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
		for(uint32_t b = 7; b < 7 + kBuckets; ++b) {
			entries[b].texture.sampleType = WGPUTextureSampleType_Float;
			entries[b].texture.viewDimension = WGPUTextureViewDimension_2DArray;
		}
		entries[7 + kBuckets].texture.sampleType = WGPUTextureSampleType_Float;  // the sky
		entries[7 + kBuckets].texture.viewDimension = WGPUTextureViewDimension_2D;
		WGPUBindGroupLayoutDescriptor layout = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		layout.entryCount = entries.size();
		layout.entries = entries.data();
		gd_group_layout_ = wgpuDeviceCreateBindGroupLayout(dev_.device, &layout);
		WGPUPipelineLayoutDescriptor pipeline_layout = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		pipeline_layout.bindGroupLayoutCount = 1;
		pipeline_layout.bindGroupLayouts = &gd_group_layout_;
		gd_layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &pipeline_layout);
		std::vector<WGPUBindGroupEntry> group;
		for(uint32_t b = 0; b < 8 + kBuckets; ++b) group.push_back(group_entry(b));
		group[0].buffer = constants_;
		group[0].size = constants_size;
		group[1].textureView = shadow_color_.view;
		group[2].sampler = shadow_sampler_;
		group[3].sampler = material_sampler_;
		const WGPUBuffer storage[3] = {gd_materials_, draw_materials_, texture_slots_};
		for(uint32_t k = 0; k < 3; ++k) group[4 + k].buffer = storage[k], group[4 + k].size = wgpuBufferGetSize(storage[k]);
		for(uint32_t k = 0; k < kBuckets; ++k) group[7 + k].textureView = buckets_[k].view;
		group[7 + kBuckets].textureView = sky_.view;
		WGPUBindGroupDescriptor group_desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		group_desc.layout = gd_group_layout_;
		group_desc.entryCount = group.size();
		group_desc.entries = group.data();
		gd_group_ = wgpuDeviceCreateBindGroup(dev_.device, &group_desc);

		// Culling: the constants and the draw count as uniforms, the draws and the arguments as storage
		WGPUBindGroupLayoutEntry cull_entries[6];
		for(uint32_t b = 0; b < 6; ++b) cull_entries[b] = layout_entry(b, WGPUShaderStage_Compute);
		cull_entries[0].buffer.type = cull_entries[1].buffer.type = WGPUBufferBindingType_Uniform;
		cull_entries[2].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
		for(uint32_t b = 3; b < 6; ++b) cull_entries[b].buffer.type = WGPUBufferBindingType_Storage;
		layout.entryCount = 6;
		layout.entries = cull_entries;
		cull_group_layout_ = wgpuDeviceCreateBindGroupLayout(dev_.device, &layout);
		pipeline_layout.bindGroupLayouts = &cull_group_layout_;
		cull_layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &pipeline_layout);
		const WGPUBuffer cull_buffers[6] = {constants_, cull_params_, cull_draws_, shadow_args_, opaque_args_, masked_args_};
		WGPUBindGroupEntry cull_group[6];
		for(uint32_t b = 0; b < 6; ++b) {
			cull_group[b] = group_entry(b);
			cull_group[b].buffer = cull_buffers[b];
			cull_group[b].size = b == 0 ? constants_size : wgpuBufferGetSize(cull_buffers[b]);
		}
		group_desc.layout = cull_group_layout_;
		group_desc.entryCount = 6;
		group_desc.entries = cull_group;
		cull_group_ = wgpuDeviceCreateBindGroup(dev_.device, &group_desc);

		WGPUShaderModule cs = create_shader(dev_, text(bistro_cs_cull));
		WGPUComputePipelineDescriptor compute = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
		compute.layout = cull_layout_;
		compute.compute.module = cs;
		cull_pipeline_ = wgpuDeviceCreateComputePipeline(dev_.device, &compute);
		WGPUShaderModule vs = create_shader(dev_, text(bistro_vs)), fs_opaque = create_shader(dev_, text(bistro_fs_opaque)),
			fs_masked = create_shader(dev_, text(bistro_fs_masked));
		gd_opaque_ = pipeline(gd_layout_, vs, fs_opaque, Vertices::full, kHdr, DepthMode::write, cfg_.samples, 2);
		gd_masked_ = pipeline(gd_layout_, vs, fs_masked, Vertices::full, kHdr, DepthMode::write, cfg_.samples, 2);
		for(auto m: {cs, vs, fs_opaque, fs_masked}) wgpuShaderModuleRelease(m);
		if(!cull_pipeline_ || !gd_opaque_ || !gd_masked_) throw std::runtime_error("creating the GPU-driven pipelines failed");

		// Pre-record the invariant indirect draw loops into render bundles: the GPU culling pass
		// fills the argument buffers each frame, so the CPU draw sequence never changes
		{
			WGPUTextureFormat shadow_fmt = kColor;
			WGPURenderBundleEncoderDescriptor desc = WGPU_RENDER_BUNDLE_ENCODER_DESCRIPTOR_INIT;
			desc.colorFormatCount = 1;
			desc.colorFormats = &shadow_fmt;
			desc.depthStencilFormat = kDepth;
			desc.sampleCount = 1;
			WGPURenderBundleEncoder bundle = wgpuDeviceCreateRenderBundleEncoder(dev_.device, &desc);
			wgpuRenderBundleEncoderSetPipeline(bundle, shadow_pipeline_);
			wgpuRenderBundleEncoderSetBindGroup(bundle, 0, shadow_group_, 0, nullptr);
			wgpuRenderBundleEncoderSetVertexBuffer(bundle, 0, vertices_, 0, WGPU_WHOLE_SIZE);
			wgpuRenderBundleEncoderSetIndexBuffer(bundle, indices_, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
			draw_indirect(bundle, shadow_args_, n);
			shadow_bundle_ = wgpuRenderBundleEncoderFinish(bundle, nullptr);
			wgpuRenderBundleEncoderRelease(bundle);
		}
		{
			WGPUTextureFormat main_fmts[2] = {kHdr, kHdr};
			WGPURenderBundleEncoderDescriptor desc = WGPU_RENDER_BUNDLE_ENCODER_DESCRIPTOR_INIT;
			desc.colorFormatCount = 2;
			desc.colorFormats = main_fmts;
			desc.depthStencilFormat = kDepth;
			desc.sampleCount = cfg_.samples;
			WGPURenderBundleEncoder bundle = wgpuDeviceCreateRenderBundleEncoder(dev_.device, &desc);
			wgpuRenderBundleEncoderSetPipeline(bundle, gd_opaque_);
			wgpuRenderBundleEncoderSetBindGroup(bundle, 0, gd_group_, 0, nullptr);
			wgpuRenderBundleEncoderSetVertexBuffer(bundle, 0, vertices_, 0, WGPU_WHOLE_SIZE);
			wgpuRenderBundleEncoderSetIndexBuffer(bundle, indices_, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
			draw_indirect(bundle, opaque_args_, opaque_);
			wgpuRenderBundleEncoderSetPipeline(bundle, gd_masked_);
			draw_indirect(bundle, masked_args_, n - opaque_);
			wgpuRenderBundleEncoderSetPipeline(bundle, sky_pipeline_);
			wgpuRenderBundleEncoderSetBindGroup(bundle, 0, frame_group_, 0, nullptr);
			wgpuRenderBundleEncoderDraw(bundle, 3, 1, 0, 0);
			main_bundle_ = wgpuRenderBundleEncoderFinish(bundle, nullptr);
			wgpuRenderBundleEncoderRelease(bundle);
		}
		if(!shadow_bundle_ || !main_bundle_) throw std::runtime_error("creating the GPU-driven render bundles failed");
	}

	Target create_target(uint32_t width, uint32_t height, WGPUTextureFormat format, WGPUTextureUsage usage, uint32_t mips = 1, uint32_t samples = 1) {
		WGPUTextureDescriptor desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
		desc.usage = usage;
		desc.dimension = WGPUTextureDimension_2D;
		desc.size = {width, height, 1};
		desc.format = format;
		desc.mipLevelCount = mips;
		desc.sampleCount = samples;
		Target t;
		t.texture = wgpuDeviceCreateTexture(dev_.device, &desc);
		t.view = t.texture ? wgpuTextureCreateView(t.texture, nullptr) : nullptr;
		if(!t.texture || !t.view) throw std::runtime_error("creating a texture failed");
		return t;
	}

	static void release(Target& t) {
		if(!t.texture) return;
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

	// Every level with wgpuQueueWriteTexture, rows of blocks; a level smaller than a block is written as one whole block
	Target upload_compressed(const scene::Texture& tex) {
		auto [format, feature] = wgpu_format(tex.vk_format);
		if(feature && !wgpuDeviceHasFeature(dev_.device, feature)) throw Unsupported(std::format("device can't sample VkFormat {} textures", tex.vk_format));
		const auto info = ktx2::format_info(tex.vk_format);
		const uint32_t mips = (uint32_t)tex.levels.size();
		Target t = create_target(tex.width, tex.height, format, WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst | array_source_usage(), mips);
		for(uint32_t m = 0; m < mips; ++m) {
			const uint32_t blocks_x = (std::max(tex.width >> m, 1u) + info.block_width - 1) / info.block_width;
			const uint32_t blocks_y = (std::max(tex.height >> m, 1u) + info.block_height - 1) / info.block_height;
			WGPUTexelCopyTextureInfo dest = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
			dest.texture = t.texture;
			dest.mipLevel = m;
			WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
			layout.bytesPerRow = blocks_x * info.block_bytes;
			layout.rowsPerImage = blocks_y;
			WGPUExtent3D extent{blocks_x * info.block_width, blocks_y * info.block_height, 1};
			wgpuQueueWriteTexture(dev_.queue, &dest, tex.levels[m].data(), tex.levels[m].size(), &layout, &extent);
		}
		return t;
	}

	// Mip 0 with wgpuQueueWriteTexture, then a render pass per level sampling the one above
	Target upload_texture(const scene::Texture& tex) {
		if(tex.compressed()) return upload_compressed(tex);
		const uint32_t mips = scene::mip_count(tex.width, tex.height);
		Target t = create_target(tex.width, tex.height, kColor,
			WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst | WGPUTextureUsage_RenderAttachment | array_source_usage(), mips);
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

	// The sky pipeline (group 0 alone), and the passes after the main one, in order: GTAO, the bloom
	// down chain, back up, the composite. Each of those has its own group: the constants, four inputs
	// (the sky where it reads fewer, since no pass renders to it), a linear clamped sampler, its parameters.
	void make_sky_and_post(uint64_t constants_size) {
		WGPUPipelineLayoutDescriptor layout = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layout.bindGroupLayoutCount = 1;
		layout.bindGroupLayouts = &group_layouts_[0];
		sky_layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &layout);
		WGPUBindGroupLayoutEntry entries[7];
		for(uint32_t b = 0; b < 7; ++b) entries[b] = layout_entry(b, WGPUShaderStage_Fragment);
		entries[0].buffer.type = entries[6].buffer.type = WGPUBufferBindingType_Uniform;
		entries[0].buffer.minBindingSize = constants_size;
		entries[6].buffer.minBindingSize = 4 * sizeof(float);
		for(uint32_t b = 1; b < 5; ++b) {
			entries[b].texture.sampleType = WGPUTextureSampleType_Float;
			entries[b].texture.viewDimension = WGPUTextureViewDimension_2D;
		}
		entries[5].sampler.type = WGPUSamplerBindingType_Filtering;
		WGPUBindGroupLayoutDescriptor group_layout = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		group_layout.entryCount = 7;
		group_layout.entries = entries;
		post_group_layout_ = wgpuDeviceCreateBindGroupLayout(dev_.device, &group_layout);
		layout.bindGroupLayouts = &post_group_layout_;
		post_layout_ = wgpuDeviceCreatePipelineLayout(dev_.device, &layout);
		WGPUSamplerDescriptor clamped = WGPU_SAMPLER_DESCRIPTOR_INIT;
		clamped.magFilter = clamped.minFilter = WGPUFilterMode_Linear;
		clamped.addressModeU = clamped.addressModeV = clamped.addressModeW = WGPUAddressMode_ClampToEdge;
		post_sampler_ = wgpuDeviceCreateSampler(dev_.device, &clamped);

		WGPUShaderModule vs = create_shader(dev_, text(sponza_vs_fullscreen)), fs = create_shader(dev_, text(sponza_fs_sky));
		WGPUShaderModule post_vs_module = create_shader(dev_, text(post_vs)), composite = create_shader(dev_, text(post_fs_composite)),
			gtao = create_shader(dev_, text(post_fs_gtao)), down = create_shader(dev_, text(post_fs_bloom_down)), up = create_shader(dev_, text(post_fs_bloom_up));
		sky_pipeline_ = pipeline(sky_layout_, vs, fs, Vertices::none, kHdr, DepthMode::sky, cfg_.samples, 2);
		gtao_pipeline_ = pipeline(post_layout_, post_vs_module, gtao, Vertices::none, kColor, DepthMode::none);
		down_pipeline_ = pipeline(post_layout_, post_vs_module, down, Vertices::none, kHdr, DepthMode::none);
		up_pipeline_ = pipeline(post_layout_, post_vs_module, up, Vertices::none, kHdr, DepthMode::none);
		composite_pipeline_ = pipeline(post_layout_, post_vs_module, composite, Vertices::none, kColor, DepthMode::none);
		for(auto m: {vs, fs, post_vs_module, composite, gtao, down, up}) wgpuShaderModuleRelease(m);

		struct Planned {
			WGPURenderPipeline pipeline;
			std::array<WGPUTextureView, 4> inputs;
			WGPUTextureView target;
			float params[4];
		};
		std::vector<Planned> planned;
		auto pass = [&](WGPURenderPipeline p, std::array<WGPUTextureView, 4> inputs, WGPUTextureView target, uint32_t width, uint32_t height,
			float tx = 0, float ty = 0) { planned.push_back({p, inputs, target, {tx, ty, float(width), float(height)}}); };
		pass(gtao_pipeline_, {ambient_.view}, ao_.view, cfg_.width, cfg_.height);
		for(uint32_t i = 0; i < kBloomLevels; ++i) {
			const uint32_t sw = i ? bloom_size_[i - 1][0] : cfg_.width, sh = i ? bloom_size_[i - 1][1] : cfg_.height;
			pass(down_pipeline_, {i ? bloom_down_[i - 1].view : hdr_.view}, bloom_down_[i].view, bloom_size_[i][0], bloom_size_[i][1], 1.0f / sw, 1.0f / sh);
		}
		for(uint32_t i = kBloomLevels - 1; i-- > 0;) {
			const Target& below = i + 2 < kBloomLevels ? bloom_up_[i + 1] : bloom_down_[i + 1];
			pass(up_pipeline_, {bloom_down_[i].view, below.view}, bloom_up_[i].view, bloom_size_[i][0], bloom_size_[i][1],
				1.0f / bloom_size_[i + 1][0], 1.0f / bloom_size_[i + 1][1]);
		}
		pass(composite_pipeline_, {hdr_.view, ambient_.view, ao_.view, bloom_up_[0].view}, color_.view, cfg_.width, cfg_.height);

		const uint64_t stride = align_up(4 * sizeof(float), dev_.limits.minUniformBufferOffsetAlignment);
		std::vector<uint8_t> params(stride * planned.size());
		for(size_t i = 0; i < planned.size(); ++i) std::memcpy(params.data() + i * stride, planned[i].params, sizeof planned[i].params);
		post_params_ = create_buffer(dev_, params.size(), WGPUBufferUsage_Uniform, params.data());
		for(size_t i = 0; i < planned.size(); ++i) {
			WGPUBindGroupEntry group[7];
			for(uint32_t b = 0; b < 7; ++b) group[b] = group_entry(b);
			group[0].buffer = constants_;
			group[0].size = constants_size;
			for(uint32_t k = 0; k < 4; ++k) group[1 + k].textureView = planned[i].inputs[k] ? planned[i].inputs[k] : sky_.view;
			group[5].sampler = post_sampler_;
			group[6].buffer = post_params_;
			group[6].offset = i * stride;
			group[6].size = 4 * sizeof(float);
			WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			desc.layout = post_group_layout_;
			desc.entryCount = 7;
			desc.entries = group;
			post_passes_.push_back({planned[i].pipeline, wgpuDeviceCreateBindGroup(dev_.device, &desc), planned[i].target});
		}
	}

	WGPURenderPipeline pipeline(WGPUPipelineLayout layout, WGPUShaderModule vs, WGPUShaderModule fs, Vertices vertices = Vertices::full,
		WGPUTextureFormat color = kHdr, DepthMode depth_mode = DepthMode::write, uint32_t samples = 1, uint32_t colors = 1) {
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
		vertex_layout.attributeCount = vertices == Vertices::full ? 4 : 1;
		vertex_layout.attributes = attributes;
		WGPUColorTargetState targets[2] = {WGPU_COLOR_TARGET_STATE_INIT, WGPU_COLOR_TARGET_STATE_INIT};
		targets[0].format = targets[1].format = color;
		WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
		fragment.module = fs;
		fragment.targetCount = colors;
		fragment.targets = targets;
		WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
		depth.format = kDepth;
		depth.depthWriteEnabled = depth_mode == DepthMode::write ? WGPUOptionalBool_True : WGPUOptionalBool_False;
		depth.depthCompare = depth_mode == DepthMode::sky ? WGPUCompareFunction_LessEqual : WGPUCompareFunction_Less;
		WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		desc.layout = layout;
		desc.vertex.module = vs;
		desc.vertex.bufferCount = vertices == Vertices::none ? 0 : 1;
		desc.vertex.buffers = &vertex_layout;
		desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
		desc.primitive.cullMode = WGPUCullMode_None;
		desc.depthStencil = depth_mode == DepthMode::none ? nullptr : &depth;
		desc.multisample.count = samples;
		desc.fragment = &fragment;
		WGPURenderPipeline p = wgpuDeviceCreateRenderPipeline(dev_.device, &desc);
		if(!p) throw std::runtime_error("wgpuDeviceCreateRenderPipeline failed");
		return p;
	}

	// With `resolve`, the color is multisampled and averaged into it at the end; color1 is a second target, resolved into resolve1
	static WGPURenderPassEncoder begin(WGPUCommandEncoder encoder, WGPUTextureView color, WGPUTextureView depth, WGPUColor clear, WGPUTextureView resolve = nullptr,
		WGPUTextureView color1 = nullptr, WGPUTextureView resolve1 = nullptr) {
		WGPURenderPassColorAttachment cs[2] = {WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT, WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT};
		const WGPUTextureView views[2] = {color, color1}, resolves[2] = {resolve, resolve1};
		for(int k = 0; k < 2; ++k) {
			cs[k].view = views[k];
			cs[k].resolveTarget = resolves[k];
			cs[k].loadOp = WGPULoadOp_Clear;
			cs[k].storeOp = resolves[k] ? WGPUStoreOp_Discard : WGPUStoreOp_Store;
			cs[k].clearValue = clear;
		}
		WGPURenderPassDepthStencilAttachment d = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
		d.view = depth;
		d.depthLoadOp = WGPULoadOp_Clear;
		d.depthStoreOp = WGPUStoreOp_Discard;
		d.depthClearValue = 1.0f;
		WGPURenderPassDescriptor desc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
		desc.colorAttachmentCount = color1 ? 2 : 1;
		desc.colorAttachments = cs;
		desc.depthStencilAttachment = depth ? &d : nullptr;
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
	Target sky_, hdr_, hdr_msaa_;
	WGPUPipelineLayout sky_layout_ = nullptr, post_layout_ = nullptr;
	WGPUBindGroupLayout post_group_layout_ = nullptr;
	Target ambient_, ambient_msaa_, ao_;
	Target bloom_down_[kBloomLevels], bloom_up_[kBloomLevels];  // the last up level is the last down level
	std::array<uint32_t, 2> bloom_size_[kBloomLevels];
	WGPUSampler post_sampler_ = nullptr;
	WGPUBuffer post_params_ = nullptr;  // every pass's float4, a uniform offset alignment apart
	struct PostPass {
		WGPURenderPipeline pipeline;
		WGPUBindGroup group;
		WGPUTextureView target;
	};
	std::vector<PostPass> post_passes_;
	WGPURenderPipeline sky_pipeline_ = nullptr, gtao_pipeline_ = nullptr, down_pipeline_ = nullptr, up_pipeline_ = nullptr, composite_pipeline_ = nullptr;
	// Every draw, or bistro's cpu variant's culled each frame
	bool cpu_culled_ = false;
	sponza::FrameConstants frame_constants_{};
	std::vector<uint32_t> shadow_list_, main_list_;
	// The gpu variant's
	bool gpu_driven_ = false;
	uint32_t cull_groups_ = 0;
	std::vector<Target> buckets_;
	WGPUBuffer gd_materials_ = nullptr, draw_materials_ = nullptr, texture_slots_ = nullptr, cull_params_ = nullptr, cull_draws_ = nullptr,
		shadow_args_ = nullptr, opaque_args_ = nullptr, masked_args_ = nullptr;
	WGPUBindGroupLayout gd_group_layout_ = nullptr, cull_group_layout_ = nullptr;
	WGPUPipelineLayout gd_layout_ = nullptr, cull_layout_ = nullptr;
	WGPUBindGroup gd_group_ = nullptr, cull_group_ = nullptr;
	WGPUComputePipeline cull_pipeline_ = nullptr;
	WGPURenderPipeline gd_opaque_ = nullptr, gd_masked_ = nullptr;
	WGPURenderBundle shadow_bundle_ = nullptr, main_bundle_ = nullptr;
	WGPUBindGroupLayout group_layouts_[2]{}, shadow_group_layout_ = nullptr, mipgen_layout_ = nullptr;
	WGPUPipelineLayout layout_ = nullptr, shadow_layout_ = nullptr;
	WGPUBindGroup frame_group_ = nullptr, shadow_group_ = nullptr;
	std::vector<WGPUBindGroup> material_groups_;
	WGPURenderPipeline shadow_pipeline_ = nullptr, opaque_pipeline_ = nullptr, masked_pipeline_ = nullptr, mipgen_pipeline_ = nullptr;
};

}  // namespace

std::unique_ptr<Test> create_sponza(wgpudev::Device& device, const Params& params) { return std::make_unique<Sponza>(device, params, sponza::RasterScene::sponza); }
std::unique_ptr<Test> create_bistro(wgpudev::Device& device, const Params& params) { return std::make_unique<Sponza>(device, params, sponza::RasterScene::bistro); }

}  // namespace nab::dawn
