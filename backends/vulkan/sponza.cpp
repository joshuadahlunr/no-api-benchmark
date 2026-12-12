/// Raw Vulkan Sponza and Bistro raster renderer with shadow map, MSAA PBR main pass, GTAO, bloom, and composite.
///
/// Uses interleaved vertex input, one shared index buffer, dynamic rendering, and mipmaps generated via vkCmdBlitImage (or prebuilt KTX2 BC7 mips for Bistro).
/// On Vulkan 1.3, per-material textures live in set 1; on nab-vulkan-1.4 (NAB_VK14), all material textures bind once in set 0 binding 5 and materials switch by push constants alone.
/// Bistro's gpu variant adds a compute frustum-culling pass writing indirect draw arguments and a bindless descriptor-indexed draw set.

#include "frames.h"
#include "pipelines.h"
#include "tests.h"

#include <nab/tests/bistro.h>
#include <nab/tests/sponza.h>

#include <bistro_cs_cull.h>
#include <bistro_fs_masked.h>
#include <bistro_fs_opaque.h>
#include <bistro_vs.h>
#include <post_fs_bloom_down.h>
#include <post_fs_bloom_up.h>
#include <post_fs_composite.h>
#include <post_fs_gtao.h>
#include <post_vs.h>
#if NAB_VK14
#include <sponza_fs_masked_bindless.h>
#include <sponza_fs_opaque_bindless.h>
#else
#include <sponza_fs_masked.h>
#include <sponza_fs_opaque.h>
#endif
#include <sponza_fs_shadow.h>
#include <sponza_fs_sky.h>
#include <sponza_vs.h>
#include <sponza_vs_fullscreen.h>
#include <sponza_vs_shadow.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace nab::vk {

	namespace {

		constexpr VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;
		constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
		constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
		constexpr uint32_t kBloomLevels = 6;
		constexpr size_t kMaxUploadBatchBytes = 64ull << 20;

#if NAB_VK14
		constexpr bool kBindlessMaterials = true;
#else
		constexpr bool kBindlessMaterials = false;
#endif

		enum class DepthMode : uint8_t {
			WRITE, // depth test (less) and write
			SKY, // depth test only (less or equal) for sky at depth 1
			NONE, // no depth attachment
		};

		struct Target {
			VkImage image = VK_NULL_HANDLE;
			VmaAllocation allocation = nullptr;
			VkImageView view = VK_NULL_HANDLE;
		};

		struct ColorAttachment {
			VkImageView view = VK_NULL_HANDLE;
			VkImageView resolve = VK_NULL_HANDLE;
		};

		struct Extent2D {
			uint32_t width = 0;
			uint32_t height = 0;
		};

		struct PipelineConfig {
			Spirv vertex_shader;
			Spirv fragment_shader;
			VkPipelineLayout layout = VK_NULL_HANDLE; // scene layout when null
			VkFormat color_format = kHdrFormat;
			uint32_t attribute_count = 4; // 4 full vertex, 1 position only (shadow), or 0 fullscreen triangle
			uint32_t sample_count = 1;
			uint32_t color_count = 1; // targets of color_format; main pass has radiance and ambient
			DepthMode depth_mode = DepthMode::WRITE;
		};

		// Fullscreen post-processing pass descriptor matching shaders/scene_post.slang.
		struct PostPass {
			VkPipeline pipeline = VK_NULL_HANDLE;
			VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
			VkImage image = VK_NULL_HANDLE;
			VkImageView view = VK_NULL_HANDLE;
			std::array<float, 4> params { };
			uint32_t width = 0;
			uint32_t height = 0;
			bool is_final = false; // read back at frame end and left in color attachment layout
		};

		struct PendingTextureUpload {
			const scene::Texture* source = nullptr;
			Target* destination = nullptr;
			Buffer staging;
			std::vector<VkBufferImageCopy> copies;
			uint32_t mip_count = 1;
		};

		struct TextureUploadEntry {
			const scene::Texture* source = nullptr;
			Target* destination = nullptr;
		};

		struct Sponza final : Test {
			Context* context = nullptr;
			sponza::Config config;
			Frames frames;
			sponza::FrameConstants frame_constants { };
			std::vector<scene::Draw> draws;
			std::vector<scene::Material> materials;
			std::vector<Target> textures;
			std::vector<VkDescriptorSet> material_sets;
			std::vector<PostPass> post_passes;
			std::vector<uint32_t> shadow_list;
			std::vector<uint32_t> main_list;

			Buffer vertices;
			Buffer indices;
			Buffer constants;
			vk::Image color;
			Target shadow_color;
			Target shadow_depth;
			Target depth;
			Target sky;
			Target hdr;
			Target hdr_msaa;
			Target ambient;
			Target ambient_msaa;
			Target ambient_occlusion;
			std::array<Target, kBloomLevels> bloom_down;
			std::array<Target, kBloomLevels> bloom_up; // last up level aliases last down level
			std::array<Extent2D, kBloomLevels> bloom_sizes;

			VkSampler shadow_sampler = VK_NULL_HANDLE;
			VkSampler material_sampler = VK_NULL_HANDLE;
			VkSampler post_sampler = VK_NULL_HANDLE;
			std::array<VkDescriptorSetLayout, 2> set_layouts { };
			VkPipelineLayout scene_layout = VK_NULL_HANDLE;
			VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
			VkDescriptorSet frame_set = VK_NULL_HANDLE;
			VkDescriptorSetLayout post_set_layout = VK_NULL_HANDLE;
			VkPipelineLayout post_layout = VK_NULL_HANDLE;

			VkPipeline shadow_pipeline = VK_NULL_HANDLE;
			VkPipeline opaque_pipeline = VK_NULL_HANDLE;
			VkPipeline masked_pipeline = VK_NULL_HANDLE;
			VkPipeline sky_pipeline = VK_NULL_HANDLE;
			VkPipeline gtao_pipeline = VK_NULL_HANDLE;
			VkPipeline down_pipeline = VK_NULL_HANDLE;
			VkPipeline up_pipeline = VK_NULL_HANDLE;
			VkPipeline composite_pipeline = VK_NULL_HANDLE;

			// GPU-driven Bistro culling and indirect draw resources.
			Buffer gpu_materials;
			Buffer draw_materials;
			Buffer cull_draws;
			Buffer shadow_arguments;
			Buffer opaque_arguments;
			Buffer masked_arguments;
			VkDescriptorSetLayout gpu_set_layout = VK_NULL_HANDLE;
			VkDescriptorSetLayout cull_set_layout = VK_NULL_HANDLE;
			VkPipelineLayout gpu_layout = VK_NULL_HANDLE;
			VkPipelineLayout cull_layout = VK_NULL_HANDLE;
			VkDescriptorPool gpu_pool = VK_NULL_HANDLE;
			VkDescriptorSet gpu_set = VK_NULL_HANDLE;
			VkDescriptorSet cull_set = VK_NULL_HANDLE;
			VkPipeline cull_pipeline = VK_NULL_HANDLE;
			VkPipeline gpu_opaque_pipeline = VK_NULL_HANDLE;
			VkPipeline gpu_masked_pipeline = VK_NULL_HANDLE;

			uint32_t opaque_count = 0;
			uint32_t cull_groups = 0;
			bool cpu_culled = false;
			bool gpu_driven = false;

			~Sponza() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	[[nodiscard]] static std::unique_ptr<Test> create_raster_scene(Context& context, const Params& params, sponza::RasterScene scene_kind);
	static void destroy_target(Context& context, Target& target);
	static void record_gpu_cull(const Sponza& test, VkCommandBuffer command_buffer);
	static void record_shadow_pass(const Sponza& test, VkCommandBuffer command_buffer);
	static void record_main_pass(const Sponza& test, VkCommandBuffer command_buffer);
	static void record_post_passes(const Sponza& test, VkCommandBuffer command_buffer);
	static void validate_invariants(const Sponza& test);

	std::unique_ptr<Test> create_sponza(Context& context, const Params& params) {
		validate_invariants(context);

		return create_raster_scene(context, params, sponza::RasterScene::sponza);
	}

	std::unique_ptr<Test> create_bistro(Context& context, const Params& params) {
		validate_invariants(context);

		return create_raster_scene(context, params, sponza::RasterScene::bistro);
	}

	namespace {

		Sponza::~Sponza() {
			if (context == nullptr || context->device == VK_NULL_HANDLE) { return; }
			const VkDevice device = context->device;
			(void)vkDeviceWaitIdle(device);
			destroy_frames(frames);
			for (const VkPipeline pipeline : {
					 shadow_pipeline,
					 opaque_pipeline,
					 masked_pipeline,
					 sky_pipeline,
					 gtao_pipeline,
					 down_pipeline,
					 up_pipeline,
					 composite_pipeline,
					 cull_pipeline,
					 gpu_opaque_pipeline,
					 gpu_masked_pipeline,
				 }) {
				vkDestroyPipeline(device, pipeline, nullptr);
			}
			for (const VkPipelineLayout layout : { scene_layout, post_layout, gpu_layout, cull_layout }) { vkDestroyPipelineLayout(device, layout, nullptr); }
			vkDestroyDescriptorPool(device, gpu_pool, nullptr);
			for (const VkDescriptorSetLayout layout : { post_set_layout, gpu_set_layout, cull_set_layout }) { vkDestroyDescriptorSetLayout(device, layout, nullptr); }
			for (Target* target : { &sky, &hdr, &hdr_msaa, &ambient, &ambient_msaa, &ambient_occlusion, &shadow_color, &shadow_depth, &depth }) { destroy_target(*context, *target); }
			for (Target& target : bloom_down) { destroy_target(*context, target); }
			for (Target& target : bloom_up) { destroy_target(*context, target); }
			for (Target& texture : textures) { destroy_target(*context, texture); }
			for (Buffer* buffer : {
					 &gpu_materials,
					 &draw_materials,
					 &cull_draws,
					 &shadow_arguments,
					 &opaque_arguments,
					 &masked_arguments,
					 &vertices,
					 &indices,
					 &constants,
				 }) {
				destroy_buffer(*context, *buffer);
			}
			vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
			for (const VkDescriptorSetLayout layout : set_layouts) { vkDestroyDescriptorSetLayout(device, layout, nullptr); }
			vkDestroySampler(device, post_sampler, nullptr);
			vkDestroySampler(device, shadow_sampler, nullptr);
			vkDestroySampler(device, material_sampler, nullptr);
			destroy_image(*context, color);
		}

		FrameResult Sponza::frame(uint64_t index) {
			validate_invariants(*this);

			FrameResult result;
			if (const std::optional<GpuSample> sample = acquire_frame(frames, index); sample.has_value()) { result.gpu.push_back(*sample); }
			const auto start_time = std::chrono::steady_clock::now();

			if (cpu_culled) { bistro::cull_cpu(frame_constants, draws, shadow_list, main_list); }
			const VkCommandBuffer command_buffer = begin_frame(frames);
			if (gpu_driven) { record_gpu_cull(*this, command_buffer); }
			record_shadow_pass(*this, command_buffer);
			record_main_pass(*this, command_buffer);
			record_post_passes(*this, command_buffer);
			submit_frame(frames);

			result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

			NAB_ASSERT(result.cpu_ns >= 0.0, "measured scene frame time must be non-negative");
			return result;
		}

		std::vector<GpuSample> Sponza::drain() {
			validate_invariants(*this);

			return drain_frames(frames);
		}

		nab::Image Sponza::readback() {
			validate_invariants(*this);

			NAB_VK(vkDeviceWaitIdle(context->device));
			const nab::Image image = read_image(*context, color);

			NAB_ASSERT(image.width == config.width, "scene readback width must match render width");
			NAB_ASSERT(image.height == config.height, "scene readback height must match render height");
			return image;
		}

	} // namespace

	// --- helpers ---

	static void validate_invariants(const Target& target) {
		NAB_ASSERT(target.image != VK_NULL_HANDLE, "render target image handle must be non-null");
		NAB_ASSERT(target.allocation != nullptr, "render target VMA allocation must be non-null");
		NAB_ASSERT(target.view != VK_NULL_HANDLE, "render target image view must be non-null");
	}

	[[nodiscard]] static Target create_target(Context& context, uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage, uint32_t mip_levels = 1, uint32_t sample_count = 1) {
		validate_invariants(context);
		NAB_ASSERT(width > 0, "target width must be positive");
		NAB_ASSERT(height > 0, "target height must be positive");
		NAB_ASSERT(mip_levels > 0, "target mip count must be positive");
		NAB_ASSERT(sample_count > 0, "target sample count must be positive");

		Target target;
		bool committed = false;
		NAB_DEFER(if (!committed) { destroy_target(context, target); });

		const VkImageCreateInfo image_info {
			.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.imageType = VK_IMAGE_TYPE_2D,
			.format = format,
			.extent = { width, height, 1 },
			.mipLevels = mip_levels,
			.arrayLayers = 1,
			.samples = static_cast<VkSampleCountFlagBits>(sample_count),
			.tiling = VK_IMAGE_TILING_OPTIMAL,
			.usage = usage,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		};
		const VmaAllocationCreateInfo allocation_info { .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE };
		NAB_VK(vmaCreateImage(context.allocator, &image_info, &allocation_info, &target.image, &target.allocation, nullptr));

		const VkImageAspectFlags aspect = format == kDepthFormat ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
		const VkImageViewCreateInfo view_info {
			.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.image = target.image,
			.viewType = VK_IMAGE_VIEW_TYPE_2D,
			.format = format,
			.subresourceRange = { aspect, 0, mip_levels, 0, 1 },
		};
		NAB_VK(vkCreateImageView(context.device, &view_info, nullptr, &target.view));
		committed = true;

		validate_invariants(target);
		return target;
	}

	static void destroy_target(Context& context, Target& target) {
		NAB_ASSERT(target.view == VK_NULL_HANDLE || context.device != VK_NULL_HANDLE, "destroying a live target view requires a live Vulkan device");
		NAB_ASSERT(target.image == VK_NULL_HANDLE || context.allocator != nullptr, "destroying a live target image requires a live allocator");

		if (target.view != VK_NULL_HANDLE) { vkDestroyImageView(context.device, target.view, nullptr); }
		if (target.image != VK_NULL_HANDLE) { vmaDestroyImage(context.allocator, target.image, target.allocation); }
		target = { };

		NAB_ASSERT(target.image == VK_NULL_HANDLE, "destroyed target image must be null");
		NAB_ASSERT(target.view == VK_NULL_HANDLE, "destroyed target view must be null");
	}

	[[nodiscard]] static VkDescriptorSet allocate_descriptor_set(const Context& context, VkDescriptorPool pool, VkDescriptorSetLayout layout) {
		validate_invariants(context);
		NAB_ASSERT(pool != VK_NULL_HANDLE, "descriptor pool must be non-null");
		NAB_ASSERT(layout != VK_NULL_HANDLE, "descriptor set layout must be non-null");

		const VkDescriptorSetAllocateInfo allocate_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = pool,
			.descriptorSetCount = 1,
			.pSetLayouts = &layout,
		};
		VkDescriptorSet set = VK_NULL_HANDLE;
		NAB_VK(vkAllocateDescriptorSets(context.device, &allocate_info, &set));

		NAB_ASSERT(set != VK_NULL_HANDLE, "allocated descriptor set must be non-null");
		return set;
	}

	static void record_mip_blits(VkCommandBuffer command_buffer, const PendingTextureUpload& upload) {
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "mip blit recording requires a non-null command buffer");
		NAB_ASSERT(upload.source != nullptr, "mip blit upload must reference a source texture");
		NAB_ASSERT(upload.destination != nullptr, "mip blit upload must reference a destination target");

		for (uint32_t mip = 1; mip < upload.mip_count; ++mip) {
			const VkImageMemoryBarrier2 to_source = make_image_barrier(upload.destination->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 1);
			image_barriers(command_buffer, { &to_source, 1 });

			const int32_t source_width = static_cast<int32_t>(std::max(1u, upload.source->width >> (mip - 1)));
			const int32_t source_height = static_cast<int32_t>(std::max(1u, upload.source->height >> (mip - 1)));
			const VkImageBlit blit {
				.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 0, 1 },
				.srcOffsets = { { 0, 0, 0 }, { source_width, source_height, 1 } },
				.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 },
				.dstOffsets = { { 0, 0, 0 }, { std::max(1, source_width / 2), std::max(1, source_height / 2), 1 } },
			};
			vkCmdBlitImage(command_buffer, upload.destination->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, upload.destination->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
		}
	}

	static void append_post_upload_barriers(const PendingTextureUpload& item, std::vector<VkImageMemoryBarrier2>& barriers) {
		NAB_ASSERT(item.source != nullptr, "post-upload barrier requires a source texture");
		NAB_ASSERT(item.destination != nullptr, "post-upload barrier requires a destination target");

		if (!item.source->compressed() && item.mip_count > 1) {
			barriers.push_back(make_image_barrier(item.destination->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 0, item.mip_count - 1));
			barriers.push_back(make_image_barrier(item.destination->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT, item.mip_count - 1, 1));
			return;
		}
		barriers.push_back(make_image_barrier(item.destination->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 0, item.mip_count));
	}

	static void flush_texture_batch(Context& context, std::vector<PendingTextureUpload>& batch) {
		validate_invariants(context);

		if (batch.empty()) { return; }
		NAB_DEFER(for (PendingTextureUpload& item : batch) { destroy_buffer(context, item.staging); } batch.clear(););

		submit_and_wait(context, [&](VkCommandBuffer command_buffer) {
			std::vector<VkImageMemoryBarrier2> barriers;
			barriers.reserve(batch.size() * 2);
			for (const PendingTextureUpload& item : batch) { barriers.push_back(make_image_barrier(item.destination->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 0, item.mip_count)); }
			image_barriers(command_buffer, barriers);

			for (const PendingTextureUpload& item : batch) { vkCmdCopyBufferToImage(command_buffer, item.staging.buffer, item.destination->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(item.copies.size()), item.copies.data()); }
			for (const PendingTextureUpload& item : batch) {
				if (!item.source->compressed() && item.mip_count > 1) { record_mip_blits(command_buffer, item); }
			}

			barriers.clear();
			for (const PendingTextureUpload& item : batch) { append_post_upload_barriers(item, barriers); }
			image_barriers(command_buffer, barriers);
		});
	}

	[[nodiscard]] static PendingTextureUpload prepare_texture_upload(Context& context, const scene::Texture& source, Target& destination) {
		validate_invariants(context);
		NAB_ASSERT(source.width > 0, "scene texture width must be positive");
		NAB_ASSERT(source.height > 0, "scene texture height must be positive");

		PendingTextureUpload upload { .source = &source, .destination = &destination };
		bool committed = false;
		NAB_DEFER(if (!committed) { destroy_buffer(context, upload.staging); });
		if (source.compressed()) {
			const auto format = static_cast<VkFormat>(source.vk_format);
			VkFormatProperties format_properties { };
			vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &format_properties);
			if ((format_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) == 0) { throw Unsupported(std::format("device can't sample VkFormat {} textures", source.vk_format)); }
			upload.mip_count = static_cast<uint32_t>(source.levels.size());
			destination = create_target(context, source.width, source.height, format, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, upload.mip_count);
			size_t total_bytes = 0;
			for (const std::vector<uint8_t>& level : source.levels) { total_bytes += level.size(); }
			upload.staging = staging_buffer(context, total_bytes);
			size_t byte_offset = 0;
			for (uint32_t mip = 0; mip < upload.mip_count; ++mip) {
				const std::vector<uint8_t>& level = source.levels[mip];
				std::memcpy(static_cast<uint8_t*>(upload.staging.mapped) + byte_offset, level.data(), level.size());
				upload.copies.push_back({
					.bufferOffset = byte_offset,
					.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 },
					.imageExtent = { std::max(source.width >> mip, 1u), std::max(source.height >> mip, 1u), 1 },
				});
				byte_offset += level.size();
			}
		} else {
			upload.mip_count = scene::mip_count(source.width, source.height);
			destination = create_target(context, source.width, source.height, kColorFormat, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, upload.mip_count);
			const size_t total_bytes = source.rgba.size();
			upload.staging = staging_buffer(context, total_bytes);
			std::memcpy(upload.staging.mapped, source.rgba.data(), total_bytes);
			upload.copies.push_back({
				.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
				.imageExtent = { source.width, source.height, 1 },
			});
		}
		NAB_VK(vmaFlushAllocation(context.allocator, upload.staging.allocation, 0, VK_WHOLE_SIZE));
		committed = true;

		validate_invariants(destination);
		NAB_ASSERT(!upload.copies.empty(), "texture upload must queue at least one mip copy");
		return upload;
	}

	static void upload_textures(Sponza& test, const std::vector<scene::Texture>& scene_textures, const scene::Texture& sky_texture) {
		NAB_ASSERT(test.context != nullptr, "scene texture upload requires a live context");
		NAB_ASSERT(!scene_textures.empty(), "scene must contain at least one texture");

		test.textures.resize(scene_textures.size());
		std::vector<TextureUploadEntry> entries;
		entries.reserve(scene_textures.size() + 1);
		for (size_t i = 0; i < scene_textures.size(); ++i) { entries.push_back({ &scene_textures[i], &test.textures[i] }); }
		entries.push_back({ &sky_texture, &test.sky });

		std::vector<PendingTextureUpload> batch;
		size_t batch_bytes = 0;
		NAB_DEFER(for (PendingTextureUpload& item : batch) { destroy_buffer(*test.context, item.staging); });

		for (const TextureUploadEntry& entry : entries) {
			PendingTextureUpload upload = prepare_texture_upload(*test.context, *entry.source, *entry.destination);
			batch_bytes += static_cast<size_t>(upload.staging.size_bytes);
			batch.push_back(std::move(upload));
			if (batch_bytes >= kMaxUploadBatchBytes) {
				flush_texture_batch(*test.context, batch);
				batch_bytes = 0;
			}
		}
		flush_texture_batch(*test.context, batch);

		validate_invariants(test.sky);
		NAB_ASSERT(test.textures.size() == scene_textures.size(), "uploaded texture count must match scene textures");
	}

	static void transition_initial_target_layouts(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "initial layout transition requires a live context");
		validate_invariants(test.shadow_color);
		validate_invariants(test.hdr);

		// Transition every target to its post-frame layout so per-frame barriers stay uniform.
		submit_and_wait(*test.context, [&](VkCommandBuffer command_buffer) {
			std::vector<VkImageMemoryBarrier2> barriers;
			const auto append_sampled = [&](VkImage image) { barriers.push_back(make_image_barrier(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)); };
			for (const VkImage image : { test.shadow_color.image, test.hdr.image, test.ambient.image, test.ambient_occlusion.image }) { append_sampled(image); }
			for (uint32_t i = 0; i < kBloomLevels; ++i) {
				append_sampled(test.bloom_down[i].image);
				if (i + 1 < kBloomLevels) { append_sampled(test.bloom_up[i].image); }
			}
			for (const VkImage image : { test.shadow_depth.image, test.depth.image }) { barriers.push_back(make_image_barrier(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)); }
			image_barriers(command_buffer, barriers);
		});
	}

	static void init_render_targets(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "render target initialization requires a live context");
		NAB_ASSERT(test.config.width > 0, "scene render width must be positive");
		NAB_ASSERT(test.config.height > 0, "scene render height must be positive");

		const uint32_t width = test.config.width;
		const uint32_t height = test.config.height;
		const uint32_t shadow_size = test.config.shadow_size;
		const uint32_t sample_count = test.config.samples;
		const VkImageUsageFlags post_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

		test.shadow_color = create_target(*test.context, shadow_size, shadow_size, kColorFormat, post_usage);
		test.shadow_depth = create_target(*test.context, shadow_size, shadow_size, kDepthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
		test.color = create_render_target(*test.context, width, height, kColorFormat);
		test.depth = create_target(*test.context, width, height, kDepthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 1, sample_count);
		if (sample_count > 1) {
			// At 1x MSAA the main pass renders straight into hdr and ambient.
			test.hdr_msaa = create_target(*test.context, width, height, kHdrFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 1, sample_count);
			test.ambient_msaa = create_target(*test.context, width, height, kHdrFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 1, sample_count);
		}
		test.hdr = create_target(*test.context, width, height, kHdrFormat, post_usage);
		test.ambient = create_target(*test.context, width, height, kHdrFormat, post_usage);
		test.ambient_occlusion = create_target(*test.context, width, height, kColorFormat, post_usage);
		for (uint32_t i = 0; i < kBloomLevels; ++i) {
			test.bloom_sizes[i] = { std::max(width >> (i + 1), 1u), std::max(height >> (i + 1), 1u) };
			test.bloom_down[i] = create_target(*test.context, test.bloom_sizes[i].width, test.bloom_sizes[i].height, kHdrFormat, post_usage);
			if (i + 1 < kBloomLevels) { test.bloom_up[i] = create_target(*test.context, test.bloom_sizes[i].width, test.bloom_sizes[i].height, kHdrFormat, post_usage); }
		}
		transition_initial_target_layouts(test);
	}

	static void init_samplers(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "sampler initialization requires a live context");

		const VkDevice device = test.context->device;
		const VkSamplerCreateInfo nearest {
			.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
			.magFilter = VK_FILTER_NEAREST,
			.minFilter = VK_FILTER_NEAREST,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
			.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.maxLod = 0.0f,
		};
		NAB_VK(vkCreateSampler(device, &nearest, nullptr, &test.shadow_sampler));

		const bool use_anisotropy = test.context->features.samplerAnisotropy != VK_FALSE;
		const float max_anisotropy = use_anisotropy ? std::min(static_cast<float>(sponza::kMaxAnisotropy), test.context->properties.limits.maxSamplerAnisotropy) : 1.0f;
		const VkSamplerCreateInfo linear {
			.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
			.magFilter = VK_FILTER_LINEAR,
			.minFilter = VK_FILTER_LINEAR,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
			.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.anisotropyEnable = use_anisotropy ? VK_TRUE : VK_FALSE,
			.maxAnisotropy = max_anisotropy,
			.maxLod = VK_LOD_CLAMP_NONE,
		};
		NAB_VK(vkCreateSampler(device, &linear, nullptr, &test.material_sampler));

		const VkSamplerCreateInfo clamped {
			.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
			.magFilter = VK_FILTER_LINEAR,
			.minFilter = VK_FILTER_LINEAR,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
			.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.maxLod = 0.0f,
		};
		NAB_VK(vkCreateSampler(device, &clamped, nullptr, &test.post_sampler));

		NAB_ASSERT(test.shadow_sampler != VK_NULL_HANDLE, "shadow sampler must be non-null");
		NAB_ASSERT(test.material_sampler != VK_NULL_HANDLE, "material sampler must be non-null");
		NAB_ASSERT(test.post_sampler != VK_NULL_HANDLE, "post-process sampler must be non-null");
	}

	static void init_scene_layouts(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "scene layout initialization requires a live context");
		NAB_ASSERT(test.shadow_sampler != VK_NULL_HANDLE, "samplers must exist before descriptor set layouts");

		const VkDevice device = test.context->device;
		const VkShaderStageFlags graphics_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
		const auto texture_count = static_cast<uint32_t>(test.textures.size());
		const std::array<VkDescriptorSetLayoutBinding, 6> frame_bindings { {
			{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, graphics_stages },
			{ 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &test.shadow_sampler },
			{ 3, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &test.material_sampler },
			{ 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, texture_count, VK_SHADER_STAGE_FRAGMENT_BIT }, // NAB_VK14 only
		} };
		const VkDescriptorSetLayoutCreateInfo frame_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = kBindlessMaterials ? 6u : 5u,
			.pBindings = frame_bindings.data(),
		};
		NAB_VK(vkCreateDescriptorSetLayout(device, &frame_info, nullptr, &test.set_layouts[0]));

		if (!kBindlessMaterials) {
			const std::array<VkDescriptorSetLayoutBinding, 4> material_bindings { {
				{ 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
				{ 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
				{ 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
				{ 3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			} };
			const VkDescriptorSetLayoutCreateInfo material_info {
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				.bindingCount = static_cast<uint32_t>(material_bindings.size()),
				.pBindings = material_bindings.data(),
			};
			NAB_VK(vkCreateDescriptorSetLayout(device, &material_info, nullptr, &test.set_layouts[1]));
		}

		const VkPushConstantRange scene_push { VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(scene::Material) };
		const VkPipelineLayoutCreateInfo scene_layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = kBindlessMaterials ? 1u : 2u,
			.pSetLayouts = test.set_layouts.data(),
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &scene_push,
		};
		NAB_VK(vkCreatePipelineLayout(device, &scene_layout_info, nullptr, &test.scene_layout));

		NAB_ASSERT(test.scene_layout != VK_NULL_HANDLE, "scene pipeline layout must be non-null");
	}

	static void init_post_layouts(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "post layout initialization requires a live context");
		NAB_ASSERT(test.post_sampler != VK_NULL_HANDLE, "post sampler must exist before post layout");

		const VkDevice device = test.context->device;
		// Post passes bind constants, four sampled images, and a clamped linear sampler.
		const std::array<VkDescriptorSetLayoutBinding, 6> post_bindings { {
			{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 5, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &test.post_sampler },
		} };
		const VkDescriptorSetLayoutCreateInfo post_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = static_cast<uint32_t>(post_bindings.size()),
			.pBindings = post_bindings.data(),
		};
		NAB_VK(vkCreateDescriptorSetLayout(device, &post_info, nullptr, &test.post_set_layout));

		const VkPushConstantRange post_push { VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4 * sizeof(float) };
		const VkPipelineLayoutCreateInfo post_layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &test.post_set_layout,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &post_push,
		};
		NAB_VK(vkCreatePipelineLayout(device, &post_layout_info, nullptr, &test.post_layout));

		NAB_ASSERT(test.post_layout != VK_NULL_HANDLE, "post-process pipeline layout must be non-null");
	}

	static void init_material_descriptors(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "material descriptor setup requires a live context");
		NAB_ASSERT(test.descriptor_pool != VK_NULL_HANDLE, "descriptor pool must exist before material sets");

		const VkDevice device = test.context->device;
		if (kBindlessMaterials) {
			std::vector<VkDescriptorImageInfo> texture_infos;
			texture_infos.reserve(test.textures.size());
			for (const Target& texture : test.textures) { texture_infos.push_back({ .imageView = texture.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }); }
			const VkWriteDescriptorSet texture_write {
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = test.frame_set,
				.dstBinding = 5,
				.descriptorCount = static_cast<uint32_t>(test.textures.size()),
				.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
				.pImageInfo = texture_infos.data(),
			};
			vkUpdateDescriptorSets(device, 1, &texture_write, 0, nullptr);
			return;
		}

		test.material_sets.reserve(test.materials.size());
		for (const scene::Material& material : test.materials) {
			const VkDescriptorSet set = allocate_descriptor_set(*test.context, test.descriptor_pool, test.set_layouts[1]);
			const std::array<uint32_t, 4> texture_indices {
				material.base_color_texture,
				material.normal_texture,
				material.metal_rough_texture,
				material.emissive_texture,
			};
			std::array<VkDescriptorImageInfo, 4> images { };
			std::array<VkWriteDescriptorSet, 4> writes { };
			for (uint32_t slot = 0; slot < 4; ++slot) {
				images[slot] = {
					.imageView = test.textures[texture_indices[slot]].view,
					.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				};
				writes[slot] = {
					.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
					.dstSet = set,
					.dstBinding = slot,
					.descriptorCount = 1,
					.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
					.pImageInfo = &images[slot],
				};
			}
			vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
			test.material_sets.push_back(set);
		}
	}

	static void init_scene_descriptors(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "descriptor initialization requires a live context");
		NAB_ASSERT(test.set_layouts[0] != VK_NULL_HANDLE, "frame descriptor set layout must exist");

		const VkDevice device = test.context->device;
		constexpr uint32_t kPostPassCount = 2 + 2 * kBloomLevels; // GTAO, bloom down/up chains, and composite
		const auto texture_count = static_cast<uint32_t>(test.textures.size());
		const uint32_t material_set_count = kBindlessMaterials ? 0u : static_cast<uint32_t>(test.materials.size());
		const uint32_t total_sets = 1 + kPostPassCount + material_set_count;
		const uint32_t bindless_textures = kBindlessMaterials ? texture_count : 0u;
		const std::array<VkDescriptorPoolSize, 3> pool_sizes { {
			{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 + kPostPassCount },
			{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 + 4 * kPostPassCount + 4 * material_set_count + bindless_textures },
			{ VK_DESCRIPTOR_TYPE_SAMPLER, 2 + kPostPassCount },
		} };
		const VkDescriptorPoolCreateInfo pool_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = total_sets,
			.poolSizeCount = static_cast<uint32_t>(pool_sizes.size()),
			.pPoolSizes = pool_sizes.data(),
		};
		NAB_VK(vkCreateDescriptorPool(device, &pool_info, nullptr, &test.descriptor_pool));

		test.frame_set = allocate_descriptor_set(*test.context, test.descriptor_pool, test.set_layouts[0]);
		const VkDescriptorBufferInfo ubo_info { test.constants.buffer, 0, VK_WHOLE_SIZE };
		const VkDescriptorImageInfo shadow_info {
			.imageView = test.shadow_color.view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};
		const VkDescriptorImageInfo sky_info {
			.imageView = test.sky.view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};
		const std::array<VkWriteDescriptorSet, 3> frame_writes { {
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.frame_set, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ubo_info },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.frame_set, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &shadow_info },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.frame_set, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &sky_info },
		} };
		vkUpdateDescriptorSets(device, static_cast<uint32_t>(frame_writes.size()), frame_writes.data(), 0, nullptr);
		init_material_descriptors(test);

		NAB_ASSERT(test.frame_set != VK_NULL_HANDLE, "scene frame descriptor set must be non-null");
	}

	[[nodiscard]] static VkPipeline create_scene_pipeline_with_stages(const Sponza& test, const PipelineConfig& config, std::span<const VkPipelineShaderStageCreateInfo> stages) {
		NAB_ASSERT(test.context != nullptr, "scene pipeline creation requires a live context");
		NAB_ASSERT(stages.size() == 2, "scene graphics pipeline expects vertex and fragment stages");

		const VkVertexInputBindingDescription binding { 0, sizeof(scene::Vertex), VK_VERTEX_INPUT_RATE_VERTEX };
		const std::array<VkVertexInputAttributeDescription, 4> attributes { {
			{ 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(scene::Vertex, position) },
			{ 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(scene::Vertex, normal) },
			{ 2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(scene::Vertex, tangent) },
			{ 3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(scene::Vertex, uv) },
		} };
		const VkPipelineVertexInputStateCreateInfo vertex_input {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
			.vertexBindingDescriptionCount = config.attribute_count > 0 ? 1u : 0u,
			.pVertexBindingDescriptions = &binding,
			.vertexAttributeDescriptionCount = config.attribute_count,
			.pVertexAttributeDescriptions = attributes.data(),
		};
		const VkPipelineInputAssemblyStateCreateInfo input_assembly { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
		const VkPipelineViewportStateCreateInfo viewport { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1 };
		const VkPipelineRasterizationStateCreateInfo rasterization { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
		const VkPipelineMultisampleStateCreateInfo multisample { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = static_cast<VkSampleCountFlagBits>(config.sample_count) };
		const VkBool32 depth_test = config.depth_mode != DepthMode::NONE ? VK_TRUE : VK_FALSE;
		const VkBool32 depth_write = config.depth_mode == DepthMode::WRITE ? VK_TRUE : VK_FALSE;
		const VkCompareOp depth_compare = config.depth_mode == DepthMode::SKY ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_LESS;
		const VkPipelineDepthStencilStateCreateInfo depth_stencil { .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = depth_test, .depthWriteEnable = depth_write, .depthCompareOp = depth_compare };
		const std::array<VkPipelineColorBlendAttachmentState, 2> blend_attachments { { { .colorWriteMask = 0xf }, { .colorWriteMask = 0xf } } };
		const VkPipelineColorBlendStateCreateInfo blend { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = config.color_count, .pAttachments = blend_attachments.data() };
		const std::array<VkFormat, 2> color_formats { config.color_format, config.color_format };
		const std::array<VkDynamicState, 2> dynamic_states { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		const VkPipelineDynamicStateCreateInfo dynamic { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = static_cast<uint32_t>(dynamic_states.size()), .pDynamicStates = dynamic_states.data() };
		const VkPipelineRenderingCreateInfo rendering { .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .colorAttachmentCount = config.color_count, .pColorAttachmentFormats = color_formats.data(), .depthAttachmentFormat = config.depth_mode == DepthMode::NONE ? VK_FORMAT_UNDEFINED : kDepthFormat };
		const VkGraphicsPipelineCreateInfo pipeline_info { .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.pNext = &rendering,
			.stageCount = static_cast<uint32_t>(stages.size()),
			.pStages = stages.data(),
			.pVertexInputState = &vertex_input,
			.pInputAssemblyState = &input_assembly,
			.pViewportState = &viewport,
			.pRasterizationState = &rasterization,
			.pMultisampleState = &multisample,
			.pDepthStencilState = &depth_stencil,
			.pColorBlendState = &blend,
			.pDynamicState = &dynamic,
			.layout = config.layout != VK_NULL_HANDLE ? config.layout : test.scene_layout };
		VkPipeline pipeline = VK_NULL_HANDLE;
		NAB_VK(vkCreateGraphicsPipelines(test.context->device, test.context->pipeline_cache, 1, &pipeline_info, nullptr, &pipeline));

		NAB_ASSERT(pipeline != VK_NULL_HANDLE, "created scene graphics pipeline must be non-null");
		return pipeline;
	}

	[[nodiscard]] static VkPipeline create_scene_pipeline(const Sponza& test, const PipelineConfig& config) {
		NAB_ASSERT(test.context != nullptr, "scene pipeline creation requires a live context");
		NAB_ASSERT(config.vertex_shader.data != nullptr, "scene vertex shader SPIR-V must be non-null");
		NAB_ASSERT(config.fragment_shader.data != nullptr, "scene fragment shader SPIR-V must be non-null");

#if NAB_VK14
		const VkShaderModuleCreateInfo vertex_module_info {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = config.vertex_shader.size_bytes,
			.pCode = reinterpret_cast<const uint32_t*>(config.vertex_shader.data),
		};
		const VkShaderModuleCreateInfo fragment_module_info {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = config.fragment_shader.size_bytes,
			.pCode = reinterpret_cast<const uint32_t*>(config.fragment_shader.data),
		};
		const std::array<VkPipelineShaderStageCreateInfo, 2> stages { {
			{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &vertex_module_info, .stage = VK_SHADER_STAGE_VERTEX_BIT, .pName = "main" },
			{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &fragment_module_info, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .pName = "main" },
		} };
		return create_scene_pipeline_with_stages(test, config, stages);
#else
		const VkShaderModule vertex_module = create_shader(*test.context, config.vertex_shader.data, config.vertex_shader.size_bytes);
		NAB_DEFER(vkDestroyShaderModule(test.context->device, vertex_module, nullptr));
		const VkShaderModule fragment_module = create_shader(*test.context, config.fragment_shader.data, config.fragment_shader.size_bytes);
		NAB_DEFER(vkDestroyShaderModule(test.context->device, fragment_module, nullptr));
		const std::array<VkPipelineShaderStageCreateInfo, 2> stages { {
			{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vertex_module, .pName = "main" },
			{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fragment_module, .pName = "main" },
		} };
		return create_scene_pipeline_with_stages(test, config, stages);
#endif
	}

	static void init_scene_pipelines(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "scene pipeline initialization requires a live context");
		NAB_ASSERT(test.scene_layout != VK_NULL_HANDLE, "scene pipeline layout must exist");

#if NAB_VK14
		const Spirv opaque_fragment = NAB_SPIRV(sponza_fs_opaque_bindless);
		const Spirv masked_fragment = NAB_SPIRV(sponza_fs_masked_bindless);
#else
		const Spirv opaque_fragment = NAB_SPIRV(sponza_fs_opaque);
		const Spirv masked_fragment = NAB_SPIRV(sponza_fs_masked);
#endif
		test.shadow_pipeline = create_scene_pipeline(test,
			{
				.vertex_shader = NAB_SPIRV(sponza_vs_shadow),
				.fragment_shader = NAB_SPIRV(sponza_fs_shadow),
				.color_format = kColorFormat,
				.attribute_count = 1,
			});
		test.opaque_pipeline = create_scene_pipeline(test,
			{
				.vertex_shader = NAB_SPIRV(sponza_vs),
				.fragment_shader = opaque_fragment,
				.color_format = kHdrFormat,
				.attribute_count = 4,
				.sample_count = test.config.samples,
				.color_count = 2,
				.depth_mode = DepthMode::WRITE,
			});
		test.masked_pipeline = create_scene_pipeline(test,
			{
				.vertex_shader = NAB_SPIRV(sponza_vs),
				.fragment_shader = masked_fragment,
				.color_format = kHdrFormat,
				.attribute_count = 4,
				.sample_count = test.config.samples,
				.color_count = 2,
				.depth_mode = DepthMode::WRITE,
			});
		test.sky_pipeline = create_scene_pipeline(test,
			{
				.vertex_shader = NAB_SPIRV(sponza_vs_fullscreen),
				.fragment_shader = NAB_SPIRV(sponza_fs_sky),
				.color_format = kHdrFormat,
				.attribute_count = 0,
				.sample_count = test.config.samples,
				.color_count = 2,
				.depth_mode = DepthMode::SKY,
			});

		NAB_ASSERT(test.shadow_pipeline != VK_NULL_HANDLE, "shadow pipeline must be non-null");
		NAB_ASSERT(test.opaque_pipeline != VK_NULL_HANDLE, "opaque pipeline must be non-null");
	}

	static void add_post_pass(Sponza& test, VkPipeline pipeline, std::array<VkImageView, 4> inputs, const Target& target, Extent2D extent, float texel_x = 0.0f, float texel_y = 0.0f) {
		NAB_ASSERT(test.context != nullptr, "post pass setup requires a live context");
		NAB_ASSERT(pipeline != VK_NULL_HANDLE, "post pass pipeline must be non-null");
		NAB_ASSERT(target.view != VK_NULL_HANDLE, "post pass target view must be non-null");

		// Unused input slots bind the sky texture, which no post pass writes to.
		const PostPass pass {
			.pipeline = pipeline,
			.descriptor_set = allocate_descriptor_set(*test.context, test.descriptor_pool, test.post_set_layout),
			.image = target.image,
			.view = target.view,
			.params = { texel_x, texel_y, static_cast<float>(extent.width), static_cast<float>(extent.height) },
			.width = extent.width,
			.height = extent.height,
		};
		const VkDescriptorBufferInfo ubo_info { test.constants.buffer, 0, VK_WHOLE_SIZE };
		std::array<VkDescriptorImageInfo, 4> image_infos { };
		std::array<VkWriteDescriptorSet, 5> writes { };
		writes[0] = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = pass.descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &ubo_info,
		};
		for (uint32_t slot = 0; slot < 4; ++slot) {
			image_infos[slot] = {
				.imageView = inputs[slot] != VK_NULL_HANDLE ? inputs[slot] : test.sky.view,
				.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			};
			writes[1 + slot] = {
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = pass.descriptor_set,
				.dstBinding = 1 + slot,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
				.pImageInfo = &image_infos[slot],
			};
		}
		vkUpdateDescriptorSets(test.context->device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
		test.post_passes.push_back(pass);
	}

	static void init_post_pipelines(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "post pipeline initialization requires a live context");
		NAB_ASSERT(test.post_layout != VK_NULL_HANDLE, "post pipeline layout must exist");

		test.gtao_pipeline = create_scene_pipeline(test,
			{
				.vertex_shader = NAB_SPIRV(post_vs),
				.fragment_shader = NAB_SPIRV(post_fs_gtao),
				.layout = test.post_layout,
				.color_format = kColorFormat,
				.attribute_count = 0,
				.depth_mode = DepthMode::NONE,
			});
		test.down_pipeline = create_scene_pipeline(test,
			{
				.vertex_shader = NAB_SPIRV(post_vs),
				.fragment_shader = NAB_SPIRV(post_fs_bloom_down),
				.layout = test.post_layout,
				.color_format = kHdrFormat,
				.attribute_count = 0,
				.depth_mode = DepthMode::NONE,
			});
		test.up_pipeline = create_scene_pipeline(test,
			{
				.vertex_shader = NAB_SPIRV(post_vs),
				.fragment_shader = NAB_SPIRV(post_fs_bloom_up),
				.layout = test.post_layout,
				.color_format = kHdrFormat,
				.attribute_count = 0,
				.depth_mode = DepthMode::NONE,
			});
		test.composite_pipeline = create_scene_pipeline(test,
			{
				.vertex_shader = NAB_SPIRV(post_vs),
				.fragment_shader = NAB_SPIRV(post_fs_composite),
				.layout = test.post_layout,
				.color_format = kColorFormat,
				.attribute_count = 0,
				.depth_mode = DepthMode::NONE,
			});

		NAB_ASSERT(test.gtao_pipeline != VK_NULL_HANDLE, "GTAO pipeline must be non-null");
		NAB_ASSERT(test.composite_pipeline != VK_NULL_HANDLE, "composite pipeline must be non-null");
	}

	static void init_post_passes(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "post pass initialization requires a live context");
		NAB_ASSERT(test.post_layout != VK_NULL_HANDLE, "post pipeline layout must exist");

		init_post_pipelines(test);
		const Extent2D full_extent { test.config.width, test.config.height };
		add_post_pass(test, test.gtao_pipeline, { test.ambient.view }, test.ambient_occlusion, full_extent);
		for (uint32_t i = 0; i < kBloomLevels; ++i) {
			const Extent2D source_extent = i > 0 ? test.bloom_sizes[i - 1] : full_extent;
			const VkImageView source_view = i > 0 ? test.bloom_down[i - 1].view : test.hdr.view;
			add_post_pass(test, test.down_pipeline, { source_view }, test.bloom_down[i], test.bloom_sizes[i], 1.0f / static_cast<float>(source_extent.width), 1.0f / static_cast<float>(source_extent.height));
		}
		for (uint32_t i = kBloomLevels - 1; i-- > 0;) {
			const Target& below = i + 2 < kBloomLevels ? test.bloom_up[i + 1] : test.bloom_down[i + 1];
			add_post_pass(test, test.up_pipeline, { test.bloom_down[i].view, below.view }, test.bloom_up[i], test.bloom_sizes[i], 1.0f / static_cast<float>(test.bloom_sizes[i + 1].width), 1.0f / static_cast<float>(test.bloom_sizes[i + 1].height));
		}
		const Target final_target { test.color.image, nullptr, test.color.view };
		add_post_pass(test, test.composite_pipeline, { test.hdr.view, test.ambient.view, test.ambient_occlusion.view, test.bloom_up[0].view }, final_target, full_extent);
		test.post_passes.back().is_final = true;

		NAB_ASSERT(!test.post_passes.empty(), "scene must register post-processing passes");
		NAB_ASSERT(test.post_passes.back().is_final, "last post-processing pass must be marked final");
	}

	static void init_gpu_driven_buffers(Sponza& test, const scene::Scene& scene) {
		NAB_ASSERT(test.context != nullptr, "GPU-driven buffer setup requires a live context");
		NAB_ASSERT(!test.materials.empty(), "GPU-driven scene must contain materials");

		const std::vector<bistro::CullDraw> cull_list = bistro::cull_draws(scene);
		const auto draw_count = static_cast<uint32_t>(cull_list.size());
		std::vector<uint32_t> draw_material_ids;
		draw_material_ids.reserve(cull_list.size());
		for (const bistro::CullDraw& draw : cull_list) { draw_material_ids.push_back(draw.material); }
		test.gpu_materials = upload_buffer(*test.context, test.materials.data(), test.materials.size() * sizeof(scene::Material), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		test.draw_materials = upload_buffer(*test.context, draw_material_ids.data(), draw_material_ids.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		test.cull_draws = upload_buffer(*test.context, cull_list.data(), cull_list.size() * sizeof(bistro::CullDraw), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

		const VkBufferUsageFlags argument_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
		// Allocate at least one command struct per array so every binding stays non-empty.
		test.shadow_arguments = device_buffer(*test.context, draw_count * sizeof(bistro::DrawArgs), argument_usage);
		test.opaque_arguments = device_buffer(*test.context, std::max(test.opaque_count, 1u) * sizeof(bistro::DrawArgs), argument_usage);
		test.masked_arguments = device_buffer(*test.context, std::max(draw_count - test.opaque_count, 1u) * sizeof(bistro::DrawArgs), argument_usage);
		test.cull_groups = (draw_count + bistro::kCullGroupSize - 1) / bistro::kCullGroupSize;

		NAB_ASSERT(test.cull_groups > 0, "GPU cull workgroup count must be positive");
		validate_invariants(test.shadow_arguments);
	}

	static void init_gpu_driven_layouts(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "GPU-driven layout setup requires a live context");
		NAB_ASSERT(!test.textures.empty(), "GPU-driven layout setup requires uploaded textures");

		const VkDevice device = test.context->device;
		const VkShaderStageFlags graphics_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
		const auto texture_count = static_cast<uint32_t>(test.textures.size());
		const std::array<VkDescriptorSetLayoutBinding, 8> draw_bindings { {
			{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, graphics_stages },
			{ 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &test.shadow_sampler },
			{ 3, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &test.material_sampler },
			{ 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, texture_count, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
			{ 11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT },
		} };
		const VkDescriptorSetLayoutCreateInfo draw_set_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = static_cast<uint32_t>(draw_bindings.size()),
			.pBindings = draw_bindings.data(),
		};
		NAB_VK(vkCreateDescriptorSetLayout(device, &draw_set_info, nullptr, &test.gpu_set_layout));

		const VkPipelineLayoutCreateInfo draw_layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &test.gpu_set_layout,
		};
		NAB_VK(vkCreatePipelineLayout(device, &draw_layout_info, nullptr, &test.gpu_layout));

		const std::array<VkDescriptorSetLayoutBinding, 5> cull_bindings { {
			{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT },
			{ 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT },
			{ 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT },
			{ 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT },
			{ 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT },
		} };
		const VkDescriptorSetLayoutCreateInfo cull_set_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = static_cast<uint32_t>(cull_bindings.size()),
			.pBindings = cull_bindings.data(),
		};
		NAB_VK(vkCreateDescriptorSetLayout(device, &cull_set_info, nullptr, &test.cull_set_layout));

		const VkPushConstantRange cull_push { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bistro::CullParams) };
		const VkPipelineLayoutCreateInfo cull_layout_info {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &test.cull_set_layout,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &cull_push,
		};
		NAB_VK(vkCreatePipelineLayout(device, &cull_layout_info, nullptr, &test.cull_layout));

		NAB_ASSERT(test.gpu_layout != VK_NULL_HANDLE, "GPU-driven draw pipeline layout must be non-null");
		NAB_ASSERT(test.cull_layout != VK_NULL_HANDLE, "GPU cull pipeline layout must be non-null");
	}

	static void init_gpu_driven_descriptors(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "GPU-driven descriptor setup requires a live context");
		NAB_ASSERT(test.gpu_set_layout != VK_NULL_HANDLE, "GPU-driven set layout must exist");

		const VkDevice device = test.context->device;
		const auto texture_count = static_cast<uint32_t>(test.textures.size());
		const std::array<VkDescriptorPoolSize, 4> pool_sizes { {
			{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2 },
			{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 + texture_count },
			{ VK_DESCRIPTOR_TYPE_SAMPLER, 2 },
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 },
		} };
		const VkDescriptorPoolCreateInfo pool_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = 2,
			.poolSizeCount = static_cast<uint32_t>(pool_sizes.size()),
			.pPoolSizes = pool_sizes.data(),
		};
		NAB_VK(vkCreateDescriptorPool(device, &pool_info, nullptr, &test.gpu_pool));

		const std::array<VkDescriptorSetLayout, 2> layouts { test.gpu_set_layout, test.cull_set_layout };
		std::array<VkDescriptorSet, 2> sets { };
		const VkDescriptorSetAllocateInfo allocate_info {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = test.gpu_pool,
			.descriptorSetCount = static_cast<uint32_t>(layouts.size()),
			.pSetLayouts = layouts.data(),
		};
		NAB_VK(vkAllocateDescriptorSets(device, &allocate_info, sets.data()));
		test.gpu_set = sets[0];
		test.cull_set = sets[1];

		const VkDescriptorBufferInfo ubo_info { test.constants.buffer, 0, VK_WHOLE_SIZE };
		const VkDescriptorImageInfo shadow_info { .imageView = test.shadow_color.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		const VkDescriptorImageInfo sky_info { .imageView = test.sky.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		std::vector<VkDescriptorImageInfo> texture_infos;
		texture_infos.reserve(test.textures.size());
		for (const Target& texture : test.textures) { texture_infos.push_back({ .imageView = texture.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }); }
		const std::array<VkDescriptorBufferInfo, 6> buffer_infos { {
			{ test.gpu_materials.buffer, 0, VK_WHOLE_SIZE },
			{ test.draw_materials.buffer, 0, VK_WHOLE_SIZE },
			{ test.cull_draws.buffer, 0, VK_WHOLE_SIZE },
			{ test.shadow_arguments.buffer, 0, VK_WHOLE_SIZE },
			{ test.opaque_arguments.buffer, 0, VK_WHOLE_SIZE },
			{ test.masked_arguments.buffer, 0, VK_WHOLE_SIZE },
		} };
		const std::array<VkWriteDescriptorSet, 11> writes { {
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.gpu_set, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ubo_info },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.gpu_set, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &shadow_info },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.gpu_set, .dstBinding = 4, .descriptorCount = texture_count, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = texture_infos.data() },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.gpu_set, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffer_infos[0] },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.gpu_set, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffer_infos[1] },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.cull_set, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ubo_info },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.cull_set, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffer_infos[2] },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.cull_set, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffer_infos[3] },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.cull_set, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffer_infos[4] },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.cull_set, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &buffer_infos[5] },
			{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = test.gpu_set, .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &sky_info },
		} };
		vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

		NAB_ASSERT(test.gpu_set != VK_NULL_HANDLE, "GPU-driven draw descriptor set must be non-null");
		NAB_ASSERT(test.cull_set != VK_NULL_HANDLE, "GPU cull descriptor set must be non-null");
	}

	static void init_gpu_driven_pipelines(Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "GPU-driven pipeline setup requires a live context");
		NAB_ASSERT(test.gpu_layout != VK_NULL_HANDLE, "GPU-driven draw layout must exist");
		NAB_ASSERT(test.cull_layout != VK_NULL_HANDLE, "GPU cull layout must exist");

		test.cull_pipeline = create_compute_pipeline(*test.context, test.cull_layout, bistro_cs_cull, sizeof(bistro_cs_cull));
		test.gpu_opaque_pipeline = create_scene_pipeline(test,
			{
				.vertex_shader = NAB_SPIRV(bistro_vs),
				.fragment_shader = NAB_SPIRV(bistro_fs_opaque),
				.layout = test.gpu_layout,
				.color_format = kHdrFormat,
				.attribute_count = 4,
				.sample_count = test.config.samples,
				.color_count = 2,
				.depth_mode = DepthMode::WRITE,
			});
		test.gpu_masked_pipeline = create_scene_pipeline(test,
			{
				.vertex_shader = NAB_SPIRV(bistro_vs),
				.fragment_shader = NAB_SPIRV(bistro_fs_masked),
				.layout = test.gpu_layout,
				.color_format = kHdrFormat,
				.attribute_count = 4,
				.sample_count = test.config.samples,
				.color_count = 2,
				.depth_mode = DepthMode::WRITE,
			});

		NAB_ASSERT(test.cull_pipeline != VK_NULL_HANDLE, "GPU cull pipeline must be non-null");
		NAB_ASSERT(test.gpu_opaque_pipeline != VK_NULL_HANDLE, "GPU opaque pipeline must be non-null");
	}

	static std::unique_ptr<Test> create_raster_scene(Context& context, const Params& params, sponza::RasterScene scene_kind) {
		validate_invariants(context);

		auto test = std::make_unique<Sponza>();
		test->context = &context;
		test->config = sponza::parse(params, scene_kind);
		test->gpu_driven = scene_kind == sponza::RasterScene::bistro && bistro::parse_variant(params) == bistro::Variant::gpu;
		test->cpu_culled = scene_kind == sponza::RasterScene::bistro && !test->gpu_driven;
		if (test->gpu_driven && context.features.multiDrawIndirect == VK_FALSE) { throw Unsupported("device lacks multiDrawIndirect"); }
		if (test->gpu_driven && context.features.drawIndirectFirstInstance == VK_FALSE) { throw Unsupported("device lacks drawIndirectFirstInstance"); }
		test->frames = create_frames(context);

		const sponza::Loaded loaded = sponza::load(scene_kind, test->config);
		test->draws = loaded.scene.draws;
		test->opaque_count = loaded.scene.opaque_draws;
		test->materials = loaded.scene.materials;
		test->frame_constants = loaded.constants;
		test->shadow_list.reserve(test->draws.size());
		test->main_list.reserve(test->draws.size());
		for (uint32_t i = 0; i < test->draws.size(); ++i) {
			test->shadow_list.push_back(i);
			test->main_list.push_back(i);
		}

		test->vertices = upload_buffer(context, loaded.scene.vertices.data(), loaded.scene.vertices.size() * sizeof(scene::Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
		test->indices = upload_buffer(context, loaded.scene.indices.data(), loaded.scene.indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
		test->constants = upload_buffer(context, &loaded.constants, sizeof(loaded.constants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		upload_textures(*test, loaded.scene.textures, loaded.sky);
		init_render_targets(*test);
		init_samplers(*test);
		init_scene_layouts(*test);
		init_post_layouts(*test);
		init_scene_descriptors(*test);
		init_scene_pipelines(*test);
		init_post_passes(*test);
		if (test->gpu_driven) {
			init_gpu_driven_buffers(*test, loaded.scene);
			init_gpu_driven_layouts(*test);
			init_gpu_driven_descriptors(*test);
			init_gpu_driven_pipelines(*test);
		}

		validate_invariants(*test);
		return test;
	}

	/// Begins dynamic rendering into up to two color attachments and an optional depth buffer.
	/// Color attachments with a non-null resolve view are multisampled and averaged on store.
	static void begin_pass(VkCommandBuffer command_buffer, std::span<const ColorAttachment> colors, VkImageView depth_view, Extent2D extent, LoadAction load_action = LoadAction::CLEAR, VkClearColorValue clear_value = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } }) {
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "begin_pass requires a non-null command buffer");
		NAB_ASSERT(!colors.empty(), "begin_pass requires at least one color attachment");
		NAB_ASSERT(colors.size() <= 2, "begin_pass supports at most two color attachments");
		NAB_ASSERT(extent.width > 0, "render pass width must be positive");
		NAB_ASSERT(extent.height > 0, "render pass height must be positive");

		const VkAttachmentLoadOp load_op = load_action == LoadAction::CLEAR ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		std::array<VkRenderingAttachmentInfo, 2> color_attachments { };
		for (size_t i = 0; i < colors.size(); ++i) {
			const bool has_resolve = colors[i].resolve != VK_NULL_HANDLE;
			color_attachments[i] = {
				.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
				.imageView = colors[i].view,
				.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				.resolveMode = has_resolve ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE,
				.resolveImageView = colors[i].resolve,
				.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				.loadOp = load_op,
				.storeOp = has_resolve ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE,
				.clearValue = { .color = clear_value },
			};
		}
		const VkRenderingAttachmentInfo depth_attachment {
			.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
			.imageView = depth_view,
			.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.clearValue = { .depthStencil = { 1.0f, 0 } },
		};
		const VkRenderingInfo rendering_info {
			.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
			.renderArea = { { 0, 0 }, { extent.width, extent.height } },
			.layerCount = 1,
			.colorAttachmentCount = static_cast<uint32_t>(colors.size()),
			.pColorAttachments = color_attachments.data(),
			.pDepthAttachment = depth_view != VK_NULL_HANDLE ? &depth_attachment : nullptr,
		};
		vkCmdBeginRendering(command_buffer, &rendering_info);
		const VkViewport viewport { 0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f };
		const VkRect2D scissor { { 0, 0 }, { extent.width, extent.height } };
		vkCmdSetViewport(command_buffer, 0, 1, &viewport);
		vkCmdSetScissor(command_buffer, 0, 1, &scissor);
	}

	static void draw_indirect_chunked(const Sponza& test, VkCommandBuffer command_buffer, const Buffer& arguments, uint32_t count) {
		NAB_ASSERT(test.context != nullptr, "indirect draw requires a live context");
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "indirect draw requires a non-null command buffer");
		validate_invariants(arguments);

		// Split long indirect argument arrays by maxDrawIndirectCount.
		const uint32_t chunk_limit = std::max<uint32_t>(1, test.context->properties.limits.maxDrawIndirectCount);
		for (uint32_t first = 0; first < count; first += chunk_limit) { vkCmdDrawIndexedIndirect(command_buffer, arguments.buffer, static_cast<VkDeviceSize>(first) * sizeof(bistro::DrawArgs), std::min(chunk_limit, count - first), sizeof(bistro::DrawArgs)); }
	}

	static void emit_memory_barrier(VkCommandBuffer command_buffer, VkPipelineStageFlags2 source_stage, VkAccessFlags2 source_access, VkPipelineStageFlags2 destination_stage, VkAccessFlags2 destination_access) {
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "memory barrier requires a non-null command buffer");

		const VkMemoryBarrier2 barrier {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = source_stage,
			.srcAccessMask = source_access,
			.dstStageMask = destination_stage,
			.dstAccessMask = destination_access,
		};
		const VkDependencyInfo dependency {
			.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			.memoryBarrierCount = 1,
			.pMemoryBarriers = &barrier,
		};
		vkCmdPipelineBarrier2(command_buffer, &dependency);
	}

	static void record_gpu_cull(const Sponza& test, VkCommandBuffer command_buffer) {
		validate_invariants(test);
		NAB_ASSERT(test.gpu_driven, "GPU cull pass only applies to GPU-driven Bistro");
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "GPU cull requires a non-null command buffer");

		// Order culling writes after the previous frame's indirect draws.
		emit_memory_barrier(command_buffer, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE);
		vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, test.cull_pipeline);
		vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, test.cull_layout, 0, 1, &test.cull_set, 0, nullptr);
		const bistro::CullParams cull_params { static_cast<uint32_t>(test.draws.size()), { } };
		vkCmdPushConstants(command_buffer, test.cull_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cull_params), &cull_params);
		vkCmdDispatch(command_buffer, test.cull_groups, 1, 1);
		emit_memory_barrier(command_buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
	}

	static void record_shadow_pass(const Sponza& test, VkCommandBuffer command_buffer) {
		validate_invariants(test);
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "shadow pass requires a non-null command buffer");

		// Order depth reuse after last frame's writes and transition shadow_color in one barrier.
		const VkMemoryBarrier2 depth_reuse {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
			.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
			.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		};
		const VkImageMemoryBarrier2 shadow_to_attachment = make_image_barrier(test.shadow_color.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		const VkDependencyInfo dependency {
			.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			.memoryBarrierCount = 1,
			.pMemoryBarriers = &depth_reuse,
			.imageMemoryBarrierCount = 1,
			.pImageMemoryBarriers = &shadow_to_attachment,
		};
		vkCmdPipelineBarrier2(command_buffer, &dependency);

		const std::array<ColorAttachment, 1> shadow_attachment { { { test.shadow_color.view, VK_NULL_HANDLE } } };
		const VkClearColorValue white_clear { .float32 = { 1.0f, 1.0f, 1.0f, 1.0f } };
		begin_pass(command_buffer, shadow_attachment, test.shadow_depth.view, { test.config.shadow_size, test.config.shadow_size }, LoadAction::CLEAR, white_clear);
		vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.shadow_pipeline);
		vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.scene_layout, 0, 1, &test.frame_set, 0, nullptr);
		const VkDeviceSize zero_offset = 0;
		vkCmdBindVertexBuffers(command_buffer, 0, 1, &test.vertices.buffer, &zero_offset);
		vkCmdBindIndexBuffer(command_buffer, test.indices.buffer, 0, VK_INDEX_TYPE_UINT32);
		if (test.gpu_driven) {
			draw_indirect_chunked(test, command_buffer, test.shadow_arguments, static_cast<uint32_t>(test.draws.size()));
		} else {
			for (const uint32_t draw_index : test.shadow_list) {
				const scene::Draw& draw = test.draws[draw_index];
				vkCmdDrawIndexed(command_buffer, draw.index_count, 1, draw.first_index, draw.vertex_offset, 0);
			}
		}
		vkCmdEndRendering(command_buffer);
	}

	static void record_main_draws(const Sponza& test, VkCommandBuffer command_buffer) {
		validate_invariants(test);
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "main draw recording requires a non-null command buffer");

		if (test.gpu_driven) {
			vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.gpu_layout, 0, 1, &test.gpu_set, 0, nullptr);
			vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.gpu_opaque_pipeline);
			draw_indirect_chunked(test, command_buffer, test.opaque_arguments, test.opaque_count);
			vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.gpu_masked_pipeline);
			draw_indirect_chunked(test, command_buffer, test.masked_arguments, static_cast<uint32_t>(test.draws.size()) - test.opaque_count);
			return;
		}

		vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.opaque_pipeline);
		uint32_t bound_material = UINT32_MAX;
		bool bound_masked = false;
		for (const uint32_t draw_index : test.main_list) {
			const scene::Draw& draw = test.draws[draw_index];
			if (!bound_masked && draw_index >= test.opaque_count) {
				vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.masked_pipeline);
				bound_masked = true;
			}
			if (draw.material != bound_material) {
				if (!kBindlessMaterials) { vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.scene_layout, 1, 1, &test.material_sets[draw.material], 0, nullptr); }
				vkCmdPushConstants(command_buffer, test.scene_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(scene::Material), &test.materials[draw.material]);
				bound_material = draw.material;
			}
			vkCmdDrawIndexed(command_buffer, draw.index_count, 1, draw.first_index, draw.vertex_offset, 0);
		}
	}

	static void record_main_pass(const Sponza& test, VkCommandBuffer command_buffer) {
		validate_invariants(test);
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "main pass requires a non-null command buffer");

		// Batch shadow map -> sampled with hdr, ambient, and MSAA targets -> attachment.
		std::array<VkImageMemoryBarrier2, 5> pre_main { };
		uint32_t barrier_count = 3;
		pre_main[0] = make_image_barrier(test.shadow_color.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		pre_main[1] = make_image_barrier(test.hdr.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		pre_main[2] = make_image_barrier(test.ambient.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
		if (test.config.samples > 1) {
			pre_main[3] = make_image_barrier(test.hdr_msaa.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			pre_main[4] = make_image_barrier(test.ambient_msaa.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
			barrier_count = 5;
		}
		image_barriers(command_buffer, { pre_main.data(), barrier_count });

		const std::array<ColorAttachment, 2> main_attachments = test.config.samples > 1 ? std::array<ColorAttachment, 2> { { { test.hdr_msaa.view, test.hdr.view }, { test.ambient_msaa.view, test.ambient.view } } } : std::array<ColorAttachment, 2> { { { test.hdr.view, VK_NULL_HANDLE }, { test.ambient.view, VK_NULL_HANDLE } } };
		begin_pass(command_buffer, main_attachments, test.depth.view, { test.config.width, test.config.height });
		record_main_draws(test, command_buffer);
		vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.sky_pipeline);
		if (test.gpu_driven) { vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.scene_layout, 0, 1, &test.frame_set, 0, nullptr); }
		vkCmdDraw(command_buffer, 3, 1, 0, 0);
		vkCmdEndRendering(command_buffer);
	}

	[[nodiscard]] static VkImageMemoryBarrier2 make_post_attachment_barrier(const PostPass& pass) {
		NAB_ASSERT(pass.image != VK_NULL_HANDLE, "post pass image handle must be non-null");

		const VkImageLayout old_layout = pass.is_final ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		const VkPipelineStageFlags2 source_stage = pass.is_final ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
		const VkAccessFlags2 source_access = pass.is_final ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT : VK_ACCESS_2_NONE;
		return make_image_barrier(pass.image, old_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, source_stage, source_access, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	}

	static void record_post_passes(const Sponza& test, VkCommandBuffer command_buffer) {
		validate_invariants(test);
		NAB_ASSERT(command_buffer != VK_NULL_HANDLE, "post pass recording requires a non-null command buffer");

		const std::array<VkImageMemoryBarrier2, 3> post_main { {
			make_image_barrier(test.hdr.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
			make_image_barrier(test.ambient.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
			make_post_attachment_barrier(test.post_passes[0]),
		} };
		image_barriers(command_buffer, post_main);

		for (size_t i = 0; i < test.post_passes.size(); ++i) {
			const PostPass& pass = test.post_passes[i];
			const std::array<ColorAttachment, 1> target_attachment { { { pass.view, VK_NULL_HANDLE } } };
			begin_pass(command_buffer, target_attachment, VK_NULL_HANDLE, { pass.width, pass.height }, LoadAction::DONT_CARE);
			vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pass.pipeline);
			vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, test.post_layout, 0, 1, &pass.descriptor_set, 0, nullptr);
			vkCmdPushConstants(command_buffer, test.post_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, static_cast<uint32_t>(sizeof(pass.params)), pass.params.data());
			vkCmdDraw(command_buffer, 3, 1, 0, 0);
			vkCmdEndRendering(command_buffer);
			if (i + 1 < test.post_passes.size()) {
				const std::array<VkImageMemoryBarrier2, 2> step_barriers { {
					make_image_barrier(pass.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
					make_post_attachment_barrier(test.post_passes[i + 1]),
				} };
				image_barriers(command_buffer, step_barriers);
			}
		}
	}

	static void validate_invariants(const Sponza& test) {
		NAB_ASSERT(test.context != nullptr, "scene test must reference a live context");
		vk::validate_invariants(*test.context);
		vk::validate_invariants(test.frames);
		vk::validate_invariants(test.vertices);
		vk::validate_invariants(test.indices);
		vk::validate_invariants(test.constants);
		vk::validate_invariants(test.color);
		vk::validate_invariants(test.shadow_color);
		vk::validate_invariants(test.shadow_depth);
		vk::validate_invariants(test.depth);
		vk::validate_invariants(test.sky);
		vk::validate_invariants(test.hdr);
		vk::validate_invariants(test.ambient);
		vk::validate_invariants(test.ambient_occlusion);
		NAB_ASSERT(!test.draws.empty(), "scene must contain at least one draw");
		NAB_ASSERT(!test.materials.empty(), "scene must contain at least one material");
		NAB_ASSERT(!test.post_passes.empty(), "scene must contain post-processing passes");
		NAB_ASSERT(test.scene_layout != VK_NULL_HANDLE, "scene pipeline layout must be non-null");
		NAB_ASSERT(test.post_layout != VK_NULL_HANDLE, "post pipeline layout must be non-null");
		NAB_ASSERT(test.frame_set != VK_NULL_HANDLE, "scene frame descriptor set must be non-null");
		NAB_ASSERT(test.shadow_pipeline != VK_NULL_HANDLE, "shadow pipeline must be non-null");
		NAB_ASSERT(test.opaque_pipeline != VK_NULL_HANDLE, "opaque pipeline must be non-null");
		NAB_ASSERT(test.masked_pipeline != VK_NULL_HANDLE, "masked pipeline must be non-null");
		NAB_ASSERT(test.sky_pipeline != VK_NULL_HANDLE, "sky pipeline must be non-null");
		if (test.gpu_driven) {
			NAB_ASSERT(test.gpu_set != VK_NULL_HANDLE, "GPU-driven scene requires a bindless draw descriptor set");
			NAB_ASSERT(test.cull_set != VK_NULL_HANDLE, "GPU-driven scene requires a cull descriptor set");
			NAB_ASSERT(test.cull_pipeline != VK_NULL_HANDLE, "GPU-driven scene requires a cull pipeline");
			NAB_ASSERT(test.gpu_opaque_pipeline != VK_NULL_HANDLE, "GPU-driven scene requires an opaque draw pipeline");
			NAB_ASSERT(test.gpu_masked_pipeline != VK_NULL_HANDLE, "GPU-driven scene requires a masked draw pipeline");
		}
	}

} // namespace nab::vk
