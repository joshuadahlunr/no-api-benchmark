#include "context.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <stdexcept>
#include <vector>

namespace nab::vk {

	[[nodiscard]] static vkdev::Requirements build_device_requirements();
	static void release_context(Context& context);

	void fail(VkResult result, const char* operation) {
		NAB_ASSERT(result != VK_SUCCESS, "fail must only be called for non-success VkResult");
		NAB_ASSERT(operation != nullptr, "Vulkan operation name must be non-null");

		throw std::runtime_error(std::format("{} failed with VkResult {}", operation, static_cast<int>(result)));
	}

	Context create_context(const BackendOptions& options) {
		Context context;
		bool committed = false;
		NAB_DEFER(if (!committed) { release_context(context); });

		const vkdev::Requirements requirements = build_device_requirements();
		static_cast<vkdev::Device&>(context) = vkdev::create_device(options, requirements);

		const VmaVulkanFunctions functions {
			.vkGetInstanceProcAddr = vkGetInstanceProcAddr,
			.vkGetDeviceProcAddr = vkGetDeviceProcAddr,
		};
		const VmaAllocatorCreateInfo vma_info {
#if NAB_VK14
			.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
#endif
			.physicalDevice = context.physical_device,
			.device = context.device,
			.pVulkanFunctions = &functions,
			.instance = context.instance,
#if NAB_VK14
			.vulkanApiVersion = VK_API_VERSION_1_4,
#else
			.vulkanApiVersion = VK_API_VERSION_1_3,
#endif
		};
		NAB_VK(vmaCreateAllocator(&vma_info, &context.allocator));

		const VkCommandPoolCreateInfo pool_info {
			.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
			.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
			.queueFamilyIndex = context.queue_family,
		};
		NAB_VK(vkCreateCommandPool(context.device, &pool_info, nullptr, &context.one_shot_pool));

		const VkPipelineCacheCreateInfo cache_info { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
		NAB_VK(vkCreatePipelineCache(context.device, &cache_info, nullptr, &context.pipeline_cache));
		committed = true;

		validate_invariants(context);
		return context;
	}

	void destroy_context(Context& context) {
		NAB_ASSERT(context.pipeline_cache == VK_NULL_HANDLE || context.device != VK_NULL_HANDLE, "pipeline cache requires a live Vulkan device");
		NAB_ASSERT(context.one_shot_pool == VK_NULL_HANDLE || context.device != VK_NULL_HANDLE, "one-shot command pool requires a live Vulkan device");
		NAB_ASSERT(context.allocator == nullptr || context.device != VK_NULL_HANDLE, "VMA allocator requires a live Vulkan device");

		if (context.device != VK_NULL_HANDLE) { validate_invariants(context); }
		release_context(context);

		NAB_ASSERT(context.device == VK_NULL_HANDLE, "destroyed Vulkan device must be null");
		NAB_ASSERT(context.allocator == nullptr, "destroyed VMA allocator must be null");
		NAB_ASSERT(context.pipeline_cache == VK_NULL_HANDLE, "destroyed pipeline cache must be null");
	}

	void validate_invariants(const Context& context) {
		vkdev::validate_invariants(context);
		NAB_ASSERT(context.instance != VK_NULL_HANDLE, "Vulkan instance must be initialized");
		NAB_ASSERT(context.physical_device != VK_NULL_HANDLE, "Vulkan physical device must be initialized");
		NAB_ASSERT(context.device != VK_NULL_HANDLE, "Vulkan logical device must be initialized");
		NAB_ASSERT(context.queue != VK_NULL_HANDLE, "Vulkan graphics queue must be initialized");
		NAB_ASSERT(context.allocator != nullptr, "VMA allocator must be initialized");
		NAB_ASSERT(context.one_shot_pool != VK_NULL_HANDLE, "one-shot command pool must be initialized");
		NAB_ASSERT(context.pipeline_cache != VK_NULL_HANDLE, "pipeline cache must be initialized");
		NAB_ASSERT(context.timestamp_period_ns > 0.0, "timestamp period must be positive");
		NAB_ASSERT(std::isfinite(context.timestamp_period_ns), "timestamp period must be finite");
		NAB_ASSERT(context.timestamp_mask != 0, "timestamp mask must be non-zero");
	}

	void validate_invariants(const Buffer& buffer) {
		NAB_ASSERT(buffer.buffer != VK_NULL_HANDLE, "buffer handle must be non-null");
		NAB_ASSERT(buffer.allocation != nullptr, "buffer VMA allocation must be non-null");
		NAB_ASSERT(buffer.size_bytes > 0, "buffer size must be positive");
	}

	void validate_invariants(const Image& image) {
		NAB_ASSERT(image.image != VK_NULL_HANDLE, "image handle must be non-null");
		NAB_ASSERT(image.allocation != nullptr, "image VMA allocation must be non-null");
		NAB_ASSERT(image.view != VK_NULL_HANDLE, "image view must be non-null");
		NAB_ASSERT(image.format != VK_FORMAT_UNDEFINED, "image format must be defined");
		NAB_ASSERT(image.width > 0, "image width must be positive");
		NAB_ASSERT(image.height > 0, "image height must be positive");
	}

	Buffer upload_buffer(Context& context, const void* data, VkDeviceSize size_bytes, VkBufferUsageFlags usage) {
		validate_invariants(context);
		NAB_ASSERT(data != nullptr, "upload data pointer must be non-null");
		NAB_ASSERT(size_bytes > 0, "upload buffer size must be positive");
		NAB_ASSERT(usage != 0, "upload buffer usage must be non-zero");

		Buffer staging = staging_buffer(context, size_bytes);
		NAB_DEFER(destroy_buffer(context, staging));
		std::memcpy(staging.mapped, data, static_cast<size_t>(size_bytes));
		NAB_VK(vmaFlushAllocation(context.allocator, staging.allocation, 0, VK_WHOLE_SIZE));

		Buffer result = device_buffer(context, size_bytes, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
		bool committed = false;
		NAB_DEFER(if (!committed) { destroy_buffer(context, result); });

		submit_and_wait(context, [&](VkCommandBuffer command_buffer) {
			const VkBufferCopy region { .size = size_bytes };
			vkCmdCopyBuffer(command_buffer, staging.buffer, result.buffer, 1, &region);
			const VkMemoryBarrier2 barrier {
				.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
				.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
				.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
				.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
			};
			const VkDependencyInfo dependency {
				.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
				.memoryBarrierCount = 1,
				.pMemoryBarriers = &barrier,
			};
			vkCmdPipelineBarrier2(command_buffer, &dependency);
		});
		committed = true;

		validate_invariants(result);
		return result;
	}

	Buffer readback_buffer(Context& context, VkDeviceSize size_bytes) {
		validate_invariants(context);
		NAB_ASSERT(size_bytes > 0, "readback buffer size must be positive");

		Buffer result;
		const VkBufferCreateInfo buffer_info {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = size_bytes,
			.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		};
		const VmaAllocationCreateInfo allocation_info {
			.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
			.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
		};
		VmaAllocationInfo mapped_info { };
		NAB_VK(vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info, &result.buffer, &result.allocation, &mapped_info));
		result.mapped = mapped_info.pMappedData;
		result.size_bytes = size_bytes;

		validate_invariants(result);
		NAB_ASSERT(result.mapped != nullptr, "readback buffer must be persistently mapped");
		return result;
	}

	Buffer device_buffer(Context& context, VkDeviceSize size_bytes, VkBufferUsageFlags usage) {
		validate_invariants(context);
		NAB_ASSERT(size_bytes > 0, "device buffer size must be positive");
		NAB_ASSERT(usage != 0, "device buffer usage must be non-zero");

		Buffer result;
		const VkBufferCreateInfo buffer_info {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = size_bytes,
			.usage = usage,
		};
		const VmaAllocationCreateInfo allocation_info { .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE };
		NAB_VK(vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info, &result.buffer, &result.allocation, nullptr));
		result.size_bytes = size_bytes;

		validate_invariants(result);
		return result;
	}

	Buffer staging_buffer(Context& context, VkDeviceSize size_bytes) {
		validate_invariants(context);
		NAB_ASSERT(size_bytes > 0, "staging buffer size must be positive");

		Buffer result;
		const VkBufferCreateInfo buffer_info {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = size_bytes,
			.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		};
		const VmaAllocationCreateInfo allocation_info {
			.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
			.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
		};
		VmaAllocationInfo mapped_info { };
		NAB_VK(vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info, &result.buffer, &result.allocation, &mapped_info));
		result.mapped = mapped_info.pMappedData;
		result.size_bytes = size_bytes;

		validate_invariants(result);
		NAB_ASSERT(result.mapped != nullptr, "staging buffer must be persistently mapped");
		return result;
	}

	std::vector<uint8_t> read_buffer(Context& context, const Buffer& buffer, VkDeviceSize size_bytes) {
		validate_invariants(context);
		validate_invariants(buffer);
		NAB_ASSERT(size_bytes > 0, "read size must be positive");
		NAB_ASSERT(size_bytes <= buffer.size_bytes, "read size cannot exceed buffer size");

		Buffer staging = readback_buffer(context, size_bytes);
		NAB_DEFER(destroy_buffer(context, staging));
		submit_and_wait(context, [&](VkCommandBuffer command_buffer) {
			const VkMemoryBarrier2 before_copy {
				.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
				.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
				.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
				.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
			};
			const VkDependencyInfo before_dependency {
				.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
				.memoryBarrierCount = 1,
				.pMemoryBarriers = &before_copy,
			};
			vkCmdPipelineBarrier2(command_buffer, &before_dependency);

			const VkBufferCopy region { .size = size_bytes };
			vkCmdCopyBuffer(command_buffer, buffer.buffer, staging.buffer, 1, &region);

			const VkMemoryBarrier2 to_host {
				.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
				.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
				.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
				.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
			};
			const VkDependencyInfo host_dependency {
				.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
				.memoryBarrierCount = 1,
				.pMemoryBarriers = &to_host,
			};
			vkCmdPipelineBarrier2(command_buffer, &host_dependency);
		});
		NAB_VK(vmaInvalidateAllocation(context.allocator, staging.allocation, 0, VK_WHOLE_SIZE));
		std::vector<uint8_t> bytes(static_cast<size_t>(size_bytes));
		std::memcpy(bytes.data(), staging.mapped, static_cast<size_t>(size_bytes));

		NAB_ASSERT(bytes.size() == static_cast<size_t>(size_bytes), "readback byte count must match requested size");
		return bytes;
	}

	void destroy_buffer(Context& context, Buffer& buffer) {
		NAB_ASSERT(buffer.buffer == VK_NULL_HANDLE || context.allocator != nullptr, "destroying a live buffer requires a live allocator");

		if (buffer.buffer != VK_NULL_HANDLE) { vmaDestroyBuffer(context.allocator, buffer.buffer, buffer.allocation); }
		buffer = { };

		NAB_ASSERT(buffer.buffer == VK_NULL_HANDLE, "destroyed buffer handle must be null");
		NAB_ASSERT(buffer.allocation == nullptr, "destroyed buffer allocation must be null");
	}

	VkDeviceAddress buffer_address(const Context& context, const Buffer& buffer) {
		validate_invariants(context);
		validate_invariants(buffer);

		const VkBufferDeviceAddressInfo address_info {
			.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
			.buffer = buffer.buffer,
		};
		const VkDeviceAddress device_address = vkGetBufferDeviceAddress(context.device, &address_info);

		NAB_ASSERT(device_address != 0, "buffer device address must be non-zero");
		return device_address;
	}

	Image create_render_target(Context& context, uint32_t width, uint32_t height, VkFormat format) {
		validate_invariants(context);
		NAB_ASSERT(width > 0, "render target width must be positive");
		NAB_ASSERT(height > 0, "render target height must be positive");
		NAB_ASSERT(format != VK_FORMAT_UNDEFINED, "render target format must be defined");

		const Image target = create_image(context, width, height, format, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

		validate_invariants(target);
		return target;
	}

	Image create_image(Context& context, uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage, uint32_t mip_levels, uint32_t sample_count) {
		validate_invariants(context);
		NAB_ASSERT(width > 0, "image width must be positive");
		NAB_ASSERT(height > 0, "image height must be positive");
		NAB_ASSERT(format != VK_FORMAT_UNDEFINED, "image format must be defined");
		NAB_ASSERT(usage != 0, "image usage must be non-zero");
		NAB_ASSERT(mip_levels > 0, "image mip count must be positive");
		NAB_ASSERT(sample_count > 0, "image sample count must be positive");

		Image result;
		bool committed = false;
		NAB_DEFER(if (!committed) { destroy_image(context, result); });

		result.format = format;
		result.width = width;
		result.height = height;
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
		NAB_VK(vmaCreateImage(context.allocator, &image_info, &allocation_info, &result.image, &result.allocation, nullptr));

		const VkImageAspectFlags aspect = format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
		const VkImageViewCreateInfo view_info {
			.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.image = result.image,
			.viewType = VK_IMAGE_VIEW_TYPE_2D,
			.format = format,
			.subresourceRange = { aspect, 0, mip_levels, 0, 1 },
		};
		NAB_VK(vkCreateImageView(context.device, &view_info, nullptr, &result.view));
		committed = true;

		validate_invariants(result);
		return result;
	}

	void destroy_image(Context& context, Image& image) {
		NAB_ASSERT(image.view == VK_NULL_HANDLE || context.device != VK_NULL_HANDLE, "destroying a live image view requires a live Vulkan device");
		NAB_ASSERT(image.image == VK_NULL_HANDLE || context.allocator != nullptr, "destroying a live image requires a live allocator");

		if (image.view != VK_NULL_HANDLE) { vkDestroyImageView(context.device, image.view, nullptr); }
		if (image.image != VK_NULL_HANDLE) { vmaDestroyImage(context.allocator, image.image, image.allocation); }
		image = { };

		NAB_ASSERT(image.image == VK_NULL_HANDLE, "destroyed image handle must be null");
		NAB_ASSERT(image.view == VK_NULL_HANDLE, "destroyed image view must be null");
	}

	nab::Image read_image(Context& context, const Image& image, VkImageLayout layout) {
		validate_invariants(context);
		validate_invariants(image);

		if (image.format != VK_FORMAT_R8G8B8A8_UNORM) { throw std::runtime_error("read_image only handles R8G8B8A8_UNORM"); }
		const VkDeviceSize size_bytes = static_cast<VkDeviceSize>(image.width) * image.height * 4;
		Buffer staging = readback_buffer(context, size_bytes);
		NAB_DEFER(destroy_buffer(context, staging));

		submit_and_wait(context, [&](VkCommandBuffer command_buffer) {
			const VkImageMemoryBarrier2 to_source {
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
				.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
				.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
				.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
				.oldLayout = layout,
				.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				.image = image.image,
				.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
			};
			const VkDependencyInfo source_dependency {
				.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
				.imageMemoryBarrierCount = 1,
				.pImageMemoryBarriers = &to_source,
			};
			vkCmdPipelineBarrier2(command_buffer, &source_dependency);

			const VkBufferImageCopy region {
				.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
				.imageExtent = { image.width, image.height, 1 },
			};
			vkCmdCopyImageToBuffer(command_buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer, 1, &region);

			const VkMemoryBarrier2 to_host {
				.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
				.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
				.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
				.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
			};
			const VkDependencyInfo host_dependency {
				.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
				.memoryBarrierCount = 1,
				.pMemoryBarriers = &to_host,
			};
			vkCmdPipelineBarrier2(command_buffer, &host_dependency);
		});

		NAB_VK(vmaInvalidateAllocation(context.allocator, staging.allocation, 0, VK_WHOLE_SIZE));
		nab::Image result;
		result.width = image.width;
		result.height = image.height;
		result.rgba.resize(static_cast<size_t>(size_bytes));
		std::memcpy(result.rgba.data(), staging.mapped, static_cast<size_t>(size_bytes));

		NAB_ASSERT(result.rgba.size() == static_cast<size_t>(size_bytes), "readback image size must match pixel count");
		return result;
	}

	void upload_image(Context& context, const Image& image, const void* rgba, VkImageLayout final_layout) {
		validate_invariants(context);
		validate_invariants(image);
		NAB_ASSERT(rgba != nullptr, "image upload texels must be non-null");
		NAB_ASSERT(image.format == VK_FORMAT_R8G8B8A8_UNORM, "upload_image expects RGBA8 format");

		const VkDeviceSize size_bytes = static_cast<VkDeviceSize>(image.width) * image.height * 4;
		Buffer staging = staging_buffer(context, size_bytes);
		NAB_DEFER(destroy_buffer(context, staging));
		std::memcpy(staging.mapped, rgba, static_cast<size_t>(size_bytes));
		NAB_VK(vmaFlushAllocation(context.allocator, staging.allocation, 0, VK_WHOLE_SIZE));

		submit_and_wait(context, [&](VkCommandBuffer command_buffer) {
			const VkImageMemoryBarrier2 to_destination {
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_NONE,
				.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
				.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
				.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				.image = image.image,
				.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
			};
			const VkDependencyInfo destination_dependency {
				.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
				.imageMemoryBarrierCount = 1,
				.pImageMemoryBarriers = &to_destination,
			};
			vkCmdPipelineBarrier2(command_buffer, &destination_dependency);

			const VkBufferImageCopy region {
				.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
				.imageExtent = { image.width, image.height, 1 },
			};
			vkCmdCopyBufferToImage(command_buffer, staging.buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

			const VkImageMemoryBarrier2 to_final {
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
				.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
				.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
				.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				.newLayout = final_layout,
				.image = image.image,
				.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
			};
			const VkDependencyInfo final_dependency {
				.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
				.imageMemoryBarrierCount = 1,
				.pImageMemoryBarriers = &to_final,
			};
			vkCmdPipelineBarrier2(command_buffer, &final_dependency);
		});
	}

	VkSampler create_nearest_sampler(Context& context) {
		validate_invariants(context);

		const VkSamplerCreateInfo sampler_info {
			.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
			.magFilter = VK_FILTER_NEAREST,
			.minFilter = VK_FILTER_NEAREST,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
			.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.maxLod = 0.0f,
		};
		VkSampler sampler = VK_NULL_HANDLE;
		NAB_VK(vkCreateSampler(context.device, &sampler_info, nullptr, &sampler));

		NAB_ASSERT(sampler != VK_NULL_HANDLE, "created nearest sampler must be non-null");
		return sampler;
	}

	VkDescriptorSet allocate_descriptor_set(const Context& context, VkDescriptorPool pool, VkDescriptorSetLayout layout) {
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

	VkShaderModule create_shader(const Context& context, const unsigned char* spirv, size_t size_bytes) {
		validate_invariants(context);
		NAB_ASSERT(spirv != nullptr, "SPIR-V pointer must be non-null");
		NAB_ASSERT(size_bytes > 0, "SPIR-V bytecode size must be positive");
		NAB_ASSERT(size_bytes % sizeof(uint32_t) == 0, "SPIR-V size must be a multiple of 4 bytes");

		const VkShaderModuleCreateInfo module_info {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = size_bytes,
			.pCode = reinterpret_cast<const uint32_t*>(spirv),
		};
		VkShaderModule shader_module = VK_NULL_HANDLE;
		NAB_VK(vkCreateShaderModule(context.device, &module_info, nullptr, &shader_module));

		NAB_ASSERT(shader_module != VK_NULL_HANDLE, "created shader module must be non-null");
		return shader_module;
	}

	VkPipeline create_compute_pipeline(const Context& context, VkPipelineLayout layout, const unsigned char* spirv, size_t size_bytes, const uint32_t* specialization) {
		validate_invariants(context);
		NAB_ASSERT(layout != VK_NULL_HANDLE, "compute pipeline layout must be non-null");
		NAB_ASSERT(spirv != nullptr, "compute shader SPIR-V must be non-null");
		NAB_ASSERT(size_bytes > 0, "compute shader SPIR-V size must be positive");
		NAB_ASSERT(size_bytes % sizeof(uint32_t) == 0, "compute shader SPIR-V size must be 4-byte aligned");

		const VkSpecializationMapEntry entry { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) };
		const VkSpecializationInfo specialization_info {
			.mapEntryCount = 1,
			.pMapEntries = &entry,
			.dataSize = sizeof(uint32_t),
			.pData = specialization,
		};
#if NAB_VK14
		const VkShaderModuleCreateInfo module_info {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = size_bytes,
			.pCode = reinterpret_cast<const uint32_t*>(spirv),
		};
		const VkComputePipelineCreateInfo pipeline_info{
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.pNext = &module_info,
			.stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.pName = "main",
			.pSpecializationInfo = specialization != nullptr ? &specialization_info : nullptr,
		},
		.layout = layout,
	};
		VkPipeline pipeline = VK_NULL_HANDLE;
		NAB_VK(vkCreateComputePipelines(context.device, context.pipeline_cache, 1, &pipeline_info, nullptr, &pipeline));
#else
		const VkShaderModule shader_module = create_shader(context, spirv, size_bytes);
		NAB_DEFER(vkDestroyShaderModule(context.device, shader_module, nullptr));
		const VkComputePipelineCreateInfo pipeline_info{
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.module = shader_module,
			.pName = "main",
			.pSpecializationInfo = specialization != nullptr ? &specialization_info : nullptr,
		},
		.layout = layout,
	};
		VkPipeline pipeline = VK_NULL_HANDLE;
		NAB_VK(vkCreateComputePipelines(context.device, context.pipeline_cache, 1, &pipeline_info, nullptr, &pipeline));
#endif

		NAB_ASSERT(pipeline != VK_NULL_HANDLE, "created compute pipeline must be non-null");
		return pipeline;
	}

	void submit_and_wait(Context& context, const std::function<void(VkCommandBuffer)>& record) {
		validate_invariants(context);
		NAB_ASSERT(static_cast<bool>(record), "one-shot submit callback must be non-empty");

		const VkCommandBufferAllocateInfo allocate_info {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = context.one_shot_pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1,
		};
		VkCommandBuffer command_buffer = VK_NULL_HANDLE;
		NAB_VK(vkAllocateCommandBuffers(context.device, &allocate_info, &command_buffer));
		NAB_DEFER(vkFreeCommandBuffers(context.device, context.one_shot_pool, 1, &command_buffer));

		const VkCommandBufferBeginInfo begin_info {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		};
		NAB_VK(vkBeginCommandBuffer(command_buffer, &begin_info));
		record(command_buffer);
		NAB_VK(vkEndCommandBuffer(command_buffer));

		const VkFenceCreateInfo fence_info { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
		VkFence fence = VK_NULL_HANDLE;
		NAB_VK(vkCreateFence(context.device, &fence_info, nullptr, &fence));
		NAB_DEFER(vkDestroyFence(context.device, fence, nullptr));

		const VkCommandBufferSubmitInfo command_submit {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
			.commandBuffer = command_buffer,
		};
		const VkSubmitInfo2 submit_info {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
			.commandBufferInfoCount = 1,
			.pCommandBufferInfos = &command_submit,
		};
		NAB_VK(vkQueueSubmit2(context.queue, 1, &submit_info, fence));
		NAB_VK(vkWaitForFences(context.device, 1, &fence, VK_TRUE, UINT64_MAX));
	}

	// --- helpers ---

	static vkdev::Requirements build_device_requirements() {
		vkdev::Requirements requirements;
#if NAB_VK14
		requirements.api_minor = 4;
#else
		requirements.api_minor = 3;
#endif
		requirements.features13.synchronization2 = VK_TRUE;
		requirements.features13.dynamicRendering = VK_TRUE;
		// Enable descriptor indexing for Bistro GPU-driven bindless textures.
		requirements.features12.runtimeDescriptorArray = VK_TRUE;
		requirements.features12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
		requirements.optional_features.multiDrawIndirect = VK_TRUE;
		requirements.optional_features.drawIndirectFirstInstance = VK_TRUE;
		// Request BC, ETC2, and ASTC so device selection matches no-api/Vulkan.
		requirements.optional_features.textureCompressionBC = VK_TRUE;
		requirements.optional_features.textureCompressionETC2 = VK_TRUE;
		requirements.optional_features.textureCompressionASTC_LDR = VK_TRUE;
		requirements.optional_features.samplerAnisotropy = VK_TRUE;
#if NAB_VK14
		// Vulkan 1.4 uses buffer device addresses and maintenance5 inline shader modules.
		requirements.features12.bufferDeviceAddress = VK_TRUE;
		requirements.features14.maintenance5 = VK_TRUE;
#endif

		NAB_ASSERT(requirements.api_minor == 3 || requirements.api_minor == 4, "Vulkan baseline targets minor version 3 or 4");
		NAB_ASSERT(requirements.features13.dynamicRendering == VK_TRUE, "dynamic rendering must be required");
		return requirements;
	}

	static void release_context(Context& context) {
		NAB_ASSERT(context.allocator == nullptr || context.device != VK_NULL_HANDLE, "VMA allocator requires a live Vulkan device");

		if (context.device != VK_NULL_HANDLE) { (void)vkDeviceWaitIdle(context.device); }
		if (context.pipeline_cache != VK_NULL_HANDLE) { vkDestroyPipelineCache(context.device, context.pipeline_cache, nullptr); }
		if (context.one_shot_pool != VK_NULL_HANDLE) { vkDestroyCommandPool(context.device, context.one_shot_pool, nullptr); }
		if (context.allocator != nullptr) { vmaDestroyAllocator(context.allocator); }
		vkdev::destroy_device(context);
		context = { };

		NAB_ASSERT(context.device == VK_NULL_HANDLE, "released Vulkan device must be null");
		NAB_ASSERT(context.allocator == nullptr, "released VMA allocator must be null");
	}

} // namespace nab::vk
