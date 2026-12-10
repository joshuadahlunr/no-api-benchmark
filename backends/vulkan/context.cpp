#include "context.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>
#include <vector>

namespace nab::vk {

void fail(VkResult result, const char* what) {
	throw std::runtime_error(std::format("{} failed with VkResult {}", what, (int)result));
}

Context::Context(const BackendOptions& options) {
	vkdev::Requirements req;
#if NAB_VK14
	req.api_minor = 4;
#else
	req.api_minor = 3;
#endif
	req.features13.synchronization2 = VK_TRUE;
	req.features13.dynamicRendering = VK_TRUE;
	// Descriptor indexing, for bistro's gpu variant's bindless textures; core in 1.2 and on every 1.3 desktop driver
	req.features12.runtimeDescriptorArray = VK_TRUE;
	req.features12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
	req.optional_features.multiDrawIndirect = VK_TRUE;
	req.optional_features.drawIndirectFirstInstance = VK_TRUE;
	// BC for bistro's textures; ETC2 and ASTC too, so the device matches no-api/Vulkan's
	req.optional_features.textureCompressionBC = VK_TRUE;
	req.optional_features.textureCompressionETC2 = VK_TRUE;
	req.optional_features.textureCompressionASTC_LDR = VK_TRUE;
	req.optional_features.samplerAnisotropy = VK_TRUE;
#if NAB_VK14
	// nab-vulkan-1.4 reaches per-draw and compute data through buffer device addresses (core in 1.2)
	// and uses inline shader modules in pipeline creation (maintenance5, core in 1.4)
	req.features12.bufferDeviceAddress = VK_TRUE;
	req.features14.maintenance5 = VK_TRUE;
#endif
	device_ = vkdev::create_device(options, req);

	instance = device_.instance;
	physical_device = device_.physical_device;
	device = device_.device;
	queue = device_.queue;
	queue_family = device_.queue_family;
	properties = device_.properties;
	features = device_.features;
	timestamp_period_ns = device_.timestamp_period_ns;
	timestamp_mask = device_.timestamp_mask;
	info = device_.info;

	VmaVulkanFunctions functions{
		.vkGetInstanceProcAddr = vkGetInstanceProcAddr,
		.vkGetDeviceProcAddr = vkGetDeviceProcAddr,
	};
	VmaAllocatorCreateInfo vma_info{
#if NAB_VK14
		.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
#endif
		.physicalDevice = physical_device,
		.device = device,
		.pVulkanFunctions = &functions,
		.instance = instance,
#if NAB_VK14
		.vulkanApiVersion = VK_API_VERSION_1_4,
#else
		.vulkanApiVersion = VK_API_VERSION_1_3,
#endif
	};
	NAB_VK(vmaCreateAllocator(&vma_info, &allocator));

	VkCommandPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = queue_family,
	};
	NAB_VK(vkCreateCommandPool(device, &pool_info, nullptr, &one_shot_pool_));
	VkPipelineCacheCreateInfo cache_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
	NAB_VK(vkCreatePipelineCache(device, &cache_info, nullptr, &pipeline_cache));
}

Context::~Context() {
	if(device) vkDeviceWaitIdle(device);
	if(pipeline_cache) vkDestroyPipelineCache(device, pipeline_cache, nullptr);
	if(one_shot_pool_) vkDestroyCommandPool(device, one_shot_pool_, nullptr);
	if(allocator) vmaDestroyAllocator(allocator);
	vkdev::destroy_device(device_);
}

Buffer Context::upload_buffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage) {
	Buffer staging;
	{
		VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
		VmaAllocationCreateInfo alloc{
			.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
			.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
		};
		VmaAllocationInfo out{};
		NAB_VK(vmaCreateBuffer(allocator, &info, &alloc, &staging.buffer, &staging.allocation, &out));
		staging.size = size;
		std::memcpy(out.pMappedData, data, size);
		NAB_VK(vmaFlushAllocation(allocator, staging.allocation, 0, VK_WHOLE_SIZE));
	}

	Buffer result;
	VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
	VmaAllocationCreateInfo alloc{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	NAB_VK(vmaCreateBuffer(allocator, &info, &alloc, &result.buffer, &result.allocation, nullptr));
	result.size = size;

	submit_and_wait([&](VkCommandBuffer cmd) {
		VkBufferCopy region{.size = size};
		vkCmdCopyBuffer(cmd, staging.buffer, result.buffer, 1, &region);
		VkMemoryBarrier2 barrier{
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
			.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
			.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
		};
		VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
		vkCmdPipelineBarrier2(cmd, &dep);
	});
	destroy(staging);
	return result;
}

Buffer Context::readback_buffer(VkDeviceSize size) {
	Buffer result;
	VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
	VmaAllocationCreateInfo alloc{
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
	};
	VmaAllocationInfo out{};
	NAB_VK(vmaCreateBuffer(allocator, &info, &alloc, &result.buffer, &result.allocation, &out));
	result.mapped = out.pMappedData;
	result.size = size;
	return result;
}

Buffer Context::device_buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
	Buffer result;
	VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage};
	VmaAllocationCreateInfo alloc{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	NAB_VK(vmaCreateBuffer(allocator, &info, &alloc, &result.buffer, &result.allocation, nullptr));
	result.size = size;
	return result;
}

Buffer Context::staging_buffer(VkDeviceSize size) {
	Buffer result;
	VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
	VmaAllocationCreateInfo alloc{
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
	};
	VmaAllocationInfo out{};
	NAB_VK(vmaCreateBuffer(allocator, &info, &alloc, &result.buffer, &result.allocation, &out));
	result.mapped = out.pMappedData;
	result.size = size;
	return result;
}

std::vector<uint8_t> Context::read_buffer(const Buffer& buffer, VkDeviceSize size) {
	Buffer staging = readback_buffer(size);
	submit_and_wait([&](VkCommandBuffer cmd) {
		VkMemoryBarrier2 before{
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
			.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
			.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
		};
		VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &before};
		vkCmdPipelineBarrier2(cmd, &dep);
		VkBufferCopy region{.size = size};
		vkCmdCopyBuffer(cmd, buffer.buffer, staging.buffer, 1, &region);
		VkMemoryBarrier2 to_host{
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
			.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
			.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
		};
		VkDependencyInfo dep2{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &to_host};
		vkCmdPipelineBarrier2(cmd, &dep2);
	});
	NAB_VK(vmaInvalidateAllocation(allocator, staging.allocation, 0, VK_WHOLE_SIZE));
	std::vector<uint8_t> out(size);
	std::memcpy(out.data(), staging.mapped, size);
	destroy(staging);
	return out;
}

void Context::destroy(Buffer& buffer) {
	if(buffer.buffer) vmaDestroyBuffer(allocator, buffer.buffer, buffer.allocation);
	buffer = {};
}

Image Context::create_render_target(uint32_t width, uint32_t height, VkFormat format) {
	return create_image(width, height, format, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
}

Image Context::create_image(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage) {
	Image result;
	result.format = format;
	result.width = width;
	result.height = height;
	VkImageCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = {width, height, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = usage,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	VmaAllocationCreateInfo alloc{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	NAB_VK(vmaCreateImage(allocator, &info, &alloc, &result.image, &result.allocation, nullptr));

	VkImageViewCreateInfo view{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = result.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	NAB_VK(vkCreateImageView(device, &view, nullptr, &result.view));
	return result;
}

void Context::destroy(Image& image) {
	if(image.view) vkDestroyImageView(device, image.view, nullptr);
	if(image.image) vmaDestroyImage(allocator, image.image, image.allocation);
	image = {};
}

nab::Image Context::read_image(const Image& image) {
	return read_image(image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
}

nab::Image Context::read_image(const Image& image, VkImageLayout layout) {
	if(image.format != VK_FORMAT_R8G8B8A8_UNORM)
		throw std::runtime_error("read_image only handles R8G8B8A8_UNORM");
	const VkDeviceSize size = (VkDeviceSize)image.width * image.height * 4;
	Buffer staging = readback_buffer(size);

	submit_and_wait([&](VkCommandBuffer cmd) {
		VkImageMemoryBarrier2 to_src{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
			.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
			.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
			.oldLayout = layout,
			.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			.image = image.image,
			.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
		};
		VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &to_src};
		vkCmdPipelineBarrier2(cmd, &dep);

		VkBufferImageCopy region{
			.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
			.imageExtent = {image.width, image.height, 1},
		};
		vkCmdCopyImageToBuffer(cmd, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer, 1, &region);

		VkMemoryBarrier2 to_host{
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
			.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
			.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
		};
		VkDependencyInfo dep2{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &to_host};
		vkCmdPipelineBarrier2(cmd, &dep2);
	});

	NAB_VK(vmaInvalidateAllocation(allocator, staging.allocation, 0, VK_WHOLE_SIZE));
	nab::Image out;
	out.width = image.width;
	out.height = image.height;
	out.rgba.resize(size);
	std::memcpy(out.rgba.data(), staging.mapped, size);
	destroy(staging);
	return out;
}

void Context::upload_image(const Image& image, const void* rgba, VkImageLayout final_layout) {
	const VkDeviceSize size = (VkDeviceSize)image.width * image.height * 4;
	Buffer staging = staging_buffer(size);
	std::memcpy(staging.mapped, rgba, size);
	NAB_VK(vmaFlushAllocation(allocator, staging.allocation, 0, VK_WHOLE_SIZE));
	submit_and_wait([&](VkCommandBuffer cmd) {
		VkImageMemoryBarrier2 to_dst{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_NONE,
			.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
			.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.image = image.image,
			.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
		};
		VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &to_dst};
		vkCmdPipelineBarrier2(cmd, &dep);
		VkBufferImageCopy region{.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {image.width, image.height, 1}};
		vkCmdCopyBufferToImage(cmd, staging.buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
		VkImageMemoryBarrier2 to_final{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
			.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
			.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.newLayout = final_layout,
			.image = image.image,
			.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
		};
		VkDependencyInfo dep2{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &to_final};
		vkCmdPipelineBarrier2(cmd, &dep2);
	});
	destroy(staging);
}

VkSampler Context::create_nearest_sampler() {
	VkSamplerCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.maxLod = 0.0f,
	};
	VkSampler sampler;
	NAB_VK(vkCreateSampler(device, &info, nullptr, &sampler));
	return sampler;
}

VkShaderModule Context::create_shader(const unsigned char* spirv, size_t size) {
	VkShaderModuleCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = reinterpret_cast<const uint32_t*>(spirv),
	};
	VkShaderModule module;
	NAB_VK(vkCreateShaderModule(device, &info, nullptr, &module));
	return module;
}

VkPipeline Context::create_compute_pipeline(VkPipelineLayout layout, const unsigned char* spirv, size_t size,
	const uint32_t* specialization) {
	VkSpecializationMapEntry entry{.constantID = 0, .offset = 0, .size = sizeof(uint32_t)};
	VkSpecializationInfo spec{.mapEntryCount = 1, .pMapEntries = &entry, .dataSize = sizeof(uint32_t), .pData = specialization};
#if NAB_VK14
	VkShaderModuleCreateInfo mod_info{
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = reinterpret_cast<const uint32_t*>(spirv),
	};
	VkComputePipelineCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.pNext = &mod_info,
			.stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.pName = "main",
			.pSpecializationInfo = specialization ? &spec : nullptr,
		},
		.layout = layout,
	};
	VkPipeline pipeline = VK_NULL_HANDLE;
	NAB_VK(vkCreateComputePipelines(device, pipeline_cache, 1, &info, nullptr, &pipeline));
	return pipeline;
#else
	VkShaderModule module = create_shader(spirv, size);
	VkComputePipelineCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.module = module,
			.pName = "main",
			.pSpecializationInfo = specialization ? &spec : nullptr,
		},
		.layout = layout,
	};
	VkPipeline pipeline = VK_NULL_HANDLE;
	VkResult r = vkCreateComputePipelines(device, pipeline_cache, 1, &info, nullptr, &pipeline);
	vkDestroyShaderModule(device, module, nullptr);
	if(r != VK_SUCCESS) fail(r, "vkCreateComputePipelines");
	return pipeline;
#endif
}

void Context::submit_and_wait(const std::function<void(VkCommandBuffer)>& record) {
	VkCommandBufferAllocateInfo alloc{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = one_shot_pool_,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	VkCommandBuffer cmd;
	NAB_VK(vkAllocateCommandBuffers(device, &alloc, &cmd));
	VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	NAB_VK(vkBeginCommandBuffer(cmd, &begin));
	record(cmd);
	NAB_VK(vkEndCommandBuffer(cmd));

	VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	VkFence fence;
	NAB_VK(vkCreateFence(device, &fence_info, nullptr, &fence));
	VkCommandBufferSubmitInfo cmd_info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
	VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cmd_info};
	NAB_VK(vkQueueSubmit2(queue, 1, &submit, fence));
	NAB_VK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
	vkDestroyFence(device, fence, nullptr);
	vkFreeCommandBuffers(device, one_shot_pool_, 1, &cmd);
}

VkDeviceAddress Context::address(const Buffer& buffer) const {
	VkBufferDeviceAddressInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buffer.buffer};
	return vkGetBufferDeviceAddress(device, &info);
}

}  // namespace nab::vk
