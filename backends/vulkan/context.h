#pragma once
// Raw Vulkan baseline: device setup and the small set of helpers the tests share.
//
// Setup mirrors no-api's (vk-bootstrap for instance and device, volk with device-level function
// pointers, VMA for memory) so differences in the measured loops come from the APIs, not from
// how the device was created. Nothing in here runs inside a measured frame.

#include <volk.h>
#include <vk_mem_alloc.h>

#include <nab/harness.h>

#include "../common/vk_device.h"

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nab::vk {

[[noreturn]] void fail(VkResult result, const char* what);

#define NAB_VK(expr)                                                \
	do {                                                            \
		VkResult nab_vk_result_ = (expr);                           \
		if(nab_vk_result_ != VK_SUCCESS) ::nab::vk::fail(nab_vk_result_, #expr); \
	} while(0)

struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
	void* mapped = nullptr;
	VkDeviceSize size = 0;
};

struct Image {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
	VkImageView view = VK_NULL_HANDLE;
	VkFormat format = VK_FORMAT_UNDEFINED;
	uint32_t width = 0, height = 0;
};

class Context {
public:
	explicit Context(const BackendOptions& options);
	~Context();
	Context(const Context&) = delete;
	Context& operator=(const Context&) = delete;

	VkInstance instance = VK_NULL_HANDLE;
	VkPhysicalDevice physical_device = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	uint32_t queue_family = 0;
	VmaAllocator allocator = nullptr;
	VkPipelineCache pipeline_cache = VK_NULL_HANDLE;

	VkPhysicalDeviceProperties properties{};
	VkPhysicalDeviceFeatures features{};  // what was enabled, not everything the device has
	double timestamp_period_ns = 1.0;
	uint64_t timestamp_mask = ~0ull;

	DeviceInfo info;

	// Device-local buffer filled through a staging copy; waits for the copy to finish
	Buffer upload_buffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage);
	// Host-visible, persistently mapped buffer the GPU writes and the CPU reads
	Buffer readback_buffer(VkDeviceSize size);
	// Uninitialized device-local buffer
	Buffer device_buffer(VkDeviceSize size, VkBufferUsageFlags usage);
	// Host-visible, persistently mapped buffer the CPU writes sequentially and the GPU reads (staging)
	Buffer staging_buffer(VkDeviceSize size);
	// Copies the first `size` bytes of a buffer (with TRANSFER_SRC usage) to the CPU; waits for the GPU
	std::vector<uint8_t> read_buffer(const Buffer& buffer, VkDeviceSize size);
	void destroy(Buffer& buffer);
	// A buffer's device address; the buffer needs VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, which only
	// nab-vulkan-1.4 enables (NAB_VK14)
	VkDeviceAddress address(const Buffer& buffer) const;

	Image create_render_target(uint32_t width, uint32_t height, VkFormat format);
	// 2D image with a view, any usage
	Image create_image(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage);
	// Fills an RGBA8 image (with TRANSFER_DST usage) through a staging copy and leaves it in
	// `final_layout`; waits for the copy
	void upload_image(const Image& image, const void* rgba, VkImageLayout final_layout);
	// Copies an RGBA8 image currently in `layout` (with TRANSFER_SRC usage) to the CPU
	nab::Image read_image(const Image& image, VkImageLayout layout);
	VkSampler create_nearest_sampler();
	void destroy(Image& image);

	// Copies a render target (in COLOR_ATTACHMENT_OPTIMAL) to tightly packed RGBA8 on the CPU
	nab::Image read_image(const Image& image);

	VkShaderModule create_shader(const unsigned char* spirv, size_t size);
	// A compute pipeline from one SPIR-V module (entry point "main", as slangc names it), optionally
	// with one 32-bit specialization constant at constant_id 0
	VkPipeline create_compute_pipeline(VkPipelineLayout layout, const unsigned char* spirv, size_t size,
		const uint32_t* specialization = nullptr);

	// Records, submits and waits for a one-off command buffer
	void submit_and_wait(const std::function<void(VkCommandBuffer)>& record);

private:
	vkdev::Device device_;
	VkCommandPool one_shot_pool_ = VK_NULL_HANDLE;
};

}  // namespace nab::vk
