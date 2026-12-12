#pragma once
/// Raw Vulkan baseline: device setup and shared resource helpers used across Vulkan tests.
///
/// Setup mirrors no-api's (vk-bootstrap for instance and device, volk with device-level function pointers, VMA for memory) so measured differences come from the APIs rather than device creation.
/// Nothing declared here runs inside a measured frame except buffer_address when queried at setup.

#include "../common/vk_device.h"
#include <nab/harness.h>

#include <vk_mem_alloc.h>
#include <volk.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace nab::vk {

	[[noreturn]] void fail(VkResult result, const char* operation);

#define NAB_VK(expr) \
	do { \
		const VkResult nab_vk_result_ = (expr); \
		if (nab_vk_result_ != VK_SUCCESS) { ::nab::vk::fail(nab_vk_result_, #expr); } \
	} while (false)

	struct Buffer {
		VkBuffer buffer = VK_NULL_HANDLE;
		VmaAllocation allocation = nullptr;
		void* mapped = nullptr;
		VkDeviceSize size_bytes = 0;
	};

	struct Image {
		VkImage image = VK_NULL_HANDLE;
		VmaAllocation allocation = nullptr;
		VkImageView view = VK_NULL_HANDLE;
		VkFormat format = VK_FORMAT_UNDEFINED;
		uint32_t width = 0;
		uint32_t height = 0;
	};

	struct Context {
		vkdev::Device device_state;
		DeviceInfo info;
		VkPhysicalDeviceProperties properties { };
		VkPhysicalDeviceFeatures features { }; // enabled subset rather than full device capabilities
		VkInstance instance = VK_NULL_HANDLE;
		VkPhysicalDevice physical_device = VK_NULL_HANDLE;
		VkDevice device = VK_NULL_HANDLE;
		VkQueue queue = VK_NULL_HANDLE;
		VmaAllocator allocator = nullptr;
		VkCommandPool one_shot_pool = VK_NULL_HANDLE;
		VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
		double timestamp_period_ns = 1.0;
		uint64_t timestamp_mask = ~0ull;
		uint32_t queue_family = 0;
	};

	[[nodiscard]] Context create_context(const BackendOptions& options);
	void destroy_context(Context& context);
	void validate_invariants(const Context& context);
	void validate_invariants(const Buffer& buffer);
	void validate_invariants(const Image& image);

	// Creates a device-local buffer populated through a staging copy and waits for completion.
	[[nodiscard]] Buffer upload_buffer(Context& context, const void* data, VkDeviceSize size_bytes, VkBufferUsageFlags usage);
	// Creates a persistently mapped host-visible buffer written by the GPU and read by the CPU.
	[[nodiscard]] Buffer readback_buffer(Context& context, VkDeviceSize size_bytes);
	// Creates an uninitialized device-local buffer.
	[[nodiscard]] Buffer device_buffer(Context& context, VkDeviceSize size_bytes, VkBufferUsageFlags usage);
	// Creates a persistently mapped host-visible buffer for sequential CPU writes to the GPU.
	[[nodiscard]] Buffer staging_buffer(Context& context, VkDeviceSize size_bytes);
	// Copies the first size_bytes of a TRANSFER_SRC buffer to CPU memory and waits.
	[[nodiscard]] std::vector<uint8_t> read_buffer(Context& context, const Buffer& buffer, VkDeviceSize size_bytes);
	void destroy_buffer(Context& context, Buffer& buffer);
	// Returns a buffer's GPU device address; requires VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT on nab-vulkan-1.4.
	[[nodiscard]] VkDeviceAddress buffer_address(const Context& context, const Buffer& buffer);

	[[nodiscard]] Image create_render_target(Context& context, uint32_t width, uint32_t height, VkFormat format);
	// Creates a 2D optimal-tiling image and color view with the requested usage flags.
	[[nodiscard]] Image create_image(Context& context, uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage);
	// Uploads RGBA8 texels to a TRANSFER_DST image via staging, leaving it in final_layout.
	void upload_image(Context& context, const Image& image, const void* rgba, VkImageLayout final_layout);
	// Copies an RGBA8 TRANSFER_SRC image from layout into tightly packed CPU pixels.
	[[nodiscard]] nab::Image read_image(Context& context, const Image& image, VkImageLayout layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	[[nodiscard]] VkSampler create_nearest_sampler(Context& context);
	void destroy_image(Context& context, Image& image);

	[[nodiscard]] VkShaderModule create_shader(const Context& context, const unsigned char* spirv, size_t size_bytes);
	/// Creates a compute pipeline from one SPIR-V module using entry point "main".
	/// Optionally supplies one 32-bit specialization constant at constant_id 0.
	[[nodiscard]] VkPipeline create_compute_pipeline(const Context& context, VkPipelineLayout layout, const unsigned char* spirv, size_t size_bytes, const uint32_t* specialization = nullptr);

	// Records, submits, and waits on a one-shot primary command buffer.
	void submit_and_wait(Context& context, const std::function<void(VkCommandBuffer)>& record);

} // namespace nab::vk
