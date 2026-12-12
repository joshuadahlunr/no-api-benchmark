/// Raw Vulkan create_destroy and transfer benchmarks.
///
/// create_destroy allocates and frees device-local VMA buffers or sampled images plus views on the CPU each frame.
/// transfer copies between a persistently mapped staging buffer and a device-local buffer with vkCmdCopyBuffer, waiting on a fence each frame.

#include "tests.h"

#include <nab/tests/create_destroy.h>
#include <nab/tests/transfer.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace nab::vk {

	namespace {

		constexpr VkBufferUsageFlags kStorageUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		constexpr VkImageUsageFlags kTextureUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

		struct CreateDestroy final : Test {
			Context* context = nullptr;
			create_destroy::Config config;
			std::vector<Buffer> buffers;
			std::vector<vk::Image> images;

			~CreateDestroy() override = default;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

		struct Transfer final : Test {
			Context* context = nullptr;
			transfer::Config config;
			std::vector<uint32_t> host_data;
			Buffer staging;
			Buffer gpu_buffer;
			VkCommandPool command_pool = VK_NULL_HANDLE;
			VkCommandBuffer command_buffer = VK_NULL_HANDLE;
			VkFence fence = VK_NULL_HANDLE;

			~Transfer() override;
			FrameResult frame(uint64_t index) override;
			std::vector<GpuSample> drain() override;
			nab::Image readback() override;
		};

	} // namespace

	static void validate_invariants(const CreateDestroy& test);
	static void validate_invariants(const Transfer& test);

	std::unique_ptr<Test> create_create_destroy(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<CreateDestroy>();
		test->context = &context;
		test->config = create_destroy::parse(params);
		test->buffers.resize(test->config.count);
		test->images.resize(test->config.count);

		validate_invariants(*test);
		NAB_ASSERT(test->buffers.size() == test->config.count, "allocated buffer slots must match count");
		return test;
	}

	std::unique_ptr<Test> create_transfer(Context& context, const Params& params) {
		validate_invariants(context);

		auto test = std::make_unique<Transfer>();
		test->context = &context;
		test->config = transfer::parse(params);
		test->host_data = transfer::pattern(test->config);
		if (test->config.upload) {
			test->staging = staging_buffer(context, test->config.bytes);
			test->gpu_buffer = device_buffer(context, test->config.bytes, kStorageUsage);
		} else {
			test->staging = readback_buffer(context, test->config.bytes);
			test->gpu_buffer = upload_buffer(context, test->host_data.data(), test->config.bytes, kStorageUsage);
			std::fill(test->host_data.begin(), test->host_data.end(), 0u);
		}

		const VkCommandPoolCreateInfo pool_info {
			.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
			.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
			.queueFamilyIndex = context.queue_family,
		};
		NAB_VK(vkCreateCommandPool(context.device, &pool_info, nullptr, &test->command_pool));

		const VkCommandBufferAllocateInfo allocate_info {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = test->command_pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1,
		};
		NAB_VK(vkAllocateCommandBuffers(context.device, &allocate_info, &test->command_buffer));

		const VkFenceCreateInfo fence_info { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
		NAB_VK(vkCreateFence(context.device, &fence_info, nullptr, &test->fence));

		validate_invariants(*test);
		NAB_ASSERT(test->fence != VK_NULL_HANDLE, "created transfer fence must be non-null");
		return test;
	}

	namespace {

		FrameResult CreateDestroy::frame(uint64_t /*index*/) {
			validate_invariants(*this);

			FrameResult result;
			const auto start_time = std::chrono::steady_clock::now();
			if (config.texture) {
				for (vk::Image& image : images) { image = create_image(*context, config.edge, config.edge, VK_FORMAT_R8G8B8A8_UNORM, kTextureUsage); }
				for (vk::Image& image : images) { destroy_image(*context, image); }
			} else {
				for (Buffer& buffer : buffers) { buffer = device_buffer(*context, config.bytes, kStorageUsage); }
				for (Buffer& buffer : buffers) { destroy_buffer(*context, buffer); }
			}
			result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

			NAB_ASSERT(result.cpu_ns >= 0.0, "measured resource churn time must be non-negative");
			return result;
		}

		std::vector<GpuSample> CreateDestroy::drain() {
			validate_invariants(*this);

			return { };
		}

		nab::Image CreateDestroy::readback() {
			validate_invariants(*this);

			const std::vector<uint32_t> pattern_data = create_destroy::pattern(config);
			NAB_ASSERT(!pattern_data.empty(), "create_destroy verification pattern must be non-empty");
			if (config.texture) {
				vk::Image image = create_image(*context, config.edge, config.edge, VK_FORMAT_R8G8B8A8_UNORM, kTextureUsage);
				NAB_DEFER(destroy_image(*context, image));
				upload_image(*context, image, pattern_data.data(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
				const nab::Image pixels = read_image(*context, image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
				NAB_ASSERT(pixels.rgba.size() == pattern_data.size() * sizeof(uint32_t), "texture readback size must match pattern");
				return words_image(pixels.rgba.data(), pixels.rgba.size());
			}
			Buffer buffer = upload_buffer(*context, pattern_data.data(), config.bytes, kStorageUsage);
			NAB_DEFER(destroy_buffer(*context, buffer));
			const std::vector<uint8_t> bytes = read_buffer(*context, buffer, config.bytes);

			NAB_ASSERT(bytes.size() == static_cast<size_t>(config.bytes), "buffer readback size must match configured bytes");
			return words_image(bytes.data(), bytes.size());
		}

		Transfer::~Transfer() {
			if (context == nullptr || context->device == VK_NULL_HANDLE) { return; }
			const VkDevice device = context->device;
			(void)vkDeviceWaitIdle(device);
			vkDestroyFence(device, fence, nullptr);
			vkDestroyCommandPool(device, command_pool, nullptr);
			destroy_buffer(*context, staging);
			destroy_buffer(*context, gpu_buffer);
		}

		FrameResult Transfer::frame(uint64_t /*index*/) {
			validate_invariants(*this);

			FrameResult result;
			const auto start_time = std::chrono::steady_clock::now();
			if (config.upload) {
				std::memcpy(staging.mapped, host_data.data(), static_cast<size_t>(config.bytes));
				NAB_VK(vmaFlushAllocation(context->allocator, staging.allocation, 0, VK_WHOLE_SIZE));
			}
			NAB_VK(vkResetCommandPool(context->device, command_pool, 0));
			const VkCommandBufferBeginInfo begin_info {
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
				.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
			};
			NAB_VK(vkBeginCommandBuffer(command_buffer, &begin_info));

			const VkBufferCopy region { .size = config.bytes };
			if (config.upload) {
				vkCmdCopyBuffer(command_buffer, staging.buffer, gpu_buffer.buffer, 1, &region);
			} else {
				vkCmdCopyBuffer(command_buffer, gpu_buffer.buffer, staging.buffer, 1, &region);
			}
			const VkMemoryBarrier2 barrier {
				.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
				.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
				.dstStageMask = config.upload ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_HOST_BIT,
				.dstAccessMask = config.upload ? VK_ACCESS_2_MEMORY_READ_BIT : VK_ACCESS_2_HOST_READ_BIT,
			};
			const VkDependencyInfo dependency {
				.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
				.memoryBarrierCount = 1,
				.pMemoryBarriers = &barrier,
			};
			vkCmdPipelineBarrier2(command_buffer, &dependency);
			NAB_VK(vkEndCommandBuffer(command_buffer));

			const VkCommandBufferSubmitInfo command_submit {
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
				.commandBuffer = command_buffer,
			};
			const VkSubmitInfo2 submit_info {
				.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
				.commandBufferInfoCount = 1,
				.pCommandBufferInfos = &command_submit,
			};
			NAB_VK(vkQueueSubmit2(context->queue, 1, &submit_info, fence));
			NAB_VK(vkWaitForFences(context->device, 1, &fence, VK_TRUE, UINT64_MAX));
			NAB_VK(vkResetFences(context->device, 1, &fence));
			if (!config.upload) {
				NAB_VK(vmaInvalidateAllocation(context->allocator, staging.allocation, 0, VK_WHOLE_SIZE));
				std::memcpy(host_data.data(), staging.mapped, static_cast<size_t>(config.bytes));
			}
			result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_time).count();

			NAB_ASSERT(result.cpu_ns >= 0.0, "measured transfer time must be non-negative");
			return result;
		}

		std::vector<GpuSample> Transfer::drain() {
			validate_invariants(*this);

			return { };
		}

		nab::Image Transfer::readback() {
			validate_invariants(*this);

			if (!config.upload) { return words_image(host_data.data(), static_cast<size_t>(config.bytes)); }
			const std::vector<uint8_t> bytes = read_buffer(*context, gpu_buffer, config.bytes);

			NAB_ASSERT(bytes.size() == static_cast<size_t>(config.bytes), "transfer readback byte count must match buffer size");
			return words_image(bytes.data(), bytes.size());
		}

	} // namespace

	// --- helpers ---

	static void validate_invariants(const CreateDestroy& test) {
		NAB_ASSERT(test.context != nullptr, "create_destroy test must reference a live context");
		vk::validate_invariants(*test.context);
		NAB_ASSERT(test.config.count > 0, "create_destroy resource count must be positive");
		NAB_ASSERT(test.buffers.size() == test.config.count, "buffer scratch array must match resource count");
		NAB_ASSERT(test.images.size() == test.config.count, "image scratch array must match resource count");
	}

	static void validate_invariants(const Transfer& test) {
		NAB_ASSERT(test.context != nullptr, "transfer test must reference a live context");
		vk::validate_invariants(*test.context);
		vk::validate_invariants(test.staging);
		vk::validate_invariants(test.gpu_buffer);
		NAB_ASSERT(test.staging.mapped != nullptr, "transfer staging buffer must be persistently mapped");
		NAB_ASSERT(test.config.bytes > 0, "transfer byte count must be positive");
		NAB_ASSERT(test.host_data.size() * sizeof(uint32_t) == test.config.bytes, "host transfer buffer must match configured size");
		NAB_ASSERT(test.command_pool != VK_NULL_HANDLE, "transfer command pool must be non-null");
		NAB_ASSERT(test.command_buffer != VK_NULL_HANDLE, "transfer command buffer must be non-null");
		NAB_ASSERT(test.fence != VK_NULL_HANDLE, "transfer fence must be non-null");
	}

} // namespace nab::vk
