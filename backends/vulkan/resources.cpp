// Raw Vulkan create_destroy and transfer.
//
// create_destroy: VMA, as a Vulkan renderer allocates -- vmaCreateBuffer for a device-local storage
// buffer; vmaCreateImage plus vkCreateImageView for a sampled texture.
// transfer: a persistently mapped staging buffer and vkCmdCopyBuffer to or from the device-local
// buffer, waited on with a fence; the staging buffer is made once, as a renderer's upload ring is.

#include "tests.h"

#include <nab/tests/create_destroy.h>
#include <nab/tests/transfer.h>

#include <chrono>
#include <cstring>

namespace nab::vk {

namespace {

constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr VkImageUsageFlags kTexture = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

class CreateDestroy final : public Test {
public:
	CreateDestroy(Context& ctx, const Params& params) : ctx_(ctx), cfg_(create_destroy::parse(params)) {
		buffers_.resize(cfg_.count);
		images_.resize(cfg_.count);
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		if(cfg_.texture) {
			for(auto& i: images_) i = ctx_.create_image(cfg_.edge, cfg_.edge, VK_FORMAT_R8G8B8A8_UNORM, kTexture);
			for(auto& i: images_) ctx_.destroy(i);
		} else {
			for(auto& b: buffers_) b = ctx_.device_buffer(cfg_.bytes, kStorage);
			for(auto& b: buffers_) ctx_.destroy(b);
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		auto data = create_destroy::pattern(cfg_);
		if(cfg_.texture) {
			auto image = ctx_.create_image(cfg_.edge, cfg_.edge, VK_FORMAT_R8G8B8A8_UNORM, kTexture);
			ctx_.upload_image(image, data.data(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			auto out = ctx_.read_image(image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			ctx_.destroy(image);
			return words_image(out.rgba.data(), out.rgba.size());
		}
		auto buffer = ctx_.upload_buffer(data.data(), cfg_.bytes, kStorage);
		auto out = ctx_.read_buffer(buffer, cfg_.bytes);
		ctx_.destroy(buffer);
		return words_image(out.data(), out.size());
	}

private:
	Context& ctx_;
	create_destroy::Config cfg_;
	std::vector<Buffer> buffers_;
	std::vector<vk::Image> images_;
};

class Transfer final : public Test {
public:
	Transfer(Context& ctx, const Params& params) : ctx_(ctx), cfg_(transfer::parse(params)), host_(transfer::pattern(cfg_)) {
		if(cfg_.upload) {
			staging_ = ctx_.staging_buffer(cfg_.bytes);
			device_ = ctx_.device_buffer(cfg_.bytes, kStorage);
		} else {
			staging_ = ctx_.readback_buffer(cfg_.bytes);
			device_ = ctx_.upload_buffer(host_.data(), cfg_.bytes, kStorage);
			std::fill(host_.begin(), host_.end(), 0u);
		}
		VkCommandPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, .queueFamilyIndex = ctx_.queue_family};
		NAB_VK(vkCreateCommandPool(ctx_.device, &pool_info, nullptr, &pool_));
		VkCommandBufferAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool_, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
		NAB_VK(vkAllocateCommandBuffers(ctx_.device, &alloc, &cmd_));
		VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		NAB_VK(vkCreateFence(ctx_.device, &fence_info, nullptr, &fence_));
	}

	~Transfer() override {
		vkDeviceWaitIdle(ctx_.device);
		vkDestroyFence(ctx_.device, fence_, nullptr);
		vkDestroyCommandPool(ctx_.device, pool_, nullptr);
		ctx_.destroy(staging_);
		ctx_.destroy(device_);
	}

	FrameResult frame(uint64_t) override {
		FrameResult result;
		auto t0 = std::chrono::steady_clock::now();
		if(cfg_.upload) {
			std::memcpy(staging_.mapped, host_.data(), cfg_.bytes);
			NAB_VK(vmaFlushAllocation(ctx_.allocator, staging_.allocation, 0, VK_WHOLE_SIZE));
		}
		NAB_VK(vkResetCommandPool(ctx_.device, pool_, 0));
		VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
		NAB_VK(vkBeginCommandBuffer(cmd_, &begin));
		VkBufferCopy region{.size = cfg_.bytes};
		if(cfg_.upload) vkCmdCopyBuffer(cmd_, staging_.buffer, device_.buffer, 1, &region);
		else vkCmdCopyBuffer(cmd_, device_.buffer, staging_.buffer, 1, &region);
		VkMemoryBarrier2 barrier{
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
			.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
			.dstStageMask = cfg_.upload ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_HOST_BIT,
			.dstAccessMask = cfg_.upload ? VK_ACCESS_2_MEMORY_READ_BIT : VK_ACCESS_2_HOST_READ_BIT,
		};
		VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
		vkCmdPipelineBarrier2(cmd_, &dep);
		NAB_VK(vkEndCommandBuffer(cmd_));
		VkCommandBufferSubmitInfo cmd_info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd_};
		VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cmd_info};
		NAB_VK(vkQueueSubmit2(ctx_.queue, 1, &submit, fence_));
		NAB_VK(vkWaitForFences(ctx_.device, 1, &fence_, VK_TRUE, UINT64_MAX));
		NAB_VK(vkResetFences(ctx_.device, 1, &fence_));
		if(!cfg_.upload) {
			NAB_VK(vmaInvalidateAllocation(ctx_.allocator, staging_.allocation, 0, VK_WHOLE_SIZE));
			std::memcpy(host_.data(), staging_.mapped, cfg_.bytes);
		}
		result.cpu_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		return result;
	}

	std::vector<GpuSample> drain() override { return {}; }

	nab::Image readback() override {
		if(!cfg_.upload) return words_image(host_.data(), cfg_.bytes);
		auto out = ctx_.read_buffer(device_, cfg_.bytes);
		return words_image(out.data(), out.size());
	}

private:
	Context& ctx_;
	transfer::Config cfg_;
	std::vector<uint32_t> host_;
	Buffer staging_, device_;
	VkCommandPool pool_ = VK_NULL_HANDLE;
	VkCommandBuffer cmd_ = VK_NULL_HANDLE;
	VkFence fence_ = VK_NULL_HANDLE;
};

}  // namespace

std::unique_ptr<Test> create_create_destroy(Context& ctx, const Params& params) {
	return std::make_unique<CreateDestroy>(ctx, params);
}

std::unique_ptr<Test> create_transfer(Context& ctx, const Params& params) {
	return std::make_unique<Transfer>(ctx, params);
}

}  // namespace nab::vk
