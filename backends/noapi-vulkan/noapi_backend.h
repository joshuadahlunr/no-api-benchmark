#pragma once

#include <string>
// no-api on its Vulkan backend: what the shared no-api tests (backends/noapi/) need from it.
//
// The device comes from the same selection and creation code as the raw Vulkan baseline
// (backends/common/vk_device.h), asking for exactly what no-api's own helpers say its backend needs
// (gpuEnableRequiredVulkan*FeaturesEXT, gpuRequiredVulkanDeviceExtensionsEXT, ...), and is handed to
// gpuCreateQueue -- the documented path for an application that creates its own device. Everything
// measured goes through no-api's API. The one exception is GPU timing: no-api has no timestamp
// queries, so FrameTimer writes raw vkCmdWriteTimestamp2 into the VkCommandBuffer behind no-api's
// command buffer, at the same two points the raw Vulkan baseline writes them.

#include <volk.h>
#include <vulkan/noapi.hpp>

#include <nab/harness.h>

#include <vk_device.h>

#include <memory>
#include <mutex>
#include <vector>

namespace nab::noapi {

class Context {
public:
	static constexpr bool kLazyGraphicsPipeline = false;
	static constexpr bool kTimerWaitsSubmission = false;

	explicit Context(const BackendOptions& options);
	~Context();
	Context(const Context&) = delete;
	Context& operator=(const Context&) = delete;

	size_t min_heap_bytes() const { return queue ? (size_t)queue->minimum_descriptor_heap_size : 0; }
	void record_unsupported(std::string_view message);
	void throw_if_unsupported();

	vkdev::Device device;
	GpuQueue* queue = nullptr;
	DeviceInfo info;
	std::string suffix;  // "-<ablation>" in an ablation build (see apply_ablations), else empty

private:
	std::mutex diag_mutex_;
	std::vector<std::string> unsupported_;
};

// Two GPU timestamps around one frame's work; one per frame in flight
class FrameTimer {
public:
	explicit FrameTimer(Context& ctx);
	~FrameTimer();
	FrameTimer(const FrameTimer&) = delete;
	FrameTimer& operator=(const FrameTimer&) = delete;

	void begin(GpuCommandBuffer* cmd);  // before the render pass
	void end(GpuCommandBuffer* cmd);    // after it, before gpuSubmit
	void submitted() {}                 // after gpuSubmit, outside the timed region
	double read_ns();                   // once the frame's submission has completed

private:
	Context& ctx_;
	VkQueryPool queries_ = VK_NULL_HANDLE;
};

// Throws nab::Unsupported unless gpuDrawIndexedInstancedIndirect can draw the drawcalls test's
// arguments (many structs, non-zero firstInstance) on this device
void require_indirect(Context& ctx);

// Throws if no-api reported an unsupported diagnostic. Vulkan validation messages report through
// the messenger instead (when --validation is enabled).
inline void check_errors(Context& ctx) { ctx.throw_if_unsupported(); }

std::unique_ptr<Test> create_drawcalls(Context& ctx, const Params& params);

}  // namespace nab::noapi
