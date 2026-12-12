#pragma once
/// Backend bridge for no-api on Vulkan, supplying the interface shared by every test in backends/noapi/.
///
/// The device comes from backends/common/vk_device.h with the features and extensions reported by no-api's setup helpers, then wraps it in gpuCreateQueue.
/// Everything measured goes through no-api's API except GPU timestamps, which FrameTimer writes directly with vkCmdWriteTimestamp2 at the same points as the raw Vulkan baseline.

#include <nab/harness.h>
#include <vk_device.h>

#include <volk.h>
#include <vulkan/noapi.hpp>

#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace nab::noapi {

	/// Thread-safe record of unsupported-operation diagnostics reported by no-api's callback.
	/// Held behind a pointer so Context stays movable without invalidating the callback userdata.
	struct DiagnosticLog {
		std::mutex mutex;
		std::vector<std::string> unsupported;
	};

	struct Context {
		static constexpr bool kLazyGraphicsPipeline = false;
		static constexpr bool kTimerWaitsSubmission = false;

		vkdev::Device device;
		GpuQueue* queue = nullptr;
		DeviceInfo info;
		std::string suffix; // "-<ablation>" in an ablation build, else empty
		std::unique_ptr<DiagnosticLog> diagnostics;
	};

	[[nodiscard]] Context create_context(const BackendOptions& options);
	void destroy_context(Context& context);
	[[nodiscard]] size_t min_heap_bytes(const Context& context);
	/// Throws nab::Unsupported unless gpuDrawIndexedInstancedIndirect supports multi-draw and non-zero firstInstance on this device.
	void require_indirect(const Context& context);
	/// Throws if no-api reported an unsupported diagnostic since the previous check.
	/// Vulkan validation messages report through the debug messenger when --validation is enabled.
	void check_errors(Context& context);
	void validate_invariants(const Context& context);

	/// Two GPU timestamps bracketing one frame on Vulkan.
	/// Allocate one instance per frame in flight.
	struct FrameTimer {
		Context& context;
		VkQueryPool queries = VK_NULL_HANDLE;

		explicit FrameTimer(Context& owner_context);
		~FrameTimer();
		FrameTimer(const FrameTimer&) = delete;
		FrameTimer& operator=(const FrameTimer&) = delete;
	};

	void begin_timer(FrameTimer& timer, GpuCommandBuffer* command_buffer);
	void end_timer(FrameTimer& timer, GpuCommandBuffer* command_buffer);
	void mark_timer_submitted(FrameTimer& timer);
	[[nodiscard]] double read_timer_ns(FrameTimer& timer);
	void validate_invariants(const FrameTimer& timer);

} // namespace nab::noapi
