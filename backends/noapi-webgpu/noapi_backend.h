#pragma once
/// Backend bridge for no-api on WebGPU, supplying the interface shared by every test in backends/noapi/.
///
/// The device comes from backends/common/wgpu_device.h with the adapter limits, optional features, timestamp queries, and Dawn toggles used by the raw WebGPU baseline, then wraps it in gpuCreateQueue.
/// Everything measured goes through no-api's API except GPU timestamps, which FrameTimer writes on the underlying WGPUCommandEncoder at the same points as the raw Dawn baseline.

#include <nab/harness.h>
#include <wgpu_device.h>

#include <webgpu/noapi.hpp>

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
		static constexpr bool kLazyGraphicsPipeline = true;
		static constexpr bool kTimerWaitsSubmission = true;

		wgpudev::Device device;
		GpuQueue* queue = nullptr;
		DeviceInfo info;
		std::string suffix; // "-<ablation>" in an ablation build, else empty
		std::unique_ptr<DiagnosticLog> diagnostics;
	};

	[[nodiscard]] Context create_context(const BackendOptions& options);
	void destroy_context(Context& context);
	[[nodiscard]] size_t min_heap_bytes(const Context& context);
	/// Throws nab::Unsupported unless gpuDrawIndexedInstancedIndirect supports non-zero firstInstance on this device.
	void require_indirect(const Context& context);
	/// Throws if Dawn reported an asynchronous error or no-api reported an unsupported operation.
	void check_errors(Context& context);
	void validate_invariants(const Context& context);

	/// Two GPU timestamps bracketing one frame on WebGPU.
	/// Allocate one instance per frame in flight.
	struct FrameTimer {
		Context& context;
		wgpudev::FrameTimestamps timestamps;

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
