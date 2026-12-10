#pragma once

#include <string>
// no-api on its WebGPU backend: what the shared no-api tests (backends/noapi/) need from it.
//
// The device comes from the same creation code as the raw Dawn baseline (backends/common/
// wgpu_device.h), which builds what gpuSetupDefaultWebGPUEXT would (the adapter's limits, no-api's
// optional features) plus the timestamp feature and toggles, and is handed to gpuCreateQueue -- the
// documented path for an application that creates its own device. Everything measured goes through
// no-api's API. The one exception is GPU timing: no-api has no timestamp queries, so FrameTimer
// writes timestamps on the WGPUCommandEncoder behind no-api's command buffer, at the same two points
// the raw Dawn baseline writes them.

#include <webgpu/noapi.hpp>

#include <nab/harness.h>

#include <wgpu_device.h>

#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace nab::noapi {

class Context {
public:
	static constexpr bool kLazyGraphicsPipeline = true;
	static constexpr bool kTimerWaitsSubmission = true;

	explicit Context(const BackendOptions& options);
	~Context();
	Context(const Context&) = delete;
	Context& operator=(const Context&) = delete;

	size_t min_heap_bytes() const { return 0; }
	void record_unsupported(std::string_view message);
	void throw_if_unsupported();

	wgpudev::Device device;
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
	explicit FrameTimer(Context& ctx) : timestamps_(ctx.device) {}

	void begin(GpuCommandBuffer* cmd) { timestamps_.begin(cmd->encoder); }  // before the render pass
	// After it, before gpuSubmit. no-api keeps a compute pass open until submission and a timestamp
	// can't be written inside one, so an open one is ended here, as gpuSubmit would have
	void end(GpuCommandBuffer* cmd) {
		if(cmd->compute_pass) {
			wgpuComputePassEncoderEnd(cmd->compute_pass);
			wgpuComputePassEncoderRelease(cmd->compute_pass);
			cmd->compute_pass = nullptr;
		}
		timestamps_.end(cmd->encoder);
	}
	void submitted() { timestamps_.submitted(); }                           // after gpuSubmit, untimed
	double read_ns() { return timestamps_.read_ns(); }

private:
	wgpudev::FrameTimestamps timestamps_;
};

// Throws nab::Unsupported unless gpuDrawIndexedInstancedIndirect can draw the drawcalls test's
// arguments (non-zero firstInstance) on this device
inline void require_indirect(Context& ctx) {
	if(!wgpuDeviceHasFeature(ctx.device.device, WGPUFeatureName_IndirectFirstInstance))
		throw Unsupported("device lacks indirect-first-instance");
}

// Throws if Dawn reported an error (validation, device loss) or no-api reported an unsupported operation
inline void check_errors(Context& ctx) {
	wgpudev::check_errors(ctx.device);
	ctx.throw_if_unsupported();
}

std::unique_ptr<Test> create_drawcalls(Context& ctx, const Params& params);

}  // namespace nab::noapi
