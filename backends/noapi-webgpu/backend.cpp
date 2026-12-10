#include "common.h"

#include <nab/tests/all.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace nab {

namespace noapi {

Context::Context(const BackendOptions& options) : device(wgpudev::create_device(options)) {
	suffix = apply_ablations();
	queue = gpuCreateQueue(device.instance, device.adapter, device.device, device.limits);
	if(!queue) {
		wgpudev::destroy_device(device);
		throw std::runtime_error("gpuCreateQueue failed");
	}
	// Unsupported or emulated paths would mean the test isn't measuring what it says it is
	gpuSetDiagnosticCallbackEXT(queue, +[](GpuQueue*, GPU_DIAGNOSTIC kind, GpuStringView message, void* user) {
		std::fprintf(stderr, "[no-api %s] %.*s\n", kind == GPU_DIAGNOSTIC_UNSUPPORTED ? "unsupported" : "emulated",
			(int)message.size(), message.data());
		if(kind == GPU_DIAGNOSTIC_UNSUPPORTED && user)
			static_cast<Context*>(user)->record_unsupported({message.data(), message.size()});
	}, this);

	info = device.info;
	info.extra["framework"] = "no-api";
	info.extra["noapi_backend"] = "webgpu";
	record_ablations(queue, info);
}

Context::~Context() {
	if(queue) {
		gpuWaitIdleEXT(queue);
		gpuFreeQueue(queue);
	}
	wgpudev::destroy_device(device);
}

void Context::record_unsupported(std::string_view message) {
	std::lock_guard lock(diag_mutex_);
	unsupported_.emplace_back(message);
}

void Context::throw_if_unsupported() {
	std::lock_guard lock(diag_mutex_);
	if(unsupported_.empty()) return;
	std::string msg = unsupported_.front();
	unsupported_.clear();
	throw std::runtime_error("no-api reported unsupported operation: " + msg);
}

}  // namespace noapi

namespace {

class NoapiWebGPUBackend final : public Backend {
public:
	explicit NoapiWebGPUBackend(const BackendOptions& options) : ctx_(options) {}

	std::string name() const override { return "noapi-webgpu" + ctx_.suffix; }
	DeviceInfo device_info() const override { return ctx_.info; }
	std::vector<std::string> tests() const override { return all_tests(); }

	std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
		if(test == drawcalls::kName) return noapi::create_drawcalls(ctx_, params);
		if(compute::is_compute(test)) return noapi::create_compute(ctx_, test, params);
		if(test == binding_changes::kName) return noapi::create_binding_changes(ctx_, params);
		if(test == create_destroy::kName) return noapi::create_create_destroy(ctx_, params);
		if(test == transfer::kName) return noapi::create_transfer(ctx_, params);
		if(test == postprocess::kName) return noapi::create_postprocess(ctx_, params);
		if(test == pipeline_create::kName) return noapi::create_pipeline_create(ctx_, params);
		if(test == sponza::kName) return noapi::create_sponza(ctx_, params);
		if(test == bistro::kName) return noapi::create_bistro(ctx_, params);
		throw Unsupported("noapi-webgpu backend does not implement '" + test + "'");
	}

private:
	noapi::Context ctx_;
};

}  // namespace

std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
	return std::make_unique<NoapiWebGPUBackend>(options);
}

}  // namespace nab
