#include "context.h"

#include <nab/tests/all.h>

namespace nab {

namespace {

class DawnBackend final : public Backend {
public:
	explicit DawnBackend(const BackendOptions& options) : device_(wgpudev::create_device(options)) {}
	~DawnBackend() override { wgpudev::destroy_device(device_); }

	std::string name() const override { return "webgpu-dawn"; }
	DeviceInfo device_info() const override { return device_.info; }
	std::vector<std::string> tests() const override { return all_tests(); }

	std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
		if(test == drawcalls::kName) return dawn::create_drawcalls(device_, params);
		if(compute::is_compute(test)) return dawn::create_compute(device_, test, params);
		if(test == binding_changes::kName) return dawn::create_binding_changes(device_, params);
		if(test == create_destroy::kName) return dawn::create_create_destroy(device_, params);
		if(test == transfer::kName) return dawn::create_transfer(device_, params);
		if(test == postprocess::kName) return dawn::create_postprocess(device_, params);
		if(test == pipeline_create::kName) return dawn::create_pipeline_create(device_, params);
		if(test == sponza::kName) return dawn::create_sponza(device_, params);
		if(test == bistro::kName) return dawn::create_bistro(device_, params);
		throw Unsupported("webgpu-dawn backend does not implement '" + test + "'");
	}

private:
	wgpudev::Device device_;
};

}  // namespace

std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
	return std::make_unique<DawnBackend>(options);
}

}  // namespace nab
