#include "context.h"

#include <nab/tests/drawcalls.h>

namespace nab {

namespace {

class DawnBackend final : public Backend {
public:
	explicit DawnBackend(const BackendOptions& options) : device_(wgpudev::create_device(options)) {}
	~DawnBackend() override { wgpudev::destroy_device(device_); }

	std::string name() const override { return "webgpu-dawn"; }
	DeviceInfo device_info() const override { return device_.info; }
	std::vector<std::string> tests() const override { return {drawcalls::kName}; }

	std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
		if(test == drawcalls::kName) return dawn::create_drawcalls(device_, params);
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
