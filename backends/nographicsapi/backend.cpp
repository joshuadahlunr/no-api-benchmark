#include "context.h"
#include "tests.h"

#include <nab/tests/all.h>

namespace nab {

namespace {

class NoGraphicsAPIBackend final : public Backend {
public:
	explicit NoGraphicsAPIBackend(const BackendOptions& options) : ctx_(options) {}

	std::string name() const override { return "nographicsapi"; }
	DeviceInfo device_info() const override { return ctx_.device_info(); }
	std::vector<std::string> tests() const override { return all_tests(); }

	std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
		if(test == drawcalls::kName) return nga::create_drawcalls(ctx_, params);
		if(compute::is_compute(test)) return nga::create_compute(ctx_, test, params);
		if(test == binding_changes::kName) return nga::create_binding_changes(ctx_, params);
		if(test == create_destroy::kName) return nga::create_create_destroy(ctx_, params);
		if(test == transfer::kName) return nga::create_transfer(ctx_, params);
		if(test == postprocess::kName) return nga::create_postprocess(ctx_, params);
		if(test == pipeline_create::kName) return nga::create_pipeline_create(ctx_, params);
		if(test == sponza::kName) return nga::create_sponza(ctx_, params);
		if(test == bistro::kName) return nga::create_bistro(ctx_, params);
		throw Unsupported("nographicsapi backend does not implement '" + test + "'");
	}

private:
	nga::Context ctx_;
};

}  // namespace

std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
	return std::make_unique<NoGraphicsAPIBackend>(options);
}

}  // namespace nab
