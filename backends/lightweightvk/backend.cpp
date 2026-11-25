#include "context.h"
#include "tests.h"

#include <nab/tests/all.h>

namespace nab {

namespace {

class LightweightVKBackend final : public Backend {
public:
	explicit LightweightVKBackend(const BackendOptions& options) : ctx_(options) {}

	std::string name() const override { return "lightweightvk"; }
	DeviceInfo device_info() const override { return ctx_.info; }
	std::vector<std::string> tests() const override { return all_tests(); }

	std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
		if(test == drawcalls::kName) return lvkb::create_drawcalls(ctx_, params);
		if(compute::is_compute(test)) return lvkb::create_compute(ctx_, test, params);
		if(test == binding_changes::kName) return lvkb::create_binding_changes(ctx_, params);
		if(test == create_destroy::kName) return lvkb::create_create_destroy(ctx_, params);
		if(test == transfer::kName) return lvkb::create_transfer(ctx_, params);
		if(test == postprocess::kName) return lvkb::create_postprocess(ctx_, params);
		if(test == pipeline_create::kName) return lvkb::create_pipeline_create(ctx_, params);
		if(test == sponza::kName) return lvkb::create_sponza(ctx_, params);
		if(test == bistro::kName) return lvkb::create_bistro(ctx_, params);
		throw Unsupported("lightweightvk backend does not implement '" + test + "'");
	}

private:
	lvkb::Context ctx_;
};

}  // namespace

std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
	return std::make_unique<LightweightVKBackend>(options);
}

}  // namespace nab
