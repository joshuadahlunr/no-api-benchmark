#include "context.h"
#include "tests.h"

#include <nab/tests/all.h>

// VMA's implementation lives here, fetching its Vulkan entry points through volk
#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

namespace nab {

namespace {

class VulkanBackend final : public Backend {
public:
	explicit VulkanBackend(const BackendOptions& options) : ctx_(options) {}

#if NAB_VK14
	std::string name() const override { return "vulkan-1.4"; }
#else
	std::string name() const override { return "vulkan"; }
#endif
	DeviceInfo device_info() const override { return ctx_.info; }
	std::vector<std::string> tests() const override { return all_tests(); }

	std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
		if(test == drawcalls::kName) return vk::create_drawcalls(ctx_, params);
		if(compute::is_compute(test)) return vk::create_compute(ctx_, test, params);
		if(test == binding_changes::kName) return vk::create_binding_changes(ctx_, params);
		if(test == create_destroy::kName) return vk::create_create_destroy(ctx_, params);
		if(test == transfer::kName) return vk::create_transfer(ctx_, params);
		if(test == postprocess::kName) return vk::create_postprocess(ctx_, params);
		if(test == pipeline_create::kName) return vk::create_pipeline_create(ctx_, params);
		if(test == sponza::kName) return vk::create_sponza(ctx_, params);
		if(test == bistro::kName) return vk::create_bistro(ctx_, params);
		throw Unsupported("vulkan backend does not implement '" + test + "'");
	}

private:
	vk::Context ctx_;
};

}  // namespace

std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
	return std::make_unique<VulkanBackend>(options);
}

}  // namespace nab
