#include "context.h"
#include "tests.h"

#include <nab/tests/drawcalls.h>

// VMA's implementation lives here, fetching its Vulkan entry points through volk
#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

namespace nab {

namespace {

class VulkanBackend final : public Backend {
public:
	explicit VulkanBackend(const BackendOptions& options) : ctx_(options) {}

	std::string name() const override { return "vulkan"; }
	DeviceInfo device_info() const override { return ctx_.info; }
	std::vector<std::string> tests() const override { return {drawcalls::kName}; }

	std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
		if(test == drawcalls::kName) return vk::create_drawcalls(ctx_, params);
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
