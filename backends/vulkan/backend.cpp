#include "context.h"
#include "tests.h"

#include <nab/tests/all.h>

// VMA's implementation lives here and fetches Vulkan entry points through volk.
#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#include <memory>
#include <string>
#include <vector>

namespace nab {

	namespace {

		struct VulkanBackend final : Backend {
			vk::Context context;

			~VulkanBackend() override;
			[[nodiscard]] std::string name() const override;
			[[nodiscard]] DeviceInfo device_info() const override;
			[[nodiscard]] std::vector<std::string> tests() const override;
			[[nodiscard]] std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override;
		};

	} // namespace

	std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
		auto backend = std::make_unique<VulkanBackend>();
		backend->context = vk::create_context(options);

		vk::validate_invariants(backend->context);
		NAB_ASSERT(backend != nullptr, "created Vulkan backend must be non-null");
		NAB_ASSERT(backend->context.device != VK_NULL_HANDLE, "created backend must own a live Vulkan device");
		return backend;
	}

	namespace {

		VulkanBackend::~VulkanBackend() {
			vk::destroy_context(context);

			NAB_ASSERT(context.device == VK_NULL_HANDLE, "destroyed backend context must clear Vulkan device");
			NAB_ASSERT(context.allocator == nullptr, "destroyed backend context must clear VMA allocator");
		}

		std::string VulkanBackend::name() const {
			vk::validate_invariants(context);

#if NAB_VK14
			const std::string backend_name = "vulkan-1.4";
#else
			const std::string backend_name = "vulkan";
#endif

			NAB_ASSERT(!backend_name.empty(), "backend name must be non-empty");
			return backend_name;
		}

		DeviceInfo VulkanBackend::device_info() const {
			vk::validate_invariants(context);
			NAB_ASSERT(context.info.api == "vulkan", "backend device info API must be vulkan");
			NAB_ASSERT(!context.info.device_name.empty(), "backend device info must include a device name");

			return context.info;
		}

		std::vector<std::string> VulkanBackend::tests() const {
			vk::validate_invariants(context);

			const std::vector<std::string> supported_tests = all_tests();

			NAB_ASSERT(!supported_tests.empty(), "backend must advertise at least one test");
			return supported_tests;
		}

		std::unique_ptr<Test> VulkanBackend::create_test(const std::string& test, const Params& params) {
			vk::validate_invariants(context);
			NAB_ASSERT(!test.empty(), "requested test name must be non-empty");

			if (test == drawcalls::kName) { return vk::create_drawcalls(context, params); }
			if (compute::is_compute(test)) { return vk::create_compute(context, test, params); }
			if (test == binding_changes::kName) { return vk::create_binding_changes(context, params); }
			if (test == create_destroy::kName) { return vk::create_create_destroy(context, params); }
			if (test == transfer::kName) { return vk::create_transfer(context, params); }
			if (test == postprocess::kName) { return vk::create_postprocess(context, params); }
			if (test == pipeline_create::kName) { return vk::create_pipeline_create(context, params); }
			if (test == sponza::kName) { return vk::create_sponza(context, params); }
			if (test == bistro::kName) { return vk::create_bistro(context, params); }
			throw Unsupported("vulkan backend does not implement '" + test + "'");
		}

	} // namespace

} // namespace nab
