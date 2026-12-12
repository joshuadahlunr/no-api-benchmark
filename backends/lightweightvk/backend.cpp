#include "context.h"
#include "tests.h"

#include <nab/tests/all.h>

#include <memory>
#include <string>
#include <vector>

namespace nab {

	namespace {

		struct LightweightVKBackend final : Backend {
			lvkb::Context context;

			explicit LightweightVKBackend(const BackendOptions& options);

			[[nodiscard]] std::string name() const override;
			[[nodiscard]] DeviceInfo device_info() const override;
			[[nodiscard]] std::vector<std::string> tests() const override;
			[[nodiscard]] std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override;
		};

	} // namespace

	std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
		std::unique_ptr<Backend> backend = std::make_unique<LightweightVKBackend>(options);

		NAB_ASSERT(backend != nullptr, "created LightweightVK backend must be non-null");
		NAB_ASSERT(backend->name() == "lightweightvk", "backend name must be lightweightvk");
		return backend;
	}

	LightweightVKBackend::LightweightVKBackend(const BackendOptions& options) : context(options) {
		lvkb::validate_invariants(context);
		NAB_ASSERT(context.lvk_context != nullptr, "backend context must be initialized");
		NAB_ASSERT(!context.info.api_version.empty(), "backend Vulkan API version must be populated");
	}

	std::string LightweightVKBackend::name() const {
		lvkb::validate_invariants(context);
		NAB_ASSERT(context.info.extra.contains("framework"), "device info must include framework tag");

		return "lightweightvk";
	}

	DeviceInfo LightweightVKBackend::device_info() const {
		lvkb::validate_invariants(context);
		NAB_ASSERT(context.info.api == "vulkan", "reported backend API must be vulkan");
		NAB_ASSERT(!context.info.device_name.empty(), "reported device name must be non-empty");

		return context.info;
	}

	std::vector<std::string> LightweightVKBackend::tests() const {
		lvkb::validate_invariants(context);

		const std::vector<std::string> supported_tests = all_tests();

		NAB_ASSERT(!supported_tests.empty(), "backend must advertise at least one benchmark test");
		return supported_tests;
	}

	std::unique_ptr<Test> LightweightVKBackend::create_test(const std::string& test, const Params& params) {
		lvkb::validate_invariants(context);
		NAB_ASSERT(!test.empty(), "requested test name must be non-empty");

		std::unique_ptr<Test> created;
		if (test == drawcalls::kName) {
			created = lvkb::create_drawcalls(context, params);
		} else if (compute::is_compute(test)) {
			created = lvkb::create_compute(context, test, params);
		} else if (test == binding_changes::kName) {
			created = lvkb::create_binding_changes(context, params);
		} else if (test == create_destroy::kName) {
			created = lvkb::create_create_destroy(context, params);
		} else if (test == transfer::kName) {
			created = lvkb::create_transfer(context, params);
		} else if (test == postprocess::kName) {
			created = lvkb::create_postprocess(context, params);
		} else if (test == pipeline_create::kName) {
			created = lvkb::create_pipeline_create(context, params);
		} else if (test == sponza::kName) {
			created = lvkb::create_sponza(context, params);
		} else if (test == bistro::kName) {
			created = lvkb::create_bistro(context, params);
		} else {
			throw Unsupported("lightweightvk backend does not implement '" + test + "'");
		}

		NAB_ASSERT(created != nullptr, "created benchmark test instance must be non-null");
		return created;
	}

} // namespace nab
