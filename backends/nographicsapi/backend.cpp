#include "context.h"
#include "tests.h"

#include <nab/tests/all.h>

#include <memory>
#include <string>
#include <vector>

namespace nab {

	struct NoGraphicsAPIBackend final : Backend {
		nga::Context context;

		explicit NoGraphicsAPIBackend(const BackendOptions& options) : context(nga::create_context(options)) { }

		~NoGraphicsAPIBackend() override {
			nga::destroy_context(context);

			NAB_ASSERT(context.device == nullptr, "destroyed backend context device must be null");
		}

		std::string name() const override { return "nographicsapi"; }

		DeviceInfo device_info() const override {
			nga::validate_invariants(context);

			const DeviceInfo info = nga::query_device_info(context);

			NAB_ASSERT(!info.device_name.empty(), "queried device info must include a device name");
			return info;
		}

		std::vector<std::string> tests() const override { return all_tests(); }

		std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
			NAB_ASSERT(!test.empty(), "test name must be non-empty");
			nga::validate_invariants(context);

			if (test == drawcalls::kName) { return nga::create_drawcalls(context, params); }
			if (compute::is_compute(test)) { return nga::create_compute(context, test, params); }
			if (test == binding_changes::kName) { return nga::create_binding_changes(context, params); }
			if (test == create_destroy::kName) { return nga::create_create_destroy(context, params); }
			if (test == transfer::kName) { return nga::create_transfer(context, params); }
			if (test == postprocess::kName) { return nga::create_postprocess(context, params); }
			if (test == pipeline_create::kName) { return nga::create_pipeline_create(context, params); }
			if (test == sponza::kName) { return nga::create_sponza(context, params); }
			if (test == bistro::kName) { return nga::create_bistro(context, params); }
			throw Unsupported("nographicsapi backend does not implement '" + test + "'");
		}
	};

	std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
		auto backend = std::make_unique<NoGraphicsAPIBackend>(options);

		NAB_ASSERT(backend != nullptr, "backend instance must be non-null");
		nga::validate_invariants(backend->context);
		return backend;
	}

} // namespace nab
