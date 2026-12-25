/// Backend adapter and diagnostics shared by no-api/Vulkan and no-api/WebGPU, built against each backend's noapi_backend.h.

#include "common.h"

#include <nab/tests/all.h>

#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nab {

	namespace noapi {

		static void record_unsupported(DiagnosticLog& diagnostics, std::string_view message);

		void on_diagnostic(GpuQueue* /*queue*/, GPU_DIAGNOSTIC kind, GpuStringView message, void* userdata) {
			NAB_ASSERT(message.data() != nullptr || message.empty(), "diagnostic message pointer must be non-null");
			NAB_ASSERT(userdata != nullptr, "diagnostic callback userdata must be non-null");

			const char* label = kind == GPU_DIAGNOSTIC_UNSUPPORTED ? "unsupported" : "emulated";
			std::fprintf(stderr, "[no-api %s] %.*s\n", label, static_cast<int>(message.size()), message.data());
			if (kind == GPU_DIAGNOSTIC_UNSUPPORTED) { record_unsupported(*static_cast<DiagnosticLog*>(userdata), { message.data(), message.size() }); }
		}

		void throw_unsupported(DiagnosticLog& diagnostics) {
			const std::lock_guard lock(diagnostics.mutex);
			if (diagnostics.unsupported.empty()) { return; }
			const std::string message = diagnostics.unsupported.front();
			diagnostics.unsupported.clear();
			throw std::runtime_error("no-api reported unsupported operation: " + message);
		}

		// --- helpers ---

		static void record_unsupported(DiagnosticLog& diagnostics, std::string_view message) {
			NAB_ASSERT(!message.empty(), "unsupported diagnostic message must be non-empty");

			const std::lock_guard lock(diagnostics.mutex);
			diagnostics.unsupported.emplace_back(message);

			NAB_ASSERT(!diagnostics.unsupported.empty(), "unsupported diagnostic log must be non-empty after recording");
		}

	} // namespace noapi

	namespace {

		struct NoapiBackend final : Backend {
			noapi::Context context;

			explicit NoapiBackend(const BackendOptions& options) : context(noapi::create_context(options)) {
				noapi::validate_invariants(context);
				NAB_ASSERT(context.queue != nullptr, "no-api backend context must own a queue");
			}

			~NoapiBackend() override {
				noapi::destroy_context(context);

				NAB_ASSERT(context.queue == nullptr, "destroyed no-api backend queue must be null");
			}

			std::string name() const override {
				noapi::validate_invariants(context);

				const std::string backend_name = "noapi-" + context.info.extra.at("noapi_backend") + context.suffix;

				NAB_ASSERT(!backend_name.empty(), "no-api backend name must be non-empty");
				return backend_name;
			}

			DeviceInfo device_info() const override {
				noapi::validate_invariants(context);

				NAB_ASSERT(context.info.api == context.info.extra.at("noapi_backend"), "device info API must match the no-api backend");
				return context.info;
			}

			std::vector<std::string> tests() const override {
				noapi::validate_invariants(context);

				const std::vector<std::string> available = all_tests();

				NAB_ASSERT(!available.empty(), "backend test list must be non-empty");
				return available;
			}

			std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override {
				noapi::validate_invariants(context);
				NAB_ASSERT(!test.empty(), "test name must be non-empty");

				if (test == drawcalls::kName) { return noapi::create_drawcalls(context, params); }
				if (compute::is_compute(test)) { return noapi::create_compute(context, test, params); }
				if (test == binding_changes::kName) { return noapi::create_binding_changes(context, params); }
				if (test == create_destroy::kName) { return noapi::create_create_destroy(context, params); }
				if (test == transfer::kName) { return noapi::create_transfer(context, params); }
				if (test == postprocess::kName) { return noapi::create_postprocess(context, params); }
				if (test == pipeline_create::kName) { return noapi::create_pipeline_create(context, params); }
				if (test == sponza::kName) { return noapi::create_sponza(context, params); }
				if (test == bistro::kName) { return noapi::create_bistro(context, params); }
				throw Unsupported(name() + " backend does not implement '" + test + "'");
			}
		};

	} // namespace

	std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
		auto backend = std::make_unique<NoapiBackend>(options);

		NAB_ASSERT(backend != nullptr, "created no-api backend must be non-null");
		return backend;
	}

} // namespace nab
