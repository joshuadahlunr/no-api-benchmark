/// Raw WebGPU (Dawn) backend entry point and test dispatch.

#include "context.h"

#include <nab/tests/all.h>

#include <memory>
#include <string>
#include <vector>

namespace nab {

	namespace {

		struct DawnBackend final : Backend {
			wgpudev::Device device { };

			~DawnBackend() override;
			[[nodiscard]] std::string name() const override;
			[[nodiscard]] DeviceInfo device_info() const override;
			[[nodiscard]] std::vector<std::string> tests() const override;
			[[nodiscard]] std::unique_ptr<Test> create_test(const std::string& test, const Params& params) override;
		};

	} // namespace

	static void validate_invariants(const DawnBackend& backend);

	std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
		auto backend = std::make_unique<DawnBackend>();
		backend->device = wgpudev::create_device(options);

		validate_invariants(*backend);
		NAB_ASSERT(backend != nullptr, "created Dawn backend must be non-null");
		NAB_ASSERT(backend->device.device != nullptr, "created Dawn backend must hold a live WebGPU device");
		return backend;
	}

	DawnBackend::~DawnBackend() {
		if (device.device != nullptr) { wgpudev::destroy_device(device); }

		NAB_ASSERT(device.device == nullptr, "destroyed Dawn backend device must be null");
		NAB_ASSERT(device.instance == nullptr, "destroyed Dawn backend instance must be null");
	}

	std::string DawnBackend::name() const {
		validate_invariants(*this);

		const std::string backend_name = "webgpu-dawn";

		NAB_ASSERT(!backend_name.empty(), "backend name must be non-empty");
		return backend_name;
	}

	DeviceInfo DawnBackend::device_info() const {
		validate_invariants(*this);

		NAB_ASSERT(device.info.api == "webgpu", "Dawn backend device info API must be webgpu");
		NAB_ASSERT(!device.info.api_version.empty(), "Dawn backend API version must be populated");
		return device.info;
	}

	std::vector<std::string> DawnBackend::tests() const {
		validate_invariants(*this);

		const std::vector<std::string> test_names = all_tests();

		NAB_ASSERT(!test_names.empty(), "backend test list must be non-empty");
		return test_names;
	}

	std::unique_ptr<Test> DawnBackend::create_test(const std::string& test, const Params& params) {
		validate_invariants(*this);
		NAB_ASSERT(!test.empty(), "requested test name must be non-empty");

		if (test == drawcalls::kName) { return dawn::create_drawcalls(device, params); }
		if (compute::is_compute(test)) { return dawn::create_compute(device, test, params); }
		if (test == binding_changes::kName) { return dawn::create_binding_changes(device, params); }
		if (test == create_destroy::kName) { return dawn::create_create_destroy(device, params); }
		if (test == transfer::kName) { return dawn::create_transfer(device, params); }
		if (test == postprocess::kName) { return dawn::create_postprocess(device, params); }
		if (test == pipeline_create::kName) { return dawn::create_pipeline_create(device, params); }
		if (test == sponza::kName) { return dawn::create_sponza(device, params); }
		if (test == bistro::kName) { return dawn::create_bistro(device, params); }
		throw Unsupported("webgpu-dawn backend does not implement '" + test + "'");
	}

	// --- helpers ---

	static void validate_invariants(const DawnBackend& backend) {
		wgpudev::validate_invariants(backend.device);
		NAB_ASSERT(backend.device.device != nullptr, "Dawn backend must own a live WebGPU device");
		NAB_ASSERT(backend.device.queue != nullptr, "Dawn backend must own a live WebGPU queue");
	}

} // namespace nab
