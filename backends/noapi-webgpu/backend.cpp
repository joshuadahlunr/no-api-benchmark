#include "common.h"

#include <nab/tests/all.h>

#include <cmath>
#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nab {

	namespace noapi {

		static void on_diagnostic(GpuQueue* queue, GPU_DIAGNOSTIC kind, GpuStringView message, void* userdata);
		static void record_unsupported(DiagnosticLog& diagnostics, std::string_view message);

		Context create_context(const BackendOptions& options) {
			Context context;
			context.diagnostics = std::make_unique<DiagnosticLog>();
			bool committed = false;
			NAB_DEFER(if (!committed) { destroy_context(context); });

			context.device = wgpudev::create_device(options);
			context.suffix = apply_ablations();
			context.queue = gpuCreateQueue(context.device.instance, context.device.adapter, context.device.device, context.device.limits);
			if (context.queue == nullptr) { throw std::runtime_error("gpuCreateQueue failed"); }
			// Unsupported or emulated paths would mean the benchmark is not measuring what it claims.
			gpuSetDiagnosticCallbackEXT(context.queue, on_diagnostic, context.diagnostics.get());

			context.info = context.device.info;
			context.info.extra["framework"] = "no-api";
			context.info.extra["noapi_backend"] = "webgpu";
			record_ablations(context.queue, context.info);
			committed = true;

			validate_invariants(context);
			NAB_ASSERT(context.queue != nullptr, "created no-api WebGPU queue must be non-null");
			return context;
		}

		void destroy_context(Context& context) {
			NAB_ASSERT(context.queue == nullptr || context.device.device != nullptr, "no-api queue requires a live WebGPU device");

			if (context.queue != nullptr) {
				gpuWaitIdleEXT(context.queue);
				gpuFreeQueue(context.queue);
				context.queue = nullptr;
			}
			wgpudev::destroy_device(context.device);

			NAB_ASSERT(context.queue == nullptr, "destroyed no-api WebGPU queue must be null");
			NAB_ASSERT(context.device.device == nullptr, "destroyed WebGPU device must be null");
		}

		size_t min_heap_bytes(const Context& context) {
			validate_invariants(context);
			NAB_ASSERT(context.queue != nullptr, "WebGPU queue must be non-null when querying heap size");

			return 0;
		}

		void require_indirect(const Context& context) {
			validate_invariants(context);

			if (wgpuDeviceHasFeature(context.device.device, WGPUFeatureName_IndirectFirstInstance) == WGPU_FALSE) { throw Unsupported("device lacks indirect-first-instance"); }

			NAB_ASSERT(wgpuDeviceHasFeature(context.device.device, WGPUFeatureName_IndirectFirstInstance) != WGPU_FALSE, "indirect-first-instance must be enabled");
		}

		void check_errors(Context& context) {
			validate_invariants(context);
			NAB_ASSERT(context.diagnostics != nullptr, "diagnostic log must be allocated before checking errors");

			wgpudev::check_errors(context.device);
			const std::lock_guard lock(context.diagnostics->mutex);
			if (context.diagnostics->unsupported.empty()) { return; }
			const std::string message = context.diagnostics->unsupported.front();
			context.diagnostics->unsupported.clear();
			throw std::runtime_error("no-api reported unsupported operation: " + message);
		}

		void validate_invariants(const Context& context) {
			wgpudev::validate_invariants(context.device);
			NAB_ASSERT(context.queue != nullptr, "no-api WebGPU queue must be initialized");
			NAB_ASSERT(context.diagnostics != nullptr, "no-api diagnostic log must be allocated");
			NAB_ASSERT(context.info.extra.contains("noapi_backend"), "device info must record noapi_backend");
			NAB_ASSERT(context.info.extra.contains("noapi_ablations"), "device info must record noapi_ablations");
		}

		FrameTimer::FrameTimer(Context& owner_context) : context(owner_context), timestamps(owner_context.device) {
			validate_invariants(*this);
			NAB_ASSERT(timestamps.queries != nullptr, "WebGPU timestamp query set must be allocated");
		}

		FrameTimer::~FrameTimer() {
			validate_invariants(*this);
			NAB_ASSERT(timestamps.queries != nullptr, "WebGPU timestamp query set must be live at teardown");
		}

		void begin_timer(FrameTimer& timer, GpuCommandBuffer* command_buffer) {
			validate_invariants(timer);
			NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");
			NAB_ASSERT(command_buffer->encoder != nullptr, "WebGPU command encoder must be non-null");

			timer.timestamps.begin(command_buffer->encoder);
		}

		void end_timer(FrameTimer& timer, GpuCommandBuffer* command_buffer) {
			validate_invariants(timer);
			NAB_ASSERT(command_buffer != nullptr, "command buffer must be non-null");
			NAB_ASSERT(command_buffer->encoder != nullptr, "WebGPU command encoder must be non-null");

			// Close any open compute pass because WebGPU cannot write timestamps inside a pass.
			if (command_buffer->compute_pass != nullptr) {
				wgpuComputePassEncoderEnd(command_buffer->compute_pass);
				wgpuComputePassEncoderRelease(command_buffer->compute_pass);
				command_buffer->compute_pass = nullptr;
			}
			timer.timestamps.end(command_buffer->encoder);

			NAB_ASSERT(command_buffer->compute_pass == nullptr, "compute pass must be closed after ending timer");
		}

		void mark_timer_submitted(FrameTimer& timer) {
			validate_invariants(timer);

			timer.timestamps.submitted();

			NAB_ASSERT(timer.timestamps.map_future.id != 0, "submitted WebGPU timer must track a map future");
		}

		double read_timer_ns(FrameTimer& timer) {
			validate_invariants(timer);

			const double elapsed_ns = timer.timestamps.read_ns();

			NAB_ASSERT(elapsed_ns >= 0.0, "elapsed GPU time must be non-negative");
			NAB_ASSERT(std::isfinite(elapsed_ns), "elapsed GPU time must be finite");
			return elapsed_ns;
		}

		void validate_invariants(const FrameTimer& timer) {
			noapi::validate_invariants(timer.context);
			wgpudev::validate_invariants(timer.timestamps);
			NAB_ASSERT(timer.timestamps.queries != nullptr, "WebGPU timestamp query set must be non-null");
		}

		// --- helpers ---

		static void on_diagnostic(GpuQueue* /*queue*/, GPU_DIAGNOSTIC kind, GpuStringView message, void* userdata) {
			NAB_ASSERT(message.data() != nullptr || message.empty(), "diagnostic message pointer must be non-null");
			NAB_ASSERT(userdata != nullptr, "diagnostic callback userdata must be non-null");

			const char* label = kind == GPU_DIAGNOSTIC_UNSUPPORTED ? "unsupported" : "emulated";
			std::fprintf(stderr, "[no-api %s] %.*s\n", label, static_cast<int>(message.size()), message.data());
			if (kind == GPU_DIAGNOSTIC_UNSUPPORTED) { record_unsupported(*static_cast<DiagnosticLog*>(userdata), { message.data(), message.size() }); }
		}

		static void record_unsupported(DiagnosticLog& diagnostics, std::string_view message) {
			NAB_ASSERT(!message.empty(), "unsupported diagnostic message must be non-empty");

			const std::lock_guard lock(diagnostics.mutex);
			diagnostics.unsupported.emplace_back(message);

			NAB_ASSERT(!diagnostics.unsupported.empty(), "unsupported diagnostic log must be non-empty after recording");
		}

	} // namespace noapi

	namespace {

		struct NoapiWebGPUBackend final : Backend {
			noapi::Context context;

			explicit NoapiWebGPUBackend(const BackendOptions& options) : context(noapi::create_context(options)) {
				noapi::validate_invariants(context);
				NAB_ASSERT(context.queue != nullptr, "WebGPU backend context must own a queue");
			}

			~NoapiWebGPUBackend() override {
				noapi::destroy_context(context);

				NAB_ASSERT(context.queue == nullptr, "destroyed WebGPU backend queue must be null");
			}

			std::string name() const override {
				noapi::validate_invariants(context);

				const std::string backend_name = "noapi-webgpu" + context.suffix;

				NAB_ASSERT(!backend_name.empty(), "WebGPU backend name must be non-empty");
				return backend_name;
			}

			DeviceInfo device_info() const override {
				noapi::validate_invariants(context);

				NAB_ASSERT(context.info.api == "webgpu", "WebGPU backend device info API must be webgpu");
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
				throw Unsupported("noapi-webgpu backend does not implement '" + test + "'");
			}
		};

	} // namespace

	std::unique_ptr<Backend> create_backend(const BackendOptions& options) {
		auto backend = std::make_unique<NoapiWebGPUBackend>(options);

		NAB_ASSERT(backend != nullptr, "created WebGPU backend must be non-null");
		return backend;
	}

} // namespace nab
