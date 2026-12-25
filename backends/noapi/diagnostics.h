#pragma once
/// Collects the diagnostics no-api reports so both backend bridges fail a run whose work was unsupported.
/// Included by each backend's noapi_backend.h after its no-api header.

#include <mutex>
#include <string>
#include <vector>

namespace nab::noapi {

	/// Thread-safe record of unsupported-operation diagnostics reported by no-api's callback.
	/// Held behind a pointer so Context stays movable without invalidating the callback userdata.
	struct DiagnosticLog {
		std::mutex mutex;
		std::vector<std::string> unsupported;
	};

	// Callback for gpuSetDiagnosticCallbackEXT; userdata points at a DiagnosticLog.
	void on_diagnostic(GpuQueue* queue, GPU_DIAGNOSTIC kind, GpuStringView message, void* userdata);
	// Throws the first unsupported diagnostic recorded since the previous call, if any.
	void throw_unsupported(DiagnosticLog& diagnostics);

} // namespace nab::noapi
