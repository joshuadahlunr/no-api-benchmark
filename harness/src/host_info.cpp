#include "host_info.h"

#include <nab/assert.h>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <sys/utsname.h>
#endif

#include <fstream>
#include <map>
#include <string>

#if defined(__EMSCRIPTEN__)
// The page cannot read the CPU or governor; web/run.py adds those from the host.
constexpr const char* kBrowserInfoScript = R"js(
	["browser=" + navigator.userAgent,
	 "cross_origin_isolated=" + (self.crossOriginIsolated ? "true" : "false"),
	 "hardware_concurrency=" + navigator.hardwareConcurrency].join("\n")
)js";
#endif

namespace nab {

#if defined(__linux__)
	[[nodiscard]] static std::string read_first_line(const char* path);
	[[nodiscard]] static std::string read_linux_cpu_model();
#endif

	std::map<std::string, std::string> host_info() {
		std::map<std::string, std::string> info;
#if defined(__EMSCRIPTEN__)
		const std::string all = emscripten_run_script_string(kBrowserInfoScript);
		for (size_t start = 0; start < all.size();) {
			const size_t newline = all.find('\n', start);
			const size_t end = newline == std::string::npos ? all.size() : newline;
			const std::string line = all.substr(start, end - start);
			const size_t separator = line.find('=');
			if (separator != std::string::npos) { info[line.substr(0, separator)] = line.substr(separator + 1); }
			start = end + 1;
		}
		info["arch"] = "wasm64";
#elif defined(__unix__) || defined(__APPLE__)
		utsname system_info { };
		if (uname(&system_info) == 0) {
			info["os"] = system_info.sysname;
			info["kernel"] = system_info.release;
			info["arch"] = system_info.machine;
		}
#elif defined(_WIN32)
		info["os"] = "Windows";
#endif

#if defined(__linux__)
		const std::string cpu_model = read_linux_cpu_model();
		if (!cpu_model.empty()) { info["cpu"] = cpu_model; }
		const std::string governor = read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
		if (!governor.empty()) { info["cpu_governor"] = governor; }
		const std::string platform_profile = read_first_line("/sys/firmware/acpi/platform_profile");
		if (!platform_profile.empty()) { info["platform_profile"] = platform_profile; }
#elif defined(__APPLE__)
		char brand[256] { };
		size_t brand_bytes = sizeof(brand);
		if (sysctlbyname("machdep.cpu.brand_string", brand, &brand_bytes, nullptr, 0) == 0) { info["cpu"] = brand; }
#endif

		NAB_ASSERT(!info.empty(), "host info must record at least one platform field");
		NAB_ASSERT(!info.contains("hostname"), "host info must omit hostname");
		NAB_ASSERT(!info.contains("user"), "host info must omit user name");
		return info;
	}

	std::string compiler_id() {
		const std::string identifier =
#if defined(__clang__)
			"clang " __clang_version__;
#elif defined(__GNUC__)
			"gcc " __VERSION__;
#elif defined(_MSC_VER)
			"msvc " + std::to_string(_MSC_FULL_VER);
#else
			"unknown";
#endif

		NAB_ASSERT(!identifier.empty(), "compiler identifier must be non-empty");
		return identifier;
	}

	// --- helpers ---

#if defined(__linux__)
	static std::string read_first_line(const char* path) {
		NAB_ASSERT(path != nullptr, "sysfs path must be non-null");
		NAB_ASSERT(path[0] != '\0', "sysfs path must be non-empty");

		std::ifstream stream(path);
		std::string line;
		std::getline(stream, line);
		return line;
	}

	static std::string read_linux_cpu_model() {
		std::ifstream cpuinfo("/proc/cpuinfo");
		for (std::string line; std::getline(cpuinfo, line);) {
			if (line.rfind("model name", 0) != 0) { continue; }
			const size_t colon = line.find(':');
			if (colon == std::string::npos) { break; }
			const size_t value_start = line.find_first_not_of(' ', colon + 1);
			if (value_start == std::string::npos) { break; }
			const std::string model = line.substr(value_start);

			NAB_ASSERT(!model.empty(), "parsed CPU model name must be non-empty");
			NAB_ASSERT(model.front() != ' ', "parsed CPU model name must trim leading spaces");
			return model;
		}
		return { };
	}
#endif

} // namespace nab
