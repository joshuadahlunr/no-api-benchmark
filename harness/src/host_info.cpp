#include "host_info.h"

#include <fstream>
#include <string>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/utsname.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace nab {

namespace {

std::string read_first_line(const char* path) {
	std::ifstream f(path);
	std::string line;
	std::getline(f, line);
	return line;
}

}  // namespace

std::map<std::string, std::string> host_info() {
	std::map<std::string, std::string> out;
#if defined(__unix__) || defined(__APPLE__)
	utsname u{};
	if(uname(&u) == 0) {
		out["os"] = u.sysname;
		out["kernel"] = u.release;
		out["arch"] = u.machine;
	}
#elif defined(_WIN32)
	out["os"] = "Windows";
#endif

#if defined(__linux__)
	std::ifstream cpuinfo("/proc/cpuinfo");
	for(std::string line; std::getline(cpuinfo, line);)
		if(line.rfind("model name", 0) == 0) {
			auto colon = line.find(':');
			if(colon != std::string::npos) out["cpu"] = line.substr(line.find_first_not_of(' ', colon + 1));
			break;
		}
	if(auto g = read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"); !g.empty())
		out["cpu_governor"] = g;
	if(auto p = read_first_line("/sys/firmware/acpi/platform_profile"); !p.empty())
		out["platform_profile"] = p;
#elif defined(__APPLE__)
	char brand[256];
	size_t size = sizeof brand;
	if(sysctlbyname("machdep.cpu.brand_string", brand, &size, nullptr, 0) == 0) out["cpu"] = brand;
#endif
	return out;
}

std::string compiler_id() {
#if defined(__clang__)
	return "clang " __clang_version__;
#elif defined(__GNUC__)
	return "gcc " __VERSION__;
#elif defined(_MSC_VER)
	return "msvc " + std::to_string(_MSC_FULL_VER);
#else
	return "unknown";
#endif
}

}  // namespace nab
