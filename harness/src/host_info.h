#pragma once

#include <map>
#include <string>

namespace nab {

	/// OS, kernel, CPU model, and CPU frequency governor where the platform exposes them.
	/// Hostname and user name are omitted because result files are published with the paper.
	[[nodiscard]] std::map<std::string, std::string> host_info();

	[[nodiscard]] std::string compiler_id();

} // namespace nab
