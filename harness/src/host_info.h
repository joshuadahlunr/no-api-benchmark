#pragma once
#include <map>
#include <string>

namespace nab {

// OS, kernel, CPU model and the CPU frequency governor where the platform exposes them.
// Deliberately no hostname or user name: results files are published with the paper.
std::map<std::string, std::string> host_info();

std::string compiler_id();

}  // namespace nab
