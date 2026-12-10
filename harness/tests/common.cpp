#include <nab/tests/common.h>

#include <cstdlib>
#include <stdexcept>

namespace nab {

std::string Params::get(const std::string& key, const std::string& fallback) const {
	read_.insert(key);
	auto it = values.find(key);
	return it == values.end() ? fallback : it->second;
}

int64_t Params::get_int(const std::string& key, int64_t fallback) const {
	read_.insert(key);
	auto it = values.find(key);
	if(it == values.end()) return fallback;
	char* end = nullptr;
	long long v = std::strtoll(it->second.c_str(), &end, 0);
	if(end == it->second.c_str() || *end != '\0')
		throw std::invalid_argument("parameter " + key + "=" + it->second + " is not an integer");
	return v;
}

std::vector<std::string> Params::unused() const {
	std::vector<std::string> out;
	for(auto& [k, v]: values)
		if(!read_.contains(k)) out.push_back(k);
	return out;
}

std::string param_choice(const Params& params, const std::string& key, const std::string& fallback,
	std::initializer_list<const char*> choices) {
	auto value = params.get(key, fallback);
	for(const char* c: choices)
		if(value == c) return value;
	std::string list;
	for(const char* c: choices) list += (list.empty() ? "" : "|") + std::string(c);
	throw std::invalid_argument(key + " must be one of " + list + ", not '" + value + "'");
}

int64_t param_range(const Params& params, const std::string& key, int64_t fallback, int64_t lo, int64_t hi) {
	int64_t v = params.get_int(key, fallback);
	if(v < lo || v > hi)
		throw std::invalid_argument(key + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
	return v;
}

}  // namespace nab
