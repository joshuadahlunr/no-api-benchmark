#include <nab/tests/common.h>

#include <cstdlib>
#include <stdexcept>

namespace nab {

	std::string Params::get(const std::string& key, const std::string& fallback) const {
		NAB_ASSERT(!key.empty(), "parameter key must not be empty");

		read_keys.insert(key);
		const auto iterator = values.find(key);
		const std::string result = iterator == values.end() ? fallback : iterator->second;

		NAB_ASSERT(read_keys.contains(key), "read key must be recorded after lookup");
		return result;
	}

	int64_t Params::get_int(const std::string& key, int64_t fallback) const {
		NAB_ASSERT(!key.empty(), "parameter key must not be empty");

		read_keys.insert(key);
		const auto iterator = values.find(key);
		if (iterator == values.end()) {
			NAB_ASSERT(read_keys.contains(key), "read key must be recorded on fallback");
			return fallback;
		}
		char* parse_end = nullptr;
		const long long parsed = std::strtoll(iterator->second.c_str(), &parse_end, 0);
		if (parse_end == iterator->second.c_str() || *parse_end != '\0') { throw std::invalid_argument("parameter " + key + "=" + iterator->second + " is not an integer"); }

		NAB_ASSERT(read_keys.contains(key), "read key must be recorded after integer parse");
		return parsed;
	}

	std::vector<std::string> Params::unused() const {
		std::vector<std::string> unconsumed;
		for (const auto& entry : values) {
			if (!read_keys.contains(entry.first)) { unconsumed.push_back(entry.first); }
		}

		NAB_ASSERT(unconsumed.size() <= values.size(), "unused key count cannot exceed total parameter count");
		return unconsumed;
	}

	std::string param_choice(const Params& params, const std::string& key, const std::string& fallback, std::initializer_list<const char*> choices) {
		NAB_ASSERT(!key.empty(), "parameter key must not be empty");
		NAB_ASSERT(choices.size() > 0, "choice list must contain at least one option");

		const std::string value = params.get(key, fallback);
		for (const char* choice : choices) {
			NAB_ASSERT(choice != nullptr, "choice entry must not be null");
			if (value == choice) { return value; }
		}
		std::string list;
		for (const char* choice : choices) {
			if (!list.empty()) { list += "|"; }
			list += choice;
		}
		throw std::invalid_argument(key + " must be one of " + list + ", not '" + value + "'");
	}

	int64_t param_range(const Params& params, const std::string& key, int64_t fallback, int64_t minimum, int64_t maximum) {
		NAB_ASSERT(!key.empty(), "parameter key must not be empty");
		NAB_ASSERT(minimum <= maximum, "range minimum must not exceed maximum");

		const int64_t value = params.get_int(key, fallback);
		if (value < minimum || value > maximum) { throw std::invalid_argument(key + " must be in [" + std::to_string(minimum) + ", " + std::to_string(maximum) + "]"); }

		NAB_ASSERT(value >= minimum, "validated value must not be below minimum");
		NAB_ASSERT(value <= maximum, "validated value must not exceed maximum");
		return value;
	}

} // namespace nab
