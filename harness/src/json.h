#pragma once
// Minimal streaming JSON writer for the benchmark results format.

#include <nab/assert.h>

#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace nab {

	enum class JsonContainer {
		OBJECT,
		ARRAY,
	};

	struct JsonScope {
		JsonContainer kind = JsonContainer::OBJECT;
		bool first = true;
	};

	struct JsonWriter {
		std::string output;
		std::vector<JsonScope> scopes;
		bool after_key = false;
	};

	inline void validate_invariants(const JsonWriter& writer) {
		if (writer.after_key) {
			NAB_ASSERT(!writer.scopes.empty(), "pending key requires an enclosing JSON object");
			NAB_ASSERT(writer.scopes.back().kind == JsonContainer::OBJECT, "pending key is only valid inside a JSON object");
			NAB_ASSERT(!writer.scopes.back().first, "object scope must not be marked first after emitting a key");
		}
	}

	inline void json_value_prefix(JsonWriter& writer) {
		validate_invariants(writer);

		if (writer.after_key) {
			writer.after_key = false;
			return;
		}
		if (!writer.scopes.empty()) {
			NAB_ASSERT(writer.scopes.back().kind == JsonContainer::ARRAY, "object values require a preceding key");

			if (!writer.scopes.back().first) { writer.output += ','; }
			writer.scopes.back().first = false;
		}
	}

	inline void json_append_string(JsonWriter& writer, std::string_view text) {
		validate_invariants(writer);

		writer.output += '"';
		for (const char ch : text) {
			// clang-format off
			switch (ch) {
			break; case '"':  writer.output += "\\\"";
			break; case '\\': writer.output += "\\\\";
			break; case '\n': writer.output += "\\n";
			break; case '\r': writer.output += "\\r";
			break; case '\t': writer.output += "\\t";
			break; default: {
				const auto byte = static_cast<unsigned char>(ch);
				if (byte < 0x20) {
					writer.output += std::format("\\u{:04x}", static_cast<unsigned int>(byte));
				} else {
					writer.output += ch;
				}
			}
			}
			// clang-format on
		}
		writer.output += '"';
	}

	inline void json_begin_object(JsonWriter& writer) {
		validate_invariants(writer);

		json_value_prefix(writer);
		writer.output += '{';
		writer.scopes.push_back({ JsonContainer::OBJECT, true });

		validate_invariants(writer);
	}

	inline void json_end_object(JsonWriter& writer) {
		validate_invariants(writer);
		NAB_ASSERT(!writer.scopes.empty(), "cannot close object without an open scope");
		NAB_ASSERT(writer.scopes.back().kind == JsonContainer::OBJECT, "closing brace must match an open object");
		NAB_ASSERT(!writer.after_key, "object cannot close immediately after a key");

		writer.scopes.pop_back();
		writer.output += '}';

		validate_invariants(writer);
	}

	inline void json_begin_array(JsonWriter& writer) {
		validate_invariants(writer);

		json_value_prefix(writer);
		writer.output += '[';
		writer.scopes.push_back({ JsonContainer::ARRAY, true });

		validate_invariants(writer);
	}

	inline void json_end_array(JsonWriter& writer) {
		validate_invariants(writer);
		NAB_ASSERT(!writer.scopes.empty(), "cannot close array without an open scope");
		NAB_ASSERT(writer.scopes.back().kind == JsonContainer::ARRAY, "closing bracket must match an open array");
		NAB_ASSERT(!writer.after_key, "array cannot close while expecting a field value");

		writer.scopes.pop_back();
		writer.output += ']';

		validate_invariants(writer);
	}

	inline void json_key(JsonWriter& writer, std::string_view key) {
		validate_invariants(writer);
		NAB_ASSERT(!writer.scopes.empty(), "JSON key requires an enclosing object");
		NAB_ASSERT(writer.scopes.back().kind == JsonContainer::OBJECT, "JSON key is only valid inside an object");
		NAB_ASSERT(!writer.after_key, "cannot emit consecutive JSON keys without a value");

		if (!writer.scopes.back().first) { writer.output += ','; }
		writer.scopes.back().first = false;
		json_append_string(writer, key);
		writer.output += ':';
		writer.after_key = true;

		validate_invariants(writer);
	}

	inline void json_value(JsonWriter& writer, std::string_view text) {
		validate_invariants(writer);

		json_value_prefix(writer);
		json_append_string(writer, text);

		validate_invariants(writer);
	}

	inline void json_value(JsonWriter& writer, const char* text) {
		NAB_ASSERT(text != nullptr, "JSON string pointer must be non-null");

		json_value(writer, std::string_view(text));
	}

	inline void json_value(JsonWriter& writer, const std::string& text) { json_value(writer, std::string_view(text)); }

	// wrapper: JSON boolean value overload required by template json_field.
	inline void json_value(JsonWriter& writer, bool boolean_value) {
		validate_invariants(writer);

		json_value_prefix(writer);
		writer.output += boolean_value ? "true" : "false";

		validate_invariants(writer);
	}

	inline void json_value(JsonWriter& writer, int64_t number) {
		validate_invariants(writer);

		json_value_prefix(writer);
		writer.output += std::to_string(number);

		validate_invariants(writer);
	}

	inline void json_value(JsonWriter& writer, uint64_t number) {
		validate_invariants(writer);

		json_value_prefix(writer);
		writer.output += std::to_string(number);

		validate_invariants(writer);
	}

	inline void json_value(JsonWriter& writer, int number) { json_value(writer, static_cast<int64_t>(number)); }

	inline void json_value(JsonWriter& writer, uint32_t number) { json_value(writer, static_cast<uint64_t>(number)); }

	inline void json_value(JsonWriter& writer, double number) {
		validate_invariants(writer);

		json_value_prefix(writer);
		if (std::isfinite(number)) {
			writer.output += std::format("{}", number);
		} else {
			writer.output += "null";
		}

		validate_invariants(writer);
	}

	inline void json_null(JsonWriter& writer) {
		validate_invariants(writer);

		json_value_prefix(writer);
		writer.output += "null";

		validate_invariants(writer);
	}

	template <typename Value> inline void json_field(JsonWriter& writer, std::string_view key, const Value& value) {
		json_key(writer, key);
		json_value(writer, value);
	}

	inline void json_array(JsonWriter& writer, std::string_view key, const std::vector<double>& values) {
		json_key(writer, key);
		json_begin_array(writer);
		for (const double entry : values) { json_value(writer, entry); }
		json_end_array(writer);
	}

} // namespace nab
