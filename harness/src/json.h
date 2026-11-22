#pragma once
// Minimal streaming JSON writer; just enough for the results format.

#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace nab {

class JsonWriter {
public:
	JsonWriter& begin_object() { value_prefix(); out_ += '{'; first_.push_back(true); return *this; }
	JsonWriter& end_object() { first_.pop_back(); out_ += '}'; return *this; }
	JsonWriter& begin_array() { value_prefix(); out_ += '['; first_.push_back(true); return *this; }
	JsonWriter& end_array() { first_.pop_back(); out_ += ']'; return *this; }

	JsonWriter& key(std::string_view k) {
		if(!first_.back()) out_ += ',';
		first_.back() = false;
		string(k);
		out_ += ':';
		after_key_ = true;
		return *this;
	}

	JsonWriter& value(std::string_view s) { value_prefix(); string(s); return *this; }
	JsonWriter& value(const char* s) { return value(std::string_view(s)); }
	JsonWriter& value(const std::string& s) { return value(std::string_view(s)); }
	JsonWriter& value(bool b) { value_prefix(); out_ += b ? "true" : "false"; return *this; }
	JsonWriter& value(int64_t i) { value_prefix(); out_ += std::to_string(i); return *this; }
	JsonWriter& value(uint64_t i) { value_prefix(); out_ += std::to_string(i); return *this; }
	JsonWriter& value(int i) { return value((int64_t)i); }
	JsonWriter& value(uint32_t i) { return value((uint64_t)i); }
	JsonWriter& value(double d) {
		value_prefix();
		if(std::isfinite(d)) out_ += std::format("{}", d);
		else out_ += "null";
		return *this;
	}
	JsonWriter& null() { value_prefix(); out_ += "null"; return *this; }

	template<typename T> JsonWriter& field(std::string_view k, const T& v) { key(k); return value(v); }

	JsonWriter& array(std::string_view k, const std::vector<double>& values) {
		key(k);
		begin_array();
		for(double v: values) value(v);
		return end_array();
	}

	const std::string& str() const { return out_; }

private:
	void value_prefix() {
		if(after_key_) { after_key_ = false; return; }
		if(!first_.empty()) {
			if(!first_.back()) out_ += ',';
			first_.back() = false;
		}
	}

	void string(std::string_view s) {
		out_ += '"';
		for(char c: s) {
			switch(c) {
			case '"': out_ += "\\\""; break;
			case '\\': out_ += "\\\\"; break;
			case '\n': out_ += "\\n"; break;
			case '\r': out_ += "\\r"; break;
			case '\t': out_ += "\\t"; break;
			default:
				if((unsigned char)c < 0x20) out_ += std::format("\\u{:04x}", (unsigned)c);
				else out_ += c;
			}
		}
		out_ += '"';
	}

	std::string out_;
	std::vector<bool> first_;
	bool after_key_ = false;
};

}  // namespace nab
