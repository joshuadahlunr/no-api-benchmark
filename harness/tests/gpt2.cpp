#include <nab/scene.h>
#include <nab/tests/gpt2.h>

#include "verify.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <stdexcept>

namespace nab {
namespace gpt2 {

namespace {

std::string read_file(const std::string& path) {
	std::ifstream f(path, std::ios::binary);
	if(!f) throw std::runtime_error(std::format("cannot open {}", path));
	return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Just enough JSON for a safetensors header and tests/reference/gpt2.json: objects, arrays,
// strings without escapes that matter here, and numbers
struct Json {
	enum Kind { Null, Number, String, Array, Object } kind = Null;
	double number = 0;
	std::string string;
	std::vector<Json> items;
	std::map<std::string, Json> fields;

	const Json& operator[](const std::string& key) const {
		auto it = fields.find(key);
		if(it == fields.end()) throw std::runtime_error("JSON: no field " + key);
		return it->second;
	}
};

struct Parser {
	const char* p;
	const char* end;

	void space() {
		while(p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
	}
	[[noreturn]] void fail() { throw std::runtime_error("JSON: malformed"); }
	void expect(char c) {
		space();
		if(p >= end || *p != c) fail();
		++p;
	}
	std::string string() {
		expect('"');
		std::string out;
		while(p < end && *p != '"') {
			if(*p == '\\') {
				if(++p >= end) fail();
				switch(*p) {
				case 'n': out += '\n'; break;
				case 't': out += '\t'; break;
				case 'u': out += '?'; p += 4; break;  // not needed beyond skipping
				default: out += *p;
				}
				++p;
			} else out += *p++;
		}
		if(p >= end) fail();
		++p;
		return out;
	}
	Json value() {
		space();
		if(p >= end) fail();
		Json j;
		if(*p == '{') {
			j.kind = Json::Object;
			++p;
			space();
			if(p < end && *p == '}') return ++p, j;
			while(true) {
				auto key = string();
				expect(':');
				j.fields[key] = value();
				space();
				if(p < end && *p == ',') { ++p; continue; }
				expect('}');
				return j;
			}
		}
		if(*p == '[') {
			j.kind = Json::Array;
			++p;
			space();
			if(p < end && *p == ']') return ++p, j;
			while(true) {
				j.items.push_back(value());
				space();
				if(p < end && *p == ',') { ++p; continue; }
				expect(']');
				return j;
			}
		}
		if(*p == '"') {
			j.kind = Json::String;
			j.string = string();
			return j;
		}
		char* after = nullptr;
		j.number = std::strtod(p, &after);
		if(after == p) fail();
		j.kind = Json::Number;
		p = after;
		return j;
	}
};

Json parse_json(const char* data, size_t size) {
	Parser parser{data, data + size};
	return parser.value();
}

struct Tensor {
	std::vector<uint32_t> words;
	std::vector<uint64_t> shape;
};

// The tensors of a safetensors file, by name; all fp32
std::map<std::string, Tensor> load_safetensors(const std::string& path) {
	if(!std::filesystem::exists(path))
		throw std::runtime_error(std::format("{} is missing; run assets/fetch.py gpt2 to download it", path));
	const std::string file = read_file(path);
	uint64_t header_size = 0;
	if(file.size() < 8) throw std::runtime_error(path + ": truncated");
	std::memcpy(&header_size, file.data(), 8);
	if(8 + header_size > file.size()) throw std::runtime_error(path + ": truncated header");
	const Json header = parse_json(file.data() + 8, header_size);
	const char* data = file.data() + 8 + header_size;
	const uint64_t data_size = file.size() - 8 - header_size;

	std::map<std::string, Tensor> out;
	for(auto& [name, t]: header.fields) {
		if(name == "__metadata__") continue;
		if(t["dtype"].string != "F32") throw std::runtime_error(std::format("{}: {} is {}, not F32", path, name, t["dtype"].string));
		const uint64_t begin = (uint64_t)t["data_offsets"].items.at(0).number, end = (uint64_t)t["data_offsets"].items.at(1).number;
		if(end < begin || end > data_size || (end - begin) % 4) throw std::runtime_error(std::format("{}: bad offsets for {}", path, name));
		Tensor tensor;
		uint64_t count = 1;
		for(auto& d: t["shape"].items) tensor.shape.push_back((uint64_t)d.number), count *= (uint64_t)d.number;
		if(count * 4 != end - begin) throw std::runtime_error(std::format("{}: {} has the wrong size for its shape", path, name));
		tensor.words.resize(count);
		std::memcpy(tensor.words.data(), data + begin, end - begin);
		out.emplace(name, std::move(tensor));
	}
	return out;
}

std::vector<uint32_t> load_prompt() {
	const std::string path = std::format("{}/tests/reference/gpt2.json", NAB_SOURCE_DIR);
	const std::string text = read_file(path);
	const Json json = parse_json(text.data(), text.size());
	std::vector<uint32_t> tokens;
	for(auto& t: json["tokens"].items) tokens.push_back((uint32_t)t.number);
	return tokens;
}

std::string reference_path(uint32_t tokens) { return std::format("{}/tests/reference/gpt2-{}.f32", NAB_SOURCE_DIR, tokens); }

}  // namespace

Config parse(const Params& params) {
	Config c;
	c.tokens = (uint32_t)param_range(params, "tokens", 64, 32, kMaxKeys - 1);
	if(c.tokens % 32) throw std::invalid_argument("gpt2: tokens must be a multiple of 32");
	return c;
}

compute::Plan plan(const Config& c) {
	using compute::Kernel;
	auto prompt = load_prompt();
	if(prompt.size() < c.tokens + 1) throw std::invalid_argument(std::format("gpt2: the prompt has only {} tokens", prompt.size()));
	prompt.resize(c.tokens + 1);
	auto tensors = load_safetensors(scene::asset_dir() + "/gpt2/model.safetensors");

	compute::Plan p;
	auto add = [&](uint64_t bytes, std::vector<uint32_t> init = {}) {
		p.buffers.push_back({bytes, std::move(init)});
		return (int)p.buffers.size() - 1;
	};
	auto weight = [&](const std::string& name, std::initializer_list<uint64_t> shape) {
		auto it = tensors.find(name);
		if(it == tensors.end()) throw std::runtime_error("gpt2: the checkpoint has no " + name);
		if(!std::equal(shape.begin(), shape.end(), it->second.shape.begin(), it->second.shape.end()))
			throw std::runtime_error("gpt2: " + name + " has an unexpected shape");
		const uint64_t bytes = it->second.words.size() * 4;
		int b = add(bytes, std::move(it->second.words));
		tensors.erase(it);
		return b;
	};

	const uint32_t rows = c.tokens + 1;  // every activation keeps a row per position, the decoded one last
	constexpr uint32_t C = kEmbed, C3 = 3 * kEmbed, C4 = 4 * kEmbed;
	const int tokens = add(rows * 4, prompt);
	const int wte = weight("wte.weight", {kVocab, C});
	const int wpe = weight("wpe.weight", {1024, C});
	const int lnf_g = weight("ln_f.weight", {C}), lnf_b = weight("ln_f.bias", {C});
	const int x = add((uint64_t)rows * C * 4), h = add((uint64_t)rows * C * 4), att = add((uint64_t)rows * C * 4);
	const int fc = add((uint64_t)rows * C4 * 4);
	const int logits = add(2ull * kVocab * 4);
	struct Layer {
		int ln1_g, ln1_b, qkv_w, qkv_b, proj_w, proj_b, ln2_g, ln2_b, fc_w, fc_b, fcproj_w, fcproj_b;
		int qkv;  // the layer's QKV rows, the K and V halves of which are its KV cache
	};
	std::vector<Layer> layers;
	for(uint32_t l = 0; l < kLayers; ++l) {
		auto n = [&](const char* s) { return std::format("h.{}.{}", l, s); };
		Layer L;
		L.ln1_g = weight(n("ln_1.weight"), {C}), L.ln1_b = weight(n("ln_1.bias"), {C});
		L.qkv_w = weight(n("attn.c_attn.weight"), {C, C3}), L.qkv_b = weight(n("attn.c_attn.bias"), {C3});
		L.proj_w = weight(n("attn.c_proj.weight"), {C, C}), L.proj_b = weight(n("attn.c_proj.bias"), {C});
		L.ln2_g = weight(n("ln_2.weight"), {C}), L.ln2_b = weight(n("ln_2.bias"), {C});
		L.fc_w = weight(n("mlp.c_fc.weight"), {C, C4}), L.fc_b = weight(n("mlp.c_fc.bias"), {C4});
		L.fcproj_w = weight(n("mlp.c_proj.weight"), {C4, C}), L.fcproj_b = weight(n("mlp.c_proj.bias"), {C});
		L.qkv = add((uint64_t)rows * C3 * 4);
		layers.push_back(L);
	}

	// Flags of gptMatmul and gptMatvec
	constexpr uint32_t kGelu = 1, kAccumulate = 2;
	auto step = [&](Kernel k, std::array<int, 4> slots, std::array<uint32_t, 4> params, uint32_t gx, uint32_t gy = 1) {
		p.steps.push_back({k, slots, params, gx, gy, !p.steps.empty()});
	};
	// out[first .. first + count) = in @ w + b (with the flags): a batched multiply for the prompt, a
	// matrix-vector one for the decoded row
	auto linear = [&](int in, int w, int b, int out, uint32_t k, uint32_t n, uint32_t flags, uint32_t first, uint32_t count) {
		if(count == 1) step(Kernel::GptMatvec, {in, w, b, out}, {k, n, flags, first}, n / 64);
		else step(Kernel::GptMatmul, {in, w, b, out}, {k, n, flags}, n / 64, count / 16);
	};
	auto forward = [&](uint32_t first, uint32_t count, uint32_t logits_row) {
		step(Kernel::GptEmbed, {tokens, wte, wpe, x}, {first}, count);
		for(auto& L: layers) {
			step(Kernel::GptLayerNorm, {x, L.ln1_g, L.ln1_b, h}, {first}, count);
			linear(h, L.qkv_w, L.qkv_b, L.qkv, C, C3, 0, first, count);
			step(Kernel::GptAttention, {L.qkv, att, -1, -1}, {first}, count, kHeads);
			linear(att, L.proj_w, L.proj_b, x, C, C, kAccumulate, first, count);
			step(Kernel::GptLayerNorm, {x, L.ln2_g, L.ln2_b, h}, {first}, count);
			linear(h, L.fc_w, L.fc_b, fc, C, C4, kGelu, first, count);
			linear(fc, L.fcproj_w, L.fcproj_b, x, C4, C, kAccumulate, first, count);
		}
		// Only the last position goes through the LM head
		const uint32_t last = first + count - 1;
		step(Kernel::GptLayerNorm, {x, lnf_g, lnf_b, h}, {last}, 1);
		step(Kernel::GptLogits, {h, wte, logits, -1}, {last, logits_row}, (kVocab + 7) / 8);
	};
	forward(0, c.tokens, 0);  // prefill
	forward(c.tokens, 1, 1);  // decode
	p.result = logits;
	p.result_bytes = 2ull * kVocab * 4;
	return p;
}

}  // namespace gpt2

VerifyResult verify_gpt2(const Params& params, const Image& image) {
	auto c = gpt2::parse(params);
	auto words = image_words(image);
	const size_t n = gpt2::kVocab;
	if(words.size() != 2 * n) return {false, std::format("result has {} words, expected {}", words.size(), 2 * n)};
	const std::string path = gpt2::reference_path(c.tokens);
	if(!std::filesystem::exists(path)) return {false, path + " is missing; scripts/gpt2_reference.py makes it"};
	const std::string ref = gpt2::read_file(path);
	if(ref.size() != 2 * n * 4) return {false, path + " has the wrong size"};
	std::vector<float> got(2 * n), expected(2 * n);
	std::memcpy(got.data(), words.data(), 2 * n * 4);
	std::memcpy(expected.data(), ref.data(), 2 * n * 4);

	// Two fp32 implementations summing in different orders agree to about 1e-4 of a logit (logits are
	// ~100 in size); a wrong weight, mask or offset anywhere moves them by whole units
	constexpr double kMaxError = 0.01;
	bool ok = true;
	std::string detail;
	for(int row = 0; row < 2; ++row) {
		const float* g = got.data() + row * n;
		const float* e = expected.data() + row * n;
		double max_error = 0;
		bool finite = true;
		for(size_t i = 0; i < n; ++i) {
			if(!std::isfinite(g[i])) finite = false;
			max_error = std::max(max_error, (double)std::abs(g[i] - e[i]));
		}
		const size_t top_got = std::max_element(g, g + n) - g, top_expected = std::max_element(e, e + n) - e;
		const bool row_ok = finite && max_error <= kMaxError && top_got == top_expected;
		ok = ok && row_ok;
		detail += std::format("{}{}: max |error| {:.4f}, top token {} (reference {})", row ? "; " : "", row ? "decode" : "prefill",
			finite ? max_error : INFINITY, top_got, top_expected);
	}
	return {ok, detail + " vs Hugging Face transformers"};
}

}  // namespace nab
