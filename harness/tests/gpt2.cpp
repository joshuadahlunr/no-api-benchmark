#include <nab/tests/gpt2.h>

#include "verify.h"
#include <nab/scene.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nab {
	namespace gpt2 {

		struct Tensor {
			std::vector<uint32_t> words;
			std::vector<uint64_t> shape;
		};

		struct LayerBuffers {
			int ln1_weight = -1;
			int ln1_bias = -1;
			int qkv_weight = -1;
			int qkv_bias = -1;
			int proj_weight = -1;
			int proj_bias = -1;
			int ln2_weight = -1;
			int ln2_bias = -1;
			int fc_weight = -1;
			int fc_bias = -1;
			int fcproj_weight = -1;
			int fcproj_bias = -1;
			int qkv_cache = -1; // QKV rows whose K and V halves form the KV cache
		};

		struct ModelBuffers {
			int tokens = -1;
			int wte = -1;
			int wpe = -1;
			int lnf_weight = -1;
			int lnf_bias = -1;
			int activation = -1;
			int hidden = -1;
			int attention = -1;
			int mlp_fc = -1;
			int logits = -1;
			std::vector<LayerBuffers> layers;
		};

		// Flags of gptMatmul and gptMatvec in shaders/common/kernels_common.slang.
		constexpr uint32_t kFlagGelu = 1;
		constexpr uint32_t kFlagAccumulate = 2;
		constexpr size_t kMaxJsonDepth = 64;

		static std::string read_file_bytes(const std::string& path);
		static std::map<std::string, Tensor> load_safetensors(const std::string& path);
		static std::vector<uint32_t> load_prompt();
		static std::string reference_path(uint32_t tokens);
		static ModelBuffers allocate_model_buffers(compute::Plan& compute_plan, const Config& config, const std::vector<uint32_t>& prompt, std::map<std::string, Tensor>& tensors);
		static void append_forward_pass(compute::Plan& compute_plan, const ModelBuffers& model, uint32_t first, uint32_t count, uint32_t logits_row);
		static void validate_invariants(const Config& config);

		Config parse(const Params& params) {
			Config config;
			config.tokens = static_cast<uint32_t>(param_range(params, "tokens", 64, 32, kMaxKeys - 1));
			if (config.tokens % 32 != 0) { throw std::invalid_argument("gpt2: tokens must be a multiple of 32"); }

			validate_invariants(config);
			return config;
		}

		compute::Plan plan(const Config& config) {
			validate_invariants(config);

			std::vector<uint32_t> prompt = load_prompt();
			if (prompt.size() < config.tokens + 1) { throw std::invalid_argument(std::format("gpt2: the prompt has only {} tokens", prompt.size())); }
			prompt.resize(config.tokens + 1);
			std::map<std::string, Tensor> tensors = load_safetensors(scene::asset_dir() + "/gpt2/model.safetensors");

			compute::Plan compute_plan;
			const ModelBuffers model = allocate_model_buffers(compute_plan, config, prompt, tensors);
			append_forward_pass(compute_plan, model, 0, config.tokens, 0); // prefill
			append_forward_pass(compute_plan, model, config.tokens, 1, 1); // decode
			compute_plan.result = model.logits;
			compute_plan.result_bytes = 2ull * kVocab * 4;

			NAB_ASSERT(!compute_plan.steps.empty(), "GPT-2 compute plan must contain dispatch steps");
			NAB_ASSERT(compute_plan.result >= 0, "GPT-2 result buffer index must be non-negative");
			return compute_plan;
		}

		// --- helpers ---

		enum class JsonKind {
			NULL_VALUE,
			NUMBER,
			STRING,
			ARRAY,
			OBJECT,
		};

		/// Flat arena JSON representation for safetensors headers and tests/reference/gpt2.json.
		/// Nodes reference children by index so destruction and traversal stay non-recursive.
		struct JsonNode {
			JsonKind kind = JsonKind::NULL_VALUE;
			double number = 0.0;
			std::string text;
			std::vector<size_t> items;
			std::map<std::string, size_t> fields;
		};

		struct JsonDocument {
			std::vector<JsonNode> nodes;
			size_t root = 0;
		};

		struct JsonParser {
			const char* cursor = nullptr;
			const char* end = nullptr;
		};

		static std::string read_file_bytes(const std::string& path) {
			NAB_ASSERT(!path.empty(), "file path must not be empty");

			std::ifstream stream(path, std::ios::binary);
			if (!stream) { throw std::runtime_error(std::format("cannot open {}", path)); }
			std::string bytes(std::filesystem::file_size(path), '\0');
			stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
			if (!stream) { throw std::runtime_error(std::format("cannot read {}", path)); }
			return bytes;
		}

		static void skip_json_space(JsonParser& parser) {
			NAB_ASSERT(parser.cursor <= parser.end, "parser cursor must not pass input end");

			while (parser.cursor < parser.end && (*parser.cursor == ' ' || *parser.cursor == '\n' || *parser.cursor == '\r' || *parser.cursor == '\t')) { ++parser.cursor; }
		}

		[[noreturn]] static void fail_json() { throw std::runtime_error("JSON: malformed"); }

		static void expect_json_char(JsonParser& parser, char expected) {
			NAB_ASSERT(parser.cursor <= parser.end, "parser cursor must not pass input end");

			skip_json_space(parser);
			if (parser.cursor >= parser.end || *parser.cursor != expected) { fail_json(); }
			++parser.cursor;
		}

		static std::string parse_json_string(JsonParser& parser) {
			NAB_ASSERT(parser.cursor <= parser.end, "parser cursor must not pass input end");

			expect_json_char(parser, '"');
			std::string text;
			while (parser.cursor < parser.end && *parser.cursor != '"') {
				if (*parser.cursor == '\\') {
					if (++parser.cursor >= parser.end) { fail_json(); }
					// clang-format off
					switch (*parser.cursor) {
					break; case 'n': text += '\n';
					break; case 't': text += '\t';
					break; case 'u':
						if (parser.end - parser.cursor < 5) { fail_json(); }
						text += '?';
						parser.cursor += 4;
					break; default: text += *parser.cursor;
					}
					// clang-format on
					++parser.cursor;
				} else {
					text += *parser.cursor++;
				}
			}
			if (parser.cursor >= parser.end) { fail_json(); }
			++parser.cursor;
			return text;
		}

		struct JsonContainerFrame {
			size_t node_index = 0;
			bool is_object = false;
		};

		static size_t json_field_index(const JsonDocument& document, const JsonNode& object, const char* key) {
			NAB_ASSERT(!document.nodes.empty(), "JSON document must contain at least one node");
			NAB_ASSERT(key != nullptr, "JSON field key must not be null");
			NAB_ASSERT(key[0] != '\0', "JSON field key must not be empty");

			const auto iterator = object.fields.find(key);
			if (iterator == object.fields.end()) { throw std::runtime_error(std::string("JSON: no field ") + key); }

			NAB_ASSERT(iterator->second < document.nodes.size(), "JSON field target index must lie within node arena");
			return iterator->second;
		}

		static bool advance_json_containers(JsonParser& parser, std::vector<JsonContainerFrame>& stack, std::string& pending_key) {
			NAB_ASSERT(parser.cursor <= parser.end, "parser cursor must not pass input end");

			while (!stack.empty()) {
				skip_json_space(parser);
				if (parser.cursor < parser.end && *parser.cursor == ',') {
					++parser.cursor;
					if (stack.back().is_object) {
						pending_key = parse_json_string(parser);
						expect_json_char(parser, ':');
					}
					return true;
				}
				expect_json_char(parser, stack.back().is_object ? '}' : ']');
				stack.pop_back();
			}
			return false;
		}

		// Parses JSON iteratively into a flat arena with nesting depth bounded by kMaxJsonDepth.
		static JsonDocument parse_json(const char* data, size_t size) {
			NAB_ASSERT(data != nullptr, "JSON input pointer must not be null");

			JsonParser parser { data, data + size };
			JsonDocument document;
			std::vector<JsonContainerFrame> stack;
			std::string pending_key;

			while (true) {
				skip_json_space(parser);
				if (parser.cursor >= parser.end) { fail_json(); }
				const size_t node_index = document.nodes.size();
				document.nodes.emplace_back();
				if (stack.empty()) {
					document.root = node_index;
				} else if (stack.back().is_object) {
					document.nodes[stack.back().node_index].fields[pending_key] = node_index;
				} else {
					document.nodes[stack.back().node_index].items.push_back(node_index);
				}

				const char token = *parser.cursor;
				if (token == '{' || token == '[') {
					const bool is_object = token == '{';
					document.nodes[node_index].kind = is_object ? JsonKind::OBJECT : JsonKind::ARRAY;
					++parser.cursor;
					skip_json_space(parser);
					const char closing = is_object ? '}' : ']';
					if (parser.cursor < parser.end && *parser.cursor == closing) {
						++parser.cursor;
					} else {
						if (stack.size() >= kMaxJsonDepth) { fail_json(); }
						stack.push_back({ node_index, is_object });
						if (is_object) {
							pending_key = parse_json_string(parser);
							expect_json_char(parser, ':');
						}
						continue;
					}
				} else if (token == '"') {
					document.nodes[node_index].kind = JsonKind::STRING;
					document.nodes[node_index].text = parse_json_string(parser);
				} else {
					char* after = nullptr;
					const double parsed = std::strtod(parser.cursor, &after);
					if (after == parser.cursor) { fail_json(); }
					document.nodes[node_index].kind = JsonKind::NUMBER;
					document.nodes[node_index].number = parsed;
					parser.cursor = after;
				}

				if (!advance_json_containers(parser, stack, pending_key)) { break; }
			}

			NAB_ASSERT(!document.nodes.empty(), "parsed JSON document must contain a root node");
			return document;
		}

		// Loads all fp32 tensors from a safetensors checkpoint indexed by tensor name.
		static std::map<std::string, Tensor> load_safetensors(const std::string& path) {
			NAB_ASSERT(!path.empty(), "safetensors path must not be empty");

			if (!std::filesystem::exists(path)) { throw std::runtime_error(std::format("{} is missing; run assets/fetch.py gpt2 to download it", path)); }
			const std::string file = read_file_bytes(path);
			uint64_t header_size = 0;
			if (file.size() < 8) { throw std::runtime_error(path + ": truncated"); }
			std::memcpy(&header_size, file.data(), 8);
			if (8 + header_size > file.size()) { throw std::runtime_error(path + ": truncated header"); }
			const JsonDocument document = parse_json(file.data() + 8, header_size);
			const JsonNode& header = document.nodes[document.root];
			const char* payload = file.data() + 8 + header_size;
			const uint64_t payload_size = file.size() - 8 - header_size;

			std::map<std::string, Tensor> tensors;
			for (const auto& [name, node_index] : header.fields) {
				if (name == "__metadata__") { continue; }
				const JsonNode& entry = document.nodes[node_index];
				const JsonNode& dtype = document.nodes[json_field_index(document, entry, "dtype")];
				if (dtype.text != "F32") { throw std::runtime_error(std::format("{}: {} is {}, not F32", path, name, dtype.text)); }
				const JsonNode& offsets = document.nodes[json_field_index(document, entry, "data_offsets")];
				const auto begin_offset = static_cast<uint64_t>(document.nodes[offsets.items.at(0)].number);
				const auto end_offset = static_cast<uint64_t>(document.nodes[offsets.items.at(1)].number);
				if (end_offset < begin_offset || end_offset > payload_size || (end_offset - begin_offset) % 4 != 0) { throw std::runtime_error(std::format("{}: bad offsets for {}", path, name)); }
				Tensor tensor;
				uint64_t element_count = 1;
				const JsonNode& shape = document.nodes[json_field_index(document, entry, "shape")];
				for (const size_t dim_index : shape.items) {
					const auto extent = static_cast<uint64_t>(document.nodes[dim_index].number);
					tensor.shape.push_back(extent);
					element_count *= extent;
				}
				if (element_count * 4 != end_offset - begin_offset) { throw std::runtime_error(std::format("{}: {} has the wrong size for its shape", path, name)); }
				tensor.words.resize(element_count);
				std::memcpy(tensor.words.data(), payload + begin_offset, end_offset - begin_offset);
				tensors.emplace(name, std::move(tensor));
			}

			NAB_ASSERT(!tensors.empty(), "safetensors checkpoint must contain at least one tensor");
			return tensors;
		}

		static std::vector<uint32_t> load_prompt() {
			const std::string path = std::format("{}/tests/reference/gpt2.json", NAB_SOURCE_DIR);
			const std::string text = read_file_bytes(path);
			const JsonDocument document = parse_json(text.data(), text.size());
			const JsonNode& tokens_node = document.nodes[json_field_index(document, document.nodes[document.root], "tokens")];
			std::vector<uint32_t> tokens;
			tokens.reserve(tokens_node.items.size());
			for (const size_t item_index : tokens_node.items) { tokens.push_back(static_cast<uint32_t>(document.nodes[item_index].number)); }

			NAB_ASSERT(!tokens.empty(), "reference prompt must contain at least one token");
			return tokens;
		}

		static std::string reference_path(uint32_t tokens) {
			NAB_ASSERT(tokens > 0, "token count must be positive");

			return std::format("{}/tests/reference/gpt2-{}.f32", NAB_SOURCE_DIR, tokens);
		}

		static int append_buffer(compute::Plan& compute_plan, uint64_t bytes, std::vector<uint32_t> init) {
			NAB_ASSERT(bytes > 0, "buffer byte size must be positive");
			NAB_ASSERT(init.size() * 4 <= bytes, "initial buffer payload must fit within allocated bytes");

			compute_plan.buffers.push_back({ bytes, std::move(init) });
			return static_cast<int>(compute_plan.buffers.size() - 1);
		}

		static int take_weight(compute::Plan& compute_plan, std::map<std::string, Tensor>& tensors, const std::string& name, std::initializer_list<uint64_t> expected_shape) {
			NAB_ASSERT(!name.empty(), "weight tensor name must not be empty");

			const auto iterator = tensors.find(name);
			if (iterator == tensors.end()) { throw std::runtime_error("gpt2: the checkpoint has no " + name); }
			if (!std::equal(expected_shape.begin(), expected_shape.end(), iterator->second.shape.begin(), iterator->second.shape.end())) { throw std::runtime_error("gpt2: " + name + " has an unexpected shape"); }
			const uint64_t bytes = iterator->second.words.size() * 4;
			const int buffer_index = append_buffer(compute_plan, bytes, std::move(iterator->second.words));
			tensors.erase(iterator);

			NAB_ASSERT(buffer_index >= 0, "weight buffer index must be non-negative");
			return buffer_index;
		}

		static ModelBuffers allocate_model_buffers(compute::Plan& compute_plan, const Config& config, const std::vector<uint32_t>& prompt, std::map<std::string, Tensor>& tensors) {
			validate_invariants(config);
			NAB_ASSERT(prompt.size() == config.tokens + 1, "prompt length must equal prefill tokens plus one decode token");

			const uint32_t rows = config.tokens + 1; // one activation row per position, decode token last
			constexpr uint32_t kWidth = kEmbed;
			constexpr uint32_t kQkvWidth = 3 * kEmbed;
			constexpr uint32_t kMlpWidth = 4 * kEmbed;
			ModelBuffers model;
			model.tokens = append_buffer(compute_plan, static_cast<uint64_t>(rows) * 4, prompt);
			model.wte = take_weight(compute_plan, tensors, "wte.weight", { kVocab, kWidth });
			model.wpe = take_weight(compute_plan, tensors, "wpe.weight", { 1024, kWidth });
			model.lnf_weight = take_weight(compute_plan, tensors, "ln_f.weight", { kWidth });
			model.lnf_bias = take_weight(compute_plan, tensors, "ln_f.bias", { kWidth });
			model.activation = append_buffer(compute_plan, static_cast<uint64_t>(rows) * kWidth * 4, { });
			model.hidden = append_buffer(compute_plan, static_cast<uint64_t>(rows) * kWidth * 4, { });
			model.attention = append_buffer(compute_plan, static_cast<uint64_t>(rows) * kWidth * 4, { });
			model.mlp_fc = append_buffer(compute_plan, static_cast<uint64_t>(rows) * kMlpWidth * 4, { });
			model.logits = append_buffer(compute_plan, 2ull * kVocab * 4, { });
			model.layers.reserve(kLayers);
			for (uint32_t layer_index = 0; layer_index < kLayers; ++layer_index) {
				const auto tensor_name = [&](const char* suffix) { return std::format("h.{}.{}", layer_index, suffix); };
				LayerBuffers layer;
				layer.ln1_weight = take_weight(compute_plan, tensors, tensor_name("ln_1.weight"), { kWidth });
				layer.ln1_bias = take_weight(compute_plan, tensors, tensor_name("ln_1.bias"), { kWidth });
				layer.qkv_weight = take_weight(compute_plan, tensors, tensor_name("attn.c_attn.weight"), { kWidth, kQkvWidth });
				layer.qkv_bias = take_weight(compute_plan, tensors, tensor_name("attn.c_attn.bias"), { kQkvWidth });
				layer.proj_weight = take_weight(compute_plan, tensors, tensor_name("attn.c_proj.weight"), { kWidth, kWidth });
				layer.proj_bias = take_weight(compute_plan, tensors, tensor_name("attn.c_proj.bias"), { kWidth });
				layer.ln2_weight = take_weight(compute_plan, tensors, tensor_name("ln_2.weight"), { kWidth });
				layer.ln2_bias = take_weight(compute_plan, tensors, tensor_name("ln_2.bias"), { kWidth });
				layer.fc_weight = take_weight(compute_plan, tensors, tensor_name("mlp.c_fc.weight"), { kWidth, kMlpWidth });
				layer.fc_bias = take_weight(compute_plan, tensors, tensor_name("mlp.c_fc.bias"), { kMlpWidth });
				layer.fcproj_weight = take_weight(compute_plan, tensors, tensor_name("mlp.c_proj.weight"), { kMlpWidth, kWidth });
				layer.fcproj_bias = take_weight(compute_plan, tensors, tensor_name("mlp.c_proj.bias"), { kWidth });
				layer.qkv_cache = append_buffer(compute_plan, static_cast<uint64_t>(rows) * kQkvWidth * 4, { });
				model.layers.push_back(layer);
			}

			NAB_ASSERT(model.layers.size() == kLayers, "allocated layer count must match kLayers");
			return model;
		}

		static void append_step(compute::Plan& compute_plan, compute::Kernel kernel, std::array<int, 4> slots, std::array<uint32_t, 4> params, uint32_t groups_x, uint32_t groups_y) {
			NAB_ASSERT(groups_x > 0, "dispatch x workgroup count must be positive");
			NAB_ASSERT(groups_y > 0, "dispatch y workgroup count must be positive");

			compute_plan.steps.push_back({ kernel, slots, params, groups_x, groups_y, !compute_plan.steps.empty() });
		}

		/// Computes out[first .. first + count) = input @ weight + bias with optional GELU or residual accumulation.
		/// Dispatches a batched matmul for prefill and a matrix-vector multiply for single-token decode.
		static void append_linear(compute::Plan& compute_plan, std::array<int, 4> slots, uint32_t input_width, uint32_t output_width, uint32_t flags, uint32_t first, uint32_t count) {
			NAB_ASSERT(output_width % 64 == 0, "output width must be a multiple of 64");
			NAB_ASSERT(count > 0, "token count must be positive");

			if (count == 1) {
				append_step(compute_plan, compute::Kernel::GptMatvec, slots, { input_width, output_width, flags, first }, output_width / 64, 1);
			} else {
				NAB_ASSERT(count % 16 == 0, "batched prefill count must be a multiple of 16");
				append_step(compute_plan, compute::Kernel::GptMatmul, slots, { input_width, output_width, flags, 0 }, output_width / 64, count / 16);
			}
		}

		static void append_forward_pass(compute::Plan& compute_plan, const ModelBuffers& model, uint32_t first, uint32_t count, uint32_t logits_row) {
			NAB_ASSERT(model.layers.size() == kLayers, "model must contain kLayers transformer layers");
			NAB_ASSERT(count > 0, "forward pass token count must be positive");
			NAB_ASSERT(logits_row < 2, "logits output row must be 0 or 1");

			constexpr uint32_t kWidth = kEmbed;
			constexpr uint32_t kQkvWidth = 3 * kEmbed;
			constexpr uint32_t kMlpWidth = 4 * kEmbed;
			append_step(compute_plan, compute::Kernel::GptEmbed, { model.tokens, model.wte, model.wpe, model.activation }, { first }, count, 1);
			for (const LayerBuffers& layer : model.layers) {
				append_step(compute_plan, compute::Kernel::GptLayerNorm, { model.activation, layer.ln1_weight, layer.ln1_bias, model.hidden }, { first }, count, 1);
				append_linear(compute_plan, { model.hidden, layer.qkv_weight, layer.qkv_bias, layer.qkv_cache }, kWidth, kQkvWidth, 0, first, count);
				append_step(compute_plan, compute::Kernel::GptAttention, { layer.qkv_cache, model.attention, -1, -1 }, { first }, count, kHeads);
				append_linear(compute_plan, { model.attention, layer.proj_weight, layer.proj_bias, model.activation }, kWidth, kWidth, kFlagAccumulate, first, count);
				append_step(compute_plan, compute::Kernel::GptLayerNorm, { model.activation, layer.ln2_weight, layer.ln2_bias, model.hidden }, { first }, count, 1);
				append_linear(compute_plan, { model.hidden, layer.fc_weight, layer.fc_bias, model.mlp_fc }, kWidth, kMlpWidth, kFlagGelu, first, count);
				append_linear(compute_plan, { model.mlp_fc, layer.fcproj_weight, layer.fcproj_bias, model.activation }, kMlpWidth, kWidth, kFlagAccumulate, first, count);
			}
			// Only the final token position goes through the LM head.
			const uint32_t last_position = first + count - 1;
			append_step(compute_plan, compute::Kernel::GptLayerNorm, { model.activation, model.lnf_weight, model.lnf_bias, model.hidden }, { last_position }, 1, 1);
			append_step(compute_plan, compute::Kernel::GptLogits, { model.hidden, model.wte, model.logits, -1 }, { last_position, logits_row }, (kVocab + 7) / 8, 1);
		}

		static void validate_invariants(const Config& config) {
			NAB_ASSERT(config.tokens >= 32, "prefill token count must be at least 32");
			NAB_ASSERT(config.tokens < kMaxKeys, "prefill token count must leave space for one decode key");
			NAB_ASSERT(config.tokens % 32 == 0, "prefill token count must be a multiple of 32");
		}

	} // namespace gpt2

	VerifyResult verify_gpt2(const Params& params, const Image& image) {
		const gpt2::Config config = gpt2::parse(params);
		const std::vector<uint32_t> words = image_words(image);
		const size_t vocab_size = gpt2::kVocab;
		if (words.size() != 2 * vocab_size) { return { false, std::format("result has {} words, expected {}", words.size(), 2 * vocab_size) }; }
		const std::string path = gpt2::reference_path(config.tokens);
		if (!std::filesystem::exists(path)) { return { false, path + " is missing; scripts/gpt2_reference.py makes it" }; }
		const std::string reference_bytes = gpt2::read_file_bytes(path);
		if (reference_bytes.size() != 2 * vocab_size * 4) { return { false, path + " has the wrong size" }; }
		std::vector<float> actual(2 * vocab_size);
		std::vector<float> expected(2 * vocab_size);
		std::memcpy(actual.data(), words.data(), 2 * vocab_size * 4);
		std::memcpy(expected.data(), reference_bytes.data(), 2 * vocab_size * 4);

		/// Different fp32 summation orders agree within ~1e-4 of a logit (~100 magnitude).
		/// Any weight, mask, or offset error moves logits by whole units.
		constexpr double kMaxError = 0.01;
		bool all_ok = true;
		std::string detail;
		for (int row = 0; row < 2; ++row) {
			const float* actual_row = actual.data() + static_cast<size_t>(row) * vocab_size;
			const float* expected_row = expected.data() + static_cast<size_t>(row) * vocab_size;
			double max_error = 0.0;
			bool finite = true;
			for (size_t i = 0; i < vocab_size; ++i) {
				if (!std::isfinite(actual_row[i])) { finite = false; }
				max_error = std::max(max_error, static_cast<double>(std::abs(actual_row[i] - expected_row[i])));
			}
			const auto top_actual = static_cast<size_t>(std::max_element(actual_row, actual_row + vocab_size) - actual_row);
			const auto top_expected = static_cast<size_t>(std::max_element(expected_row, expected_row + vocab_size) - expected_row);
			const bool row_ok = finite && max_error <= kMaxError && top_actual == top_expected;
			all_ok = all_ok && row_ok;
			const char* separator = row == 0 ? "" : "; ";
			const char* stage = row == 0 ? "prefill" : "decode";
			const double reported_error = finite ? max_error : std::numeric_limits<double>::infinity();
			detail += std::format("{}{}: max |error| {:.4f}, top token {} (reference {})", separator, stage, reported_error, top_actual, top_expected);
		}
		return { all_ok, detail + " vs Hugging Face transformers" };
	}

} // namespace nab
