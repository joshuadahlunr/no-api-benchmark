#include "tests.h"

#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace nab::nga {

	static constexpr uint32_t kSpirvMagic = 0x07230203u;
	static constexpr size_t kSpirvHeaderWords = 5;
	static constexpr size_t kSpirvWordBytes = sizeof(uint32_t);
	static constexpr uint32_t kOpDecorate = 71;
	static constexpr uint32_t kOpSpecConstant = 50;
	static constexpr uint32_t kDecorationSpecId = 1;

	[[nodiscard]] static uint32_t find_spec_id_zero(std::span<const uint32_t> words);
	static void patch_spec_constant(std::vector<uint32_t>& words, uint32_t result_id, uint32_t value);

	std::vector<uint32_t> specialize(std::span<const unsigned char> spirv, uint32_t value) {
		NAB_ASSERT(!spirv.empty(), "SPIR-V bytecode must be non-empty");
		NAB_ASSERT(spirv.data() != nullptr, "SPIR-V bytecode pointer must be non-null");

		if (spirv.size() < kSpirvHeaderWords * kSpirvWordBytes || spirv.size() % kSpirvWordBytes != 0) { throw std::runtime_error("specialize: malformed SPIR-V module"); }
		std::vector<uint32_t> words(spirv.size() / kSpirvWordBytes);
		std::memcpy(words.data(), spirv.data(), words.size() * kSpirvWordBytes);
		NAB_ASSERT(words[0] == kSpirvMagic, "SPIR-V module must start with magic word");

		// Locate the result id decorated with SpecId 0, then overwrite its OpSpecConstant default.
		const uint32_t result_id = find_spec_id_zero(words);
		patch_spec_constant(words, result_id, value);

		NAB_ASSERT(words.size() == spirv.size() / kSpirvWordBytes, "patched SPIR-V word count must be preserved");
		return words;
	}

	// --- helpers ---

	static uint32_t find_spec_id_zero(std::span<const uint32_t> words) {
		NAB_ASSERT(words.size() >= kSpirvHeaderWords, "SPIR-V word span must include header");
		NAB_ASSERT(words[0] == kSpirvMagic, "SPIR-V header must begin with magic word");

		uint32_t result_id = 0;
		for (size_t i = kSpirvHeaderWords; i < words.size();) {
			const uint32_t word_count = words[i] >> 16;
			if (word_count == 0 || i + word_count > words.size()) { throw std::runtime_error("specialize: malformed SPIR-V instruction"); }
			const uint32_t opcode = words[i] & 0xffffu;
			if (opcode == kOpDecorate && word_count >= 4 && words[i + 2] == kDecorationSpecId && words[i + 3] == 0) { result_id = words[i + 1]; }
			i += word_count;
		}
		if (result_id == 0) { throw std::runtime_error("specialize: no SpecId 0 in the module"); }

		NAB_ASSERT(result_id != 0, "SpecId 0 must resolve to a non-zero result id");
		return result_id;
	}

	static void patch_spec_constant(std::vector<uint32_t>& words, uint32_t result_id, uint32_t value) {
		NAB_ASSERT(words.size() >= kSpirvHeaderWords, "SPIR-V buffer must include header");
		NAB_ASSERT(result_id != 0, "target specialization result id must be non-zero");

		for (size_t i = kSpirvHeaderWords; i < words.size();) {
			const uint32_t word_count = words[i] >> 16;
			if (word_count == 0 || i + word_count > words.size()) { throw std::runtime_error("specialize: malformed SPIR-V instruction"); }
			const uint32_t opcode = words[i] & 0xffffu;
			if (opcode == kOpSpecConstant && word_count >= 4 && words[i + 2] == result_id) {
				words[i + 3] = value;

				NAB_ASSERT(words[i + 3] == value, "patched specialization constant must hold new value");
				return;
			}
			i += word_count;
		}
		throw std::runtime_error("specialize: SpecId 0 is not an OpSpecConstant");
	}

} // namespace nab::nga
