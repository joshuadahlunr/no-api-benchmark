#pragma once
// Helpers shared by the test definitions and their verifiers.

#include <nab/harness.h>

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace nab {

	/// lowbias32 (Chris Wellons).
	/// Matches nabHash in shaders/common/nab_common.slang so shaders and verifiers derive identical values.
	[[nodiscard]] inline uint32_t hash32(uint32_t value) {
		value += 0x9e3779b9u;
		value ^= value >> 16;
		value *= 0x7feb352du;
		value ^= value >> 15;
		value *= 0x846ca68bu;
		value ^= value >> 16;
		return value;
	}

	/// Packs raw 32-bit buffer bytes into a one-row Image for readback().
	/// Width equals the number of 32-bit words and height is 1.
	[[nodiscard]] inline Image words_image(const void* data, size_t bytes) {
		NAB_ASSERT(bytes % 4 == 0, "word image byte count must be a multiple of 4");
		NAB_ASSERT(bytes == 0 || data != nullptr, "non-empty word image requires valid data");

		Image image;
		image.width = static_cast<uint32_t>(bytes / 4);
		image.height = 1;
		image.rgba.resize(bytes);
		if (bytes > 0) std::memcpy(image.rgba.data(), data, bytes);
		return image;
	}

	[[nodiscard]] inline std::vector<uint32_t> image_words(const Image& image) {
		NAB_ASSERT(image.rgba.size() % 4 == 0, "image buffer size must be a multiple of 4");

		std::vector<uint32_t> words(image.rgba.size() / 4);
		if (!words.empty()) std::memcpy(words.data(), image.rgba.data(), words.size() * 4);
		return words;
	}

	// Parameter value validated against a fixed set of choices.
	[[nodiscard]] std::string param_choice(const Params& params, const std::string& key, const std::string& fallback, std::initializer_list<const char*> choices);
	[[nodiscard]] int64_t param_range(const Params& params, const std::string& key, int64_t fallback, int64_t minimum, int64_t maximum);

} // namespace nab
