#pragma once
// Helpers shared by the test definitions (nab/tests/*.h) and their verifiers.

#include <nab/harness.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace nab {

// lowbias32 (Chris Wellons). The same function is nabHash in shaders/common/nab_common.slang, so
// shaders and verifiers derive identical data from an index.
inline uint32_t hash32(uint32_t x) {
	x += 0x9e3779b9u;
	x ^= x >> 16; x *= 0x7feb352du;
	x ^= x >> 15; x *= 0x846ca68bu;
	x ^= x >> 16;
	return x;
}

// Tests whose result is a buffer rather than a render target hand it back through readback() as a
// one-row Image of raw bytes: width is the size in 32-bit words, height 1.
inline Image words_image(const void* data, size_t bytes) {
	Image out;
	out.width = (uint32_t)(bytes / 4);
	out.height = 1;
	out.rgba.resize(bytes);
	std::memcpy(out.rgba.data(), data, bytes);
	return out;
}

inline std::vector<uint32_t> image_words(const Image& image) {
	std::vector<uint32_t> out(image.rgba.size() / 4);
	std::memcpy(out.data(), image.rgba.data(), out.size() * 4);
	return out;
}

// Parameter value that has to be one of a fixed set
std::string param_choice(const Params& params, const std::string& key, const std::string& fallback,
	std::initializer_list<const char*> choices);
int64_t param_range(const Params& params, const std::string& key, int64_t fallback, int64_t lo, int64_t hi);

}  // namespace nab
