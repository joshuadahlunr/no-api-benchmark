#pragma once

#include <nab/assert.h>
#include <nab/harness.h>

#include "verify.h"

#include <cstddef>
#include <cstdint>
#include <format>
#include <string>

namespace nab {

	/// Requires every pixel to equal the packed RGBA8 value `expected_at(x, y)`.
	template <typename ExpectedAt> [[nodiscard]] VerifyResult compare_image(const Image& image, uint32_t width, uint32_t height, const ExpectedAt& expected_at) {
		NAB_ASSERT(width > 0, "expected image width must be positive");
		NAB_ASSERT(height > 0, "expected image height must be positive");

		if (image.width != width || image.height != height) { return { false, std::format("render target is {}x{}, expected {}x{}", image.width, image.height, width, height) }; }
		NAB_ASSERT(image.rgba.size() == static_cast<size_t>(width) * height * 4, "RGBA byte buffer must match render target dimensions");
		uint64_t mismatches = 0;
		std::string first_mismatch;
		for (uint32_t py = 0; py < height; ++py) {
			for (uint32_t px = 0; px < width; ++px) {
				const uint8_t* pixel = &image.rgba[(static_cast<size_t>(py) * width + px) * 4];
				const uint32_t actual = static_cast<uint32_t>(pixel[0]) | (static_cast<uint32_t>(pixel[1]) << 8) | (static_cast<uint32_t>(pixel[2]) << 16) | (static_cast<uint32_t>(pixel[3]) << 24);
				const uint32_t expected = expected_at(px, py);
				if (actual != expected) {
					if (mismatches == 0) { first_mismatch = std::format("first at ({}, {}): got {:08x}, expected {:08x}", px, py, actual, expected); }
					++mismatches;
				}
			}
		}
		const uint64_t total_pixels = static_cast<uint64_t>(width) * height;
		if (mismatches > 0) { return { false, std::format("{} of {} pixels wrong; {}", mismatches, total_pixels, first_mismatch) }; }
		return { true, std::format("all {} pixels match", total_pixels) };
	}

} // namespace nab
