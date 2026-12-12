#pragma once
/// KTX2 textures (https://registry.khronos.org/KTX/specs/2.0/ktxspec.v2.html) read into memory with every mip level as a tightly packed block of bytes, ready to copy into a texture as is.
///
/// Supercompression may be none or Zstd.
/// Basis Universal payloads (BasisLZ, or UASTC with vkFormat 0) are rejected rather than transcoded so every backend samples the same compressed blocks.

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace nab::ktx2 {

	// Per-block layout for a VkFormat; uncompressed formats use 1x1 blocks of one texel.
	struct FormatInfo {
		uint32_t block_width = 1;
		uint32_t block_height = 1;
		uint32_t block_bytes = 0;
		bool compressed = false;
		bool srgb = false;
	};

	/// Returns block metadata for a known VkFormat (BC, ETC2/EAC, ASTC, and common 8/16/32-bit color formats).
	/// Throws std::runtime_error for unknown formats.
	[[nodiscard]] FormatInfo format_info(uint32_t vk_format);

	struct Image {
		uint32_t vk_format = 0; // the VkFormat value, which is how KTX2 names its formats
		FormatInfo format;
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t depth = 1;
		uint32_t layers = 1; // 1 for a file that is not an array
		uint32_t faces = 1;
		/// levels[0] is the full-size image.
		/// Each level stores ceil(width / block_width) x ceil(height / block_height) blocks per layer, face, and depth slice.
		std::vector<std::vector<uint8_t>> levels;

		[[nodiscard]] uint32_t level_width(uint32_t level) const { return std::max(width >> level, 1u); }
		[[nodiscard]] uint32_t level_height(uint32_t level) const { return std::max(height >> level, 1u); }
	};

	// Both throw std::runtime_error naming the file for anything malformed or unsupported.
	[[nodiscard]] Image parse(std::span<const uint8_t> file, const std::string& name = "KTX2 data");
	[[nodiscard]] Image read(const std::string& path);

} // namespace nab::ktx2
