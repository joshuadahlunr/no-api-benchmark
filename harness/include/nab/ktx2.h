#pragma once
// KTX2 textures (https://registry.khronos.org/KTX/specs/2.0/ktxspec.v2.html) read into memory with
// every mip level as its own tightly packed block of bytes, ready to copy into a texture as is.
//
// Supercompression may be none or Zstd. Basis Universal payloads (BasisLZ, or UASTC with vkFormat
// 0) are rejected rather than transcoded: the harness uploads exactly the bytes in the file, so
// every backend samples the same compressed blocks.

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace nab::ktx2 {

// What a VkFormat stores per block; uncompressed formats have 1x1 blocks of one texel
struct FormatInfo {
	uint32_t block_width = 1, block_height = 1, block_bytes = 0;
	bool compressed = false, srgb = false;
};

// Throws std::runtime_error for a format the harness doesn't know: every BC, ETC2/EAC and ASTC
// format, and the common 8, 16 and 32 bit color ones, are known
FormatInfo format_info(uint32_t vk_format);

struct Image {
	uint32_t vk_format = 0;  // the VkFormat value, which is how KTX2 names its formats
	FormatInfo format;
	uint32_t width = 0, height = 0, depth = 1;
	uint32_t layers = 1, faces = 1;  // layers is 1 for a file that isn't an array
	// levels[0] is the full size image. Each holds, for every layer then face then depth slice,
	// ceil(width / block width) x ceil(height / block height) blocks in rows.
	std::vector<std::vector<uint8_t>> levels;

	uint32_t level_width(uint32_t level) const { return std::max(width >> level, 1u); }
	uint32_t level_height(uint32_t level) const { return std::max(height >> level, 1u); }
};

// Both throw std::runtime_error, naming the file, for anything malformed or unsupported
Image parse(std::span<const uint8_t> file, const std::string& name = "KTX2 data");
Image read(const std::string& path);

}  // namespace nab::ktx2
