#include <nab/ktx2.h>

#include <zstd.h>

#include <algorithm>
#include <cstring>
#include <format>
#include <fstream>
#include <stdexcept>

namespace nab::ktx2 {

FormatInfo format_info(uint32_t f) {
	// VkFormat values from vulkan_core.h; the compressed ones are contiguous runs of UNORM/SRGB pairs
	if(f >= 131 && f <= 146) {  // VK_FORMAT_BC1_RGB_UNORM_BLOCK .. VK_FORMAT_BC7_SRGB_BLOCK
		bool eight = f <= 134 || f == 139 || f == 140;  // BC1, BC4
		bool srgb = f == 132 || f == 134 || f == 136 || f == 138 || f == 146;
		return {4, 4, eight ? 8u : 16u, true, srgb};
	}
	if(f >= 147 && f <= 156) {  // VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK .. VK_FORMAT_EAC_R11G11_SNORM_BLOCK
		bool eight = f <= 150 || f == 153 || f == 154;  // ETC2 RGB8 and RGB8A1, EAC R11
		bool srgb = f == 148 || f == 150 || f == 152;
		return {4, 4, eight ? 8u : 16u, true, srgb};
	}
	if(f >= 157 && f <= 184) {  // VK_FORMAT_ASTC_4x4_UNORM_BLOCK .. VK_FORMAT_ASTC_12x12_SRGB_BLOCK
		constexpr uint32_t extents[14][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {8, 5}, {8, 6}, {8, 8}, {10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12}};
		auto [w, h] = extents[(f - 157) / 2];
		return {w, h, 16, true, (f - 157) % 2 == 1};
	}
	switch(f) {
	case 9: case 10: case 13: case 14: return {1, 1, 1};                    // R8 UNORM, SNORM, UINT, SINT
	case 15: return {1, 1, 1, false, true};                                // R8 SRGB
	case 16: case 17: case 20: case 21: case 70: case 74: case 76: return {1, 1, 2};  // R8G8, R16
	case 22: return {1, 1, 2, false, true};                                // R8G8 SRGB
	case 37: case 38: case 41: case 42: case 44: return {1, 1, 4};         // R8G8B8A8, B8G8R8A8 UNORM
	case 43: case 50: return {1, 1, 4, false, true};                       // R8G8B8A8, B8G8R8A8 SRGB
	case 64: case 122: case 123: return {1, 1, 4};                         // A2B10G10R10, B10G11R11, E5B9G9R9
	case 77: case 81: case 83: return {1, 1, 4};                           // R16G16 UNORM, UINT, SFLOAT
	case 98: case 99: case 100: return {1, 1, 4};                          // R32 UINT, SINT, SFLOAT
	case 91: case 92: case 95: case 96: case 97: return {1, 1, 8};         // R16G16B16A16
	case 101: case 102: case 103: return {1, 1, 8};                        // R32G32
	case 107: case 108: case 109: return {1, 1, 16};                       // R32G32B32A32
	}
	throw std::runtime_error(std::format("KTX2: VkFormat {} is not one the harness knows", f));
}

namespace {

template<typename T>
T read_at(std::span<const uint8_t> file, size_t offset) {
	T value;
	std::memcpy(&value, file.data() + offset, sizeof value);
	return value;
}

}  // namespace

Image parse(std::span<const uint8_t> file, const std::string& name) {
	auto fail = [&](std::string_view why) -> std::runtime_error { return std::runtime_error(std::format("{}: {}", name, why)); };

	constexpr uint8_t identifier[12] = {0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n'};
	constexpr size_t header_bytes = 12 + 9 * 4 + 4 * 4 + 2 * 8;  // identifier, header, index
	if(file.size() < header_bytes || std::memcmp(file.data(), identifier, sizeof identifier) != 0) throw fail("not a KTX2 file");

	Image image;
	image.vk_format = read_at<uint32_t>(file, 12);
	image.width = read_at<uint32_t>(file, 20);
	image.height = std::max(read_at<uint32_t>(file, 24), 1u);
	image.depth = std::max(read_at<uint32_t>(file, 28), 1u);
	image.layers = std::max(read_at<uint32_t>(file, 32), 1u);
	image.faces = read_at<uint32_t>(file, 36);
	uint32_t level_count = read_at<uint32_t>(file, 40);
	uint32_t supercompression = read_at<uint32_t>(file, 44);

	if(image.vk_format == 0) throw fail("Basis Universal (vkFormat 0) payloads are not supported; store a GPU format instead");
	if(supercompression != 0 && supercompression != 2)
		throw fail(std::format("supercompression scheme {} is not supported (only none and Zstd)", supercompression));
	if(image.width == 0) throw fail("width is 0");
	if(image.faces != 1 && image.faces != 6) throw fail(std::format("{} faces; a KTX2 file has 1 or 6", image.faces));
	image.format = format_info(image.vk_format);
	// 0 asks the reader to make the mips, which uploading the bytes as they are can't do
	if(level_count == 0) throw fail("levelCount 0 (mips to be generated at load) is not supported");
	if(level_count > 32) throw fail("more than 32 levels");

	const size_t index = header_bytes;
	if(file.size() < index + size_t(level_count) * 24) throw fail("truncated level index");

	image.levels.resize(level_count);
	for(uint32_t level = 0; level < level_count; ++level) {
		uint64_t offset = read_at<uint64_t>(file, index + level * 24);
		uint64_t length = read_at<uint64_t>(file, index + level * 24 + 8);
		uint64_t unpacked = read_at<uint64_t>(file, index + level * 24 + 16);
		if(offset > file.size() || length > file.size() - offset) throw fail(std::format("level {} lies outside the file", level));

		const FormatInfo& f = image.format;
		uint64_t blocks_x = (image.level_width(level) + f.block_width - 1) / f.block_width;
		uint64_t blocks_y = (image.level_height(level) + f.block_height - 1) / f.block_height;
		uint64_t expected = blocks_x * blocks_y * f.block_bytes * std::max(image.depth >> level, 1u) * image.layers * image.faces;
		if(unpacked != expected) throw fail(std::format("level {} holds {} bytes, but its size and format make {}", level, unpacked, expected));

		auto& out = image.levels[level];
		out.resize(expected);
		if(supercompression == 0) {
			if(length != expected) throw fail(std::format("level {} is {} bytes, expected {}", level, length, expected));
			std::memcpy(out.data(), file.data() + offset, expected);
		} else {
			size_t got = ZSTD_decompress(out.data(), out.size(), file.data() + offset, length);
			if(ZSTD_isError(got)) throw fail(std::format("level {}: Zstd: {}", level, ZSTD_getErrorName(got)));
			if(got != expected) throw fail(std::format("level {} unpacks to {} bytes, expected {}", level, got, expected));
		}
	}
	return image;
}

Image read(const std::string& path) {
	std::ifstream in(path, std::ios::binary | std::ios::ate);
	if(!in) throw std::runtime_error("cannot open " + path);
	std::vector<uint8_t> bytes(size_t(in.tellg()));
	in.seekg(0);
	if(!in.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()))) throw std::runtime_error("cannot read " + path);
	return parse(bytes, path);
}

}  // namespace nab::ktx2
