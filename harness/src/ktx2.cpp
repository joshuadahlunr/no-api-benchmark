#include <nab/ktx2.h>

#include <nab/assert.h>

#include <zstd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nab::ktx2 {

	struct BlockExtent {
		uint32_t width = 1;
		uint32_t height = 1;
	};

	struct UncompressedFormatEntry {
		uint32_t vk_format = 0;
		uint32_t block_bytes = 0;
		bool srgb = false;
	};

	constexpr size_t kHeaderBytes = 12 + 9 * 4 + 4 * 4 + 2 * 8; // identifier, header, index
	constexpr size_t kLevelEntryBytes = 24;
	constexpr uint32_t kMaxLevelCount = 32;
	constexpr uint32_t kSupercompressionNone = 0;
	constexpr uint32_t kSupercompressionZstd = 2;

	static void validate_invariants(const FormatInfo& info);
	static void validate_invariants(const Image& image);
	[[nodiscard]] static std::optional<FormatInfo> lookup_uncompressed_format(uint32_t vk_format);
	template <typename Value> [[nodiscard]] static Value read_at(std::span<const uint8_t> file, size_t offset);
	[[nodiscard]] static std::vector<uint8_t> decode_level(std::span<const uint8_t> file, const std::string& name, const Image& image, uint32_t supercompression, uint32_t level);

	FormatInfo format_info(uint32_t vk_format) {
		// VkFormat values from vulkan_core.h; compressed runs pair UNORM and SRGB formats.
		if (vk_format >= 131 && vk_format <= 146) { // VK_FORMAT_BC1_RGB_UNORM_BLOCK .. VK_FORMAT_BC7_SRGB_BLOCK
			const bool eight_byte_block = vk_format <= 134 || vk_format == 139 || vk_format == 140; // BC1, BC4
			const bool srgb = vk_format == 132 || vk_format == 134 || vk_format == 136 || vk_format == 138 || vk_format == 146;
			const FormatInfo info { 4, 4, eight_byte_block ? 8u : 16u, true, srgb };

			validate_invariants(info);
			return info;
		}
		if (vk_format >= 147 && vk_format <= 156) { // VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK .. VK_FORMAT_EAC_R11G11_SNORM_BLOCK
			const bool eight_byte_block = vk_format <= 150 || vk_format == 153 || vk_format == 154; // ETC2 RGB8 and RGB8A1, EAC R11
			const bool srgb = vk_format == 148 || vk_format == 150 || vk_format == 152;
			const FormatInfo info { 4, 4, eight_byte_block ? 8u : 16u, true, srgb };

			validate_invariants(info);
			return info;
		}
		if (vk_format >= 157 && vk_format <= 184) { // VK_FORMAT_ASTC_4x4_UNORM_BLOCK .. VK_FORMAT_ASTC_12x12_SRGB_BLOCK
			constexpr std::array<BlockExtent, 14> kAstcExtents = { {
				{ 4, 4 },
				{ 5, 4 },
				{ 5, 5 },
				{ 6, 5 },
				{ 6, 6 },
				{ 8, 5 },
				{ 8, 6 },
				{ 8, 8 },
				{ 10, 5 },
				{ 10, 6 },
				{ 10, 8 },
				{ 10, 10 },
				{ 12, 10 },
				{ 12, 12 },
			} };
			static_assert(kAstcExtents.size() == (184 - 157 + 1) / 2);
			const uint32_t astc_offset = vk_format - 157;
			const BlockExtent extent = kAstcExtents[astc_offset / 2];
			const FormatInfo info { extent.width, extent.height, 16, true, astc_offset % 2 == 1 };

			validate_invariants(info);
			return info;
		}
		const std::optional<FormatInfo> uncompressed = lookup_uncompressed_format(vk_format);
		if (uncompressed.has_value()) {
			validate_invariants(*uncompressed);
			return *uncompressed;
		}
		throw std::runtime_error(std::format("KTX2: VkFormat {} is not one the harness knows", vk_format));
	}

	Image parse(std::span<const uint8_t> file, const std::string& name) {
		NAB_ASSERT(!name.empty(), "KTX2 source name must be non-empty");

		const auto fail = [&](std::string_view why) -> std::runtime_error { return std::runtime_error(std::format("{}: {}", name, why)); };

		constexpr uint8_t kIdentifier[12] = { 0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n' };
		if (file.size() < kHeaderBytes || std::memcmp(file.data(), kIdentifier, sizeof(kIdentifier)) != 0) { throw fail("not a KTX2 file"); }

		Image image;
		image.vk_format = read_at<uint32_t>(file, 12);
		image.width = read_at<uint32_t>(file, 20);
		image.height = std::max(read_at<uint32_t>(file, 24), 1u);
		image.depth = std::max(read_at<uint32_t>(file, 28), 1u);
		image.layers = std::max(read_at<uint32_t>(file, 32), 1u);
		image.faces = read_at<uint32_t>(file, 36);
		const uint32_t level_count = read_at<uint32_t>(file, 40);
		const uint32_t supercompression = read_at<uint32_t>(file, 44);

		if (image.vk_format == 0) { throw fail("Basis Universal (vkFormat 0) payloads are not supported; store a GPU format instead"); }
		if (supercompression != kSupercompressionNone && supercompression != kSupercompressionZstd) { throw fail(std::format("supercompression scheme {} is not supported (only none and Zstd)", supercompression)); }
		if (image.width == 0) { throw fail("width is 0"); }
		if (image.faces != 1 && image.faces != 6) { throw fail(std::format("{} faces; a KTX2 file has 1 or 6", image.faces)); }
		image.format = format_info(image.vk_format);
		// Level count 0 asks the reader to generate mips, which raw upload cannot do.
		if (level_count == 0) { throw fail("levelCount 0 (mips to be generated at load) is not supported"); }
		if (level_count > kMaxLevelCount) { throw fail("more than 32 levels"); }
		if (file.size() < kHeaderBytes + static_cast<size_t>(level_count) * kLevelEntryBytes) { throw fail("truncated level index"); }

		image.levels.resize(level_count);
		for (uint32_t level = 0; level < level_count; ++level) { image.levels[level] = decode_level(file, name, image, supercompression, level); }

		NAB_ASSERT(image.levels.size() == level_count, "parsed image must store every declared mip level");
		validate_invariants(image);
		return image;
	}

	Image read(const std::string& path) {
		NAB_ASSERT(!path.empty(), "KTX2 file path must be non-empty");

		std::ifstream input(path, std::ios::binary | std::ios::ate);
		if (!input) { throw std::runtime_error("cannot open " + path); }
		const std::streampos file_end = input.tellg();
		if (file_end < 0) { throw std::runtime_error("cannot read " + path); }
		std::vector<uint8_t> bytes(static_cast<size_t>(file_end));
		input.seekg(0);
		if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) { throw std::runtime_error("cannot read " + path); }
		Image image = parse(bytes, path);

		validate_invariants(image);
		return image;
	}

	// --- helpers ---

	static void validate_invariants(const FormatInfo& info) {
		NAB_ASSERT(info.block_width >= 1, "format block width must be at least 1");
		NAB_ASSERT(info.block_height >= 1, "format block height must be at least 1");
		NAB_ASSERT(info.block_bytes >= 1, "format block byte size must be at least 1");
	}

	static void validate_invariants(const Image& image) {
		NAB_ASSERT(image.vk_format != 0, "parsed KTX2 image must have a GPU VkFormat");
		NAB_ASSERT(image.width > 0, "parsed KTX2 image width must be positive");
		NAB_ASSERT(image.height > 0, "parsed KTX2 image height must be positive");
		NAB_ASSERT(image.depth > 0, "parsed KTX2 image depth must be positive");
		NAB_ASSERT(image.layers > 0, "parsed KTX2 image layer count must be positive");
		NAB_ASSERT(image.faces == 1 || image.faces == 6, "parsed KTX2 image must have 1 or 6 faces");
		NAB_ASSERT(!image.levels.empty(), "parsed KTX2 image must contain at least one mip level");
		NAB_ASSERT(image.format.block_width >= 1, "parsed KTX2 format block width must be at least 1");
		NAB_ASSERT(image.format.block_height >= 1, "parsed KTX2 format block height must be at least 1");
		NAB_ASSERT(image.format.block_bytes >= 1, "parsed KTX2 format block byte size must be at least 1");
	}

	static std::optional<FormatInfo> lookup_uncompressed_format(uint32_t vk_format) {
		constexpr std::array<UncompressedFormatEntry, 40> kUncompressedFormats = { {
			{ 9, 1, false },
			{ 10, 1, false },
			{ 13, 1, false },
			{ 14, 1, false },
			{ 15, 1, true },
			{ 16, 2, false },
			{ 17, 2, false },
			{ 20, 2, false },
			{ 21, 2, false },
			{ 22, 2, true },
			{ 37, 4, false },
			{ 38, 4, false },
			{ 41, 4, false },
			{ 42, 4, false },
			{ 43, 4, true },
			{ 44, 4, false },
			{ 50, 4, true },
			{ 64, 4, false },
			{ 70, 2, false },
			{ 74, 2, false },
			{ 76, 2, false },
			{ 77, 4, false },
			{ 81, 4, false },
			{ 83, 4, false },
			{ 91, 8, false },
			{ 92, 8, false },
			{ 95, 8, false },
			{ 96, 8, false },
			{ 97, 8, false },
			{ 98, 4, false },
			{ 99, 4, false },
			{ 100, 4, false },
			{ 101, 8, false },
			{ 102, 8, false },
			{ 103, 8, false },
			{ 107, 16, false },
			{ 108, 16, false },
			{ 109, 16, false },
			{ 122, 4, false },
			{ 123, 4, false },
		} };
		static_assert(kUncompressedFormats.size() == 40);

		for (const UncompressedFormatEntry& entry : kUncompressedFormats) {
			if (entry.vk_format == vk_format) {
				NAB_ASSERT(entry.block_bytes > 0, "uncompressed format byte size must be positive");
				return FormatInfo { 1, 1, entry.block_bytes, false, entry.srgb };
			}
		}
		return std::nullopt;
	}

	template <typename Value> static Value read_at(std::span<const uint8_t> file, size_t offset) {
		NAB_ASSERT(offset <= file.size(), "read offset must lie within file");
		NAB_ASSERT(sizeof(Value) <= file.size() - offset, "read range must fit within file");

		Value value { };
		std::memcpy(&value, file.data() + offset, sizeof(value));
		return value;
	}

	static std::vector<uint8_t> decode_level(std::span<const uint8_t> file, const std::string& name, const Image& image, uint32_t supercompression, uint32_t level) {
		NAB_ASSERT(!name.empty(), "KTX2 source name must be non-empty");
		NAB_ASSERT(level < image.levels.size(), "mip level index must be within image levels");
		NAB_ASSERT(supercompression == kSupercompressionNone || supercompression == kSupercompressionZstd, "supercompression scheme must be none or Zstd");

		const auto fail = [&](std::string_view why) -> std::runtime_error { return std::runtime_error(std::format("{}: {}", name, why)); };
		const size_t entry_offset = kHeaderBytes + static_cast<size_t>(level) * kLevelEntryBytes;
		const uint64_t offset = read_at<uint64_t>(file, entry_offset);
		const uint64_t length = read_at<uint64_t>(file, entry_offset + 8);
		const uint64_t unpacked = read_at<uint64_t>(file, entry_offset + 16);
		if (offset > file.size() || length > file.size() - offset) { throw fail(std::format("level {} lies outside the file", level)); }

		const FormatInfo& format = image.format;
		const uint64_t blocks_x = (image.level_width(level) + format.block_width - 1) / format.block_width;
		const uint64_t blocks_y = (image.level_height(level) + format.block_height - 1) / format.block_height;
		const uint64_t level_depth = std::max(image.depth >> level, 1u);
		const uint64_t expected = blocks_x * blocks_y * format.block_bytes * level_depth * image.layers * image.faces;
		if (unpacked != expected) { throw fail(std::format("level {} holds {} bytes, but its size and format make {}", level, unpacked, expected)); }

		std::vector<uint8_t> output(expected);
		if (supercompression == kSupercompressionNone) {
			if (length != expected) { throw fail(std::format("level {} is {} bytes, expected {}", level, length, expected)); }
			std::memcpy(output.data(), file.data() + offset, expected);
		} else {
			const size_t decoded_bytes = ZSTD_decompress(output.data(), output.size(), file.data() + offset, length);
			if (ZSTD_isError(decoded_bytes)) { throw fail(std::format("level {}: Zstd: {}", level, ZSTD_getErrorName(decoded_bytes))); }
			if (decoded_bytes != expected) { throw fail(std::format("level {} unpacks to {} bytes, expected {}", level, decoded_bytes, expected)); }
		}

		NAB_ASSERT(output.size() == expected, "decoded mip level size must match expected byte count");
		return output;
	}

} // namespace nab::ktx2
