#pragma once
/// Decoding of Vulkan's packed version and timestamp fields, shared by every backend that reports DeviceInfo from a Vulkan device.
/// Takes plain integers so backends whose Vulkan loaders conflict can all include it.

#include <cstdint>
#include <format>
#include <string>

namespace nab::vkinfo {

	inline constexpr uint32_t kNvidiaVendorId = 0x10DEu;
	inline constexpr uint32_t kIntelVendorId = 0x8086u;

	// Formats a version packed by VK_MAKE_API_VERSION as major.minor.patch.
	[[nodiscard]] inline std::string version_string(uint32_t packed_version) { return std::format("{}.{}.{}", (packed_version >> 22) & 0x7fu, (packed_version >> 12) & 0x3ffu, packed_version & 0xfffu); }

	// Decodes vendor-specific Vulkan driverVersion bit layouts.
	[[nodiscard]] inline std::string driver_version_string(uint32_t vendor_id, uint32_t driver_version) {
		if (vendor_id == kNvidiaVendorId) {
			// NVIDIA encodes driver versions as 10.8.8.6 bits.
			return std::format("{}.{}.{}.{}", driver_version >> 22, (driver_version >> 14) & 0xffu, (driver_version >> 6) & 0xffu, driver_version & 0x3fu);
		}
#if defined(_WIN32)
		if (vendor_id == kIntelVendorId) {
			// Intel on Windows encodes driver versions as 18.14 bits.
			return std::format("{}.{}", driver_version >> 14, driver_version & 0x3fffu);
		}
#endif
		return version_string(driver_version);
	}

	// Returns the mask of meaningful timestamp bits, or zero when the queue has no timestamps.
	[[nodiscard]] inline uint64_t timestamp_mask(uint32_t valid_bits) {
		if (valid_bits >= 64) { return ~0ull; }
		return (1ull << valid_bits) - 1;
	}

} // namespace nab::vkinfo
