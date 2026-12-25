#include "png.h"

#include <nab/assert.h>

#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <cstddef>
#include <format>
#include <stdexcept>
#include <vector>

namespace nab {

	std::optional<Image> load_png(const std::string& path) {
		NAB_ASSERT(!path.empty(), "PNG path must be non-empty");

		int width = 0;
		int height = 0;
		int channels = 0;
		stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels, 4);
		if (pixels == nullptr) { return std::nullopt; }
		NAB_DEFER(stbi_image_free(pixels));
		NAB_ASSERT(width > 0, "decoded PNG width must be positive");
		NAB_ASSERT(height > 0, "decoded PNG height must be positive");

		const size_t byte_count = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
		return Image { static_cast<uint32_t>(width), static_cast<uint32_t>(height), std::vector<uint8_t>(pixels, pixels + byte_count) };
	}

	void write_png(const std::string& path, const Image& image) {
		NAB_ASSERT(!path.empty(), "PNG path must be non-empty");
		NAB_ASSERT(image.rgba.size() == static_cast<size_t>(image.width) * image.height * 4, "image bytes must match RGBA8 dimensions");

		const int wrote = stbi_write_png(path.c_str(), static_cast<int>(image.width), static_cast<int>(image.height), 4, image.rgba.data(), static_cast<int>(image.width * 4));
		if (wrote == 0) { throw std::runtime_error("cannot write --dump-image " + path); }
	}

	std::string raster_reference_path(const std::string& test, uint32_t height, uint32_t samples) {
		NAB_ASSERT(!test.empty(), "test name must not be empty");
		NAB_ASSERT(height > 0, "reference height must be positive");
		NAB_ASSERT(samples > 0, "reference sample count must be positive");

		// 4x MSAA references omit a suffix while other sample counts append -<N>x.
		const std::string suffix = samples == 4 ? "" : std::format("-{}x", samples);
		return std::format("{}/tests/reference/{}-{}{}.png", NAB_SOURCE_DIR, test, height, suffix);
	}

} // namespace nab
