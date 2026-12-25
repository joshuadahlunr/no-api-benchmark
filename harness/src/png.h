#pragma once

#include <nab/harness.h>

#include <cstdint>
#include <optional>
#include <string>

namespace nab {

	/// Decodes an image file as RGBA8, or returns nullopt when it is missing or unreadable.
	[[nodiscard]] std::optional<Image> load_png(const std::string& path);

	/// Writes an RGBA8 image for `--dump-image` and throws std::runtime_error on failure.
	void write_png(const std::string& path, const Image& image);

	/// Returns the committed reference path for a raster scene.
	[[nodiscard]] std::string raster_reference_path(const std::string& test, uint32_t height, uint32_t samples);

} // namespace nab
