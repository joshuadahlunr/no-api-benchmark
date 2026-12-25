#pragma once

#include <nab/harness.h>

#include <cstdint>
#include <string>

namespace nab {

	struct VerifyResult {
		bool ok = false;
		std::string detail;
	};

	/// Checks a test's final render target against what its parameters say it should contain.
	/// The same verifier is used for every backend.
	/// `reference` is another backend's image of the same configuration for tests verified that way (see sponza.h); other tests ignore it.
	[[nodiscard]] VerifyResult verify(const std::string& test, const Params& params, const Image& image, const Image* reference = nullptr);

	[[nodiscard]] VerifyResult verify_drawcalls(const Params& params, const Image& image);
	[[nodiscard]] VerifyResult verify_dispatch_chain(const Params& params, const Image& image);
	[[nodiscard]] VerifyResult verify_binding_changes(const Params& params, const Image& image);
	[[nodiscard]] VerifyResult verify_create_destroy(const Params& params, const Image& image);
	[[nodiscard]] VerifyResult verify_transfer(const Params& params, const Image& image);
	[[nodiscard]] VerifyResult verify_postprocess(const Params& params, const Image& image);
	[[nodiscard]] VerifyResult verify_pipeline_create(const Params& params, const Image& image);
	[[nodiscard]] VerifyResult verify_sponza(const Params& params, const Image& image, const Image* reference);
	[[nodiscard]] VerifyResult verify_bistro(const Params& params, const Image& image, const Image* reference);
	// Compares PSNR against reference, or against the committed raster_reference_path when reference is null.
	[[nodiscard]] VerifyResult verify_raster_reference(const std::string& test, const Image& image, const Image* reference, uint32_t height, uint32_t samples);
	[[nodiscard]] VerifyResult verify_cornell(const Params& params, const Image& image);
	[[nodiscard]] VerifyResult verify_gpt2(const Params& params, const Image& image);
	[[nodiscard]] VerifyResult verify_kernel(const std::string& test, const Params& params, const Image& image);

} // namespace nab
