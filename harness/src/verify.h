#pragma once
#include <nab/harness.h>

#include <string>

namespace nab {

struct VerifyResult {
	bool ok = false;
	std::string detail;
};

// Checks a test's final render target against what its parameters say it should contain.
// The same verifier is used for every backend.
// `reference` is another backend's image of the same configuration, for the tests verified that way
// (see sponza.h); the others ignore it.
VerifyResult verify(const std::string& test, const Params& params, const Image& image, const Image* reference = nullptr);

VerifyResult verify_drawcalls(const Params& params, const Image& image);
VerifyResult verify_dispatch_chain(const Params& params, const Image& image);
VerifyResult verify_binding_changes(const Params& params, const Image& image);
VerifyResult verify_create_destroy(const Params& params, const Image& image);
VerifyResult verify_transfer(const Params& params, const Image& image);
VerifyResult verify_postprocess(const Params& params, const Image& image);
VerifyResult verify_pipeline_create(const Params& params, const Image& image);
VerifyResult verify_sponza(const Params& params, const Image& image, const Image* reference);
VerifyResult verify_bistro(const Params& params, const Image& image, const Image* reference);
// PSNR against `reference`, or against tests/reference/<test>-<height>.png when there is none
VerifyResult verify_raster_reference(const std::string& test, const Image& image, const Image* reference, uint32_t height);
VerifyResult verify_cornell(const Params& params, const Image& image);
VerifyResult verify_gpt2(const Params& params, const Image& image);
VerifyResult verify_kernel(const std::string& test, const Params& params, const Image& image);

}  // namespace nab
