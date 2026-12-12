#include "verify.h"

#include <nab/assert.h>
#include <nab/tests/binding_changes.h>
#include <nab/tests/bistro.h>
#include <nab/tests/cornell.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/dispatch_chain.h>
#include <nab/tests/drawcalls.h>
#include <nab/tests/gpt2.h>
#include <nab/tests/kernels.h>
#include <nab/tests/pipeline_create.h>
#include <nab/tests/postprocess.h>
#include <nab/tests/sponza.h>
#include <nab/tests/transfer.h>

namespace nab {

	VerifyResult verify(const std::string& test, const Params& params, const Image& image, const Image* reference) {
		NAB_ASSERT(!test.empty(), "test name must be non-empty");
		NAB_ASSERT(image.rgba.size() == static_cast<size_t>(image.width) * image.height * 4, "image bytes must match RGBA8 dimensions");
		NAB_ASSERT(reference == nullptr || reference->rgba.size() == static_cast<size_t>(reference->width) * reference->height * 4, "reference bytes must match RGBA8 dimensions");

		if (test == drawcalls::kName) { return verify_drawcalls(params, image); }
		if (test == dispatch_chain::kName) { return verify_dispatch_chain(params, image); }
		if (test == binding_changes::kName) { return verify_binding_changes(params, image); }
		if (test == create_destroy::kName) { return verify_create_destroy(params, image); }
		if (test == transfer::kName) { return verify_transfer(params, image); }
		if (test == postprocess::kName) { return verify_postprocess(params, image); }
		if (test == pipeline_create::kName) { return verify_pipeline_create(params, image); }
		if (test == sponza::kName) { return verify_sponza(params, image, reference); }
		if (test == bistro::kName) { return verify_bistro(params, image, reference); }
		if (test == cornell::kName) { return verify_cornell(params, image); }
		if (test == gpt2::kName) { return verify_gpt2(params, image); }
		if (kernels::is_kernel(test)) { return verify_kernel(test, params, image); }
		return { false, "no verifier for test '" + test + "'" };
	}

} // namespace nab
