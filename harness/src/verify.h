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
VerifyResult verify(const std::string& test, const Params& params, const Image& image);

VerifyResult verify_drawcalls(const Params& params, const Image& image);

}  // namespace nab
