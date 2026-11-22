#include "verify.h"

#include <nab/tests/drawcalls.h>

namespace nab {

VerifyResult verify(const std::string& test, const Params& params, const Image& image) {
	if(test == drawcalls::kName) return verify_drawcalls(params, image);
	return {false, "no verifier for test '" + test + "'"};
}

}  // namespace nab
