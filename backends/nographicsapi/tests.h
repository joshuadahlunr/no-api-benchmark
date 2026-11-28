#pragma once
#include "context.h"

#include <memory>
#include <span>
#include <vector>
#include <string>

namespace nab::nga {

std::unique_ptr<Test> create_drawcalls(Context& ctx, const Params& params);
std::unique_ptr<Test> create_compute(Context& ctx, const std::string& test, const Params& params);  // dispatch_chain, kernels, cornell, gpt2
std::unique_ptr<Test> create_binding_changes(Context& ctx, const Params& params);
std::unique_ptr<Test> create_create_destroy(Context& ctx, const Params& params);
std::unique_ptr<Test> create_transfer(Context& ctx, const Params& params);
std::unique_ptr<Test> create_postprocess(Context& ctx, const Params& params);
std::unique_ptr<Test> create_pipeline_create(Context& ctx, const Params& params);
std::unique_ptr<Test> create_sponza(Context& ctx, const Params& params);
std::unique_ptr<Test> create_bistro(Context& ctx, const Params& params);

// Sets the default value of the first OpSpecConstant (constant_id 0) in a SPIR-V module.
// NoGraphicsAPI's PSO creation takes no specialization data, so a specialized pipeline is the
// module with the default patched, which the driver compiles as it would the specialization.
std::vector<uint32_t> specialize(std::span<const unsigned char> spirv, uint32_t value);

}  // namespace nab::nga
