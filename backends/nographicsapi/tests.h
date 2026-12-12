#pragma once

#include "context.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace nab::nga {

	[[nodiscard]] std::unique_ptr<Test> create_drawcalls(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_compute(Context& context, const std::string& test, const Params& params); // dispatch_chain, kernels, cornell, gpt2
	[[nodiscard]] std::unique_ptr<Test> create_binding_changes(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_create_destroy(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_transfer(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_postprocess(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_pipeline_create(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_sponza(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_bistro(Context& context, const Params& params);

	/// Patches the default value of the OpSpecConstant decorated with SpecId 0 in a SPIR-V module.
	/// Because NoGraphicsAPI PSO creation accepts no specialization map, patching the default lets the driver compile the specialized constant directly.
	[[nodiscard]] std::vector<uint32_t> specialize(std::span<const unsigned char> spirv, uint32_t value);

} // namespace nab::nga
