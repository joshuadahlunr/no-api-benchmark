#pragma once
// Factory entry points for every test implemented by the raw Vulkan backend.

#include "context.h"

#include <memory>
#include <string>

namespace nab::vk {

	[[nodiscard]] std::unique_ptr<Test> create_drawcalls(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_compute(Context& context, const std::string& test, const Params& params); // dispatch_chain and kernels
	[[nodiscard]] std::unique_ptr<Test> create_binding_changes(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_create_destroy(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_transfer(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_postprocess(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_pipeline_create(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_sponza(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_bistro(Context& context, const Params& params);

} // namespace nab::vk
