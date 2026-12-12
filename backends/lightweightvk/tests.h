#pragma once
/// Factory declarations for LightweightVK benchmark tests and shared vertex layout helpers.

#include "context.h"

#include <memory>
#include <string>

namespace nab::lvkb {

	[[nodiscard]] std::unique_ptr<Test> create_drawcalls(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_compute(Context& context, const std::string& test, const Params& params); // dispatch_chain, kernels
	[[nodiscard]] std::unique_ptr<Test> create_binding_changes(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_create_destroy(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_transfer(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_postprocess(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_pipeline_create(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_sponza(Context& context, const Params& params);
	[[nodiscard]] std::unique_ptr<Test> create_bistro(Context& context, const Params& params);

	// Drawcalls grid vertex layout with one float2 corner per vertex at binding 0.
	[[nodiscard]] lvk::VertexInput grid_vertex_input();

} // namespace nab::lvkb
