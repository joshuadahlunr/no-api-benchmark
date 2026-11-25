#pragma once
#include "context.h"

#include <memory>
#include <string>

namespace nab::lvkb {

std::unique_ptr<Test> create_drawcalls(Context& ctx, const Params& params);
std::unique_ptr<Test> create_compute(Context& ctx, const std::string& test, const Params& params);  // dispatch_chain, kernels
std::unique_ptr<Test> create_binding_changes(Context& ctx, const Params& params);
std::unique_ptr<Test> create_create_destroy(Context& ctx, const Params& params);
std::unique_ptr<Test> create_transfer(Context& ctx, const Params& params);
std::unique_ptr<Test> create_postprocess(Context& ctx, const Params& params);
std::unique_ptr<Test> create_pipeline_create(Context& ctx, const Params& params);
std::unique_ptr<Test> create_sponza(Context& ctx, const Params& params);
std::unique_ptr<Test> create_bistro(Context& ctx, const Params& params);

// The drawcalls grid's vertex layout: one float2 corner per vertex, binding 0
lvk::VertexInput grid_vertex_input();

}  // namespace nab::lvkb
