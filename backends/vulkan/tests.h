#pragma once
#include "context.h"

#include <memory>

namespace nab::vk {

std::unique_ptr<Test> create_drawcalls(Context& ctx, const Params& params);

}  // namespace nab::vk
