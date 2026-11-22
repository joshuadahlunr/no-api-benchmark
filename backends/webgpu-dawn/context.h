#pragma once

#include <wgpu_device.h>

#include <memory>

namespace nab::dawn {

std::unique_ptr<Test> create_drawcalls(wgpudev::Device& device, const Params& params);

}  // namespace nab::dawn
