#pragma once
// Cornell box, rendered by a compute path tracer with a software BVH (the same Slang kernel on every
// backend: pathTraceKernel in shaders/common/kernels_common.slang). It runs from the shared dispatch
// list (nab/tests/compute_plan.h) as one 16x16-workgroup dispatch per frame.
//
// The scene is the classic box (white floor, ceiling and back wall, red left wall, green right wall,
// a square area light just below the ceiling, a tall rotated box) with an icosphere in place of the
// short box. `detail` subdivides the icosphere, so the triangle count, and with it the depth of the
// BVH every ray walks, ranges from a few dozen to ~80k triangles.
//
// Each frame renders the same image from the same seeds: `spp` paths per pixel of up to `bounces`
// diffuse bounces, with next-event estimation towards the light. The verifier renders it again on
// the CPU with the same code and compares by PSNR; bit-exact agreement isn't possible, as tiny
// floating-point differences send the odd path a different way.
//
// Buffers, all 32-bit words:
//   BVH nodes, kNodeWords each: bmin.xyz, a, bmax.xyz, count. count == 0: interior node whose
//     children are nodes a and a + 1; otherwise a leaf of triangles a .. a + count - 1.
//   triangles, kTriWords each: v0.xyz, material, e1.xyz, 0, e2.xyz, 0 (e1 = v1 - v0, e2 = v2 - v0)
//   output: size * size packed RGBA8 (nabPackColor), row 0 at the top

#include <nab/tests/common.h>

#include <array>

namespace nab::cornell {

inline constexpr const char* kName = "cornell";

inline constexpr uint32_t kNodeWords = 8;
inline constexpr uint32_t kTriWords = 12;
inline constexpr uint32_t kStack = 32;  // traversal stack entries in the kernel

// Materials, as in ptAlbedo in kernels_common.slang
enum Material : uint32_t { kWhite = 0, kRed = 1, kGreen = 2, kLight = 3, kBlue = 4 };

struct Config {
	uint32_t detail = 0;   // icosphere subdivision level
	uint32_t size = 0;     // the image is size x size, a multiple of 16
	uint32_t spp = 0;
	uint32_t bounces = 0;
};

// detail (default 4, 0..7), size (default 512), spp (default 4), bounces (default 4, 1..16)
Config parse(const Params& params);

struct Scene {
	std::vector<uint32_t> nodes;
	std::vector<uint32_t> triangles;
	uint32_t triangle_count = 0, node_count = 0, depth = 0;
};

// Builds the scene and its BVH (binned SAH), deterministic in detail
Scene build(uint32_t detail);

// The image the kernel renders, on the CPU
std::vector<uint32_t> render_reference(const Scene& scene, const Config& c);

}  // namespace nab::cornell
