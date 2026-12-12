#pragma once
/// Cornell box rendered by a compute path tracer with a software BVH (pathTraceKernel in shaders/common/kernels_common.slang).
/// Runs from the shared dispatch list (nab/tests/compute_plan.h) as one 16x16-workgroup dispatch per frame.
///
/// The scene replaces the short box with a subdivided icosphere whose `detail` controls triangle count and BVH depth.
/// Each frame traces `spp` deterministic paths per pixel up to `bounces` diffuse bounces with next-event estimation toward the ceiling light.
/// The verifier re-renders on the CPU and compares by PSNR because minor floating-point differences can diverge individual paths.
///
/// Buffers (all 32-bit words):
/// - BVH nodes (kNodeWords each): bmin.xyz, first_or_child, bmax.xyz, count (0 for interior nodes).
/// - Triangles (kTriWords each): v0.xyz, material, e1.xyz, 0, e2.xyz, 0.
/// - Output: size * size packed RGBA8 (nabPackColor), row 0 at top.

#include <nab/tests/common.h>

#include <array>

namespace nab::cornell {

	inline constexpr const char* kName = "cornell";

	inline constexpr uint32_t kNodeWords = 8;
	inline constexpr uint32_t kTriWords = 12;
	inline constexpr uint32_t kStack = 32; // traversal stack entries in the kernel

	// Materials matching ptAlbedo in kernels_common.slang.
	enum Material : uint32_t {
		kWhite = 0,
		kRed = 1,
		kGreen = 2,
		kLight = 3,
		kBlue = 4,
	};

	struct Config {
		uint32_t detail = 0; // icosphere subdivision level
		uint32_t size = 0; // the image is size x size, a multiple of 16
		uint32_t spp = 0;
		uint32_t bounces = 0;
	};

	// Reads detail (default 4, 0..7), size (default 512), spp (default 4), and bounces (default 4, 1..16).
	[[nodiscard]] Config parse(const Params& params);

	struct Scene {
		std::vector<uint32_t> nodes;
		std::vector<uint32_t> triangles;
		uint32_t triangle_count = 0;
		uint32_t node_count = 0;
		uint32_t depth = 0;
	};

	// Builds the scene and binned-SAH BVH deterministically for detail.
	[[nodiscard]] Scene build(uint32_t detail);

	// Renders the CPU reference image for the kernel.
	[[nodiscard]] std::vector<uint32_t> render_reference(const Scene& scene, const Config& config);

} // namespace nab::cornell
