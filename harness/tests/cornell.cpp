#include <nab/tests/cornell.h>

#include "verify.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <format>
#include <map>
#include <stdexcept>
#include <thread>
#include <utility>

namespace nab {
	namespace cornell {

		struct Vec3 {
			float x = 0.0f;
			float y = 0.0f;
			float z = 0.0f;

			[[nodiscard]] float operator[](int axis) const {
				NAB_ASSERT(axis >= 0, "axis index must be non-negative");
				NAB_ASSERT(axis < 3, "axis index must be below 3");

				if (axis == 0) { return x; }
				if (axis == 1) { return y; }
				return z;
			}
		};

		struct Triangle {
			Vec3 v0 { };
			Vec3 v1 { };
			Vec3 v2 { };
			uint32_t material = kWhite;
		};

		struct BuildNode {
			Vec3 bmin { };
			Vec3 bmax { };
			uint32_t first_or_child = 0;
			uint32_t count = 0;
		};

		struct Bounds {
			Vec3 lo { };
			Vec3 hi { };
		};

		struct BvhBuild {
			std::vector<BuildNode> nodes;
			std::vector<uint32_t> order;
			uint32_t depth = 0;
		};

		struct SplitCandidate {
			float cost = 0.0f;
			int axis = -1;
			int bin = 0;
		};

		struct Tracer {
			const uint32_t* nodes = nullptr;
			const uint32_t* triangles = nullptr;
		};

		struct RayHit {
			uint32_t triangle = ~0u;
			float distance = 0.0f;
		};

		enum class TraceMode {
			CLOSEST,
			ANY,
		};

		// Light quad matching kPtLight* in shaders/common/kernels_common.slang.
		constexpr float kLightX0 = 0.4f;
		constexpr float kLightX1 = 0.6f;
		constexpr float kLightZ0 = 0.4f;
		constexpr float kLightZ1 = 0.6f;
		constexpr float kLightY = 0.998f;
		constexpr float kLightArea = (kLightX1 - kLightX0) * (kLightZ1 - kLightZ0);
		constexpr Vec3 kLightEmission = { 17.0f, 12.0f, 4.0f };
		constexpr float kPi = 3.14159265358979f;
		constexpr float kCameraZ = 2.0f;
		constexpr float kTanHalfFov = 0.5f;
		constexpr float kMiss = 1e30f;
		constexpr int kSahBins = 12;
		constexpr uint32_t kMaxLeafTriangles = 8;
		constexpr uint32_t kMaxDetail = 7;

		static std::vector<Triangle> build_scene_triangles(uint32_t detail);
		static BvhBuild build_bvh(const std::vector<Triangle>& triangles);
		static Vec3 trace_sample(const Tracer& tracer, uint32_t pixel_x, uint32_t pixel_y, uint32_t size, uint32_t bounces, uint32_t& rng_state);
		static uint32_t pack_color(Vec3 color);
		static uint32_t float_to_bits(float value);
		static void validate_invariants(const Config& config);
		static void validate_invariants(const Scene& scene);

		Config parse(const Params& params) {
			Config config;
			config.detail = static_cast<uint32_t>(param_range(params, "detail", 4, 0, kMaxDetail));
			config.size = static_cast<uint32_t>(param_range(params, "size", 512, 16, 4096));
			if (config.size % 16 != 0) { throw std::invalid_argument("cornell: size must be a multiple of 16"); }
			config.spp = static_cast<uint32_t>(param_range(params, "spp", 4, 1, 256));
			config.bounces = static_cast<uint32_t>(param_range(params, "bounces", 4, 1, 16));

			validate_invariants(config);
			return config;
		}

		Scene build(uint32_t detail) {
			NAB_ASSERT(detail <= kMaxDetail, "icosphere detail level must not exceed kMaxDetail");

			const std::vector<Triangle> triangles = build_scene_triangles(detail);
			const BvhBuild bvh = build_bvh(triangles);
			Scene scene;
			scene.triangle_count = static_cast<uint32_t>(triangles.size());
			scene.node_count = static_cast<uint32_t>(bvh.nodes.size());
			scene.depth = bvh.depth;
			if (scene.depth >= kStack) { throw std::logic_error("cornell: BVH deeper than the traversal stack"); }
			scene.nodes.reserve(bvh.nodes.size() * kNodeWords);
			for (const BuildNode& node : bvh.nodes) {
				scene.nodes.insert(scene.nodes.end(),
					{
						float_to_bits(node.bmin.x),
						float_to_bits(node.bmin.y),
						float_to_bits(node.bmin.z),
						node.first_or_child,
						float_to_bits(node.bmax.x),
						float_to_bits(node.bmax.y),
						float_to_bits(node.bmax.z),
						node.count,
					});
			}
			scene.triangles.reserve(bvh.order.size() * kTriWords);
			for (const uint32_t index : bvh.order) {
				const Triangle& tri = triangles[index];
				const Vec3 edge1 = { tri.v1.x - tri.v0.x, tri.v1.y - tri.v0.y, tri.v1.z - tri.v0.z };
				const Vec3 edge2 = { tri.v2.x - tri.v0.x, tri.v2.y - tri.v0.y, tri.v2.z - tri.v0.z };
				scene.triangles.insert(scene.triangles.end(),
					{
						float_to_bits(tri.v0.x),
						float_to_bits(tri.v0.y),
						float_to_bits(tri.v0.z),
						tri.material,
						float_to_bits(edge1.x),
						float_to_bits(edge1.y),
						float_to_bits(edge1.z),
						0u,
						float_to_bits(edge2.x),
						float_to_bits(edge2.y),
						float_to_bits(edge2.z),
						0u,
					});
			}

			validate_invariants(scene);
			return scene;
		}

		std::vector<uint32_t> render_reference(const Scene& scene, const Config& config) {
			validate_invariants(scene);
			validate_invariants(config);

			std::vector<uint32_t> pixels(static_cast<size_t>(config.size) * config.size);
			const Tracer tracer { scene.nodes.data(), scene.triangles.data() };
			const auto run_worker = [&](uint32_t worker_index, uint32_t stride) {
				for (uint32_t py = worker_index; py < config.size; py += stride) {
					for (uint32_t px = 0; px < config.size; ++px) {
						uint32_t rng_state = hash32(py * config.size + px);
						Vec3 sum = { 0.0f, 0.0f, 0.0f };
						for (uint32_t sample_index = 0; sample_index < config.spp; ++sample_index) {
							const Vec3 sample_radiance = trace_sample(tracer, px, py, config.size, config.bounces, rng_state);
							sum = { sum.x + sample_radiance.x, sum.y + sample_radiance.y, sum.z + sample_radiance.z };
						}
						const Vec3 mean = {
							sum.x / static_cast<float>(config.spp),
							sum.y / static_cast<float>(config.spp),
							sum.z / static_cast<float>(config.spp),
						};
						const auto gamma = [](float value) { return std::sqrt(std::clamp(value, 0.0f, 1.0f)); };
						const Vec3 color = { gamma(mean.x), gamma(mean.y), gamma(mean.z) };
						pixels[static_cast<size_t>(py) * config.size + px] = pack_color(color);
					}
				}
			};
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
			run_worker(0, 1);
#else
			const uint32_t workers = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
			if (workers <= 1) {
				run_worker(0, 1);
			} else {
				std::vector<std::thread> threads;
				threads.reserve(workers);
				for (uint32_t worker = 0; worker < workers; ++worker) { threads.emplace_back(run_worker, worker, workers); }
				for (std::thread& thread : threads) { thread.join(); }
			}
#endif

			NAB_ASSERT(pixels.size() == static_cast<size_t>(config.size) * config.size, "rendered image must match size squared");
			return pixels;
		}

		// --- helpers ---

		static Vec3 operator+(Vec3 a, Vec3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }

		static Vec3 operator-(Vec3 a, Vec3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }

		static Vec3 operator-(Vec3 a) { return { -a.x, -a.y, -a.z }; }

		static Vec3 operator*(Vec3 a, Vec3 b) { return { a.x * b.x, a.y * b.y, a.z * b.z }; }

		static Vec3 operator*(Vec3 a, float scale) { return { a.x * scale, a.y * scale, a.z * scale }; }

		static Vec3 operator/(Vec3 a, float divisor) {
			NAB_ASSERT(divisor != 0.0f, "vector divisor must be non-zero");

			return { a.x / divisor, a.y / divisor, a.z / divisor };
		}

		static float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

		static Vec3 cross(Vec3 a, Vec3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }

		static Vec3 normalize(Vec3 vector) {
			const float length = std::sqrt(dot(vector, vector));
			NAB_ASSERT(length > 0.0f, "vector length must be positive before normalization");

			return vector / length;
		}

		static Vec3 vec_min(Vec3 a, Vec3 b) { return { std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z) }; }

		static Vec3 vec_max(Vec3 a, Vec3 b) { return { std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z) }; }

		static uint32_t float_to_bits(float value) { return std::bit_cast<uint32_t>(value); }

		static float bits_to_float(uint32_t bits) { return std::bit_cast<float>(bits); }

		static void append_quad(std::vector<Triangle>& triangles, Vec3 v0, Vec3 v1, Vec3 v2, Vec3 v3, uint32_t material) {
			const size_t initial_count = triangles.size();

			triangles.push_back({ v0, v1, v2, material });
			triangles.push_back({ v0, v2, v3, material });

			NAB_ASSERT(triangles.size() == initial_count + 2, "quad must append two triangles");
		}

		// Appends a box of the given extents, rotated about y with its base centered on origin.
		static void append_box(std::vector<Triangle>& triangles, Vec3 origin, Vec3 extents, float angle, uint32_t material) {
			const size_t initial_count = triangles.size();
			NAB_ASSERT(extents.x > 0.0f, "box x extent must be positive");
			NAB_ASSERT(extents.y > 0.0f, "box y extent must be positive");
			NAB_ASSERT(extents.z > 0.0f, "box z extent must be positive");

			const float cos_angle = std::cos(angle);
			const float sin_angle = std::sin(angle);
			const auto corner = [&](float x, float y, float z) {
				const float local_x = (x - 0.5f) * extents.x;
				const float local_z = (z - 0.5f) * extents.z;
				return Vec3 {
					origin.x + cos_angle * local_x + sin_angle * local_z,
					origin.y + y * extents.y,
					origin.z - sin_angle * local_x + cos_angle * local_z,
				};
			};
			append_quad(triangles, corner(0, 1, 0), corner(1, 1, 0), corner(1, 1, 1), corner(0, 1, 1), material); // top
			append_quad(triangles, corner(0, 0, 0), corner(0, 0, 1), corner(1, 0, 1), corner(1, 0, 0), material); // bottom
			append_quad(triangles, corner(0, 0, 1), corner(0, 1, 1), corner(1, 1, 1), corner(1, 0, 1), material); // +z
			append_quad(triangles, corner(0, 0, 0), corner(1, 0, 0), corner(1, 1, 0), corner(0, 1, 0), material); // -z
			append_quad(triangles, corner(0, 0, 0), corner(0, 1, 0), corner(0, 1, 1), corner(0, 0, 1), material); // -x
			append_quad(triangles, corner(1, 0, 0), corner(1, 0, 1), corner(1, 1, 1), corner(1, 1, 0), material); // +x

			NAB_ASSERT(triangles.size() == initial_count + 12, "box must append twelve triangles");
		}

		static void subdivide_icosphere_once(std::vector<Vec3>& vertices, std::vector<std::array<uint32_t, 3>>& faces) {
			NAB_ASSERT(!vertices.empty(), "icosphere vertices must not be empty");
			NAB_ASSERT(!faces.empty(), "icosphere faces must not be empty");

			std::map<std::pair<uint32_t, uint32_t>, uint32_t> midpoints;
			const auto midpoint_of = [&](uint32_t first, uint32_t second) {
				const auto edge_key = std::minmax(first, second);
				const auto existing = midpoints.find(edge_key);
				if (existing != midpoints.end()) { return existing->second; }
				vertices.push_back(normalize((vertices[first] + vertices[second]) * 0.5f));
				const auto added_index = static_cast<uint32_t>(vertices.size() - 1);
				midpoints[edge_key] = added_index;
				return added_index;
			};
			const size_t expected_faces = faces.size() * 4;
			std::vector<std::array<uint32_t, 3>> next_faces;
			next_faces.reserve(expected_faces);
			for (const auto& face : faces) {
				const uint32_t ab = midpoint_of(face[0], face[1]);
				const uint32_t bc = midpoint_of(face[1], face[2]);
				const uint32_t ca = midpoint_of(face[2], face[0]);
				next_faces.push_back({ face[0], ab, ca });
				next_faces.push_back({ face[1], bc, ab });
				next_faces.push_back({ face[2], ca, bc });
				next_faces.push_back({ ab, bc, ca });
			}
			faces = std::move(next_faces);

			NAB_ASSERT(faces.size() == expected_faces, "subdivision must quadruple face count");
		}

		static void append_icosphere(std::vector<Triangle>& triangles, Vec3 center, float radius, uint32_t level, uint32_t material) {
			NAB_ASSERT(radius > 0.0f, "icosphere radius must be positive");
			NAB_ASSERT(level <= kMaxDetail, "icosphere subdivision level must not exceed kMaxDetail");

			const float golden = (1.0f + std::sqrt(5.0f)) / 2.0f;
			std::vector<Vec3> vertices = {
				{ -1, golden, 0 },
				{ 1, golden, 0 },
				{ -1, -golden, 0 },
				{ 1, -golden, 0 },
				{ 0, -1, golden },
				{ 0, 1, golden },
				{ 0, -1, -golden },
				{ 0, 1, -golden },
				{ golden, 0, -1 },
				{ golden, 0, 1 },
				{ -golden, 0, -1 },
				{ -golden, 0, 1 },
			};
			for (Vec3& vertex : vertices) { vertex = normalize(vertex); }
			std::vector<std::array<uint32_t, 3>> faces = {
				{ 0, 11, 5 },
				{ 0, 5, 1 },
				{ 0, 1, 7 },
				{ 0, 7, 10 },
				{ 0, 10, 11 },
				{ 1, 5, 9 },
				{ 5, 11, 4 },
				{ 11, 10, 2 },
				{ 10, 7, 6 },
				{ 7, 1, 8 },
				{ 3, 9, 4 },
				{ 3, 4, 2 },
				{ 3, 2, 6 },
				{ 3, 6, 8 },
				{ 3, 8, 9 },
				{ 4, 9, 5 },
				{ 2, 4, 11 },
				{ 6, 2, 10 },
				{ 8, 6, 7 },
				{ 9, 8, 1 },
			};
			for (uint32_t step = 0; step < level; ++step) { subdivide_icosphere_once(vertices, faces); }
			for (const auto& face : faces) {
				triangles.push_back({
					center + vertices[face[0]] * radius,
					center + vertices[face[1]] * radius,
					center + vertices[face[2]] * radius,
					material,
				});
			}
		}

		static std::vector<Triangle> build_scene_triangles(uint32_t detail) {
			NAB_ASSERT(detail <= kMaxDetail, "icosphere detail level must not exceed kMaxDetail");

			std::vector<Triangle> triangles;
			append_quad(triangles, { 0, 0, 0 }, { 1, 0, 0 }, { 1, 0, 1 }, { 0, 0, 1 }, kWhite); // floor
			append_quad(triangles, { 0, 1, 0 }, { 0, 1, 1 }, { 1, 1, 1 }, { 1, 1, 0 }, kWhite); // ceiling
			append_quad(triangles, { 0, 0, 0 }, { 0, 1, 0 }, { 1, 1, 0 }, { 1, 0, 0 }, kWhite); // back
			append_quad(triangles, { 0, 0, 0 }, { 0, 0, 1 }, { 0, 1, 1 }, { 0, 1, 0 }, kRed); // left
			append_quad(triangles, { 1, 0, 0 }, { 1, 1, 0 }, { 1, 1, 1 }, { 1, 0, 1 }, kGreen); // right
			append_quad(triangles, { kLightX0, kLightY, kLightZ0 }, { kLightX1, kLightY, kLightZ0 }, { kLightX1, kLightY, kLightZ1 }, { kLightX0, kLightY, kLightZ1 }, kLight);
			append_box(triangles, { 0.33f, 0.0f, 0.36f }, { 0.3f, 0.6f, 0.3f }, 0.30f, kWhite);
			append_icosphere(triangles, { 0.69f, 0.19f, 0.63f }, 0.19f, detail, kBlue);

			NAB_ASSERT(!triangles.empty(), "cornell scene must contain triangles");
			return triangles;
		}

		static float surface_area(const Bounds& bounds) {
			const Vec3 extent = bounds.hi - bounds.lo;
			return extent.x * extent.y + extent.y * extent.z + extent.z * extent.x;
		}

		static Bounds compute_triangle_bounds(const std::vector<Triangle>& triangles, const std::vector<uint32_t>& order, uint32_t first, uint32_t count) {
			NAB_ASSERT(count > 0, "triangle bounds range must be non-empty");
			NAB_ASSERT(first + count <= order.size(), "triangle bounds range must lie within order");

			Bounds bounds { { kMiss, kMiss, kMiss }, { -kMiss, -kMiss, -kMiss } };
			for (uint32_t i = first; i < first + count; ++i) {
				const Triangle& tri = triangles[order[i]];
				bounds.lo = vec_min(bounds.lo, vec_min(tri.v0, vec_min(tri.v1, tri.v2)));
				bounds.hi = vec_max(bounds.hi, vec_max(tri.v0, vec_max(tri.v1, tri.v2)));
			}
			return bounds;
		}

		static Bounds compute_centroid_bounds(const std::vector<Vec3>& centroids, const std::vector<uint32_t>& order, uint32_t first, uint32_t count) {
			NAB_ASSERT(count > 0, "centroid bounds range must be non-empty");
			NAB_ASSERT(first + count <= order.size(), "centroid bounds range must lie within order");

			Bounds bounds { { kMiss, kMiss, kMiss }, { -kMiss, -kMiss, -kMiss } };
			for (uint32_t i = first; i < first + count; ++i) {
				bounds.lo = vec_min(bounds.lo, centroids[order[i]]);
				bounds.hi = vec_max(bounds.hi, centroids[order[i]]);
			}
			return bounds;
		}

		static SplitCandidate find_best_split(const std::vector<Triangle>& triangles, const std::vector<Vec3>& centroids, const std::vector<uint32_t>& order, uint32_t first, uint32_t count, const Bounds& centroid_bounds) {
			NAB_ASSERT(count > 2, "SAH split search requires more than two triangles");

			struct SahBin {
				Bounds bounds { { kMiss, kMiss, kMiss }, { -kMiss, -kMiss, -kMiss } };
				uint32_t count = 0;
			};
			SplitCandidate best { kMiss, -1, 0 };
			for (int axis = 0; axis < 3; ++axis) {
				const float extent = centroid_bounds.hi[axis] - centroid_bounds.lo[axis];
				if (extent <= 0.0f) { continue; }
				std::array<SahBin, kSahBins> bins { };
				for (uint32_t i = first; i < first + count; ++i) {
					const Triangle& tri = triangles[order[i]];
					const float scaled = (centroids[order[i]][axis] - centroid_bounds.lo[axis]) / extent * kSahBins;
					const int bin_index = std::min(kSahBins - 1, static_cast<int>(scaled));
					bins[bin_index].bounds.lo = vec_min(bins[bin_index].bounds.lo, vec_min(tri.v0, vec_min(tri.v1, tri.v2)));
					bins[bin_index].bounds.hi = vec_max(bins[bin_index].bounds.hi, vec_max(tri.v0, vec_max(tri.v1, tri.v2)));
					++bins[bin_index].count;
				}
				for (int split_bin = 1; split_bin < kSahBins; ++split_bin) {
					Bounds left_bounds { { kMiss, kMiss, kMiss }, { -kMiss, -kMiss, -kMiss } };
					Bounds right_bounds { { kMiss, kMiss, kMiss }, { -kMiss, -kMiss, -kMiss } };
					uint32_t left_count = 0;
					uint32_t right_count = 0;
					for (int bin = 0; bin < split_bin; ++bin) {
						if (bins[bin].count > 0) {
							left_bounds.lo = vec_min(left_bounds.lo, bins[bin].bounds.lo);
							left_bounds.hi = vec_max(left_bounds.hi, bins[bin].bounds.hi);
							left_count += bins[bin].count;
						}
					}
					for (int bin = split_bin; bin < kSahBins; ++bin) {
						if (bins[bin].count > 0) {
							right_bounds.lo = vec_min(right_bounds.lo, bins[bin].bounds.lo);
							right_bounds.hi = vec_max(right_bounds.hi, bins[bin].bounds.hi);
							right_count += bins[bin].count;
						}
					}
					if (left_count == 0 || right_count == 0) { continue; }
					const float cost = static_cast<float>(left_count) * surface_area(left_bounds) + static_cast<float>(right_count) * surface_area(right_bounds);
					if (cost < best.cost) { best = { cost, axis, split_bin }; }
				}
			}
			return best;
		}

		static uint32_t partition_triangles(const std::vector<Vec3>& centroids, std::vector<uint32_t>& order, uint32_t first, uint32_t count, const Bounds& centroid_bounds, const SplitCandidate& candidate) {
			NAB_ASSERT(count > 2, "partition requires more than two triangles");

			if (candidate.axis < 0) {
				return first + count / 2; // every centroid coincides: halve the range
			}
			const float extent = centroid_bounds.hi[candidate.axis] - centroid_bounds.lo[candidate.axis];
			const auto begin_it = order.begin() + static_cast<std::ptrdiff_t>(first);
			const auto end_it = begin_it + static_cast<std::ptrdiff_t>(count);
			const auto mid_it = std::stable_partition(begin_it, end_it, [&](uint32_t tri_index) {
				const float scaled = (centroids[tri_index][candidate.axis] - centroid_bounds.lo[candidate.axis]) / extent * kSahBins;
				return std::min(kSahBins - 1, static_cast<int>(scaled)) < candidate.bin;
			});
			const auto split_index = static_cast<uint32_t>(mid_it - order.begin());

			NAB_ASSERT(split_index > first, "partition must place at least one triangle on the left");
			NAB_ASSERT(split_index < first + count, "partition must place at least one triangle on the right");
			return split_index;
		}

		/// Builds a binned-SAH BVH deterministically in DFS pre-order using an explicit worklist bounded by kStack.
		static BvhBuild build_bvh(const std::vector<Triangle>& triangles) {
			NAB_ASSERT(!triangles.empty(), "BVH builder requires at least one triangle");

			struct SplitJob {
				uint32_t node_index = 0;
				uint32_t first = 0;
				uint32_t count = 0;
				uint32_t depth = 0;
			};
			BvhBuild result;
			result.order.resize(triangles.size());
			std::vector<Vec3> centroids(triangles.size());
			for (uint32_t i = 0; i < triangles.size(); ++i) {
				result.order[i] = i;
				centroids[i] = (triangles[i].v0 + triangles[i].v1 + triangles[i].v2) * (1.0f / 3.0f);
			}
			result.nodes.reserve(triangles.size() * 2);
			result.nodes.push_back({ });

			std::vector<SplitJob> worklist;
			worklist.reserve(kStack);
			worklist.push_back({ 0, 0, static_cast<uint32_t>(triangles.size()), 1 });
			while (!worklist.empty()) {
				const SplitJob job = worklist.back();
				worklist.pop_back();
				result.depth = std::max(result.depth, job.depth);
				const Bounds node_bounds = compute_triangle_bounds(triangles, result.order, job.first, job.count);
				result.nodes[job.node_index].bmin = node_bounds.lo;
				result.nodes[job.node_index].bmax = node_bounds.hi;
				if (job.count <= 2) {
					result.nodes[job.node_index].first_or_child = job.first;
					result.nodes[job.node_index].count = job.count;
					continue;
				}
				const Bounds centroid_bounds = compute_centroid_bounds(centroids, result.order, job.first, job.count);
				const SplitCandidate candidate = find_best_split(triangles, centroids, result.order, job.first, job.count, centroid_bounds);
				const bool make_leaf = (candidate.axis < 0 && job.count <= kMaxLeafTriangles) || (candidate.axis >= 0 && job.count <= kMaxLeafTriangles && candidate.cost >= static_cast<float>(job.count) * surface_area(node_bounds));
				if (make_leaf) {
					result.nodes[job.node_index].first_or_child = job.first;
					result.nodes[job.node_index].count = job.count;
					continue;
				}
				const uint32_t split_index = partition_triangles(centroids, result.order, job.first, job.count, centroid_bounds, candidate);
				if (job.depth + 1 >= kStack) { throw std::logic_error("cornell: BVH deeper than the traversal stack"); }
				const uint32_t left_child = static_cast<uint32_t>(result.nodes.size());
				result.nodes.push_back({ });
				result.nodes.push_back({ });
				result.nodes[job.node_index].first_or_child = left_child;
				result.nodes[job.node_index].count = 0;
				worklist.push_back({ left_child + 1, split_index, job.first + job.count - split_index, job.depth + 1 });
				worklist.push_back({ left_child, job.first, split_index - job.first, job.depth + 1 });
			}

			NAB_ASSERT(!result.nodes.empty(), "built BVH must contain at least the root node");
			NAB_ASSERT(result.depth < kStack, "built BVH depth must stay within traversal stack");
			return result;
		}

		/// CPU copy of pathTraceKernel in shaders/common/kernels_common.slang.
		/// Keep both implementations in lockstep operation for operation.

		static Vec3 material_albedo(uint32_t material) {
			static constexpr std::array<Vec3, 5> kAlbedos = { {
				{ 0.725f, 0.71f, 0.68f }, // kWhite
				{ 0.63f, 0.065f, 0.05f }, // kRed
				{ 0.14f, 0.45f, 0.091f }, // kGreen
				{ 0.725f, 0.71f, 0.68f }, // kLight
				{ 0.25f, 0.35f, 0.7f }, // kBlue
			} };
			if (material < kAlbedos.size()) { return kAlbedos[material]; }
			return kAlbedos[kWhite];
		}

		static float rand_float(uint32_t& rng_state) {
			rng_state = hash32(rng_state);
			return static_cast<float>(rng_state >> 8) * (1.0f / 16777216.0f);
		}

		static float safe_component(float value) {
			if (std::abs(value) >= 1e-7f) { return value; }
			return value < 0.0f ? -1e-7f : 1e-7f;
		}

		static Vec3 safe_direction(Vec3 direction) { return { safe_component(direction.x), safe_component(direction.y), safe_component(direction.z) }; }

		static Vec3 load_vec3(const uint32_t* words, uint32_t offset) {
			NAB_ASSERT(words != nullptr, "word buffer pointer must not be null");

			return { bits_to_float(words[offset]), bits_to_float(words[offset + 1]), bits_to_float(words[offset + 2]) };
		}

		static float intersect_node_box(const Tracer& tracer, uint32_t node, Vec3 origin, Vec3 inv_direction, float max_distance) {
			NAB_ASSERT(tracer.nodes != nullptr, "BVH node buffer must not be null");

			const uint32_t base = node * kNodeWords;
			const Vec3 t0 = (load_vec3(tracer.nodes, base) - origin) * inv_direction;
			const Vec3 t1 = (load_vec3(tracer.nodes, base + 4) - origin) * inv_direction;
			const Vec3 lo = vec_min(t0, t1);
			const Vec3 hi = vec_max(t0, t1);
			const float near_t = std::max(std::max(lo.x, lo.y), std::max(lo.z, 0.0f));
			const float far_t = std::min(std::min(hi.x, hi.y), std::min(hi.z, max_distance));
			return near_t <= far_t ? near_t : kMiss;
		}

		static float intersect_triangle(Vec3 origin, Vec3 direction, Vec3 v0, Vec3 edge1, Vec3 edge2) {
			const Vec3 pvec = cross(direction, edge2);
			const float determinant = dot(edge1, pvec);
			if (std::abs(determinant) < 1e-12f) { return kMiss; }
			const float inv_det = 1.0f / determinant;
			const Vec3 tvec = origin - v0;
			const float bary_u = dot(tvec, pvec) * inv_det;
			if (bary_u < 0.0f || bary_u > 1.0f) { return kMiss; }
			const Vec3 qvec = cross(tvec, edge1);
			const float bary_v = dot(direction, qvec) * inv_det;
			if (bary_v < 0.0f || bary_u + bary_v > 1.0f) { return kMiss; }
			const float hit_t = dot(edge2, qvec) * inv_det;
			return hit_t > 1e-5f ? hit_t : kMiss;
		}

		// Finds the closest hit (or any hit for shadow rays) before max_distance.
		static RayHit trace_ray(const Tracer& tracer, Vec3 origin, Vec3 direction, float max_distance, TraceMode mode) {
			NAB_ASSERT(tracer.nodes != nullptr, "BVH node buffer must not be null");
			NAB_ASSERT(tracer.triangles != nullptr, "triangle buffer must not be null");

			const Vec3 inv_direction = { 1.0f / direction.x, 1.0f / direction.y, 1.0f / direction.z };
			std::array<uint32_t, kStack> stack { };
			uint32_t stack_top = 0;
			uint32_t node = 0;
			uint32_t hit_triangle = ~0u;
			float best_distance = max_distance;
			while (true) {
				const uint32_t base = node * kNodeWords;
				const uint32_t first_or_child = tracer.nodes[base + 3];
				const uint32_t count = tracer.nodes[base + 7];
				if (count > 0) {
					for (uint32_t i = 0; i < count; ++i) {
						const uint32_t tri_base = (first_or_child + i) * kTriWords;
						const float hit_t = intersect_triangle(origin, direction, load_vec3(tracer.triangles, tri_base), load_vec3(tracer.triangles, tri_base + 4), load_vec3(tracer.triangles, tri_base + 8));
						if (hit_t < best_distance) {
							best_distance = hit_t;
							hit_triangle = first_or_child + i;
							if (mode == TraceMode::ANY) { return { hit_triangle, best_distance }; }
						}
					}
				} else {
					float dist_left = intersect_node_box(tracer, first_or_child, origin, inv_direction, best_distance);
					float dist_right = intersect_node_box(tracer, first_or_child + 1, origin, inv_direction, best_distance);
					uint32_t nearer = first_or_child;
					uint32_t farther = first_or_child + 1;
					if (dist_right < dist_left) {
						std::swap(dist_left, dist_right);
						std::swap(nearer, farther);
					}
					if (dist_left < kMiss) {
						if (dist_right < kMiss && stack_top < kStack) { stack[stack_top++] = farther; }
						node = nearer;
						continue;
					}
				}
				if (stack_top == 0) { break; }
				node = stack[--stack_top];
			}
			return { hit_triangle, best_distance };
		}

		static Vec3 sample_cosine_hemisphere(Vec3 normal, uint32_t& rng_state) {
			const float u1 = rand_float(rng_state);
			const float u2 = rand_float(rng_state);
			const float phi = 2.0f * kPi * u1;
			const float radius = std::sqrt(u2);
			const float sign = normal.z >= 0.0f ? 1.0f : -1.0f;
			const float scale_a = -1.0f / (sign + normal.z);
			const float scale_b = normal.x * normal.y * scale_a;
			const Vec3 tangent_x = { 1.0f + sign * normal.x * normal.x * scale_a, sign * scale_b, -sign * normal.x };
			const Vec3 tangent_y = { scale_b, sign + normal.y * normal.y * scale_a, -normal.y };
			const float normal_weight = std::sqrt(std::max(0.0f, 1.0f - u2));
			return normalize(tangent_x * (radius * std::cos(phi)) + tangent_y * (radius * std::sin(phi)) + normal * normal_weight);
		}

		static Vec3 trace_sample(const Tracer& tracer, uint32_t pixel_x, uint32_t pixel_y, uint32_t size, uint32_t bounces, uint32_t& rng_state) {
			NAB_ASSERT(size > 0, "image size must be positive");
			NAB_ASSERT(bounces > 0, "bounce limit must be positive");

			const float sample_u = (static_cast<float>(pixel_x) + rand_float(rng_state)) / static_cast<float>(size);
			const float sample_v = (static_cast<float>(pixel_y) + rand_float(rng_state)) / static_cast<float>(size);
			Vec3 origin = { 0.5f, 0.5f, kCameraZ };
			Vec3 direction = normalize(Vec3 { (sample_u * 2.0f - 1.0f) * kTanHalfFov, (1.0f - sample_v * 2.0f) * kTanHalfFov, -1.0f });
			Vec3 throughput = { 1.0f, 1.0f, 1.0f };
			Vec3 radiance = { 0.0f, 0.0f, 0.0f };
			for (uint32_t bounce = 0; bounce <= bounces; ++bounce) {
				direction = safe_direction(direction);
				const RayHit hit = trace_ray(tracer, origin, direction, kMiss, TraceMode::CLOSEST);
				if (hit.triangle == ~0u) { break; }
				const uint32_t tri_base = hit.triangle * kTriWords;
				const Vec3 edge1 = load_vec3(tracer.triangles, tri_base + 4);
				const Vec3 edge2 = load_vec3(tracer.triangles, tri_base + 8);
				const uint32_t material = tracer.triangles[tri_base + 3];
				if (material == kLight) {
					if (bounce == 0) { radiance = radiance + throughput * kLightEmission; }
					break;
				}
				Vec3 normal = normalize(cross(edge1, edge2));
				if (dot(normal, direction) > 0.0f) { normal = -normal; }
				const Vec3 hit_point = origin + direction * hit.distance + normal * 1e-4f;
				const Vec3 albedo = material_albedo(material);

				const float light_u = rand_float(rng_state);
				const float light_v = rand_float(rng_state);
				const Vec3 light_point = { kLightX0 + (kLightX1 - kLightX0) * light_u, kLightY, kLightZ0 + (kLightZ1 - kLightZ0) * light_v };
				const Vec3 to_light = light_point - hit_point;
				const float dist_sq = dot(to_light, to_light);
				const float dist = std::sqrt(dist_sq);
				const Vec3 light_dir = to_light / dist;
				const float cos_surface = dot(normal, light_dir);
				const float cos_light = light_dir.y;
				if (cos_surface > 0.0f && cos_light > 0.0f) {
					const RayHit shadow = trace_ray(tracer, hit_point, safe_direction(light_dir), dist * 0.999f, TraceMode::ANY);
					if (shadow.triangle == ~0u) { radiance = radiance + throughput * albedo * kLightEmission * (cos_surface * cos_light * kLightArea / (dist_sq * kPi)); }
				}
				if (bounce == bounces) { break; }
				throughput = throughput * albedo;
				direction = sample_cosine_hemisphere(normal, rng_state);
				origin = hit_point;
			}
			return radiance;
		}

		static uint32_t pack_color(Vec3 color) {
			const auto to_byte = [](float value) { return static_cast<uint32_t>(std::round(std::clamp(value, 0.0f, 1.0f) * 255.0f)); };
			const uint32_t packed = to_byte(color.x) | (to_byte(color.y) << 8) | (to_byte(color.z) << 16) | (255u << 24);

			NAB_ASSERT((packed >> 24) == 0xffu, "packed pixel alpha channel must be opaque");
			return packed;
		}

		static void validate_invariants(const Config& config) {
			NAB_ASSERT(config.detail <= kMaxDetail, "icosphere detail level must not exceed kMaxDetail");
			NAB_ASSERT(config.size >= 16, "image size must be at least 16");
			NAB_ASSERT(config.size % 16 == 0, "image size must be a multiple of 16");
			NAB_ASSERT(config.spp > 0, "samples per pixel must be positive");
			NAB_ASSERT(config.bounces > 0, "bounce count must be positive");
		}

		static void validate_invariants(const Scene& scene) {
			NAB_ASSERT(scene.triangle_count > 0, "scene must contain at least one triangle");
			NAB_ASSERT(scene.node_count > 0, "scene BVH must contain at least one node");
			NAB_ASSERT(scene.depth > 0, "scene BVH depth must be positive");
			NAB_ASSERT(scene.depth < kStack, "scene BVH depth must fit within traversal stack");
			NAB_ASSERT(scene.nodes.size() == static_cast<size_t>(scene.node_count) * kNodeWords, "BVH node word buffer must match node count");
			NAB_ASSERT(scene.triangles.size() == static_cast<size_t>(scene.triangle_count) * kTriWords, "triangle word buffer must match triangle count");
		}

	} // namespace cornell

	VerifyResult verify_cornell(const Params& params, const Image& image) {
		const cornell::Config config = cornell::parse(params);
		const std::vector<uint32_t> actual = image_words(image);
		const size_t expected_pixels = static_cast<size_t>(config.size) * config.size;
		if (actual.size() != expected_pixels) { return { false, std::format("result has {} words, expected {}", actual.size(), expected_pixels) }; }
		const cornell::Scene scene = cornell::build(config.detail);
		const std::vector<uint32_t> expected = cornell::render_reference(scene, config);
		NAB_ASSERT(expected.size() == actual.size(), "CPU reference size must match GPU image size");

		double squared_error = 0.0;
		uint64_t exact_matches = 0;
		for (size_t i = 0; i < actual.size(); ++i) {
			if (actual[i] == expected[i]) { ++exact_matches; }
			for (int channel = 0; channel < 3; ++channel) {
				const double diff = static_cast<double>((actual[i] >> (8 * channel)) & 0xffu) - static_cast<double>((expected[i] >> (8 * channel)) & 0xffu);
				squared_error += diff * diff;
			}
		}
		const double mse = squared_error / (static_cast<double>(actual.size()) * 3.0);
		const double psnr = mse == 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
		// Threshold sits well above scene-wide divergence and below valid floating-point variance.
		constexpr double kMinPsnr = 30.0;
		const std::string detail = std::format("PSNR {:.1f} dB vs the CPU reference ({:.1f}% of pixels exact; {} triangles, {} BVH nodes, depth {})", psnr, 100.0 * static_cast<double>(exact_matches) / static_cast<double>(actual.size()), scene.triangle_count, scene.node_count, scene.depth);
		return { psnr >= kMinPsnr, detail };
	}

} // namespace nab
