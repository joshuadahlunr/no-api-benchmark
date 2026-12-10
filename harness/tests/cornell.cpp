#include <nab/tests/cornell.h>

#include "verify.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <map>
#include <stdexcept>
#include <thread>

namespace nab {
namespace cornell {

namespace {

struct V3 {
	float x = 0, y = 0, z = 0;
	float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
};
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator-(V3 a) { return {-a.x, -a.y, -a.z}; }
V3 operator*(V3 a, V3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
V3 operator/(V3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V3 normalize(V3 a) { return a / std::sqrt(dot(a, a)); }
V3 vmin(V3 a, V3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
V3 vmax(V3 a, V3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

struct Tri {
	V3 v0, v1, v2;
	uint32_t material;
};

void quad(std::vector<Tri>& out, V3 a, V3 b, V3 c, V3 d, uint32_t m) {
	out.push_back({a, b, c, m});
	out.push_back({a, c, d, m});
}

// Unit-cube box of the given size, rotated about y, its base centered on `at`
void box(std::vector<Tri>& out, V3 at, V3 size, float angle, uint32_t m) {
	const float c = std::cos(angle), s = std::sin(angle);
	auto p = [&](float x, float y, float z) {
		x = (x - 0.5f) * size.x, z = (z - 0.5f) * size.z;
		return V3{at.x + c * x + s * z, at.y + y * size.y, at.z - s * x + c * z};
	};
	quad(out, p(0, 1, 0), p(1, 1, 0), p(1, 1, 1), p(0, 1, 1), m);  // top
	quad(out, p(0, 0, 0), p(0, 0, 1), p(1, 0, 1), p(1, 0, 0), m);  // bottom
	quad(out, p(0, 0, 1), p(0, 1, 1), p(1, 1, 1), p(1, 0, 1), m);  // +z
	quad(out, p(0, 0, 0), p(1, 0, 0), p(1, 1, 0), p(0, 1, 0), m);  // -z
	quad(out, p(0, 0, 0), p(0, 1, 0), p(0, 1, 1), p(0, 0, 1), m);  // -x
	quad(out, p(1, 0, 0), p(1, 0, 1), p(1, 1, 1), p(1, 1, 0), m);  // +x
}

void icosphere(std::vector<Tri>& out, V3 center, float radius, uint32_t level, uint32_t m) {
	const float t = (1.0f + std::sqrt(5.0f)) / 2.0f;
	std::vector<V3> v = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t},
		{t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
	for(auto& p: v) p = normalize(p);
	std::vector<std::array<uint32_t, 3>> f = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
		{11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9}, {4, 9, 5}, {2, 4, 11},
		{6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
	for(uint32_t l = 0; l < level; ++l) {
		std::map<std::pair<uint32_t, uint32_t>, uint32_t> mid;
		auto midpoint = [&](uint32_t a, uint32_t b) {
			auto key = std::minmax(a, b);
			auto it = mid.find(key);
			if(it != mid.end()) return it->second;
			v.push_back(normalize((v[a] + v[b]) * 0.5f));
			return mid[key] = (uint32_t)v.size() - 1;
		};
		std::vector<std::array<uint32_t, 3>> next;
		next.reserve(f.size() * 4);
		for(auto& tri: f) {
			uint32_t a = midpoint(tri[0], tri[1]), b = midpoint(tri[1], tri[2]), c = midpoint(tri[2], tri[0]);
			next.push_back({tri[0], a, c});
			next.push_back({tri[1], b, a});
			next.push_back({tri[2], c, b});
			next.push_back({a, b, c});
		}
		f = std::move(next);
	}
	for(auto& tri: f) out.push_back({center + v[tri[0]] * radius, center + v[tri[1]] * radius, center + v[tri[2]] * radius, m});
}

// Light quad, as kPtLight* in kernels_common.slang
constexpr float kLightX0 = 0.4f, kLightX1 = 0.6f, kLightZ0 = 0.4f, kLightZ1 = 0.6f, kLightY = 0.998f;
constexpr float kLightArea = (kLightX1 - kLightX0) * (kLightZ1 - kLightZ0);
constexpr V3 kLightEmission = {17.0f, 12.0f, 4.0f};
constexpr float kPi = 3.14159265358979f;
constexpr float kCamZ = 2.0f, kTanHalf = 0.5f;
constexpr float kMiss = 1e30f;

std::vector<Tri> scene_triangles(uint32_t detail) {
	std::vector<Tri> t;
	quad(t, {0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}, kWhite);  // floor
	quad(t, {0, 1, 0}, {0, 1, 1}, {1, 1, 1}, {1, 1, 0}, kWhite);  // ceiling
	quad(t, {0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0}, kWhite);  // back
	quad(t, {0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0}, kRed);    // left
	quad(t, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}, {1, 0, 1}, kGreen);  // right
	quad(t, {kLightX0, kLightY, kLightZ0}, {kLightX1, kLightY, kLightZ0}, {kLightX1, kLightY, kLightZ1}, {kLightX0, kLightY, kLightZ1}, kLight);
	box(t, {0.33f, 0, 0.36f}, {0.3f, 0.6f, 0.3f}, 0.30f, kWhite);
	icosphere(t, {0.69f, 0.19f, 0.63f}, 0.19f, detail, kBlue);
	return t;
}

struct BuildNode {
	V3 bmin, bmax;
	uint32_t a = 0, count = 0;
};

class Builder {
public:
	explicit Builder(const std::vector<Tri>& tris) : tris_(tris) {
		order_.resize(tris.size());
		centroid_.resize(tris.size());
		for(uint32_t i = 0; i < tris.size(); ++i) {
			order_[i] = i;
			centroid_[i] = (tris[i].v0 + tris[i].v1 + tris[i].v2) * (1.0f / 3.0f);
		}
		nodes_.reserve(tris.size() * 2);
		nodes_.push_back({});
		split(0, 0, (uint32_t)tris.size(), 1);
	}

	std::vector<BuildNode> nodes_;
	std::vector<uint32_t> order_;
	uint32_t depth_ = 0;

private:
	static constexpr int kBins = 12;
	static constexpr uint32_t kMaxLeaf = 8;

	static float area(V3 lo, V3 hi) {
		V3 e = hi - lo;
		return e.x * e.y + e.y * e.z + e.z * e.x;
	}

	void bounds(uint32_t first, uint32_t count, V3& lo, V3& hi) const {
		lo = {kMiss, kMiss, kMiss}, hi = {-kMiss, -kMiss, -kMiss};
		for(uint32_t i = first; i < first + count; ++i) {
			const Tri& t = tris_[order_[i]];
			lo = vmin(lo, vmin(t.v0, vmin(t.v1, t.v2)));
			hi = vmax(hi, vmax(t.v0, vmax(t.v1, t.v2)));
		}
	}

	void split(uint32_t ni, uint32_t first, uint32_t count, uint32_t depth) {
		depth_ = std::max(depth_, depth);
		V3 lo, hi;
		bounds(first, count, lo, hi);
		nodes_[ni].bmin = lo, nodes_[ni].bmax = hi;
		auto leaf = [&] { nodes_[ni].a = first, nodes_[ni].count = count; };
		if(count <= 2) return leaf();

		V3 clo = {kMiss, kMiss, kMiss}, chi = {-kMiss, -kMiss, -kMiss};
		for(uint32_t i = first; i < first + count; ++i) clo = vmin(clo, centroid_[order_[i]]), chi = vmax(chi, centroid_[order_[i]]);

		float best = kMiss;
		int best_axis = -1, best_bin = 0;
		for(int axis = 0; axis < 3; ++axis) {
			const float extent = chi[axis] - clo[axis];
			if(extent <= 0) continue;
			struct Bin {
				V3 lo{kMiss, kMiss, kMiss}, hi{-kMiss, -kMiss, -kMiss};
				uint32_t n = 0;
			} bins[kBins];
			for(uint32_t i = first; i < first + count; ++i) {
				const Tri& t = tris_[order_[i]];
				int b = std::min(kBins - 1, (int)((centroid_[order_[i]][axis] - clo[axis]) / extent * kBins));
				bins[b].lo = vmin(bins[b].lo, vmin(t.v0, vmin(t.v1, t.v2)));
				bins[b].hi = vmax(bins[b].hi, vmax(t.v0, vmax(t.v1, t.v2)));
				++bins[b].n;
			}
			for(int s = 1; s < kBins; ++s) {
				V3 llo{kMiss, kMiss, kMiss}, lhi{-kMiss, -kMiss, -kMiss}, rlo = llo, rhi = lhi;
				uint32_t ln = 0, rn = 0;
				for(int b = 0; b < s; ++b)
					if(bins[b].n) llo = vmin(llo, bins[b].lo), lhi = vmax(lhi, bins[b].hi), ln += bins[b].n;
				for(int b = s; b < kBins; ++b)
					if(bins[b].n) rlo = vmin(rlo, bins[b].lo), rhi = vmax(rhi, bins[b].hi), rn += bins[b].n;
				if(!ln || !rn) continue;
				float cost = ln * area(llo, lhi) + rn * area(rlo, rhi);
				if(cost < best) best = cost, best_axis = axis, best_bin = s;
			}
		}
		uint32_t mid;
		if(best_axis < 0) {
			if(count <= kMaxLeaf) return leaf();
			mid = first + count / 2;  // every centroid in one point: split the list in half
		} else {
			if(count <= kMaxLeaf && best >= count * area(lo, hi)) return leaf();
			const float extent = chi[best_axis] - clo[best_axis];
			auto it = std::stable_partition(order_.begin() + first, order_.begin() + first + count, [&](uint32_t t) {
				return std::min(kBins - 1, (int)((centroid_[t][best_axis] - clo[best_axis]) / extent * kBins)) < best_bin;
			});
			mid = (uint32_t)(it - order_.begin());
		}
		const uint32_t left = (uint32_t)nodes_.size();
		nodes_.push_back({});
		nodes_.push_back({});
		nodes_[ni].a = left, nodes_[ni].count = 0;
		split(left, first, mid - first, depth + 1);
		split(left + 1, mid, first + count - mid, depth + 1);
	}

	const std::vector<Tri>& tris_;
	std::vector<V3> centroid_;
};

uint32_t fbits(float f) { return std::bit_cast<uint32_t>(f); }
float bitsf(uint32_t u) { return std::bit_cast<float>(u); }

// ---------------------------------------------------------------------------
// CPU copy of pathTraceKernel (kernels_common.slang). Keep the two in step, operation for operation.
// ---------------------------------------------------------------------------

V3 albedo(uint32_t m) {
	switch(m) {
	case kRed: return {0.63f, 0.065f, 0.05f};
	case kGreen: return {0.14f, 0.45f, 0.091f};
	case kBlue: return {0.25f, 0.35f, 0.7f};
	default: return {0.725f, 0.71f, 0.68f};
	}
}

float rand(uint32_t& s) {
	s = hash32(s);
	return float(s >> 8) * (1.0f / 16777216.0f);
}

float safe1(float v) { return std::abs(v) < 1e-7f ? (v < 0 ? -1e-7f : 1e-7f) : v; }
V3 safe(V3 d) { return {safe1(d.x), safe1(d.y), safe1(d.z)}; }

struct Tracer {
	const uint32_t* nodes;
	const uint32_t* tris;

	V3 load3(const uint32_t* b, uint32_t at) const { return {bitsf(b[at]), bitsf(b[at + 1]), bitsf(b[at + 2])}; }

	float node_box(uint32_t node, V3 o, V3 inv, float tmax) const {
		const uint32_t base = node * kNodeWords;
		V3 t0 = (load3(nodes, base) - o) * inv, t1 = (load3(nodes, base + 4) - o) * inv;
		V3 lo = vmin(t0, t1), hi = vmax(t0, t1);
		float tn = std::max(std::max(lo.x, lo.y), std::max(lo.z, 0.0f));
		float tf = std::min(std::min(hi.x, hi.y), std::min(hi.z, tmax));
		return tn <= tf ? tn : kMiss;
	}

	static float triangle(V3 o, V3 d, V3 v0, V3 e1, V3 e2) {
		V3 p = cross(d, e2);
		float det = dot(e1, p);
		if(std::abs(det) < 1e-12f) return kMiss;
		float inv = 1.0f / det;
		V3 s = o - v0;
		float u = dot(s, p) * inv;
		if(u < 0.0f || u > 1.0f) return kMiss;
		V3 q = cross(s, e1);
		float v = dot(d, q) * inv;
		if(v < 0.0f || u + v > 1.0f) return kMiss;
		float t = dot(e2, q) * inv;
		return t > 1e-5f ? t : kMiss;
	}

	// Closest hit (or any, for shadow rays) before tmax: the triangle, or ~0u
	uint32_t trace(V3 o, V3 d, float tmax, bool any, float& t_hit) const {
		V3 inv = {1.0f / d.x, 1.0f / d.y, 1.0f / d.z};
		uint32_t stack[kStack];
		uint32_t sp = 0, node = 0, hit = ~0u;
		float best = tmax;
		while(true) {
			const uint32_t base = node * kNodeWords;
			const uint32_t a = nodes[base + 3], count = nodes[base + 7];
			if(count > 0) {
				for(uint32_t i = 0; i < count; ++i) {
					const uint32_t tb = (a + i) * kTriWords;
					float t = triangle(o, d, load3(tris, tb), load3(tris, tb + 4), load3(tris, tb + 8));
					if(t < best) {
						best = t, hit = a + i;
						if(any) { t_hit = best; return hit; }
					}
				}
			} else {
				float tl = node_box(a, o, inv, best), tr = node_box(a + 1, o, inv, best);
				uint32_t nearer = a, farther = a + 1;
				if(tr < tl) std::swap(tl, tr), std::swap(nearer, farther);
				if(tl < kMiss) {
					if(tr < kMiss && sp < kStack) stack[sp++] = farther;
					node = nearer;
					continue;
				}
			}
			if(sp == 0) break;
			node = stack[--sp];
		}
		t_hit = best;
		return hit;
	}

	V3 sample(uint32_t x, uint32_t y, uint32_t size, uint32_t bounces, uint32_t& rng) const {
		float px = (float(x) + rand(rng)) / float(size);
		float py = (float(y) + rand(rng)) / float(size);
		V3 o = {0.5f, 0.5f, kCamZ};
		V3 d = normalize(V3{(px * 2.0f - 1.0f) * kTanHalf, (1.0f - py * 2.0f) * kTanHalf, -1.0f});
		V3 thr = {1, 1, 1}, rad = {0, 0, 0};
		for(uint32_t b = 0; b <= bounces; ++b) {
			d = safe(d);
			float t;
			uint32_t tri = trace(o, d, kMiss, false, t);
			if(tri == ~0u) break;
			const uint32_t tb = tri * kTriWords;
			V3 e1 = load3(tris, tb + 4), e2 = load3(tris, tb + 8);
			uint32_t mat = tris[tb + 3];
			if(mat == kLight) {
				if(b == 0) rad = rad + thr * kLightEmission;
				break;
			}
			V3 n = normalize(cross(e1, e2));
			if(dot(n, d) > 0.0f) n = -n;
			V3 p = o + d * t + n * 1e-4f;
			V3 alb = albedo(mat);

			float lu = rand(rng), lv = rand(rng);
			V3 lp = {kLightX0 + (kLightX1 - kLightX0) * lu, kLightY, kLightZ0 + (kLightZ1 - kLightZ0) * lv};
			V3 l = lp - p;
			float dist2 = dot(l, l), dist = std::sqrt(dist2);
			V3 wi = l / dist;
			float cs = dot(n, wi), cl = wi.y;
			if(cs > 0.0f && cl > 0.0f) {
				float ts;
				if(trace(p, safe(wi), dist * 0.999f, true, ts) == ~0u)
					rad = rad + thr * alb * kLightEmission * (cs * cl * kLightArea / (dist2 * kPi));
			}
			if(b == bounces) break;
			thr = thr * alb;

			float r1 = rand(rng), r2 = rand(rng);
			float phi = 2.0f * kPi * r1, r = std::sqrt(r2);
			float sign = n.z >= 0.0f ? 1.0f : -1.0f;
			float ka = -1.0f / (sign + n.z), kb = n.x * n.y * ka;
			V3 tx = {1.0f + sign * n.x * n.x * ka, sign * kb, -sign * n.x};
			V3 ty = {kb, sign + n.y * n.y * ka, -n.y};
			d = normalize(tx * (r * std::cos(phi)) + ty * (r * std::sin(phi)) + n * std::sqrt(std::max(0.0f, 1.0f - r2)));
			o = p;
		}
		return rad;
	}
};

uint32_t pack(V3 c) {
	auto u8 = [](float v) { return (uint32_t)std::round(std::clamp(v, 0.0f, 1.0f) * 255.0f); };
	return u8(c.x) | (u8(c.y) << 8) | (u8(c.z) << 16) | (255u << 24);
}

}  // namespace

Config parse(const Params& params) {
	Config c;
	c.detail = (uint32_t)param_range(params, "detail", 4, 0, 7);
	c.size = (uint32_t)param_range(params, "size", 512, 16, 4096);
	if(c.size % 16) throw std::invalid_argument("cornell: size must be a multiple of 16");
	c.spp = (uint32_t)param_range(params, "spp", 4, 1, 256);
	c.bounces = (uint32_t)param_range(params, "bounces", 4, 1, 16);
	return c;
}

Scene build(uint32_t detail) {
	auto tris = scene_triangles(detail);
	Builder b(tris);
	Scene s;
	s.triangle_count = (uint32_t)tris.size();
	s.node_count = (uint32_t)b.nodes_.size();
	s.depth = b.depth_;
	if(s.depth >= kStack) throw std::logic_error("cornell: BVH deeper than the traversal stack");
	for(auto& n: b.nodes_)
		s.nodes.insert(s.nodes.end(), {fbits(n.bmin.x), fbits(n.bmin.y), fbits(n.bmin.z), n.a, fbits(n.bmax.x), fbits(n.bmax.y),
			fbits(n.bmax.z), n.count});
	for(uint32_t i: b.order_) {
		const Tri& t = tris[i];
		V3 e1 = t.v1 - t.v0, e2 = t.v2 - t.v0;
		s.triangles.insert(s.triangles.end(), {fbits(t.v0.x), fbits(t.v0.y), fbits(t.v0.z), t.material, fbits(e1.x), fbits(e1.y),
			fbits(e1.z), 0u, fbits(e2.x), fbits(e2.y), fbits(e2.z), 0u});
	}
	return s;
}

std::vector<uint32_t> render_reference(const Scene& scene, const Config& c) {
	std::vector<uint32_t> out((size_t)c.size * c.size);
	const Tracer tracer{scene.nodes.data(), scene.triangles.data()};
	auto run_worker = [&](uint32_t w, uint32_t step) {
		for(uint32_t y = w; y < c.size; y += step)
			for(uint32_t x = 0; x < c.size; ++x) {
				uint32_t rng = hash32(y * c.size + x);
				V3 sum = {0, 0, 0};
				for(uint32_t s = 0; s < c.spp; ++s) sum = sum + tracer.sample(x, y, c.size, c.bounces, rng);
				V3 m = sum / float(c.spp);
				auto g = [](float v) { return std::sqrt(std::clamp(v, 0.0f, 1.0f)); };
				out[(size_t)y * c.size + x] = pack({g(m.x), g(m.y), g(m.z)});
			}
	};
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
	run_worker(0, 1);
#else
	const uint32_t workers = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
	if(workers <= 1) {
		run_worker(0, 1);
	} else {
		std::vector<std::thread> threads;
		for(uint32_t w = 0; w < workers; ++w) threads.emplace_back(run_worker, w, workers);
		for(auto& t: threads) t.join();
	}
#endif
	return out;
}

}  // namespace cornell

VerifyResult verify_cornell(const Params& params, const Image& image) {
	auto c = cornell::parse(params);
	auto got = image_words(image);
	if(got.size() != (size_t)c.size * c.size)
		return {false, std::format("result has {} words, expected {}", got.size(), (size_t)c.size * c.size)};
	auto scene = cornell::build(c.detail);
	auto expected = cornell::render_reference(scene, c);

	double sq = 0;
	uint64_t exact = 0;
	for(size_t i = 0; i < got.size(); ++i) {
		if(got[i] == expected[i]) ++exact;
		for(int ch = 0; ch < 3; ++ch) {
			double d = double((got[i] >> (8 * ch)) & 0xff) - double((expected[i] >> (8 * ch)) & 0xff);
			sq += d * d;
		}
	}
	const double mse = sq / (got.size() * 3.0);
	const double psnr = mse == 0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
	// Scene-wide divergence would put the PSNR in the teens; the threshold sits well above that and
	// below the agreement two correct implementations reach (see the test's header)
	constexpr double kMinPsnr = 30.0;
	auto detail = std::format("PSNR {:.1f} dB vs the CPU reference ({:.1f}% of pixels exact; {} triangles, {} BVH nodes, depth {})",
		psnr, 100.0 * exact / got.size(), scene.triangle_count, scene.node_count, scene.depth);
	return {psnr >= kMinPsnr, detail};
}

}  // namespace nab
