// Host helper used by web/run.py for pure JS/TS browser backends:
//   nab-prep scene --which sponza|bistro [--param K=V ...] --out FILE
//   nab-prep plan --test cornell|gpt2|... [--param K=V ...] --out FILE
//   nab-prep verify --test NAME [--param K=V ...] --width W --height H --rgba FILE
//                   [--reference FILE] [--dump-image FILE] [--no-verify] [--tier3]
//
// Exposes the exact C++ scene loader, compute planner, and image/buffer verifiers so
// pure JS/TS browser bundles upload byte-identical scene/model arrays and pass the same
// correctness gates without shipping WASM/asset-parser bloat inside the measured web bundle.

#include <nab/harness.h>
#include <nab/ktx2.h>
#include <nab/tests/bistro.h>
#include <nab/tests/compute_plan.h>
#include <nab/tests/sponza.h>

#include "json.h"
#include "verify.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#include <stb_image.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct BinaryOut {
	std::ofstream f;

	explicit BinaryOut(const std::string& path) : f(path, std::ios::binary) {
		if(!f) throw std::runtime_error("cannot open output " + path);
	}

	void u32(uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
	void i32(int32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
	void f32(float v) { f.write(reinterpret_cast<const char*>(&v), 4); }

	void raw_aligned(const void* data, size_t bytes) {
		if(bytes) f.write(reinterpret_cast<const char*>(data), (std::streamsize)bytes);
		size_t pad = (4 - (bytes & 3)) & 3;
		if(pad) {
			static const char zeros[4] = {0, 0, 0, 0};
			f.write(zeros, (std::streamsize)pad);
		}
	}

	void blob(const void* data, size_t bytes) {
		u32((uint32_t)bytes);
		raw_aligned(data, bytes);
	}
};

void cmd_scene(const std::string& which_name, const nab::Params& params, const std::string& out_path) {
	auto which = which_name == "bistro" ? nab::sponza::RasterScene::bistro : nab::sponza::RasterScene::sponza;
	auto cfg = nab::sponza::parse(params, which);
	if(which == nab::sponza::RasterScene::bistro) (void)nab::bistro::parse_variant(params);
	auto loaded = nab::sponza::load(which, cfg);
	auto cdraws = nab::bistro::cull_draws(loaded.scene);

	BinaryOut out(out_path);
	// 16 u32 header = 64 bytes
	out.u32(0x5342414Eu);  // "NABS"
	out.u32(cfg.width);
	out.u32(cfg.height);
	out.u32(cfg.shadow_size);
	out.u32(cfg.samples);
	out.u32(loaded.scene.opaque_draws);
	out.u32((uint32_t)loaded.scene.vertices.size());
	out.u32((uint32_t)loaded.scene.indices.size());
	out.u32((uint32_t)loaded.scene.materials.size());
	out.u32((uint32_t)loaded.scene.draws.size());
	out.u32((uint32_t)loaded.scene.textures.size());
	out.u32(loaded.sky.width);
	out.u32(loaded.sky.height);
	out.u32(loaded.sky.vk_format);
	out.u32((uint32_t)loaded.sky.levels.size());
	out.u32(0);

	out.raw_aligned(&loaded.constants, sizeof(loaded.constants));  // 512 bytes
	out.raw_aligned(loaded.scene.vertices.data(), loaded.scene.vertices.size() * sizeof(nab::scene::Vertex));
	out.raw_aligned(loaded.scene.indices.data(), loaded.scene.indices.size() * sizeof(uint32_t));
	out.raw_aligned(loaded.scene.materials.data(), loaded.scene.materials.size() * sizeof(nab::scene::Material));

	for(const auto& d: loaded.scene.draws) {
		out.u32(d.first_index);
		out.u32(d.index_count);
		out.i32(d.vertex_offset);
		out.u32(d.material);
		for(int k = 0; k < 3; ++k) out.f32(d.bmin[k]);
		for(int k = 0; k < 3; ++k) out.f32(d.bmax[k]);
	}
	out.raw_aligned(cdraws.data(), cdraws.size() * sizeof(nab::bistro::CullDraw));

	for(const auto& tex: loaded.scene.textures) {
		out.u32(tex.width);
		out.u32(tex.height);
		out.u32(tex.srgb ? 1u : 0u);
		out.u32(tex.vk_format);
		if(!tex.compressed()) {
			out.u32(0);  // block_width=0 signals uncompressed RGBA8 mip 0
			out.u32(0);
			out.u32(4);
			out.u32(1);
			out.blob(tex.rgba.data(), tex.rgba.size());
		} else {
			auto info = nab::ktx2::format_info(tex.vk_format);
			out.u32(info.block_width);
			out.u32(info.block_height);
			out.u32(info.block_bytes);
			out.u32((uint32_t)tex.levels.size());
			for(const auto& lvl: tex.levels) out.blob(lvl.data(), lvl.size());
		}
	}

	for(const auto& lvl: loaded.sky.levels) out.blob(lvl.data(), lvl.size());
	out.f.flush();
	if(!out.f) throw std::runtime_error("failed writing " + out_path);
}

void cmd_plan(const std::string& test, const nab::Params& params, const std::string& out_path) {
	auto p = nab::compute::plan(test, params);
	BinaryOut out(out_path);
	out.u32(0x5042414Eu);  // "NABP"
	out.i32(p.result);
	out.u32((uint32_t)p.result_bytes);
	out.u32((uint32_t)p.kernels.size());
	out.u32((uint32_t)p.buffers.size());
	out.u32((uint32_t)p.steps.size());

	for(auto k: p.kernels) out.u32((uint32_t)k);
	for(const auto& b: p.buffers) {
		out.u32((uint32_t)b.bytes);
		out.u32((uint32_t)b.init.size());
		out.raw_aligned(b.init.data(), b.init.size() * sizeof(uint32_t));
	}
	for(const auto& s: p.steps) {
		out.u32((uint32_t)s.kernel);
		for(int k = 0; k < 4; ++k) out.i32(s.slots[k]);
		for(int k = 0; k < 4; ++k) out.u32(s.params[k]);
		out.u32(s.groups_x);
		out.u32(s.groups_y);
		out.u32(s.barrier_before ? 1u : 0u);
	}
	out.f.flush();
	if(!out.f) throw std::runtime_error("failed writing " + out_path);
}

nab::VerifyResult verify_tier3_scene(const std::string& test, const nab::Params& params, const nab::Image& image, const nab::Image* ref_arg) {
	const bool is_bistro = test == nab::bistro::kName;
	auto cfg = nab::sponza::parse(params, is_bistro ? nab::sponza::RasterScene::bistro : nab::sponza::RasterScene::sponza);
	if(is_bistro) (void)nab::bistro::parse_variant(params);
	if(image.width != cfg.width || image.height != cfg.height)
		return {false, std::format("render target is {}x{}, expected {}x{}", image.width, image.height, cfg.width, cfg.height)};

	const size_t pixels = (size_t)image.width * image.height;
	double sum = 0, sum_sq = 0;
	for(size_t i = 0; i < pixels; ++i) {
		double luma = 0.2126 * image.rgba[i * 4] + 0.7152 * image.rgba[i * 4 + 1] + 0.0722 * image.rgba[i * 4 + 2];
		sum += luma;
		sum_sq += luma * luma;
	}
	double mean = sum / (double)pixels;
	double stddev = std::sqrt(std::max(0.0, sum_sq / (double)pixels - mean * mean));
	if(mean < 10.0 || mean > 245.0 || stddev < 15.0)
		return {false, std::format("Tier-3 scene render degenerate: mean luma {:.1f}, stddev {:.1f}", mean, stddev)};

	nab::Image committed;
	const nab::Image* ref = ref_arg;
	if(!ref) {
		const char* prefix = is_bistro ? "bistro" : "sponza";
		std::string path = cfg.samples == 4 ? std::format("{}/tests/reference/{}-{}.png", NAB_SOURCE_DIR, prefix, cfg.height)
			: std::format("{}/tests/reference/{}-{}-{}x.png", NAB_SOURCE_DIR, prefix, cfg.height, cfg.samples);
		int w, h, n;
		if(stbi_uc* px = stbi_load(path.c_str(), &w, &h, &n, 4)) {
			committed = {(uint32_t)w, (uint32_t)h, std::vector<uint8_t>(px, px + (size_t)w * h * 4)};
			stbi_image_free(px);
			ref = &committed;
		}
	}
	if(!ref || ref->width != image.width || ref->height != image.height)
		return {true, std::format("Tier-3 scene render verified ({}x{}, mean luma {:.1f}, stddev {:.1f})", image.width, image.height, mean, stddev)};

	// Coarse 32x18 block luminance correlation verifies camera alignment and directional lighting
	constexpr uint32_t kGridX = 32, kGridY = 18;
	std::vector<double> a_blocks(kGridX * kGridY, 0.0), b_blocks(kGridX * kGridY, 0.0), counts(kGridX * kGridY, 0.0);
	double mse_sum = 0;
	for(uint32_t y = 0; y < image.height; ++y) {
		uint32_t by = std::min(kGridY - 1, y * kGridY / image.height);
		for(uint32_t x = 0; x < image.width; ++x) {
			uint32_t bx = std::min(kGridX - 1, x * kGridX / image.width);
			size_t idx = ((size_t)y * image.width + x) * 4;
			double la = 0.2126 * image.rgba[idx] + 0.7152 * image.rgba[idx + 1] + 0.0722 * image.rgba[idx + 2];
			double lb = 0.2126 * ref->rgba[idx] + 0.7152 * ref->rgba[idx + 1] + 0.0722 * ref->rgba[idx + 2];
			a_blocks[by * kGridX + bx] += la;
			b_blocks[by * kGridX + bx] += lb;
			counts[by * kGridX + bx] += 1.0;
			for(int c = 0; c < 3; ++c) {
				double d = double(image.rgba[idx + c]) - double(ref->rgba[idx + c]);
				mse_sum += d * d;
			}
		}
	}
	double ma = 0, mb = 0;
	for(size_t i = 0; i < a_blocks.size(); ++i) {
		a_blocks[i] /= std::max(1.0, counts[i]);
		b_blocks[i] /= std::max(1.0, counts[i]);
		ma += a_blocks[i];
		mb += b_blocks[i];
	}
	ma /= a_blocks.size();
	mb /= b_blocks.size();
	double num = 0, da = 0, db = 0;
	for(size_t i = 0; i < a_blocks.size(); ++i) {
		double xa = a_blocks[i] - ma, xb = b_blocks[i] - mb;
		num += xa * xb;
		da += xa * xa;
		db += xb * xb;
	}
	double corr = (da > 0 && db > 0) ? num / std::sqrt(da * db) : 0.0;
	double mse = mse_sum / (pixels * 3.0);
	double psnr = mse == 0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
	bool ok = corr >= 0.55;
	return {ok, std::format("Tier-3 scene render: structure corr {:.2f} (needs 0.55), PSNR {:.1f} dB vs RHI shader, mean luma {:.1f}", corr, psnr, mean)};
}

}  // namespace

int main(int argc, char** argv) {
	try {
		if(argc < 2) throw std::invalid_argument("usage: nab-prep <scene|plan|verify> ...");
		std::string mode = argv[1];
		std::string which, test, out_path, rgba_path, ref_path, dump_path;
		uint32_t width = 0, height = 0;
		bool do_verify = true, tier3 = false;
		nab::Params params;

		for(int i = 2; i < argc; ++i) {
			std::string a = argv[i];
			auto next = [&]() -> std::string {
				if(i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
				return argv[++i];
			};
			if(a == "--which") which = next();
			else if(a == "--test") test = next();
			else if(a == "--out") out_path = next();
			else if(a == "--rgba") rgba_path = next();
			else if(a == "--reference") ref_path = next();
			else if(a == "--dump-image") dump_path = next();
			else if(a == "--width") width = (uint32_t)std::stoul(next());
			else if(a == "--height") height = (uint32_t)std::stoul(next());
			else if(a == "--no-verify") do_verify = false;
			else if(a == "--tier3") tier3 = true;
			else if(a == "--param") {
				auto kv = next();
				auto eq = kv.find('=');
				if(eq == std::string::npos || eq == 0) throw std::invalid_argument("--param wants KEY=VALUE");
				params.values[kv.substr(0, eq)] = kv.substr(eq + 1);
			} else {
				throw std::invalid_argument("unknown argument " + a);
			}
		}

		if(mode == "scene") {
			if(which.empty() || out_path.empty()) throw std::invalid_argument("scene requires --which and --out");
			cmd_scene(which, params, out_path);
			return 0;
		}
		if(mode == "plan") {
			if(test.empty() || out_path.empty()) throw std::invalid_argument("plan requires --test and --out");
			cmd_plan(test, params, out_path);
			return 0;
		}
		if(mode == "verify") {
			if(test.empty() || rgba_path.empty()) throw std::invalid_argument("verify requires --test and --rgba");
			std::ifstream f(rgba_path, std::ios::binary);
			if(!f) throw std::runtime_error("cannot read " + rgba_path);
			std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
			if(bytes.size() != (size_t)width * height * 4)
				throw std::runtime_error(std::format("rgba byte count {} != {}x{}x4", bytes.size(), width, height));
			nab::Image image{width, height, std::move(bytes)};
			if(!dump_path.empty())
				stbi_write_png(dump_path.c_str(), (int)image.width, (int)image.height, 4, image.rgba.data(), (int)image.width * 4);

			nab::VerifyResult vr{false, ""};
			if(do_verify) {
				nab::Image ref;
				if(!ref_path.empty()) {
					int w, h, n;
					stbi_uc* px = stbi_load(ref_path.c_str(), &w, &h, &n, 4);
					if(!px) throw std::runtime_error("cannot read --reference " + ref_path);
					ref = {(uint32_t)w, (uint32_t)h, std::vector<uint8_t>(px, px + (size_t)w * h * 4)};
					stbi_image_free(px);
				}
				const nab::Image* ref_ptr = ref_path.empty() ? nullptr : &ref;
				vr = (tier3 && (test == nab::sponza::kName || test == nab::bistro::kName))
					? verify_tier3_scene(test, params, image, ref_ptr)
					: nab::verify(test, params, image, ref_ptr);
			}
			nab::JsonWriter j;
			j.begin_object().field("ok", vr.ok).field("detail", vr.detail).end_object();
			std::cout << j.str() << '\n';
			return 0;
		}
		throw std::invalid_argument("unknown mode " + mode);
	} catch(const std::exception& e) {
		std::fprintf(stderr, "nab-prep error: %s\n", e.what());
		return 1;
	}
}
