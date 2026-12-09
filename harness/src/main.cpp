// Benchmark driver shared by every backend executable.
//
//   nab-<backend> --test drawcalls --param draws=10000 --param variant=push --out result.json
//
// Runs warmup + measured frames, then verifies the final image and writes one JSON object.
// Exit codes: 0 ok, 1 error, 2 verification failed, 3 unsupported on this backend.

#include <nab/harness.h>

#include "host_info.h"
#include "json.h"
#include "stats.h"
#include "verify.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#include <stb_image.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>

#ifndef NAB_BUILD_TYPE
#define NAB_BUILD_TYPE "unknown"
#endif
#ifndef NAB_BACKEND_SUFFIX
#define NAB_BACKEND_SUFFIX ""
#endif

namespace nab {

std::string Params::get(const std::string& key, const std::string& fallback) const {
	read_.insert(key);
	auto it = values.find(key);
	return it == values.end() ? fallback : it->second;
}

int64_t Params::get_int(const std::string& key, int64_t fallback) const {
	read_.insert(key);
	auto it = values.find(key);
	if(it == values.end()) return fallback;
	char* end = nullptr;
	long long v = std::strtoll(it->second.c_str(), &end, 0);
	if(end == it->second.c_str() || *end != '\0')
		throw std::invalid_argument("parameter " + key + "=" + it->second + " is not an integer");
	return v;
}

std::vector<std::string> Params::unused() const {
	std::vector<std::string> out;
	for(auto& [k, v]: values)
		if(!read_.contains(k)) out.push_back(k);
	return out;
}

}  // namespace nab

namespace {

struct Options {
	std::string test;
	nab::Params params;
	nab::BackendOptions backend;
	uint64_t warmup = 100;
	uint64_t frames = 1000;
	std::string out;
	std::string dump_image;
	std::string reference;
	bool samples = false;
	bool verify = true;
	bool list = false;
};

[[noreturn]] void usage(const char* argv0, int code) {
	std::fprintf(code ? stderr : stdout,
		"usage: %s --test NAME [options]\n"
		"  --list               list the tests this backend implements\n"
		"  --param KEY=VALUE    test parameter (repeatable)\n"
		"  --warmup N           frames run before measuring (default 100)\n"
		"  --frames N           measured frames (default 1000)\n"
		"  --out FILE           write the JSON result here instead of stdout\n"
		"  --device SUBSTRING   pick the GPU whose name contains SUBSTRING\n"
		"  --validation         enable API validation (results are marked invalid)\n"
		"  --samples            include every per-frame sample in the JSON\n"
		"  --dump-image FILE    write the final render target as PNG\n"
		"  --reference FILE     PNG the final image is compared with, for tests verified against\n"
		"                       another backend's output (run_all.py passes raw Vulkan's)\n"
		"  --no-verify          skip verifying the final image\n",
		argv0);
	std::exit(code);
}

Options parse_args(int argc, char** argv) {
	Options o;
	for(int i = 1; i < argc; ++i) {
		std::string a = argv[i];
		auto next = [&]() -> std::string {
			if(i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); usage(argv[0], 1); }
			return argv[++i];
		};
		if(a == "--help" || a == "-h") usage(argv[0], 0);
		else if(a == "--list") o.list = true;
		else if(a == "--test") o.test = next();
		else if(a == "--param") {
			auto kv = next();
			auto eq = kv.find('=');
			if(eq == std::string::npos || eq == 0) { std::fprintf(stderr, "--param wants KEY=VALUE\n"); usage(argv[0], 1); }
			o.params.values[kv.substr(0, eq)] = kv.substr(eq + 1);
		}
		else if(a == "--warmup") o.warmup = std::stoull(next());
		else if(a == "--frames") o.frames = std::stoull(next());
		else if(a == "--out") o.out = next();
		else if(a == "--device") o.backend.device = next();
		else if(a == "--validation") o.backend.validation = true;
		else if(a == "--samples") o.samples = true;
		else if(a == "--dump-image") o.dump_image = next();
		else if(a == "--reference") o.reference = next();
		else if(a == "--no-verify") o.verify = false;
		else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0], 1); }
	}
	if(!o.list && o.test.empty()) usage(argv[0], 1);
	if(o.frames == 0) { std::fprintf(stderr, "--frames must be at least 1\n"); std::exit(1); }
	return o;
}

std::string utc_now() {
	auto t = std::time(nullptr);
	char buf[32];
	std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
	return buf;
}

void write_stats(nab::JsonWriter& j, std::string_view name, const nab::Stats& s) {
	j.key(name).begin_object()
		.field("n", (uint64_t)s.n)
		.field("mean", s.mean).field("stddev", s.stddev)
		.field("min", s.min).field("p5", s.p5).field("median", s.median)
		.field("p95", s.p95).field("p99", s.p99).field("max", s.max)
		.end_object();
}

// Time to first frame, split into its parts: device and framework setup, the test's own setup
// (buffers, pipelines), and recording + submitting the first frame
struct Startup {
	double backend_ns = 0, test_ns = 0, first_frame_ns = 0, to_first_frame_ns = 0;
};

struct Outcome {
	std::string status = "error";  // ok | verify_failed | unsupported | error
	std::string detail;
	std::vector<double> cpu, frame, gpu;
	bool verified = false;
};

int exit_code(const std::string& status) {
	if(status == "ok") return 0;
	if(status == "verify_failed") return 2;
	if(status == "unsupported") return 3;
	return 1;
}

}  // namespace

int main(int argc, char** argv) {
	using clock = std::chrono::steady_clock;
	const auto process_start = clock::now();
	auto opts = parse_args(argc, argv);

	std::unique_ptr<nab::Backend> backend;
	Startup startup;
	try {
		backend = nab::create_backend(opts.backend);
		startup.backend_ns = std::chrono::duration<double, std::nano>(clock::now() - process_start).count();
	} catch(const std::exception& e) {
		std::fprintf(stderr, "failed to create backend: %s\n", e.what());
		return 1;
	}

	if(opts.list) {
		for(auto& t: backend->tests()) std::printf("%s\n", t.c_str());
		return 0;
	}

	Outcome r;
	try {
		const auto test_start = clock::now();
		auto test = backend->create_test(opts.test, opts.params);
		startup.test_ns = std::chrono::duration<double, std::nano>(clock::now() - test_start).count();
		if(auto unused = opts.params.unused(); !unused.empty()) {
			std::string names;
			for(auto& u: unused) names += (names.empty() ? "" : ", ") + u;
			throw std::invalid_argument("unknown parameter(s) for " + opts.test + ": " + names);
		}

		const uint64_t total = opts.warmup + opts.frames;
		r.cpu.reserve(opts.frames);
		r.frame.reserve(opts.frames);
		r.gpu.reserve(opts.frames);
		auto take_gpu = [&](const std::vector<nab::GpuSample>& samples) {
			for(auto& s: samples)
				if(s.frame >= opts.warmup) r.gpu.push_back(s.ns);
		};
		for(uint64_t i = 0; i < total; ++i) {
			auto t0 = clock::now();
			auto f = test->frame(i);
			auto t1 = clock::now();
			if(i == 0) {
				startup.first_frame_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
				startup.to_first_frame_ns = std::chrono::duration<double, std::nano>(t1 - process_start).count();
			}
			if(i >= opts.warmup) {
				r.cpu.push_back(f.cpu_ns);
				r.frame.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
			}
			take_gpu(f.gpu);
		}
		take_gpu(test->drain());

		r.status = "ok";
		if(opts.verify || !opts.dump_image.empty()) {
			auto image = test->readback();
			if(!opts.dump_image.empty())
				stbi_write_png(opts.dump_image.c_str(), (int)image.width, (int)image.height, 4, image.rgba.data(), (int)image.width * 4);
			if(opts.verify) {
				nab::Image reference;
				if(!opts.reference.empty()) {
					int w, h, n;
					stbi_uc* px = stbi_load(opts.reference.c_str(), &w, &h, &n, 4);
					if(!px) throw std::runtime_error("cannot read --reference " + opts.reference);
					reference = {(uint32_t)w, (uint32_t)h, std::vector<uint8_t>(px, px + (size_t)w * h * 4)};
					stbi_image_free(px);
				}
				auto v = nab::verify(opts.test, opts.params, image, opts.reference.empty() ? nullptr : &reference);
				r.verified = v.ok;
				r.detail = v.detail;
				if(!v.ok) r.status = "verify_failed";
			}
		}
	} catch(const nab::Unsupported& e) {
		r.status = "unsupported";
		r.detail = e.what();
	} catch(const std::exception& e) {
		r.status = "error";
		r.detail = e.what();
	}

	nab::JsonWriter j;
	j.begin_object();
	j.field("schema", 1);
	j.field("timestamp", utc_now());
	j.field("backend", backend->name() + NAB_BACKEND_SUFFIX);
	j.field("test", opts.test);
	j.key("params").begin_object();
	for(auto& [k, v]: opts.params.values) j.field(k, v);
	j.end_object();
	j.field("status", r.status);
	j.field("detail", r.detail);
	j.field("verified", r.verified);

	auto dev = backend->device_info();
	j.key("device").begin_object()
		.field("api", dev.api).field("api_version", dev.api_version)
		.field("name", dev.device_name)
		.field("driver_name", dev.driver_name).field("driver_info", dev.driver_info)
		.field("driver_version", dev.driver_version)
		.field("vendor_id", dev.vendor_id).field("device_id", dev.device_id);
	for(auto& [k, v]: dev.extra) j.field(k, v);
	j.end_object();

	auto host = nab::host_info();
	j.key("host").begin_object();
	for(auto& [k, v]: host) j.field(k, v);
	j.end_object();

	j.key("config").begin_object()
		.field("warmup", opts.warmup).field("frames", opts.frames)
		.field("validation", opts.backend.validation)
		.field("build_type", NAB_BUILD_TYPE)
		.field("compiler", nab::compiler_id())
		.end_object();

	if(r.status == "ok" || r.status == "verify_failed") {
		j.key("metrics").begin_object();
		write_stats(j, "cpu_ns", nab::compute_stats(r.cpu));
		write_stats(j, "gpu_ns", nab::compute_stats(r.gpu));
		write_stats(j, "frame_ns", nab::compute_stats(r.frame));
		j.end_object();
		j.key("startup").begin_object()
			.field("backend_ns", startup.backend_ns).field("test_ns", startup.test_ns)
			.field("first_frame_ns", startup.first_frame_ns).field("to_first_frame_ns", startup.to_first_frame_ns)
			.end_object();
		if(opts.samples) {
			j.key("samples").begin_object();
			j.array("cpu_ns", r.cpu).array("gpu_ns", r.gpu).array("frame_ns", r.frame);
			j.end_object();
		}
	}
	j.end_object();

	if(opts.out.empty()) {
		std::cout << j.str() << '\n';
	} else {
		std::ofstream f(opts.out);
		f << j.str() << '\n';
		if(!f) { std::fprintf(stderr, "failed to write %s\n", opts.out.c_str()); return 1; }
	}
	if(r.status != "ok") std::fprintf(stderr, "%s: %s\n", r.status.c_str(), r.detail.c_str());
	return exit_code(r.status);
}
