#include <nab/tests/compute_plan.h>
#include <nab/tests/cornell.h>
#include <nab/tests/dispatch_chain.h>
#include <nab/tests/gpt2.h>
#include <nab/tests/kernels.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace nab::compute {

const char* entry_name(Kernel kernel) {
	switch(kernel) {
	case Kernel::ChainDependent: return "chainDependent";
	case Kernel::ChainIndependent: return "chainIndependent";
	case Kernel::ReducePartial: return "reducePartial";
	case Kernel::ReduceFinal: return "reduceFinal";
	case Kernel::ScanBlock: return "scanBlock";
	case Kernel::ScanBlockInPlace: return "scanBlockInPlace";
	case Kernel::ScanSums: return "scanSums";
	case Kernel::ScanAdd: return "scanAdd";
	case Kernel::SortHistogram: return "sortHistogram";
	case Kernel::SortScatter: return "sortScatter";
	case Kernel::Sgemm: return "sgemm";
	case Kernel::PathTrace: return "pathTrace";
	case Kernel::GptEmbed: return "gptEmbed";
	case Kernel::GptLayerNorm: return "gptLayerNorm";
	case Kernel::GptMatmul: return "gptMatmul";
	case Kernel::GptMatvec: return "gptMatvec";
	case Kernel::GptAttention: return "gptAttention";
	case Kernel::GptLogits: return "gptLogits";
	}
	return "unknown";
}

bool is_2d(Kernel kernel) { return kernel == Kernel::Sgemm || kernel == Kernel::PathTrace || kernel == Kernel::GptMatmul; }

bool is_compute(const std::string& test) {
	return test == dispatch_chain::kName || kernels::is_kernel(test) || test == cornell::kName || test == gpt2::kName;
}

namespace {

std::vector<uint32_t> as_words(const std::vector<float>& f) {
	std::vector<uint32_t> out(f.size());
	std::memcpy(out.data(), f.data(), f.size() * 4);
	return out;
}

// Exclusive scan of `count` words in buffer `data` (slot 1), in place, with `sums` (slot 2) holding
// the block sums. Appends the three passes.
void append_scan(Plan& p, int data, int sums, uint32_t count, bool barrier_before) {
	const uint32_t blocks = kernels::ceil_div(count, kernels::kScanBlock);
	p.steps.push_back({Kernel::ScanBlockInPlace, {-1, data, sums, -1}, {count}, blocks, 1, barrier_before});
	p.steps.push_back({Kernel::ScanSums, {-1, -1, sums, -1}, {blocks}, 1, 1, true});
	p.steps.push_back({Kernel::ScanAdd, {-1, data, sums, -1}, {count}, blocks, 1, true});
}

}  // namespace

Plan plan(const std::string& test, const Params& params) {
	Plan p;
	if(test == dispatch_chain::kName) {
		auto c = dispatch_chain::parse(params);
		p.buffers.push_back({(uint64_t)dispatch_chain::result_words(c) * 4, {}});
		for(uint32_t i = 0; i < c.dispatches; ++i)
			p.steps.push_back({c.dependent ? Kernel::ChainDependent : Kernel::ChainIndependent, {0, -1, -1, -1}, {i}, 1, 1,
				c.dependent && i > 0});
		p.result = 0;
	} else if(test == gpt2::kName) {
		p = gpt2::plan(gpt2::parse(params));
	} else if(test == cornell::kName) {
		auto c = cornell::parse(params);
		auto scene = cornell::build(c.detail);
		const uint64_t pixels = (uint64_t)c.size * c.size;
		p.buffers = {{scene.nodes.size() * 4, scene.nodes}, {scene.triangles.size() * 4, scene.triangles}, {pixels * 4, {}}};
		p.steps.push_back({Kernel::PathTrace, {0, 1, 2, -1}, {c.size, c.spp, c.bounces}, c.size / 16, c.size / 16, false});
		p.result = 2;
		p.result_bytes = pixels * 4;
	} else {
		auto c = kernels::parse(test, params);
		const uint32_t n = c.n;
		if(c.kernel == kernels::kReduce) {
			const uint32_t partials = kernels::ceil_div(n, kernels::kReduceTile);
			p.buffers = {{(uint64_t)n * 4, kernels::make_input(c)}, {(uint64_t)partials * 4, {}}, {256, {}}};
			p.steps.push_back({Kernel::ReducePartial, {0, 1, -1, -1}, {n}, partials, 1, false});
			p.steps.push_back({Kernel::ReduceFinal, {-1, 1, 2, -1}, {partials}, 1, 1, true});
			p.result = 2;
		} else if(c.kernel == kernels::kScan) {
			const uint32_t blocks = kernels::ceil_div(n, kernels::kScanBlock);
			p.buffers = {{(uint64_t)n * 4, kernels::make_input(c)}, {(uint64_t)n * 4, {}}, {(uint64_t)std::max(blocks, 64u) * 4, {}}};
			p.steps.push_back({Kernel::ScanBlock, {0, 1, 2, -1}, {n}, blocks, 1, false});
			p.steps.push_back({Kernel::ScanSums, {-1, -1, 2, -1}, {blocks}, 1, 1, true});
			p.steps.push_back({Kernel::ScanAdd, {-1, 1, 2, -1}, {n}, blocks, 1, true});
			p.result = 1;
		} else if(c.kernel == kernels::kSort) {
			const uint32_t tiles = n / kernels::kSortTile;
			const uint32_t hist = tiles * kernels::kSortDigits;
			const uint32_t blocks = kernels::ceil_div(hist, kernels::kScanBlock);
			if(blocks > kernels::kScanBlock) throw std::invalid_argument("sort: too many keys for a two-level histogram scan");
			// 0 input keys, 1 and 2 ping-pong keys, 3 histograms, 4 block sums
			p.buffers = {{(uint64_t)n * 4, kernels::make_input(c)}, {(uint64_t)n * 4, {}}, {(uint64_t)n * 4, {}},
				{(uint64_t)hist * 4, {}}, {(uint64_t)std::max(blocks, 64u) * 4, {}}};
			for(uint32_t pass = 0; pass < kernels::kSortPasses; ++pass) {
				const int in = pass == 0 ? 0 : 1 + (int)((pass - 1) % 2);
				const int out = 1 + (int)(pass % 2);
				const uint32_t shift = pass * kernels::kSortBits;
				p.steps.push_back({Kernel::SortHistogram, {in, 3, -1, -1}, {n, shift, tiles}, tiles, 1, pass > 0});
				append_scan(p, 3, 4, hist, true);
				p.steps.push_back({Kernel::SortScatter, {in, 3, -1, out}, {n, shift, tiles}, tiles, 1, true});
			}
			p.result = 1 + (int)((kernels::kSortPasses - 1) % 2);
		} else {
			const uint32_t tiles = n / kernels::kSgemmTile;
			p.buffers = {{(uint64_t)n * n * 4, as_words(kernels::make_matrix(c, 0))},
				{(uint64_t)n * n * 4, as_words(kernels::make_matrix(c, 1))}, {(uint64_t)n * n * 4, {}}};
			p.steps.push_back({Kernel::Sgemm, {0, 1, 2, -1}, {n}, tiles, tiles, false});
			p.result = 2;
		}
		p.result_bytes = (uint64_t)kernels::result_words(c) * 4;
	}
	if(test == dispatch_chain::kName) p.result_bytes = p.buffers[0].bytes;

	for(auto& s: p.steps)
		if(std::find(p.kernels.begin(), p.kernels.end(), s.kernel) == p.kernels.end()) p.kernels.push_back(s.kernel);
	return p;
}

}  // namespace nab::compute
