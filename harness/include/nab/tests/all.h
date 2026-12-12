#pragma once
// Every test definition, for backend dispatch on test name.

#include <nab/tests/binding_changes.h>
#include <nab/tests/bistro.h>
#include <nab/tests/compute_plan.h>
#include <nab/tests/cornell.h>
#include <nab/tests/create_destroy.h>
#include <nab/tests/dispatch_chain.h>
#include <nab/tests/drawcalls.h>
#include <nab/tests/gpt2.h>
#include <nab/tests/kernels.h>
#include <nab/tests/pipeline_create.h>
#include <nab/tests/postprocess.h>
#include <nab/tests/sponza.h>
#include <nab/tests/transfer.h>

namespace nab {

	[[nodiscard]] inline std::vector<std::string> all_tests() {
		return {
			drawcalls::kName,
			dispatch_chain::kName,
			binding_changes::kName,
			create_destroy::kName,
			transfer::kName,
			postprocess::kName,
			pipeline_create::kName,
			kernels::kReduce,
			kernels::kScan,
			kernels::kSort,
			kernels::kSgemm,
			cornell::kName,
			sponza::kName,
			bistro::kName,
			gpt2::kName,
		};
	}

} // namespace nab
