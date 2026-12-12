# no-api on its WebGPU backend (Dawn). Shaders are Slang source that no-api compiles to WGSL at
# runtime with the same pinned Slang release the raw Dawn baseline compiles with offline.
include(${PROJECT_SOURCE_DIR}/backends/noapi/tests.cmake)

# nab_noapi_webgpu_backend(<suffix> <ablations>)
# Adds nab-noapi-webgpu<suffix>, the backend with no-api's <ablations> applied (see no-api's ablations.h),
# or as shipped when both are empty.
function(nab_noapi_webgpu_backend suffix ablations)
	set(target nab-noapi-webgpu${suffix})
	nab_add_backend(noapi-webgpu${suffix} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/backend.cpp)
	nab_noapi_tests(${target})
	# The no-api tests are shared with the other no-api backend; they include noapi_backend.h from here
	target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR})
	target_link_libraries(${target} PRIVATE
		noapi-webgpu
		nab-wgpudevice
	)
	# no-api's headers want C++26 (<expected>, <print>, #elifdef)
	set_target_properties(${target} PROPERTIES CXX_STANDARD 26)
	if(ablations)
		target_compile_definitions(${target} PRIVATE NAB_NOAPI_ABLATIONS=${ablations} NAB_NOAPI_SUFFIX="${suffix}")
	endif()
endfunction()

if(NAB_NOAPI_ABLATIONS)
	nab_noapi_webgpu_backend(-addradd ABLATION_ADDRESS_ADD)
	nab_noapi_webgpu_backend(-rootbuf ABLATION_ROOT_DATA_BUFFERS)
	nab_noapi_webgpu_backend(-samplerlookup ABLATION_SAMPLER_LOOKUP)
	nab_noapi_webgpu_backend(-nobatch ABLATION_NO_DRAW_BATCHING)
	nab_noapi_webgpu_backend(-autosync ABLATION_AUTO_SYNC)
	nab_noapi_webgpu_backend(-nomonocache ABLATION_NO_MONOTEXTURE_CACHE)
	nab_noapi_webgpu_backend(-monoswitch ABLATION_MONOBUFFER_SWITCH)
else()
	nab_noapi_webgpu_backend("" "")
endif()
