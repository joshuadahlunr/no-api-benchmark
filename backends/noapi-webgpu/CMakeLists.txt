# Build no-api on WebGPU, embedding Slang sources compiled to WGSL at runtime with the pinned Slang release.
include(${PROJECT_SOURCE_DIR}/backends/noapi/tests.cmake)

# Define nab-noapi-webgpu<suffix> with optional no-api ablations from ablations.h.
function(nab_noapi_webgpu_backend suffix ablations)
	set(target nab-noapi-webgpu${suffix})
	nab_add_backend(noapi-webgpu${suffix} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/backend.cpp)
	nab_noapi_tests(${target})
	# Expose this directory's noapi_backend.h to the shared no-api tests.
	target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR})
	target_link_libraries(${target} PRIVATE
		noapi-webgpu
		nab-wgpudevice
	)
	# Require C++26 for no-api headers.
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
