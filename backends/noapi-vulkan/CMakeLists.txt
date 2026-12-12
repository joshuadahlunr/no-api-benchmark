# no-api on its Vulkan backend. Shaders are Slang source compiled by no-api at runtime, so they are
# embedded as text rather than as SPIR-V; the runtime compiler is the same pinned Slang release
# (NOAPI_SLANG_ROOT) the other backends compile with offline, with the same options.
include(${PROJECT_SOURCE_DIR}/backends/noapi/tests.cmake)

# nab_noapi_vulkan_backend(<suffix> <ablations>)
# Adds nab-noapi-vulkan<suffix>, the backend with no-api's <ablations> applied (see no-api's ablations.h),
# or as shipped when both are empty.
function(nab_noapi_vulkan_backend suffix ablations)
	set(target nab-noapi-vulkan${suffix})
	nab_add_backend(noapi-vulkan${suffix} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/backend.cpp)
	nab_noapi_tests(${target})
	# The no-api tests are shared with the other no-api backend; they include noapi_backend.h from here
	target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR})
	target_link_libraries(${target} PRIVATE
		noapi-vulkan
		nab-vkdevice
		vk-bootstrap::vk-bootstrap
		volk::volk
	)
	# no-api's headers want C++26 (<expected>, <print>, #elifdef)
	set_target_properties(${target} PROPERTIES CXX_STANDARD 26)
	if(ablations)
		target_compile_definitions(${target} PRIVATE NAB_NOAPI_ABLATIONS=${ablations} NAB_NOAPI_SUFFIX="${suffix}")
	endif()
endfunction()

if(NAB_NOAPI_ABLATIONS)
	nab_noapi_vulkan_backend(-addradd ABLATION_ADDRESS_ADD)
	nab_noapi_vulkan_backend(-nobatch ABLATION_NO_DRAW_BATCHING)
	nab_noapi_vulkan_backend(-heapcopy ABLATION_DESCRIPTOR_HEAP_COPY)
else()
	nab_noapi_vulkan_backend("" "")
endif()
