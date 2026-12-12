# Build no-api on Vulkan, embedding Slang sources compiled at runtime with the pinned NOAPI_SLANG_ROOT release.
include(${PROJECT_SOURCE_DIR}/backends/noapi/tests.cmake)

# Define nab-noapi-vulkan<suffix> with optional no-api ablations from ablations.h.
function(nab_noapi_vulkan_backend suffix ablations)
	set(target nab-noapi-vulkan${suffix})
	nab_add_backend(noapi-vulkan${suffix} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/backend.cpp)
	nab_noapi_tests(${target})
	# Expose this directory's noapi_backend.h to the shared no-api tests.
	target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR})
	target_link_libraries(${target} PRIVATE
		noapi-vulkan
		nab-vkdevice
		vk-bootstrap::vk-bootstrap
		volk::volk
	)
	# Require C++26 for no-api headers.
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
