# Shared Vulkan instance and device creation for Vulkan backends.
if(NOT EMSCRIPTEN)
	add_library(nab-vkdevice STATIC vk_device.cpp)
	target_include_directories(nab-vkdevice PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
	target_link_libraries(nab-vkdevice
		PUBLIC volk::volk nab-harness
		PRIVATE vk-bootstrap::vk-bootstrap)
	target_compile_definitions(nab-vkdevice PUBLIC VK_NO_PROTOTYPES)
	nab_enable_warnings(nab-vkdevice)
endif()

# Shared WebGPU instance and device creation for WebGPU backends.
if(NAB_ENABLE_WEBGPU)
	add_library(nab-wgpudevice STATIC wgpu_device.cpp)
	target_include_directories(nab-wgpudevice PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
	target_link_libraries(nab-wgpudevice PUBLIC webgpu nab-harness)
	target_compile_definitions(nab-wgpudevice PRIVATE NAB_DAWN_VERSION="${DAWN_VERSION}")
	nab_enable_warnings(nab-wgpudevice)
endif()
