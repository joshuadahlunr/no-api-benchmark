# LightweightVK, built the way its own README and samples build it: its CMake fetches the
# dependencies it pins (glslang, volk, VMA, SPIRV-Reflect, ...) through deploy_deps.py. Only the
# core library is built; samples, profilers, windowing and the ML extensions are switched off,
# since none of them is on the measured path.

set(LVK_DEPLOY_DEPS ON CACHE BOOL "" FORCE)
set(LVK_DEPLOY_SCREENSHOT_TESTS OFF CACHE BOOL "" FORCE)
set(LVK_WITH_SAMPLES OFF CACHE BOOL "" FORCE)
# Its default; the ImGui helper built into LVKLibrary does not compile without a windowing library.
# The benchmark still creates its context headlessly and never opens a window.
set(LVK_WITH_GLFW ON CACHE BOOL "" FORCE)
set(LVK_WITH_SDL3 OFF CACHE BOOL "" FORCE)
set(LVK_WITH_TRACY OFF CACHE BOOL "" FORCE)
set(LVK_WITH_TRACY_GPU OFF CACHE BOOL "" FORCE)
set(LVK_WITH_IMPLOT OFF CACHE BOOL "" FORCE)
set(LVK_WITH_OPENXR OFF CACHE BOOL "" FORCE)
set(LVK_WITH_TENSORS OFF CACHE BOOL "" FORCE)
set(LVK_WITH_ML_EMULATION_LAYER OFF CACHE BOOL "" FORCE)
set(LVK_WITH_SLANG OFF CACHE BOOL "" FORCE)
set(LVK_WITH_WAYLAND OFF CACHE BOOL "" FORCE)
# Local patches (patches/lightweightvk-*.patch), each disclosed in the results as device.lvk_patches. Applied
# to the submodule's working tree once; one already applied is left alone, one that applies neither way fails.
#   optional-input-attachment-indexing  shaderInputAttachmentArrayDynamicIndexing is enabled only where the
#       device has it, as lvk already does for other features: Mesa's anv lacks it, and no test uses it.
set(NAB_LVK_DIR ${PROJECT_SOURCE_DIR}/third_party/lightweightvk)
file(GLOB nab_lvk_patch_files ${PROJECT_SOURCE_DIR}/patches/lightweightvk-*.patch)
list(SORT nab_lvk_patch_files)
set(NAB_LVK_PATCHES "")
find_package(Git REQUIRED)
foreach(patch ${nab_lvk_patch_files})
	get_filename_component(name ${patch} NAME_WE)
	string(REPLACE "lightweightvk-" "" name ${name})
	execute_process(COMMAND ${GIT_EXECUTABLE} -C ${NAB_LVK_DIR} apply --reverse --check ${patch} RESULT_VARIABLE already ERROR_QUIET)
	if(NOT already EQUAL 0)
		execute_process(COMMAND ${GIT_EXECUTABLE} -C ${NAB_LVK_DIR} apply ${patch} RESULT_VARIABLE applied)
		if(NOT applied EQUAL 0)
			message(FATAL_ERROR "patches/${name}: does not apply to third_party/lightweightvk")
		endif()
		message(STATUS "LightweightVK: applied patch ${name}")
	endif()
	list(APPEND NAB_LVK_PATCHES ${name})
endforeach()
string(REPLACE ";" "," NAB_LVK_PATCHES "${NAB_LVK_PATCHES}")

add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/lightweightvk ${PROJECT_BINARY_DIR}/third_party/lightweightvk)
if(NAB_ENABLE_LTO)
	set_target_properties(LVKLibrary LVKVulkan PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
endif()
