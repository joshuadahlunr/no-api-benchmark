# sebbbi/NoGraphicsAPI, built the way its README builds it: the static library and its utility
# library (bump allocator, upload queue, texture allocator), headless, examples and tests off.
#
# Local patches (patches/nographicsapi-*.patch), each disclosed in the results as device.nga_patches.
# Applied to the submodule's working tree once; one already applied is left alone, one that applies
# neither way fails.
#   optional-gen12-features  VK_EXT_mesh_shader and shaderStorageImageReadWithoutFormat are enabled
#       only where the device has them (mesh PSOs fail without the former): Mesa's anv has neither on
#       Gen12 (Xe-LP) iGPUs, and no test draws meshlets or reads a storage image. Timestamps are kept on
#       queues whose counters have fewer than 64 valid bits (anv's have 36, which wrap after about an
#       hour), where NoGraphicsAPI would otherwise turn them off.
set(NOGRAPHICSAPI_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(NOGRAPHICSAPI_BUILD_TESTS OFF CACHE BOOL "" FORCE)

set(NAB_NGA_DIR ${PROJECT_SOURCE_DIR}/third_party/NoGraphicsAPI)
file(GLOB nab_nga_patch_files ${PROJECT_SOURCE_DIR}/patches/nographicsapi-*.patch)
list(SORT nab_nga_patch_files)
set(NAB_NGA_PATCHES "")
find_package(Git REQUIRED)
foreach(patch ${nab_nga_patch_files})
	get_filename_component(name ${patch} NAME_WE)
	string(REPLACE "nographicsapi-" "" name ${name})
	execute_process(COMMAND ${GIT_EXECUTABLE} -C ${NAB_NGA_DIR} apply --reverse --check ${patch} RESULT_VARIABLE already ERROR_QUIET)
	if(NOT already EQUAL 0)
		execute_process(COMMAND ${GIT_EXECUTABLE} -C ${NAB_NGA_DIR} apply ${patch} RESULT_VARIABLE applied)
		if(NOT applied EQUAL 0)
			message(FATAL_ERROR "patches/${name}: does not apply to third_party/NoGraphicsAPI")
		endif()
		message(STATUS "NoGraphicsAPI: applied patch ${name}")
	endif()
	list(APPEND NAB_NGA_PATCHES ${name})
endforeach()
string(REPLACE ";" "," NAB_NGA_PATCHES "${NAB_NGA_PATCHES}")

add_subdirectory(${NAB_NGA_DIR} ${PROJECT_BINARY_DIR}/third_party/NoGraphicsAPI)
if(NAB_ENABLE_LTO)
	set_target_properties(NoGraphicsAPI NoGraphicsAPIUtility_allocators NoGraphicsAPIUtility_textures NoGraphicsAPIUtility_uploads PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
endif()
