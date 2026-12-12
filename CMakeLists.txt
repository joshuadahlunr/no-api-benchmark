cmake_minimum_required(VERSION 3.24)
project(NoApiBench CXX C)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

option(NAB_BACKEND_VULKAN "Build the raw Vulkan baseline backend" ON)
option(NAB_BACKEND_NOAPI_VULKAN "Build the no-api/Vulkan backend" ON)
option(NAB_ENABLE_WEBGPU "Configure no-api's WebGPU backend (builds Dawn from source; slow)" OFF)
option(NAB_BACKEND_WEBGPU_DAWN "Build the raw WebGPU (Dawn) baseline backend; needs NAB_ENABLE_WEBGPU" ON)
option(NAB_BACKEND_NOAPI_WEBGPU "Build the no-api/WebGPU backend; needs NAB_ENABLE_WEBGPU" ON)
# Separate build groups keep frameworks with conflicting vendored dependencies isolated.
# Groups: core, noapi-ablations, lightweightvk, nographicsapi.
set(NAB_BUILD_GROUP "core" CACHE STRING "Which backends this build directory builds: core, noapi-ablations, lightweightvk or nographicsapi")
set_property(CACHE NAB_BUILD_GROUP PROPERTY STRINGS core noapi-ablations lightweightvk nographicsapi)
if(NOT NAB_BUILD_GROUP MATCHES "^(core|noapi-ablations|lightweightvk|nographicsapi)$")
	message(FATAL_ERROR "NAB_BUILD_GROUP must be core, noapi-ablations, lightweightvk or nographicsapi, not '${NAB_BUILD_GROUP}'")
endif()
set(NAB_NOAPI_ABLATIONS OFF)
if(NAB_BUILD_GROUP STREQUAL "noapi-ablations")
	set(NAB_NOAPI_ABLATIONS ON)
endif()
# Apply LTO uniformly across every benchmarked framework.
option(NAB_ENABLE_LTO "Build every benchmarked library and backend with LTO" OFF)
option(NAB_ENABLE_ASSERTS "Keep NAB_ASSERT checks active even in Release builds" OFF)

# Emscripten builds the browser WebGPU rows; configure with emcmake.
if(EMSCRIPTEN)
	if(NOT NAB_BUILD_GROUP MATCHES "^(core|noapi-ablations)$")
		message(FATAL_ERROR "Only the core and noapi-ablations groups have a browser build")
	endif()
	set(NAB_ENABLE_WEBGPU ON CACHE BOOL "" FORCE)
	set(NAB_BACKEND_VULKAN OFF CACHE BOOL "" FORCE)
	set(NAB_BACKEND_NOAPI_VULKAN OFF CACHE BOOL "" FORCE)
	# Every object in one module shares wasm64 pointers and native wasm exceptions.
	add_compile_options(-m64 -fwasm-exceptions)
	add_link_options(-m64 -fwasm-exceptions)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Enable strict compiler warnings on own targets without affecting vendored dependencies.
function(nab_enable_warnings)
	foreach(target IN LISTS ARGN)
		if(MSVC)
			target_compile_options(${target} PRIVATE /W4)
		else()
			target_compile_options(${target} PRIVATE -Wall -Wextra -Wno-missing-field-initializers -Wshadow -Wstrict-aliasing)
		endif()
	endforeach()
endfunction()

# ---------------------------------------------------------------------------
# Dependency pins
# ---------------------------------------------------------------------------

# Disable system find_package lookups so every backend uses no-api's pinned versions.
foreach(pkg volk VulkanMemoryAllocator vk-bootstrap glslang slang)
	set(CMAKE_DISABLE_FIND_PACKAGE_${pkg} ON)
endforeach()

include(cmake/slang.cmake)  # prebuilt Slang matching no-api's submodule; sets NOAPI_SLANG_ROOT
include(cmake/shaders.cmake)
include(cmake/zstd.cmake)  # KTX2 texture loading

# Disable glslang's optimizer because the fetched checkout omits SPIRV-Tools.
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

add_subdirectory(harness)

if(NAB_BUILD_GROUP STREQUAL "lightweightvk")
	include(cmake/lightweightvk.cmake)
	add_subdirectory(backends/lightweightvk)
	return()
endif()

if(NAB_BUILD_GROUP STREQUAL "nographicsapi")
	include(cmake/nographicsapi.cmake)
	add_subdirectory(backends/nographicsapi)
	return()
endif()

if(EMSCRIPTEN)
	set(NOAPI_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
else()
	set(NOAPI_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
endif()
set(NOAPI_ENABLE_WEBGPU ${NAB_ENABLE_WEBGPU} CACHE BOOL "" FORCE)
set(NOAPI_ENABLE_LTO ${NAB_ENABLE_LTO} CACHE BOOL "" FORCE)
set(NOAPI_ENABLE_ABLATIONS ${NAB_NOAPI_ABLATIONS} CACHE BOOL "" FORCE)
add_subdirectory(third_party/no-api)

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

add_subdirectory(backends/common)

if(NAB_BACKEND_VULKAN AND NOT NAB_NOAPI_ABLATIONS)
	add_subdirectory(backends/vulkan)
endif()

if(NAB_BACKEND_NOAPI_VULKAN)
	add_subdirectory(backends/noapi-vulkan)
endif()

if(NAB_ENABLE_WEBGPU AND NAB_BACKEND_WEBGPU_DAWN AND NOT NAB_NOAPI_ABLATIONS)
	add_subdirectory(backends/webgpu-dawn)
endif()

if(NAB_ENABLE_WEBGPU AND NAB_BACKEND_NOAPI_WEBGPU)
	add_subdirectory(backends/noapi-webgpu)
endif()
