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
# One switch for every benchmarked library, so no framework gets an optimization the others don't
option(NAB_ENABLE_LTO "Build every benchmarked library and backend with LTO" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Dependency pins
#
# no-api is the single source of truth for shared dependency versions (volk, VMA, vk-bootstrap,
# glslang, Slang, Dawn). It looks for system copies with find_package before falling back to its
# pinned FetchContent declarations, which would let whatever the benchmarking machine happens to
# have installed leak into the results. Disabling those lookups forces the pinned versions.
# ---------------------------------------------------------------------------

foreach(pkg volk VulkanMemoryAllocator vk-bootstrap glslang slang)
	set(CMAKE_DISABLE_FIND_PACKAGE_${pkg} ON)
endforeach()

include(cmake/slang.cmake)  # prebuilt Slang matching no-api's submodule; sets NOAPI_SLANG_ROOT
include(cmake/shaders.cmake)

# glslang as fetched has no SPIRV-Tools checkout, so its optimizer has to be off or it refuses to
# configure. no-api only uses glslang to compile its internal blit shader (gpuBlitTextureEXT), so
# nothing measured goes through it.
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

set(NOAPI_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
set(NOAPI_ENABLE_WEBGPU ${NAB_ENABLE_WEBGPU} CACHE BOOL "" FORCE)
set(NOAPI_ENABLE_LTO ${NAB_ENABLE_LTO} CACHE BOOL "" FORCE)
add_subdirectory(third_party/no-api)

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

add_subdirectory(harness)
add_subdirectory(backends/common)

if(NAB_BACKEND_VULKAN)
	add_subdirectory(backends/vulkan)
endif()

if(NAB_BACKEND_NOAPI_VULKAN)
	add_subdirectory(backends/noapi-vulkan)
endif()

if(NAB_ENABLE_WEBGPU AND NAB_BACKEND_WEBGPU_DAWN)
	add_subdirectory(backends/webgpu-dawn)
endif()

if(NAB_ENABLE_WEBGPU AND NAB_BACKEND_NOAPI_WEBGPU)
	add_subdirectory(backends/noapi-webgpu)
endif()
