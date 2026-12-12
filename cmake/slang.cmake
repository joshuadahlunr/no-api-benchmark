# Fetch prebuilt Slang matching no-api's submodule so runtime and offline builds share one compiler.
# Prebuilt releases include spirv-opt for optimized shaders.

set(NAB_SLANG_VERSION "2026.23.1")

# Published SHA-256 digests from the GitHub release.
set(slang_sha256_linux-x86_64 "2f62c0dec237609f810f9a0cdec8c1ee70e84c272a98d51f351773ff0657fdea")
set(slang_sha256_linux-aarch64 "a639419b4b4c3ec37e33841384f608a37967f2085b94d473ddbe41b7d77c7444")
set(slang_sha256_macos-aarch64 "34b09a55e2c3b1417e11846a259638f178b725c74613b04e863c095016fb21c6")
set(slang_sha256_macos-x86_64 "7133f615559b3ce894fbb38602c73754ab56dd219afad394d3196ff9f82115b5")
set(slang_sha256_windows-x86_64 "76382805ade1a6569d86f75c37b1460d938967fa741ea5820e54152058ab06e5")

# Verify that no-api's Slang submodule tag matches NAB_SLANG_VERSION.
set(noapi_slang_directory "${CMAKE_CURRENT_SOURCE_DIR}/third_party/no-api/external/slang")
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${noapi_slang_directory}/.git")
	execute_process(
		COMMAND "${GIT_EXECUTABLE}" -C "${noapi_slang_directory}" describe --tags --exact-match
		OUTPUT_VARIABLE noapi_slang_tag OUTPUT_STRIP_TRAILING_WHITESPACE
		ERROR_QUIET RESULT_VARIABLE noapi_slang_result)
	if(NOT noapi_slang_result EQUAL 0)
		message(FATAL_ERROR "no-api's Slang submodule is not on a release tag; cmake/slang.cmake needs a matching prebuilt release")
	endif()
	if(NOT noapi_slang_tag STREQUAL "v${NAB_SLANG_VERSION}")
		message(FATAL_ERROR "no-api pins Slang ${noapi_slang_tag} but cmake/slang.cmake pins v${NAB_SLANG_VERSION}; update NAB_SLANG_VERSION and the digests")
	endif()
else()
	message(WARNING "Could not verify no-api's Slang pin (no git or submodule not initialized)")
endif()

if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
	set(slang_architecture x86_64)
elseif(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
	set(slang_architecture aarch64)
else()
	message(FATAL_ERROR "No pinned Slang release for processor ${CMAKE_HOST_SYSTEM_PROCESSOR}")
endif()
if(CMAKE_HOST_APPLE)
	set(slang_os macos)
elseif(CMAKE_HOST_WIN32)
	set(slang_os windows)
else()
	set(slang_os linux)
endif()
set(slang_platform "${slang_os}-${slang_architecture}")
if(NOT DEFINED slang_sha256_${slang_platform})
	message(FATAL_ERROR "No pinned Slang release for ${slang_platform}")
endif()

include(FetchContent)
FetchContent_Declare(slang_prebuilt
	URL "https://github.com/shader-slang/slang/releases/download/v${NAB_SLANG_VERSION}/slang-${NAB_SLANG_VERSION}-${slang_platform}.tar.gz"
	URL_HASH "SHA256=${slang_sha256_${slang_platform}}"
	DOWNLOAD_EXTRACT_TIMESTAMP ON
)
FetchContent_MakeAvailable(slang_prebuilt)

# Explicitly instantiate two slang-ir.cpp templates that wasm -O3 otherwise inlines and drops.
if(EMSCRIPTEN)
	set(slang_patch "${CMAKE_CURRENT_SOURCE_DIR}/patches/slang-wasm-explicit-instantiations.patch")
	execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${noapi_slang_directory}" apply --reverse --check "${slang_patch}" RESULT_VARIABLE slang_patched ERROR_QUIET)
	if(NOT slang_patched EQUAL 0)
		execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${noapi_slang_directory}" apply "${slang_patch}" RESULT_VARIABLE slang_applied)
		if(NOT slang_applied EQUAL 0)
			message(FATAL_ERROR "patches/slang-wasm-explicit-instantiations.patch does not apply to ${noapi_slang_directory}")
		endif()
		message(STATUS "Slang: applied patch slang-wasm-explicit-instantiations")
	endif()
endif()

# Use the prebuilt native library, or let Emscripten compile no-api's Slang submodule for wasm64.
if(EMSCRIPTEN)
	set(NOAPI_SLANG_ROOT "" CACHE PATH "" FORCE)
else()
	set(NOAPI_SLANG_ROOT "${slang_prebuilt_SOURCE_DIR}" CACHE PATH "" FORCE)
endif()
find_program(NAB_SLANGC slangc HINTS "${slang_prebuilt_SOURCE_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
message(STATUS "Slang ${NAB_SLANG_VERSION}: ${NAB_SLANGC}")
