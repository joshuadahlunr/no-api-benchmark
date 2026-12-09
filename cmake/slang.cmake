# Prebuilt Slang, pinned to the exact release no-api's external/slang submodule is checked out at.
#
# no-api compiles its shaders at runtime against this library, and the other backends compile
# theirs offline with this release's slangc, so every framework goes through the same compiler.
# The prebuilt release is used rather than a source build because a source build of Slang has to
# leave its glslang wrapper (and with it spirv-opt) out, which would leave every shader unoptimized.

set(NAB_SLANG_VERSION "2026.23.1")

# SHA-256 digests as published on the GitHub release
set(_slang_sha256_linux-x86_64  "2f62c0dec237609f810f9a0cdec8c1ee70e84c272a98d51f351773ff0657fdea")
set(_slang_sha256_linux-aarch64 "a639419b4b4c3ec37e33841384f608a37967f2085b94d473ddbe41b7d77c7444")
set(_slang_sha256_macos-aarch64 "34b09a55e2c3b1417e11846a259638f178b725c74613b04e863c095016fb21c6")
set(_slang_sha256_macos-x86_64  "7133f615559b3ce894fbb38602c73754ab56dd219afad394d3196ff9f82115b5")
set(_slang_sha256_windows-x86_64 "76382805ade1a6569d86f75c37b1460d938967fa741ea5820e54152058ab06e5")

# Fail loudly if no-api has moved its Slang pin and this file was not updated to match
set(_noapi_slang "${CMAKE_CURRENT_SOURCE_DIR}/third_party/no-api/external/slang")
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${_noapi_slang}/.git")
	execute_process(
		COMMAND "${GIT_EXECUTABLE}" -C "${_noapi_slang}" describe --tags --exact-match
		OUTPUT_VARIABLE _noapi_slang_tag OUTPUT_STRIP_TRAILING_WHITESPACE
		ERROR_QUIET RESULT_VARIABLE _noapi_slang_res)
	if(NOT _noapi_slang_res EQUAL 0)
		message(FATAL_ERROR "no-api's Slang submodule is not on a release tag; cmake/slang.cmake needs a matching prebuilt release")
	endif()
	if(NOT _noapi_slang_tag STREQUAL "v${NAB_SLANG_VERSION}")
		message(FATAL_ERROR "no-api pins Slang ${_noapi_slang_tag} but cmake/slang.cmake pins v${NAB_SLANG_VERSION}; update NAB_SLANG_VERSION and the digests")
	endif()
else()
	message(WARNING "Could not verify no-api's Slang pin (no git or submodule not initialized)")
endif()

if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
	set(_slang_arch x86_64)
elseif(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
	set(_slang_arch aarch64)
else()
	message(FATAL_ERROR "No pinned Slang release for processor ${CMAKE_HOST_SYSTEM_PROCESSOR}")
endif()
if(CMAKE_HOST_APPLE)
	set(_slang_os macos)
elseif(CMAKE_HOST_WIN32)
	set(_slang_os windows)
else()
	set(_slang_os linux)
endif()
set(_slang_platform "${_slang_os}-${_slang_arch}")
if(NOT DEFINED _slang_sha256_${_slang_platform})
	message(FATAL_ERROR "No pinned Slang release for ${_slang_platform}")
endif()

include(FetchContent)
FetchContent_Declare(slang_prebuilt
	URL "https://github.com/shader-slang/slang/releases/download/v${NAB_SLANG_VERSION}/slang-${NAB_SLANG_VERSION}-${_slang_platform}.tar.gz"
	URL_HASH "SHA256=${_slang_sha256_${_slang_platform}}"
	DOWNLOAD_EXTRACT_TIMESTAMP ON
)
FetchContent_MakeAvailable(slang_prebuilt)

# The wasm -O3 build inlines every use of two templates slang-ir.cpp only instantiates implicitly, dropping them; the patch instantiates them explicitly
if(EMSCRIPTEN)
	set(_slang_patch "${CMAKE_CURRENT_SOURCE_DIR}/patches/slang-wasm-explicit-instantiations.patch")
	execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${_noapi_slang}" apply --reverse --check "${_slang_patch}" RESULT_VARIABLE _slang_patched ERROR_QUIET)
	if(NOT _slang_patched EQUAL 0)
		execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${_noapi_slang}" apply "${_slang_patch}" RESULT_VARIABLE _slang_applied)
		if(NOT _slang_applied EQUAL 0)
			message(FATAL_ERROR "patches/slang-wasm-explicit-instantiations.patch does not apply to ${_noapi_slang}")
		endif()
		message(STATUS "Slang: applied patch slang-wasm-explicit-instantiations")
	endif()
endif()

# The prebuilt library is native, so a browser build has no-api compile its Slang submodule (the same tag, checked above) for wasm64 instead
if(EMSCRIPTEN)
	set(NOAPI_SLANG_ROOT "" CACHE PATH "" FORCE)
else()
	set(NOAPI_SLANG_ROOT "${slang_prebuilt_SOURCE_DIR}" CACHE PATH "" FORCE)
endif()
find_program(NAB_SLANGC slangc HINTS "${slang_prebuilt_SOURCE_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
message(STATUS "Slang ${NAB_SLANG_VERSION}: ${NAB_SLANGC}")
