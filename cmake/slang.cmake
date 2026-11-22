# Prebuilt Slang, pinned to the exact release no-api's external/slang submodule is checked out at.
#
# no-api compiles its shaders at runtime against this library, and the other backends compile
# theirs offline with this release's slangc, so every framework goes through the same compiler.
# The prebuilt release is used rather than a source build because a source build of Slang has to
# leave its glslang wrapper (and with it spirv-opt) out, which would leave every shader unoptimized.

set(NAB_SLANG_VERSION "2026.18.3")

# SHA-256 digests as published on the GitHub release
set(_slang_sha256_linux-x86_64  "4d664ca905124ae68204ee05170f5acd8dc53956baf850b2e7b23215cfb78f7b")
set(_slang_sha256_linux-aarch64 "03d5b855bf43e9e25ca580c321c38e58cee5f5c73db79abb1dbb837ca11bd1da")
set(_slang_sha256_macos-aarch64 "6c8bf066a4254e8d053f864a52ea18388702d409ed9f20b3d6da66e8d772c906")
set(_slang_sha256_macos-x86_64  "8ce872b8b2c991d824b6f0b3a314d4bd8fc43b932d09cbc8f59f2d93cfcbd029")
set(_slang_sha256_windows-x86_64 "80d43de4e9d2558e24eb3a11b731d0ee595010affd489cfb4c78aca61d39d7f1")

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
if(APPLE)
	set(_slang_os macos)
elseif(WIN32)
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

set(NOAPI_SLANG_ROOT "${slang_prebuilt_SOURCE_DIR}" CACHE PATH "" FORCE)
find_program(NAB_SLANGC slangc HINTS "${slang_prebuilt_SOURCE_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
message(STATUS "Slang ${NAB_SLANG_VERSION}: ${NAB_SLANGC}")
