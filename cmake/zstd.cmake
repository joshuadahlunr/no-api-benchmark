# Pin zstd for KTX2 texture decompression during untimed scene loading.

set(NAB_ZSTD_VERSION "1.5.7")
set(zstd_sha256 "eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3")  # published GitHub release digest

set(ZSTD_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_STATIC ON CACHE BOOL "" FORCE)
set(ZSTD_BUILD_COMPRESSION OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_DICTBUILDER OFF CACHE BOOL "" FORCE)
set(ZSTD_LEGACY_SUPPORT OFF CACHE BOOL "" FORCE)
set(ZSTD_MULTITHREAD_SUPPORT OFF CACHE BOOL "" FORCE)

include(FetchContent)
FetchContent_Declare(zstd
	URL "https://github.com/facebook/zstd/releases/download/v${NAB_ZSTD_VERSION}/zstd-${NAB_ZSTD_VERSION}.tar.gz"
	URL_HASH "SHA256=${zstd_sha256}"
	SOURCE_SUBDIR build/cmake
	DOWNLOAD_EXTRACT_TIMESTAMP ON
	EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(zstd)
if(NOT TARGET libzstd_static)
	message(FATAL_ERROR "zstd ${NAB_ZSTD_VERSION} did not define libzstd_static")
endif()
