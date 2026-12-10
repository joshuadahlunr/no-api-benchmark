# The driver every backend executable links: main(), timing, statistics, verification, JSON.
add_library(nab-harness-core STATIC
	src/host_info.cpp
	src/ktx2.cpp
	src/verify.cpp
	tests/common.cpp
	tests/compute_plan.cpp
	tests/cornell.cpp
	tests/gpt2.cpp
	tests/scene.cpp
	tests/sponza.cpp
	tests/drawcalls.cpp
	tests/environment.cpp
	tests/kernels.cpp
	tests/microbenchmarks.cpp
)
target_include_directories(nab-harness-core
	PUBLIC include
	PRIVATE src ${PROJECT_SOURCE_DIR}/third_party/stb ${PROJECT_SOURCE_DIR}/third_party/cgltf)
find_package(Threads REQUIRED)
target_link_libraries(nab-harness-core PRIVATE Threads::Threads libzstd_static)
target_compile_definitions(nab-harness-core PUBLIC NAB_BUILD_TYPE="$<CONFIG>"
	NAB_SOURCE_DIR="${PROJECT_SOURCE_DIR}" NAB_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets/data")

add_library(nab-harness STATIC src/main.cpp)
target_include_directories(nab-harness PRIVATE src ${PROJECT_SOURCE_DIR}/third_party/stb)
target_link_libraries(nab-harness PUBLIC nab-harness-core)

# Host data/verification helper for pure JS/TS browser backends (kept out of bin/ so run_all.py ignores it)
if(NOT EMSCRIPTEN AND NAB_BUILD_GROUP STREQUAL "core")
	add_executable(nab-prep src/prep.cpp)
	target_include_directories(nab-prep PRIVATE src ${PROJECT_SOURCE_DIR}/third_party/stb)
	target_link_libraries(nab-prep PRIVATE nab-harness-core)
endif()
# A browser build's rows are reported apart from the same backend's native ones
if(EMSCRIPTEN)
	target_compile_definitions(nab-harness PRIVATE NAB_BACKEND_SUFFIX="-chrome")
endif()

set(NAB_WEB_SUSPEND "JSPI" CACHE STRING "How a browser build blocks on a WebGPU future: JSPI (no instrumentation, Chrome 137+) or ASYNCIFY")
set_property(CACHE NAB_WEB_SUSPEND PROPERTY STRINGS JSPI ASYNCIFY)

# nab_add_backend(<name> <sources>...)
#
# One executable per framework: nab-<name>. LTO follows NAB_ENABLE_LTO for every backend alike.
# Under Emscripten it is nab-<name>.js + .wasm, run by web/runner.html.
function(nab_add_backend name)
	add_executable(nab-${name} ${ARGN})
	target_link_libraries(nab-${name} PRIVATE nab-harness)
	if(EMSCRIPTEN)
		# Slang's embedded core module needs the large heap and stack, as in no-api's own web build; 16GB is Chrome's wasm64 ceiling
		target_link_options(nab-${name} PRIVATE
			-s${NAB_WEB_SUSPEND}
			-sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=512MB -sMAXIMUM_MEMORY=16GB -sSTACK_SIZE=16MB
			-sENVIRONMENT=web -sEXIT_RUNTIME=1 -sFORCE_FILESYSTEM=1
			-sEXPORTED_RUNTIME_METHODS=FS,addRunDependency,removeRunDependency)
		# What run_all.py runs: the same command line as a native backend, carried out in Chrome by web/run.py
		file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/bin/nab-${name}-chrome"
			CONTENT "#!/bin/sh\nexec python3 '${PROJECT_SOURCE_DIR}/web/run.py' --module '${PROJECT_BINARY_DIR}/bin/nab-${name}.js' \"$@\"\n"
			FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
	endif()
	if(NAB_ENABLE_LTO)
		set_target_properties(nab-${name} PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
	endif()
	set_target_properties(nab-${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
endfunction()
