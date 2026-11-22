# The driver every backend executable links: main(), timing, statistics, verification, JSON.
add_library(nab-harness STATIC
	src/main.cpp
	src/host_info.cpp
	src/verify.cpp
	tests/common.cpp
	tests/compute_plan.cpp
	tests/drawcalls.cpp
	tests/kernels.cpp
	tests/microbenchmarks.cpp
)
target_include_directories(nab-harness
	PUBLIC include
	PRIVATE src ${PROJECT_SOURCE_DIR}/third_party/stb)
target_compile_definitions(nab-harness PRIVATE NAB_BUILD_TYPE="$<CONFIG>")

# nab_add_backend(<name> <sources>...)
#
# One executable per framework: nab-<name>. LTO follows NAB_ENABLE_LTO for every backend alike.
function(nab_add_backend name)
	add_executable(nab-${name} ${ARGN})
	target_link_libraries(nab-${name} PRIVATE nab-harness)
	if(NAB_ENABLE_LTO)
		set_target_properties(nab-${name} PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
	endif()
	set_target_properties(nab-${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
endfunction()
