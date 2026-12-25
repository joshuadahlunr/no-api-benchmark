# Offline Slang-to-SPIR-V and WGSL compilation matching no-api's runtime Slang options.
# Uniform profile, -O3 optimization, and Y inversion keep shader codegen identical across frameworks.

set(NAB_SHADER_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}/../shaders/common")
get_filename_component(NAB_SHADER_COMMON_DIR "${NAB_SHADER_COMMON_DIR}" ABSOLUTE)
set(NAB_EMBED_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/embed.cmake")

# Entry points of the shared compute kernels, matching `compute::Kernel` in compute_plan.h.
set(NAB_KERNEL_ENTRIES
	chainDependent chainIndependent
	reducePartial reduceFinal
	scanBlock scanBlockInPlace scanSums scanAdd
	sortHistogram sortScatter
	sgemm pathTrace
	gptEmbed gptLayerNorm gptMatmul gptMatvec gptAttention gptLogits
)

# Compile one Slang entry point with `FLAGS` and embed the `<SYMBOL>.<EXTENSION>` output in `<SYMBOL>.h`.
function(nab_slang_compile target)
	cmake_parse_arguments(ARG "" "SOURCE;ENTRY;STAGE;SYMBOL;EXTENSION" "FLAGS" ${ARGN})
	get_filename_component(source_path "${ARG_SOURCE}" ABSOLUTE)
	set(output_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders")
	set(output_path "${output_directory}/${ARG_SYMBOL}.${ARG_EXTENSION}")
	set(header_path "${output_directory}/${ARG_SYMBOL}.h")
	file(GLOB common_sources CONFIGURE_DEPENDS "${NAB_SHADER_COMMON_DIR}/*.slang")
	add_custom_command(
		OUTPUT "${output_path}" "${header_path}"
		COMMAND "${CMAKE_COMMAND}" -E make_directory "${output_directory}"
		COMMAND "${NAB_SLANGC}" "${source_path}"
			${ARG_FLAGS} -O3
			-entry "${ARG_ENTRY}" -stage "${ARG_STAGE}"
			-I "${NAB_SHADER_COMMON_DIR}"
			-warnings-disable 39001  # allow intentional binding overlap in kernels.slang
			-o "${output_path}"
		COMMAND "${CMAKE_COMMAND}" -DINPUT=${output_path} -DOUTPUT=${header_path} -DSYMBOL=${ARG_SYMBOL} -P "${NAB_EMBED_SCRIPT}"
		DEPENDS "${source_path}" ${common_sources} "${NAB_EMBED_SCRIPT}"
		COMMENT "slangc ${ARG_ENTRY} (${ARG_STAGE}) -> ${ARG_SYMBOL}.${ARG_EXTENSION}"
		VERBATIM
	)
	target_sources(${target} PRIVATE "${header_path}")
	target_include_directories(${target} PRIVATE "${output_directory}")
endfunction()

# Compile one Slang entry point to SPIR-V.
# Pass `NO_INVERT_Y` for frameworks that flip Y via a negative viewport.
function(nab_slang_spirv target)
	cmake_parse_arguments(ARG "NO_INVERT_Y" "" "" ${ARGN})
	set(invert_y -fvk-invert-y)
	if(ARG_NO_INVERT_Y)
		set(invert_y "")
	endif()
	nab_slang_compile(${target} ${ARG_UNPARSED_ARGUMENTS} EXTENSION spv
		FLAGS -target spirv -profile spirv_1_5 ${invert_y})
endfunction()

# Compile one Slang entry point to WGSL with `glsl_450`.
function(nab_slang_wgsl target)
	nab_slang_compile(${target} ${ARGN} EXTENSION wgsl
		FLAGS -target wgsl -profile glsl_450)
endfunction()

# Compile one Slang entry point for NoGraphicsAPI's Vulkan 1.4 descriptor-heap ABI with Y inversion.
function(nab_slang_spirv_nga target)
	nab_slang_compile(${target} ${ARGN} EXTENSION spv
		FLAGS -target spirv -profile spirv_1_5 -emit-spirv-directly
			-fvk-use-entrypoint-name -fvk-use-c-layout -matrix-layout-row-major
			-capability spvDescriptorHeapEXT -fvk-invert-y
			-I "${PROJECT_SOURCE_DIR}/third_party/NoGraphicsAPI/include")
endfunction()

# Embed a shader source file verbatim into `<SYMBOL>.h` as a byte array without null termination.
function(nab_embed_text target)
	cmake_parse_arguments(ARG "" "SOURCE;SYMBOL" "" ${ARGN})
	get_filename_component(source_path "${ARG_SOURCE}" ABSOLUTE)
	set(output_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders")
	set(header_path "${output_directory}/${ARG_SYMBOL}.h")
	add_custom_command(
		OUTPUT "${header_path}"
		COMMAND "${CMAKE_COMMAND}" -E make_directory "${output_directory}"
		COMMAND "${CMAKE_COMMAND}" -DINPUT=${source_path} -DOUTPUT=${header_path} -DSYMBOL=${ARG_SYMBOL} -P "${NAB_EMBED_SCRIPT}"
		DEPENDS "${source_path}" "${NAB_EMBED_SCRIPT}"
		COMMENT "embed ${ARG_SYMBOL}"
		VERBATIM
	)
	target_sources(${target} PRIVATE "${header_path}")
	target_include_directories(${target} PRIVATE "${output_directory}")
endfunction()
