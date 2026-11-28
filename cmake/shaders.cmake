# Offline Slang -> SPIR-V compilation for backends that take precompiled shaders.
#
# The options mirror what no-api passes to Slang at runtime (slang_compiler.hpp): the spirv_1_5
# profile, maximal optimization (-O3), and an inverted Y so clip space matches WebGPU's.
# Keeping them identical means shader codegen is not a variable between no-api and the baselines.

set(NAB_SHADER_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}/../shaders/common")
get_filename_component(NAB_SHADER_COMMON_DIR "${NAB_SHADER_COMMON_DIR}" ABSOLUTE)
set(NAB_EMBED_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/embed.cmake")

# nab_slang_spirv(<target> SOURCE <file.slang> ENTRY <entry> STAGE <stage> SYMBOL <identifier> [NO_INVERT_Y])
#
# Compiles one entry point to SPIR-V and embeds it in <SYMBOL>.h as
#   alignas(4) static const unsigned char <SYMBOL>[];
# NO_INVERT_Y is for frameworks that flip Y themselves with a negative viewport (LightweightVK), where
# inverting it in the shader as well would turn every image upside down.
function(nab_slang_spirv target)
	cmake_parse_arguments(A "NO_INVERT_Y" "SOURCE;ENTRY;STAGE;SYMBOL" "" ${ARGN})
	set(invert_y -fvk-invert-y)
	if(A_NO_INVERT_Y)
		set(invert_y "")
	endif()
	get_filename_component(src "${A_SOURCE}" ABSOLUTE)
	set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
	set(spv "${out_dir}/${A_SYMBOL}.spv")
	set(hdr "${out_dir}/${A_SYMBOL}.h")
	file(GLOB common_sources CONFIGURE_DEPENDS "${NAB_SHADER_COMMON_DIR}/*.slang")
	add_custom_command(
		OUTPUT "${spv}" "${hdr}"
		COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
		COMMAND "${NAB_SLANGC}" "${src}"
			-target spirv -profile spirv_1_5 -O3 ${invert_y}
			-entry "${A_ENTRY}" -stage "${A_STAGE}"
			-I "${NAB_SHADER_COMMON_DIR}"
			-warnings-disable 39001  # explicit binding overlap: kernels.slang aliases a slot as two buffer types on purpose
			-o "${spv}"
		COMMAND "${CMAKE_COMMAND}" -DINPUT=${spv} -DOUTPUT=${hdr} -DSYMBOL=${A_SYMBOL} -P "${NAB_EMBED_SCRIPT}"
		DEPENDS "${src}" ${common_sources} "${NAB_EMBED_SCRIPT}"
		COMMENT "slangc ${A_ENTRY} (${A_STAGE}) -> ${A_SYMBOL}.spv"
		VERBATIM
	)
	target_sources(${target} PRIVATE "${hdr}")
	target_include_directories(${target} PRIVATE "${out_dir}")
endfunction()

# nab_slang_wgsl(<target> SOURCE <file.slang> ENTRY <entry> STAGE <stage> SYMBOL <identifier>)
#
# Compiles one entry point to WGSL, the way no-api's WebGPU backend compiles Slang at runtime
# (profile glsl_450, -O3), and embeds the text in <SYMBOL>.h like nab_embed_text.
function(nab_slang_wgsl target)
	cmake_parse_arguments(A "" "SOURCE;ENTRY;STAGE;SYMBOL" "" ${ARGN})
	get_filename_component(src "${A_SOURCE}" ABSOLUTE)
	set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
	set(wgsl "${out_dir}/${A_SYMBOL}.wgsl")
	set(hdr "${out_dir}/${A_SYMBOL}.h")
	file(GLOB common_sources CONFIGURE_DEPENDS "${NAB_SHADER_COMMON_DIR}/*.slang")
	add_custom_command(
		OUTPUT "${wgsl}" "${hdr}"
		COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
		COMMAND "${NAB_SLANGC}" "${src}"
			-target wgsl -profile glsl_450 -O3
			-entry "${A_ENTRY}" -stage "${A_STAGE}"
			-I "${NAB_SHADER_COMMON_DIR}"
			-warnings-disable 39001
			-o "${wgsl}"
		COMMAND "${CMAKE_COMMAND}" -DINPUT=${wgsl} -DOUTPUT=${hdr} -DSYMBOL=${A_SYMBOL} -P "${NAB_EMBED_SCRIPT}"
		DEPENDS "${src}" ${common_sources} "${NAB_EMBED_SCRIPT}"
		COMMENT "slangc ${A_ENTRY} (${A_STAGE}) -> ${A_SYMBOL}.wgsl"
		VERBATIM
	)
	target_sources(${target} PRIVATE "${hdr}")
	target_include_directories(${target} PRIVATE "${out_dir}")
endfunction()

# nab_slang_spirv_nga(<target> SOURCE <file.slang> ENTRY <entry> STAGE <stage> SYMBOL <identifier>)
#
# Compiles one entry point for sebbbi/NoGraphicsAPI's Vulkan 1.4 descriptor-heap ABI
# (see third_party/NoGraphicsAPI/docs/slang.md), with the same -O3 and Y-inversion as raw Vulkan.
function(nab_slang_spirv_nga target)
	cmake_parse_arguments(A "" "SOURCE;ENTRY;STAGE;SYMBOL" "" ${ARGN})
	get_filename_component(src "${A_SOURCE}" ABSOLUTE)
	set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
	set(spv "${out_dir}/${A_SYMBOL}.spv")
	set(hdr "${out_dir}/${A_SYMBOL}.h")
	file(GLOB common_sources CONFIGURE_DEPENDS "${NAB_SHADER_COMMON_DIR}/*.slang")
	add_custom_command(
		OUTPUT "${spv}" "${hdr}"
		COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
		COMMAND "${NAB_SLANGC}" "${src}"
			-target spirv -profile spirv_1_5 -O3 -emit-spirv-directly
			-fvk-use-entrypoint-name -fvk-use-c-layout -matrix-layout-row-major
			-capability spvDescriptorHeapEXT -fvk-invert-y
			-entry "${A_ENTRY}" -stage "${A_STAGE}"
			-I "${NAB_SHADER_COMMON_DIR}"
			-I "${PROJECT_SOURCE_DIR}/third_party/NoGraphicsAPI/include"
			-warnings-disable 39001
			-o "${spv}"
		COMMAND "${CMAKE_COMMAND}" -DINPUT=${spv} -DOUTPUT=${hdr} -DSYMBOL=${A_SYMBOL} -P "${NAB_EMBED_SCRIPT}"
		DEPENDS "${src}" ${common_sources} "${NAB_EMBED_SCRIPT}"
		COMMENT "slangc (nga) ${A_ENTRY} (${A_STAGE}) -> ${A_SYMBOL}.spv"
		VERBATIM
	)
	target_sources(${target} PRIVATE "${hdr}")
	target_include_directories(${target} PRIVATE "${out_dir}")
endfunction()

# nab_embed_text(<target> SOURCE <file> SYMBOL <identifier>)
#
# Embeds a source file as-is (for frameworks that compile shaders at runtime) in <SYMBOL>.h as
#   alignas(4) static const unsigned char <SYMBOL>[];  -- not null terminated, use sizeof
function(nab_embed_text target)
	cmake_parse_arguments(A "" "SOURCE;SYMBOL" "" ${ARGN})
	get_filename_component(src "${A_SOURCE}" ABSOLUTE)
	set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
	set(hdr "${out_dir}/${A_SYMBOL}.h")
	add_custom_command(
		OUTPUT "${hdr}"
		COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
		COMMAND "${CMAKE_COMMAND}" -DINPUT=${src} -DOUTPUT=${hdr} -DSYMBOL=${A_SYMBOL} -P "${NAB_EMBED_SCRIPT}"
		DEPENDS "${src}" "${NAB_EMBED_SCRIPT}"
		COMMENT "embed ${A_SYMBOL}"
		VERBATIM
	)
	target_sources(${target} PRIVATE "${hdr}")
	target_include_directories(${target} PRIVATE "${out_dir}")
endfunction()
