# nab_noapi_tests(<target>)
# Adds the shared no-api tests (this directory) to a no-api backend executable, with every Slang
# module they register embedded as text: no-api compiles shaders at runtime.
function(nab_noapi_tests target)
	set(dir "${PROJECT_SOURCE_DIR}/backends/noapi")
	target_sources(${target} PRIVATE
		${dir}/common.cpp
		${dir}/compute.cpp
		${dir}/drawcalls.cpp
		${dir}/graphics.cpp
		${dir}/resources.cpp
		${dir}/sponza.cpp
	)
	target_include_directories(${target} PRIVATE ${dir})
	foreach(module drawcalls_common nab_common kernels_common postprocess_common salted_common scene_common bistro_common post_common)
		nab_embed_text(${target} SOURCE ${NAB_SHADER_COMMON_DIR}/${module}.slang SYMBOL ${module}_src)
	endforeach()
	foreach(module drawcalls_noapi drawcalls_vs_native drawcalls_vs_indirect drawcalls_fs kernels_noapi binding_changes_noapi postprocess_noapi scene_noapi sponza_noapi bistro_cull_noapi bistro_noapi post_noapi)
		nab_embed_text(${target} SOURCE ${dir}/shaders/${module}.slang SYMBOL ${module}_src)
	endforeach()
endfunction()
