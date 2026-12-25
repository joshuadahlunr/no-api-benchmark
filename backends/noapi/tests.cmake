# Add the shared no-api tests and embed their Slang source modules for runtime compilation.
function(nab_noapi_tests target)
	set(noapi_directory "${PROJECT_SOURCE_DIR}/backends/noapi")
	target_sources(${target} PRIVATE
		${noapi_directory}/backend.cpp
		${noapi_directory}/common.cpp
		${noapi_directory}/compute.cpp
		${noapi_directory}/drawcalls.cpp
		${noapi_directory}/graphics.cpp
		${noapi_directory}/resources.cpp
		${noapi_directory}/sponza.cpp
	)
	target_include_directories(${target} PRIVATE ${noapi_directory})
	foreach(module drawcalls_common nab_common kernels_common postprocess_common salted_common scene_common bistro_common post_common)
		nab_embed_text(${target} SOURCE ${NAB_SHADER_COMMON_DIR}/${module}.slang SYMBOL ${module}_src)
	endforeach()
	foreach(module drawcalls_noapi drawcalls_vs_native drawcalls_vs_indirect drawcalls_fs kernels_noapi binding_changes_noapi postprocess_noapi scene_noapi sponza_noapi bistro_cull_noapi bistro_noapi post_noapi)
		nab_embed_text(${target} SOURCE ${noapi_directory}/shaders/${module}.slang SYMBOL ${module}_src)
	endforeach()
endfunction()
