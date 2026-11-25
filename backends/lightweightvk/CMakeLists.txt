# LightweightVK. Shaders are Slang sources compiled offline to SPIR-V with the same slangc and options
# as the raw Vulkan baseline (nab_slang_spirv), written against lvk's model (buffer device addresses
# in push constants, its bindless texture set), and handed to lvk as binary modules. Y is not inverted
# in the shaders: lvk flips it in cmdBindViewport instead.
nab_add_backend(lightweightvk
	backend.cpp
	binding_changes.cpp
	compute.cpp
	context.cpp
	drawcalls.cpp
	pipeline_create.cpp
	postprocess.cpp
	resources.cpp
	sponza.cpp
)
target_link_libraries(nab-lightweightvk PRIVATE LVKLibrary)
set_target_properties(nab-lightweightvk PROPERTIES CXX_STANDARD 20)
execute_process(COMMAND git -C ${PROJECT_SOURCE_DIR}/third_party/lightweightvk describe --tags --always
	OUTPUT_VARIABLE nab_lvk_version OUTPUT_STRIP_TRAILING_WHITESPACE)
target_compile_definitions(nab-lightweightvk PRIVATE NAB_LVK_VERSION="${nab_lvk_version}" NAB_LVK_PATCHES="${NAB_LVK_PATCHES}")

nab_slang_spirv(nab-lightweightvk SOURCE shaders/drawcalls.slang ENTRY vsPush     STAGE vertex   SYMBOL drawcalls_vs_push NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/drawcalls.slang ENTRY vsInstance STAGE vertex   SYMBOL drawcalls_vs_instance NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/drawcalls.slang ENTRY fsMain     STAGE fragment SYMBOL drawcalls_fs NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/binding_changes.slang ENTRY vsMain STAGE vertex   SYMBOL binding_changes_vs NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/binding_changes.slang ENTRY fsMain STAGE fragment SYMBOL binding_changes_fs NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/postprocess.slang ENTRY vsFullscreen STAGE vertex   SYMBOL postprocess_vs NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/postprocess.slang ENTRY fsPattern    STAGE fragment SYMBOL postprocess_fs_pattern NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/postprocess.slang ENTRY fsStep       STAGE fragment SYMBOL postprocess_fs_step NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/pipeline_create.slang ENTRY csSalted     STAGE compute  SYMBOL pipeline_create_cs NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/pipeline_create.slang ENTRY vsFullscreen STAGE vertex   SYMBOL pipeline_create_vs NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/pipeline_create.slang ENTRY fsSalted     STAGE fragment SYMBOL pipeline_create_fs NO_INVERT_Y)
foreach(entry vsMain vsShadow vsFullscreen)
	nab_slang_spirv(nab-lightweightvk SOURCE shaders/sponza.slang ENTRY ${entry} STAGE vertex SYMBOL sponza_${entry} NO_INVERT_Y)
endforeach()
foreach(entry fsShadow fsOpaque fsMasked fsSky)
	nab_slang_spirv(nab-lightweightvk SOURCE shaders/sponza.slang ENTRY ${entry} STAGE fragment SYMBOL sponza_${entry} NO_INVERT_Y)
endforeach()
nab_slang_spirv(nab-lightweightvk SOURCE shaders/bistro.slang ENTRY vsMain   STAGE vertex   SYMBOL bistro_vsMain NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/bistro.slang ENTRY fsOpaque STAGE fragment SYMBOL bistro_fsOpaque NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/bistro.slang ENTRY fsMasked STAGE fragment SYMBOL bistro_fsMasked NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/bistro_cull.slang ENTRY csCull STAGE compute SYMBOL bistro_csCull NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/scene_post.slang ENTRY vsFullscreen STAGE vertex   SYMBOL post_vsFullscreen NO_INVERT_Y)
nab_slang_spirv(nab-lightweightvk SOURCE shaders/scene_post.slang ENTRY fsComposite  STAGE fragment SYMBOL post_fsComposite NO_INVERT_Y)
foreach(entry fsGtao fsBloomDown fsBloomUp)
	nab_slang_spirv(nab-lightweightvk SOURCE shaders/scene_post.slang ENTRY ${entry} STAGE fragment SYMBOL post_${entry} NO_INVERT_Y)
endforeach()
foreach(kernel chainDependent chainIndependent reducePartial reduceFinal scanBlock scanBlockInPlace scanSums scanAdd sortHistogram sortScatter sgemm pathTrace gptEmbed gptLayerNorm gptMatmul gptMatvec gptAttention gptLogits)
	nab_slang_spirv(nab-lightweightvk SOURCE shaders/kernels.slang ENTRY ${kernel} STAGE compute SYMBOL kernel_${kernel} NO_INVERT_Y)
endforeach()
