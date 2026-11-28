# sebbbi/NoGraphicsAPI. Shaders are Slang sources compiled offline to SPIR-V with the same slangc as
# every other framework, against NoGraphicsAPI's shader ABI (docs/slang.md: GPU_ROOT, descriptor heap
# indices, C layout, row-major matrices; nab_slang_spirv_nga), and handed to its PSO creation as bytes.
find_package(Vulkan REQUIRED)
nab_add_backend(nographicsapi
	backend.cpp
	binding_changes.cpp
	compute.cpp
	context.cpp
	drawcalls.cpp
	pipeline_create.cpp
	postprocess.cpp
	resources.cpp
	specialize.cpp
	sponza.cpp
)
target_link_libraries(nab-nographicsapi PRIVATE NoGraphicsAPI NoGraphicsAPIUtility_allocators NoGraphicsAPIUtility_textures NoGraphicsAPIUtility_uploads Vulkan::Vulkan)
set_target_properties(nab-nographicsapi PROPERTIES CXX_STANDARD 20)
execute_process(COMMAND git -C ${PROJECT_SOURCE_DIR}/third_party/NoGraphicsAPI rev-parse --short=12 HEAD
	OUTPUT_VARIABLE nab_nga_version OUTPUT_STRIP_TRAILING_WHITESPACE)
target_compile_definitions(nab-nographicsapi PRIVATE NAB_NGA_VERSION="${nab_nga_version}" NAB_NGA_PATCHES="${NAB_NGA_PATCHES}")

foreach(entry vsNative vsInstance)
	nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/drawcalls.slang ENTRY ${entry} STAGE vertex SYMBOL drawcalls_${entry})
endforeach()
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/drawcalls.slang ENTRY fsMain STAGE fragment SYMBOL drawcalls_fsMain)
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/binding_changes.slang ENTRY vsMain STAGE vertex   SYMBOL binding_changes_vsMain)
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/binding_changes.slang ENTRY fsMain STAGE fragment SYMBOL binding_changes_fsMain)
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/postprocess.slang ENTRY vsFullscreen STAGE vertex   SYMBOL postprocess_vsFullscreen)
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/postprocess.slang ENTRY fsPattern    STAGE fragment SYMBOL postprocess_fsPattern)
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/postprocess.slang ENTRY fsStep       STAGE fragment SYMBOL postprocess_fsStep)
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/pipeline_create.slang ENTRY csSalted     STAGE compute  SYMBOL pipeline_create_csSalted)
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/pipeline_create.slang ENTRY vsFullscreen STAGE vertex   SYMBOL pipeline_create_vsFullscreen)
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/pipeline_create.slang ENTRY fsSalted     STAGE fragment SYMBOL pipeline_create_fsSalted)
foreach(kernel chainDependent chainIndependent reducePartial reduceFinal scanBlock scanBlockInPlace scanSums scanAdd sortHistogram sortScatter sgemm pathTrace gptEmbed gptLayerNorm gptMatmul gptMatvec gptAttention gptLogits)
	nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/kernels.slang ENTRY ${kernel} STAGE compute SYMBOL kernel_${kernel})
endforeach()
foreach(entry vsMain vsShadow vsFullscreen vsBistro)
	nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/sponza.slang ENTRY ${entry} STAGE vertex SYMBOL sponza_${entry})
endforeach()
foreach(entry fsShadow fsOpaque fsMasked fsSky fsBistroOpaque fsBistroMasked)
	nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/sponza.slang ENTRY ${entry} STAGE fragment SYMBOL sponza_${entry})
endforeach()
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/sponza.slang ENTRY csCull STAGE compute SYMBOL sponza_csCull)
nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/scene_post.slang ENTRY vsFullscreen STAGE vertex SYMBOL post_vsFullscreen)
foreach(entry fsGtao fsBloomDown fsBloomUp fsComposite fsDownsample)
	nab_slang_spirv_nga(nab-nographicsapi SOURCE shaders/scene_post.slang ENTRY ${entry} STAGE fragment SYMBOL post_${entry})
endforeach()
