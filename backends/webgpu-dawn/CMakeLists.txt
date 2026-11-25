# Raw WebGPU baseline on Dawn: the same Dawn build no-api's WebGPU backend links, so the two WebGPU
# rows differ only in what sits between the application and Dawn.
nab_add_backend(webgpu-dawn
	backend.cpp
	compute.cpp
	drawcalls.cpp
	graphics.cpp
	resources.cpp
	sponza.cpp
	util.cpp
)
target_link_libraries(nab-webgpu-dawn PRIVATE nab-wgpudevice webgpu)

nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/drawcalls.slang ENTRY vsDynamic  STAGE vertex   SYMBOL drawcalls_vs_dynamic)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/drawcalls.slang ENTRY vsInstance STAGE vertex   SYMBOL drawcalls_vs_instance)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/drawcalls.slang ENTRY fsMain     STAGE fragment SYMBOL drawcalls_fs)

nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/binding_changes.slang ENTRY vsMain STAGE vertex   SYMBOL binding_changes_vs)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/binding_changes.slang ENTRY fsMain STAGE fragment SYMBOL binding_changes_fs)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/postprocess.slang ENTRY vsFullscreen STAGE vertex   SYMBOL postprocess_vs)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/postprocess.slang ENTRY fsPattern    STAGE fragment SYMBOL postprocess_fs_pattern)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/postprocess.slang ENTRY fsStep       STAGE fragment SYMBOL postprocess_fs_step)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/pipeline_create.slang ENTRY csSalted     STAGE compute  SYMBOL pipeline_create_cs)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/pipeline_create.slang ENTRY vsFullscreen STAGE vertex   SYMBOL pipeline_create_vs)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/pipeline_create.slang ENTRY fsSalted     STAGE fragment SYMBOL pipeline_create_fs)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/sponza.slang ENTRY vsMain   STAGE vertex   SYMBOL sponza_vs)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/sponza.slang ENTRY vsShadow STAGE vertex   SYMBOL sponza_vs_shadow)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/sponza.slang ENTRY fsShadow STAGE fragment SYMBOL sponza_fs_shadow)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/sponza.slang ENTRY fsOpaque STAGE fragment SYMBOL sponza_fs_opaque)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/sponza.slang ENTRY fsMasked STAGE fragment SYMBOL sponza_fs_masked)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/mipgen.slang ENTRY vsFullscreen STAGE vertex   SYMBOL mipgen_vs)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/mipgen.slang ENTRY fsDownsample STAGE fragment SYMBOL mipgen_fs)
foreach(kernel chainDependent chainIndependent reducePartial reduceFinal scanBlock scanBlockInPlace scanSums scanAdd sortHistogram sortScatter sgemm pathTrace gptEmbed gptLayerNorm gptMatmul gptMatvec gptAttention gptLogits)
	nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/kernels.slang ENTRY ${kernel} STAGE compute SYMBOL kernel_${kernel})
endforeach()
