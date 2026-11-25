# Raw Vulkan baseline. Uses the same volk, VMA and vk-bootstrap targets no-api pins, so the two
# Vulkan paths differ only in what sits between the application and the driver.
nab_add_backend(vulkan
	backend.cpp
	binding_changes.cpp
	compute.cpp
	context.cpp
	drawcalls.cpp
	frames.cpp
	pipeline_create.cpp
	pipelines.cpp
	postprocess.cpp
	resources.cpp
	sponza.cpp
)
target_link_libraries(nab-vulkan PRIVATE
	nab-vkdevice
	volk::volk
	GPUOpen::VulkanMemoryAllocator
)

nab_slang_spirv(nab-vulkan SOURCE shaders/drawcalls.slang ENTRY vsPush     STAGE vertex   SYMBOL drawcalls_vs_push)
nab_slang_spirv(nab-vulkan SOURCE shaders/drawcalls.slang ENTRY vsInstance STAGE vertex   SYMBOL drawcalls_vs_instance)
nab_slang_spirv(nab-vulkan SOURCE shaders/drawcalls.slang ENTRY fsMain     STAGE fragment SYMBOL drawcalls_fs)

nab_slang_spirv(nab-vulkan SOURCE shaders/binding_changes.slang ENTRY vsMain STAGE vertex   SYMBOL binding_changes_vs)
nab_slang_spirv(nab-vulkan SOURCE shaders/binding_changes.slang ENTRY fsMain STAGE fragment SYMBOL binding_changes_fs)
nab_slang_spirv(nab-vulkan SOURCE shaders/postprocess.slang ENTRY vsFullscreen STAGE vertex   SYMBOL postprocess_vs)
nab_slang_spirv(nab-vulkan SOURCE shaders/postprocess.slang ENTRY fsPattern    STAGE fragment SYMBOL postprocess_fs_pattern)
nab_slang_spirv(nab-vulkan SOURCE shaders/postprocess.slang ENTRY fsStep       STAGE fragment SYMBOL postprocess_fs_step)
nab_slang_spirv(nab-vulkan SOURCE shaders/pipeline_create.slang ENTRY csSalted     STAGE compute  SYMBOL pipeline_create_cs)
nab_slang_spirv(nab-vulkan SOURCE shaders/pipeline_create.slang ENTRY vsFullscreen STAGE vertex   SYMBOL pipeline_create_vs)
nab_slang_spirv(nab-vulkan SOURCE shaders/pipeline_create.slang ENTRY fsSalted     STAGE fragment SYMBOL pipeline_create_fs)
nab_slang_spirv(nab-vulkan SOURCE shaders/sponza.slang ENTRY vsMain   STAGE vertex   SYMBOL sponza_vs)
nab_slang_spirv(nab-vulkan SOURCE shaders/sponza.slang ENTRY vsShadow STAGE vertex   SYMBOL sponza_vs_shadow)
nab_slang_spirv(nab-vulkan SOURCE shaders/sponza.slang ENTRY fsShadow STAGE fragment SYMBOL sponza_fs_shadow)
nab_slang_spirv(nab-vulkan SOURCE shaders/sponza.slang ENTRY fsOpaque STAGE fragment SYMBOL sponza_fs_opaque)
nab_slang_spirv(nab-vulkan SOURCE shaders/sponza.slang ENTRY fsMasked STAGE fragment SYMBOL sponza_fs_masked)
foreach(kernel chainDependent chainIndependent reducePartial reduceFinal scanBlock scanBlockInPlace scanSums scanAdd sortHistogram sortScatter sgemm pathTrace gptEmbed gptLayerNorm gptMatmul gptMatvec gptAttention gptLogits)
	nab_slang_spirv(nab-vulkan SOURCE shaders/kernels.slang ENTRY ${kernel} STAGE compute SYMBOL kernel_${kernel})
endforeach()

# volk supplies every Vulkan entry point; nothing may link against the loader's prototypes
target_compile_definitions(nab-vulkan PRIVATE VK_NO_PROTOTYPES VMA_STATIC_VULKAN_FUNCTIONS=0 VMA_DYNAMIC_VULKAN_FUNCTIONS=1)
