# Build raw Vulkan baselines using no-api's pinned volk, VMA, and vk-bootstrap targets.
# Target nab-vulkan-1.4 uses bindless BDA; nab-vulkan uses Vulkan 1.3 descriptors.
set(nab_vulkan_sources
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
nab_add_backend(vulkan ${nab_vulkan_sources})
nab_add_backend(vulkan-1.4 ${nab_vulkan_sources})
target_compile_definitions(nab-vulkan-1.4 PRIVATE NAB_VK14=1)

# Mark vendored VMA headers as system includes so nab_enable_warnings only checks own code.
if(TARGET VulkanMemoryAllocator)
	get_target_property(vma_includes VulkanMemoryAllocator INTERFACE_INCLUDE_DIRECTORIES)
	if(vma_includes)
		set_target_properties(VulkanMemoryAllocator PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${vma_includes}")
	endif()
endif()

foreach(target nab-vulkan nab-vulkan-1.4)
	target_link_libraries(${target} PRIVATE
		nab-vkdevice
		volk::volk
		GPUOpen::VulkanMemoryAllocator
	)
	# Load all Vulkan entry points through volk instead of the system loader.
	target_compile_definitions(${target} PRIVATE VK_NO_PROTOTYPES VMA_STATIC_VULKAN_FUNCTIONS=0 VMA_DYNAMIC_VULKAN_FUNCTIONS=1)
endforeach()

# Compile shaders once for nab-vulkan and share the generated headers with nab-vulkan-1.4.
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
nab_slang_spirv(nab-vulkan SOURCE shaders/sponza.slang ENTRY vsFullscreen STAGE vertex SYMBOL sponza_vs_fullscreen)
nab_slang_spirv(nab-vulkan SOURCE shaders/sponza.slang ENTRY fsSky    STAGE fragment SYMBOL sponza_fs_sky)
nab_slang_spirv(nab-vulkan SOURCE shaders/scene_post.slang ENTRY vsFullscreen STAGE vertex   SYMBOL post_vs)
nab_slang_spirv(nab-vulkan SOURCE shaders/scene_post.slang ENTRY fsComposite  STAGE fragment SYMBOL post_fs_composite)
nab_slang_spirv(nab-vulkan SOURCE shaders/scene_post.slang ENTRY fsGtao       STAGE fragment SYMBOL post_fs_gtao)
nab_slang_spirv(nab-vulkan SOURCE shaders/scene_post.slang ENTRY fsBloomDown  STAGE fragment SYMBOL post_fs_bloom_down)
nab_slang_spirv(nab-vulkan SOURCE shaders/scene_post.slang ENTRY fsBloomUp    STAGE fragment SYMBOL post_fs_bloom_up)
nab_slang_spirv(nab-vulkan SOURCE shaders/bistro.slang ENTRY vsMain   STAGE vertex   SYMBOL bistro_vs)
nab_slang_spirv(nab-vulkan SOURCE shaders/bistro.slang ENTRY fsOpaque STAGE fragment SYMBOL bistro_fs_opaque)
nab_slang_spirv(nab-vulkan SOURCE shaders/bistro.slang ENTRY fsMasked STAGE fragment SYMBOL bistro_fs_masked)
nab_slang_spirv(nab-vulkan SOURCE shaders/bistro.slang ENTRY csCull   STAGE compute  SYMBOL bistro_cs_cull)
foreach(kernel chainDependent chainIndependent reducePartial reduceFinal scanBlock scanBlockInPlace scanSums scanAdd sortHistogram sortScatter sgemm pathTrace gptEmbed gptLayerNorm gptMatmul gptMatvec gptAttention gptLogits)
	nab_slang_spirv(nab-vulkan SOURCE shaders/kernels.slang ENTRY ${kernel} STAGE compute SYMBOL kernel_${kernel})
	nab_slang_spirv(nab-vulkan SOURCE shaders/kernels.slang ENTRY ${kernel}Bda STAGE compute SYMBOL kernel_${kernel}Bda)
endforeach()
# Compile Vulkan 1.4 bindless and BDA entry points.
nab_slang_spirv(nab-vulkan SOURCE shaders/drawcalls.slang ENTRY vsPointer         STAGE vertex   SYMBOL drawcalls_vs_pointer)
nab_slang_spirv(nab-vulkan SOURCE shaders/drawcalls.slang ENTRY vsInstancePointer STAGE vertex   SYMBOL drawcalls_vs_instance_pointer)
nab_slang_spirv(nab-vulkan SOURCE shaders/binding_changes.slang ENTRY vsBindless STAGE vertex   SYMBOL binding_changes_vs_bindless)
nab_slang_spirv(nab-vulkan SOURCE shaders/binding_changes.slang ENTRY fsBindless STAGE fragment SYMBOL binding_changes_fs_bindless)
nab_slang_spirv(nab-vulkan SOURCE shaders/sponza.slang ENTRY fsOpaqueBindless STAGE fragment SYMBOL sponza_fs_opaque_bindless)
nab_slang_spirv(nab-vulkan SOURCE shaders/sponza.slang ENTRY fsMaskedBindless STAGE fragment SYMBOL sponza_fs_masked_bindless)

get_target_property(nab_vulkan_all_sources nab-vulkan SOURCES)
list(FILTER nab_vulkan_all_sources INCLUDE REGEX "/shaders/[^/]+\\.h$")
target_sources(nab-vulkan-1.4 PRIVATE ${nab_vulkan_all_sources})
target_include_directories(nab-vulkan-1.4 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/shaders")
