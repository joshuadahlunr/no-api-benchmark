# Raw Vulkan baseline. Uses the same volk, VMA and vk-bootstrap targets no-api pins, so the two
# Vulkan paths differ only in what sits between the application and the driver.
nab_add_backend(vulkan
	backend.cpp
	context.cpp
	drawcalls.cpp
)
target_link_libraries(nab-vulkan PRIVATE
	nab-vkdevice
	volk::volk
	GPUOpen::VulkanMemoryAllocator
)

nab_slang_spirv(nab-vulkan SOURCE shaders/drawcalls.slang ENTRY vsPush     STAGE vertex   SYMBOL drawcalls_vs_push)
nab_slang_spirv(nab-vulkan SOURCE shaders/drawcalls.slang ENTRY vsInstance STAGE vertex   SYMBOL drawcalls_vs_instance)
nab_slang_spirv(nab-vulkan SOURCE shaders/drawcalls.slang ENTRY fsMain     STAGE fragment SYMBOL drawcalls_fs)

# volk supplies every Vulkan entry point; nothing may link against the loader's prototypes
target_compile_definitions(nab-vulkan PRIVATE VK_NO_PROTOTYPES VMA_STATIC_VULKAN_FUNCTIONS=0 VMA_DYNAMIC_VULKAN_FUNCTIONS=1)
