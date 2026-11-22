# no-api on its Vulkan backend. Shaders are Slang source compiled by no-api at runtime, so they are
# embedded as text rather than as SPIR-V; the runtime compiler is the same pinned Slang release
# (NOAPI_SLANG_ROOT) the other backends compile with offline, with the same options.
nab_add_backend(noapi-vulkan
	backend.cpp
	../noapi/drawcalls.cpp
)
# The no-api tests are shared with no-api/WebGPU; they include noapi_backend.h from here
target_include_directories(nab-noapi-vulkan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(nab-noapi-vulkan PRIVATE
	noapi-vulkan
	nab-vkdevice
	vk-bootstrap::vk-bootstrap
	volk::volk
)
# no-api's headers want C++26 (<expected>, <print>, #elifdef)
set_target_properties(nab-noapi-vulkan PROPERTIES CXX_STANDARD 26)

nab_embed_text(nab-noapi-vulkan SOURCE ${NAB_SHADER_COMMON_DIR}/drawcalls_common.slang SYMBOL drawcalls_common_src)
nab_embed_text(nab-noapi-vulkan SOURCE ../noapi/shaders/drawcalls_noapi.slang       SYMBOL drawcalls_noapi_src)
nab_embed_text(nab-noapi-vulkan SOURCE ../noapi/shaders/drawcalls_vs_native.slang   SYMBOL drawcalls_vs_native_src)
nab_embed_text(nab-noapi-vulkan SOURCE ../noapi/shaders/drawcalls_vs_indirect.slang SYMBOL drawcalls_vs_indirect_src)
nab_embed_text(nab-noapi-vulkan SOURCE ../noapi/shaders/drawcalls_fs.slang          SYMBOL drawcalls_fs_src)
