# no-api on its WebGPU backend (Dawn). Shaders are Slang source that no-api compiles to WGSL at
# runtime with the same pinned Slang release the raw Dawn baseline compiles with offline.
nab_add_backend(noapi-webgpu
	backend.cpp
	../noapi/drawcalls.cpp
)
# The no-api tests are shared with no-api/Vulkan; they include noapi_backend.h from here
target_include_directories(nab-noapi-webgpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(nab-noapi-webgpu PRIVATE
	noapi-webgpu
	nab-wgpudevice
)
# no-api's headers want C++26 (<expected>, <print>, #elifdef)
set_target_properties(nab-noapi-webgpu PROPERTIES CXX_STANDARD 26)

nab_embed_text(nab-noapi-webgpu SOURCE ${NAB_SHADER_COMMON_DIR}/drawcalls_common.slang SYMBOL drawcalls_common_src)
nab_embed_text(nab-noapi-webgpu SOURCE ../noapi/shaders/drawcalls_noapi.slang       SYMBOL drawcalls_noapi_src)
nab_embed_text(nab-noapi-webgpu SOURCE ../noapi/shaders/drawcalls_vs_native.slang   SYMBOL drawcalls_vs_native_src)
nab_embed_text(nab-noapi-webgpu SOURCE ../noapi/shaders/drawcalls_vs_indirect.slang SYMBOL drawcalls_vs_indirect_src)
nab_embed_text(nab-noapi-webgpu SOURCE ../noapi/shaders/drawcalls_fs.slang          SYMBOL drawcalls_fs_src)
