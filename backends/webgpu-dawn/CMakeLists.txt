# Raw WebGPU baseline on Dawn: the same Dawn build no-api's WebGPU backend links, so the two WebGPU
# rows differ only in what sits between the application and Dawn.
nab_add_backend(webgpu-dawn
	backend.cpp
	drawcalls.cpp
)
target_link_libraries(nab-webgpu-dawn PRIVATE nab-wgpudevice webgpu)

nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/drawcalls.slang ENTRY vsDynamic  STAGE vertex   SYMBOL drawcalls_vs_dynamic)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/drawcalls.slang ENTRY vsInstance STAGE vertex   SYMBOL drawcalls_vs_instance)
nab_slang_wgsl(nab-webgpu-dawn SOURCE shaders/drawcalls.slang ENTRY fsMain     STAGE fragment SYMBOL drawcalls_fs)
