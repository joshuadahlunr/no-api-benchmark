# LightweightVK, built the way its own README and samples build it: its CMake fetches the
# dependencies it pins (glslang, volk, VMA, SPIRV-Reflect, ...) through deploy_deps.py. Only the
# core library is built; samples, profilers, windowing and the ML extensions are switched off,
# since none of them is on the measured path.

set(LVK_DEPLOY_DEPS ON CACHE BOOL "" FORCE)
set(LVK_DEPLOY_SCREENSHOT_TESTS OFF CACHE BOOL "" FORCE)
set(LVK_WITH_SAMPLES OFF CACHE BOOL "" FORCE)
# Its default; the ImGui helper built into LVKLibrary does not compile without a windowing library.
# The benchmark still creates its context headlessly and never opens a window.
set(LVK_WITH_GLFW ON CACHE BOOL "" FORCE)
set(LVK_WITH_SDL3 OFF CACHE BOOL "" FORCE)
set(LVK_WITH_TRACY OFF CACHE BOOL "" FORCE)
set(LVK_WITH_TRACY_GPU OFF CACHE BOOL "" FORCE)
set(LVK_WITH_IMPLOT OFF CACHE BOOL "" FORCE)
set(LVK_WITH_OPENXR OFF CACHE BOOL "" FORCE)
set(LVK_WITH_TENSORS OFF CACHE BOOL "" FORCE)
set(LVK_WITH_ML_EMULATION_LAYER OFF CACHE BOOL "" FORCE)
set(LVK_WITH_SLANG OFF CACHE BOOL "" FORCE)
set(LVK_WITH_WAYLAND OFF CACHE BOOL "" FORCE)
add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/lightweightvk ${PROJECT_BINARY_DIR}/third_party/lightweightvk)
if(NAB_ENABLE_LTO)
	set_target_properties(LVKLibrary LVKVulkan PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
endif()
