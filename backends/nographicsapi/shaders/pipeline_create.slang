// NoGraphicsAPI shaders for pipeline_create, salted through specialization constant 0, whose default
// backends/nographicsapi/specialize.cpp sets per pipeline; the compute output is a GPU pointer in the root.

#include <NoGraphicsAPI/shader.slang>
import salted_common;
import postprocess_common;

[vk::constant_id(0)] const uint kSalt = 0;

struct OutputRoot {
	uint* output;
	uint2 padding;
}
GPU_ROOT(OutputRoot, root);

[shader("compute")] [numthreads(64, 1, 1)]
void csSalted(uint3 t : SV_GroupThreadID) { root.output[t.x] = saltedComputeValue(t.x, kSalt); }

[shader("vertex")]
FullscreenVaryings vsFullscreen(uint vertex : SV_VulkanVertexID) { return fullscreenVertex(vertex); }

[shader("fragment")]
float4 fsSalted(FullscreenVaryings v) : SV_Target { return saltedColor(v.position, kSalt); }
