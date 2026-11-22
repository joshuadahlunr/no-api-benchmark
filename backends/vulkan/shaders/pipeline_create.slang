// Raw Vulkan shaders for pipeline_create, salted through specialization constant 0.

import salted_common;
import postprocess_common;

[vk::constant_id(0)] const uint kSalt = 0;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> output;

[shader("compute")] [numthreads(64, 1, 1)]
void csSalted(uint3 t : SV_GroupThreadID) { output[t.x] = saltedComputeValue(t.x, kSalt); }

[shader("vertex")]
FullscreenVaryings vsFullscreen(uint vertex : SV_VulkanVertexID) { return fullscreenVertex(vertex); }

[shader("fragment")]
float4 fsSalted(FullscreenVaryings v) : SV_Target { return saltedColor(v.position, kSalt); }
