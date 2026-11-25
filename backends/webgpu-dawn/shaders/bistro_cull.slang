// Raw WebGPU's culling dispatch for bistro's gpu variant (shaders/common/bistro_common.slang): the
// frame constants and the draw count as uniforms, the draws and the three argument arrays as storage.

import bistro_common;

[[vk::binding(0, 0)]] ConstantBuffer<SceneFrame> frame;
[[vk::binding(1, 0)]] ConstantBuffer<CullParams> cull;
[[vk::binding(2, 0)]] StructuredBuffer<CullDraw> draws;
[[vk::binding(3, 0)]] RWStructuredBuffer<DrawArgs> shadowArgs;
[[vk::binding(4, 0)]] RWStructuredBuffer<DrawArgs> opaqueArgs;
[[vk::binding(5, 0)]] RWStructuredBuffer<DrawArgs> maskedArgs;

[shader("compute")]
[numthreads(64, 1, 1)]
void csCull(uint3 id : SV_DispatchThreadID) {
	let index = id.x;
	if(index >= cull.drawCount) return;
	let d = draws[index];
	shadowArgs[index] = bistroShadowArgs(frame, d, index);
	if(d.masked != 0) maskedArgs[d.mainSlot] = bistroMainArgs(frame, d, index);
	else opaqueArgs[d.mainSlot] = bistroMainArgs(frame, d, index);
}
