// LightweightVK's culling dispatch for bistro's gpu variant (shaders/common/bistro_common.slang), the
// way lvk's compute samples pass buffers: device addresses in the push constant block.

import bistro_common;

struct CullPush {
	SceneFrame* frame;
	CullDraw* draws;
	DrawArgs* shadowArgs;
	DrawArgs* opaqueArgs;
	DrawArgs* maskedArgs;
	uint drawCount;
}
[[vk::push_constant]] ConstantBuffer<CullPush> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void csCull(uint3 id : SV_DispatchThreadID) {
	let index = id.x;
	if(index >= pc.drawCount) return;
	let d = pc.draws[index];
	pc.shadowArgs[index] = bistroShadowArgs(*pc.frame, d, index);
	if(d.masked != 0) pc.maskedArgs[d.mainSlot] = bistroMainArgs(*pc.frame, d, index);
	else pc.opaqueArgs[d.mainSlot] = bistroMainArgs(*pc.frame, d, index);
}
