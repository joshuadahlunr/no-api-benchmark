// Raw Vulkan bindings for the drawcalls test: the object buffer at set 0, binding 0, and the
// object index either in a push constant (vsPush) or in the instance index (vsInstance), which
// in Vulkan includes the draw's firstInstance.

import drawcalls_common;

[[vk::binding(0, 0)]]
StructuredBuffer<Object> objects;

struct PushData {
	uint object;
};
[[vk::push_constant]]
ConstantBuffer<PushData> push;

[shader("vertex")]
DrawcallsVaryings vsPush(float2 corner : POSITION) {
	return drawcallsVertex(objects[push.object], corner);
}

[shader("vertex")]
DrawcallsVaryings vsInstance(float2 corner : POSITION, uint instance : SV_VulkanInstanceID) {
	return drawcallsVertex(objects[instance], corner);
}

[shader("fragment")]
float4 fsMain(DrawcallsVaryings v) : SV_Target {
	return drawcallsUnpackColor(v.color);
}

// nab-vulkan-1.4 (NAB_VK14): no descriptor set, the objects reached through a buffer device
// address in the push constants. vsPointer gets the draw's own object; vsInstancePointer the array,
// indexed by the instance index as vsInstance does.
struct PointerPush {
	Object* object;
}
[[vk::push_constant]] ConstantBuffer<PointerPush> pointerPush;

[shader("vertex")]
DrawcallsVaryings vsPointer(float2 corner : POSITION) {
	return drawcallsVertex(*pointerPush.object, corner);
}

[shader("vertex")]
DrawcallsVaryings vsInstancePointer(float2 corner : POSITION, uint instance : SV_VulkanInstanceID) {
	return drawcallsVertex(pointerPush.object[instance], corner);
}
