// no-api's side of the drawcalls shaders: how a draw reaches its data through the one root pointer
// it is given. Registered with the runtime compiler as the module "drawcalls_noapi"; the shared
// drawcalls_common module is registered alongside it, so the vertex math and the Object layout are
// the same code every other backend compiles.

import noapi;
__exported import drawcalls_common;

// Object is a plain struct in the shared module; this is the memory layout no-api loads it with
// (32 bytes, matching nab::drawcalls::Object)
extension Object : IGpuLoadable {
	static const uint gpuStride = 32;
	static Object gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		Object o;
		o.rect = from.next<float4>();
		o.color = from.next<uint4>();
		return o;
	}
}

// The root data a draw's pointer points at. Native draws get one per draw, already offset to that
// draw's four vertices and its object; the indirect batch shares one pointing at the starts of
// both arrays and offsets by the draw's vertexOffset and firstInstance instead.
struct DrawRoot : IGpuLoadable {
	GpuPtr<float2> vertices;
	GpuPtr<Object> objects;

	static const uint gpuStride = 16;
	static DrawRoot gpuLoad(GpuAddress at) {
		var from = GpuReader(at);
		DrawRoot r;
		r.vertices = from.next<GpuPtr<float2> >();
		r.objects = from.next<GpuPtr<Object> >();
		return r;
	}
}
