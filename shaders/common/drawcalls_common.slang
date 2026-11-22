// Shared drawcalls logic. Every backend's drawcalls shader imports this, so the only thing that
// differs between frameworks is how a draw finds its Object, which is what the test measures.
// Must match nab::drawcalls::Object in harness/include/nab/tests/drawcalls.h.

struct Object {
	float4 rect;   // NDC offset.xy, NDC scale.xy (Y up)
	uint4 color;   // color.x = packed RGBA8, R in the low byte
};

struct DrawcallsVaryings {
	float4 position : SV_Position;
	nointerpolation uint color : COLOR0;
};

DrawcallsVaryings drawcallsVertex(Object object, float2 corner) {
	DrawcallsVaryings result;
	result.position = float4(object.rect.xy + corner * object.rect.zw, 0.0, 1.0);
	result.color = object.color.x;
	return result;
}

float4 drawcallsUnpackColor(uint c) {
	return float4(float(c & 0xff), float((c >> 8) & 0xff), float((c >> 16) & 0xff), float(c >> 24)) / 255.0;
}
