// Shared postprocess logic (harness/include/nab/tests/postprocess.h): the full-screen triangle, the
// first pass's pattern and the step every later pass applies.

import nab_common;

struct FullscreenVaryings {
	float4 position : SV_Position;
}

// Three vertices covering the whole target; no vertex input
FullscreenVaryings fullscreenVertex(uint vertex) {
	FullscreenVaryings v;
	let uv = float2(float((vertex << 1) & 2u), float(vertex & 2u));
	v.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
	return v;
}

// nab::postprocess::pattern, for the pixel whose center is `position`
float4 postPattern(float4 position) {
	uint x = uint(position.x), y = uint(position.y);
	uint r = (x * 7u + y * 13u) & 0xffu, g = (x ^ y) & 0xffu, b = (x + y * 3u) & 0xffu;
	return nabUnpackColor(r | (g << 8) | (b << 16) | 0xff000000u);
}

// The previous pass's texel with r, g and b each incremented (mod 256)
float4 postStep(float4 previous) {
	let c = nabPackColor(previous);
	uint r = ((c & 0xffu) + 1u) & 0xffu, g = (((c >> 8) & 0xffu) + 1u) & 0xffu, b = (((c >> 16) & 0xffu) + 1u) & 0xffu;
	return nabUnpackColor(r | (g << 8) | (b << 16) | (c & 0xff000000u));
}

// Where a pass samples the previous one: the center of this pixel
float2 postUV(float4 position, float2 size) { return position.xy / size; }
