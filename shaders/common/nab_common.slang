// Helpers every test's shaders share with the harness (harness/include/nab/tests/common.h).

// lowbias32 (Chris Wellons); nab::hash32 on the host
uint nabHash(uint x) {
	x += 0x9e3779b9u;
	x ^= x >> 16; x *= 0x7feb352du;
	x ^= x >> 15; x *= 0x846ca68bu;
	x ^= x >> 16;
	return x;
}

// Packed RGBA8 (R in the low byte) to the float4 a UNORM target stores back to the same bytes
float4 nabUnpackColor(uint c) {
	return float4(float(c & 0xff), float((c >> 8) & 0xff), float((c >> 16) & 0xff), float(c >> 24)) / 255.0;
}

// The other way: a UNORM8 value read from a texture back to its packed bytes
uint nabPackColor(float4 c) {
	uint4 b = uint4(round(saturate(c) * 255.0));
	return b.x | (b.y << 8) | (b.z << 16) | (b.w << 24);
}
