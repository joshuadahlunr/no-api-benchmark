// pipeline_create's shaders (harness/include/nab/tests/pipeline_create.h). The salt only has to make
// each frame's pipeline different, so it feeds a comparison that never holds for the values used.

import nab_common;

uint saltedComputeValue(uint t, uint salt) {
	let v = t * 2u + 1u;
	return v == salt * 0x9e3779b1u + 0x7fffffffu ? 0u : v;
}

float4 saltedColor(float4 position, uint salt) {
	if(position.x == float(salt) + 100000.5) return float4(0.0);
	return nabUnpackColor(0xff3366ccu);  // kGraphicsColor
}
