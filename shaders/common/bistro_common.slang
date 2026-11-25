// The GPU-driven bistro variant's shared pieces (harness/include/nab/tests/bistro.h): the culling
// that writes every pass's indirect arguments, and the varyings that carry a draw's index from the
// vertex shader (where firstInstance delivers it) to the fragment shader (which looks up its material).

__exported import scene_common;

// harness: bistro::CullDraw (48 bytes)
struct CullDraw {
	float3 bmin;
	uint indexCount;
	float3 bmax;
	uint firstIndex;
	int vertexOffset;
	uint material;
	uint mainSlot;  // its entry in the opaque or the masked arguments
	uint masked;
}

// harness: bistro::CullParams (16 bytes)
struct CullParams {
	uint drawCount;
	uint padding0, padding1, padding2;  // not a uint3, which would align to 16 bytes and make it 32
}

// harness: bistro::DrawArgs, VkDrawIndexedIndirectCommand's layout (20 bytes)
struct DrawArgs {
	uint indexCount;
	uint instanceCount;
	uint firstIndex;
	int vertexOffset;
	uint firstInstance;
}

static const uint kBistroCullGroupSize = 64;

// Whether the box is at least partly inside the clip volume of `rows` (x and y in -w..w, z in 0..w),
// against the planes read off the matrix rows: for each, the box corner furthest along its normal
bool bistroInside(float4 rows[4], float3 bmin, float3 bmax) {
	float4 planes[6] = {rows[3] + rows[0], rows[3] - rows[0], rows[3] + rows[1], rows[3] - rows[1], rows[2], rows[3] - rows[2]};
	[ForceUnroll] for(int i = 0; i < 6; ++i) {
		let p = planes[i];
		let corner = float3(p.x >= 0.0 ? bmax.x : bmin.x, p.y >= 0.0 ? bmax.y : bmin.y, p.z >= 0.0 ? bmax.z : bmin.z);
		if(dot(p.xyz, corner) + p.w < 0.0) return false;
	}
	return true;
}

// A draw's arguments in one pass: its own, with one instance if it survived culling and none if not,
// and its index as firstInstance
DrawArgs bistroArgs(CullDraw d, uint index, bool visible) {
	DrawArgs a;
	a.indexCount = d.indexCount;
	a.instanceCount = visible ? 1u : 0u;
	a.firstIndex = d.firstIndex;
	a.vertexOffset = d.vertexOffset;
	a.firstInstance = index;
	return a;
}

DrawArgs bistroShadowArgs(SceneFrame f, CullDraw d, uint index) { return bistroArgs(d, index, bistroInside(f.lightViewProj, d.bmin, d.bmax)); }
DrawArgs bistroMainArgs(SceneFrame f, CullDraw d, uint index) { return bistroArgs(d, index, bistroInside(f.viewProj, d.bmin, d.bmax)); }

// ScenePoint and the draw's index, which every fragment of the draw shares
struct BistroVaryings {
	float4 clip : SV_Position;
	float3 world : WORLDPOS;
	float3 normal : NORMAL;
	float4 tangent : TANGENT;
	float2 uv : TEXCOORD0;
	nointerpolation uint draw : TEXCOORD1;
}

BistroVaryings bistroVertex(SceneFrame f, SceneVertex v, uint draw) {
	let s = scenePoint(f, v);
	BistroVaryings o;
	o.clip = s.clip;
	o.world = s.world;
	o.normal = s.normal;
	o.tangent = s.tangent;
	o.uv = s.uv;
	o.draw = draw;
	return o;
}

// A fragment shader takes BistroVaryings' fields as parameters of their own, in the same order and
// with the same semantics, and builds its ScenePoint here: handing the struct to a function makes
// Slang's WGSL copy it into one with @interpolate(flat) but no @location, which WGSL rejects.
//   float4 position : SV_Position, float3 world : WORLDPOS, float3 normal : NORMAL,
//   float4 tangent : TANGENT, float2 uv : TEXCOORD0, nointerpolation uint draw : TEXCOORD1

ScenePoint bistroPoint(float4 clip, float3 world, float3 normal, float4 tangent, float2 uv) {
	ScenePoint s;
	s.clip = clip;
	s.world = world;
	s.normal = normal;
	s.tangent = tangent;
	s.uv = uv;
	return s;
}
