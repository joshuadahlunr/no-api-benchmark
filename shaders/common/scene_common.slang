// Shading the large raster workloads share (harness/include/nab/tests/sponza.h): every backend's
// shaders are thin wrappers that fetch vertices, materials and textures the way their API does and
// hand them to these functions, so the image is the same everywhere and only the plumbing differs.
//
// Clip space here is +y up with depth 0..1 (the Vulkan builds flip y at compile time, as for every
// other test). Matrices are four float4 rows, so nothing depends on a target's matrix layout rules.

import nab_common;

// harness: sponza::FrameConstants (192 bytes)
struct SceneFrame {
	float4 viewProj[4];
	float4 lightViewProj[4];
	float4 cameraPos;
	float4 sunDir;     // xyz towards the sun, w the shadow map size
	float4 sunColor;
	float4 ambient;
}

// harness: scene::Vertex (48 bytes)
struct SceneVertex {
	float3 position;
	float3 normal;
	float4 tangent;
	float2 uv;
}

// harness: scene::Material (48 bytes)
struct SceneMaterial {
	float4 baseColor;
	uint baseTexture;
	uint normalTexture;
	uint metalRoughTexture;
	float metallic;
	float roughness;
	float alphaCutoff;
	uint flags;
	uint textureLog2Size;
}

static const uint kSceneAlphaMask = 1;
static const uint kSceneDoubleSided = 2;

// Which of a material's textures ISceneSurface.sample reads
static const uint kSceneBaseColor = 0;
static const uint kSceneNormal = 1;
static const uint kSceneMetalRough = 2;

struct SceneVaryings {
	float4 clip : SV_Position;
	float3 world : WORLDPOS;
	float3 normal : NORMAL;
	float4 tangent : TANGENT;
	float2 uv : TEXCOORD0;
}

// What the shading needs from a backend: the current material's textures, sampled with linear
// filtering and repeat addressing at an explicit mip level, and the shadow map, sampled nearest
// and clamped at level 0
interface ISceneSurface {
	float4 sample(uint which, float2 uv, float lod);
	float4 shadow(float2 uv);
}

float4 sceneTransform(float4 rows[4], float3 p) {
	let h = float4(p, 1.0);
	return float4(dot(rows[0], h), dot(rows[1], h), dot(rows[2], h), dot(rows[3], h));
}

SceneVaryings sceneVertex(SceneFrame f, SceneVertex v) {
	SceneVaryings o;
	o.clip = sceneTransform(f.viewProj, v.position);
	o.world = v.position;
	o.normal = v.normal;
	o.tangent = v.tangent;
	o.uv = v.uv;
	return o;
}

float4 sceneShadowVertex(SceneFrame f, float3 position) { return sceneTransform(f.lightViewProj, position); }

// The shadow pass stores its depth in an RGBA8 target, 24 bits across r, g and b
float4 scenePackDepth(float depth) {
	let u = uint(saturate(depth) * 16777215.0);
	return float4(float(u & 0xffu), float((u >> 8) & 0xffu), float(u >> 16), 255.0) / 255.0;
}

float sceneUnpackDepth(float4 c) {
	let b = uint3(round(c.rgb * 255.0));
	return float(b.x | (b.y << 8) | (b.z << 16)) / 16777215.0;
}

// The mip level a texture of 2^log2Size texels would use, given uvLod: log2 of the uv footprint of
// one pixel, which the fragment shader works out up front where derivatives are allowed
float sceneLod(float uvLod, uint log2Size) { return max(uvLod + float(log2Size), 0.0); }

float sceneUvLod(float2 uv) {
	let dx = ddx(uv);
	let dy = ddy(uv);
	return 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-20));
}

static const float kScenePi = 3.14159265358979;

float3 sceneToLinear(float3 c) { return pow(c, float3(2.2)); }

// Narkowicz's ACES fit, then gamma 2.2
float3 sceneTonemap(float3 c) {
	c *= 0.6;
	let mapped = saturate((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14));
	return pow(mapped, float3(1.0 / 2.2));
}

// 2x2 nearest taps of the shadow map around the point, each a full-or-nothing comparison
float sceneShadow<S : ISceneSurface>(S s, SceneFrame f, float3 world, float3 n) {
	let texel = 1.0 / f.sunDir.w;
	let clip = sceneTransform(f.lightViewProj, world + n * 0.02);
	let uv = clip.xy * float2(0.5, -0.5) + 0.5;
	if(any(uv < 0.0) || any(uv > 1.0)) return 1.0;
	let depth = clip.z - 0.0008;
	float lit = 0.0;
	for(int y = 0; y < 2; ++y)
		for(int x = 0; x < 2; ++x)
			lit += depth <= sceneUnpackDepth(s.shadow(uv + (float2(x, y) - 0.5) * texel)) ? 1.0 : 0.0;
	return lit * 0.25;
}

// The whole of the main pass's fragment shader. uvLod comes from sceneUvLod, called first; with
// alphaMask, a texel under the material's cutoff is discarded.
float4 sceneShade<S : ISceneSurface>(S s, SceneFrame f, SceneMaterial m, SceneVaryings v, float uvLod, bool alphaMask) {
	let baseTexel = s.sample(kSceneBaseColor, v.uv, sceneLod(uvLod, m.textureLog2Size & 0xffu));
	let alpha = baseTexel.a * m.baseColor.a;
	if(alphaMask && alpha < m.alphaCutoff) discard;
	let base = sceneToLinear(baseTexel.rgb) * m.baseColor.rgb;
	let normalTexel = s.sample(kSceneNormal, v.uv, sceneLod(uvLod, (m.textureLog2Size >> 8) & 0xffu)).xyz * 2.0 - 1.0;
	let mr = s.sample(kSceneMetalRough, v.uv, sceneLod(uvLod, (m.textureLog2Size >> 16) & 0xffu));
	let roughness = clamp(mr.g * m.roughness, 0.05, 1.0);
	let metallic = saturate(mr.b * m.metallic);

	let view = normalize(f.cameraPos.xyz - v.world);
	float3 nGeom = normalize(v.normal);
	if(dot(nGeom, view) < 0.0) nGeom = -nGeom;  // double sided, and the odd flipped face
	let t = normalize(v.tangent.xyz - nGeom * dot(nGeom, v.tangent.xyz));
	let b = cross(nGeom, t) * v.tangent.w;
	let n = normalize(t * normalTexel.x + b * normalTexel.y + nGeom * max(normalTexel.z, 0.0));

	let l = f.sunDir.xyz;
	let h = normalize(l + view);
	let nl = saturate(dot(n, l));
	let nv = max(dot(n, view), 1e-4);
	let nh = saturate(dot(n, h));
	let vh = saturate(dot(view, h));

	let a = roughness * roughness;
	let a2 = a * a;
	let dd = nh * nh * (a2 - 1.0) + 1.0;
	let distribution = a2 / (kScenePi * dd * dd);
	let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
	let visibility = 1.0 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k) * 4.0);
	let f0 = lerp(float3(0.04), base, metallic);
	let fresnel = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
	let specular = distribution * visibility * fresnel;
	let diffuse = (1.0 - fresnel) * (1.0 - metallic) * base / kScenePi;

	let shadow = nl > 0.0 ? sceneShadow(s, f, v.world, nGeom) : 0.0;
	let lit = (diffuse + specular) * f.sunColor.rgb * nl * shadow + f.ambient.rgb * base * (1.0 - 0.5 * metallic);
	return float4(sceneTonemap(lit), 1.0);
}
