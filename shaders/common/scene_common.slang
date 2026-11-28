// Shading the large raster workloads share (harness/include/nab/tests/sponza.h): every backend's
// shaders are thin wrappers that fetch vertices, materials and textures the way their API does and
// hand them to these functions, so the image is the same everywhere and only the plumbing differs.
//
// Clip space here is +y up with depth 0..1 (the Vulkan builds flip y at compile time, as for every
// other test). Matrices are four float4 rows, so nothing depends on a target's matrix layout rules.

import nab_common;

// harness: sponza::FrameConstants (512 bytes)
struct SceneFrame {
	float4 viewProj[4];
	float4 lightViewProj[4];
	float4 cameraPos;
	float4 sunDir;       // xyz towards the sun, w the shadow map size
	float4 sunColor;     // w the shadow depth bias
	float4 ambient;      // xyz the fog's color, w the shadow lookup's offset along the normal
	float4 invViewProj[4];
	float4 view[4];
	float4 sh[9];        // the sky's irradiance
	float4 lighting;     // x exposure, y sky intensity, z cos of the sun disc's radius, w fog density
	float4 projection;   // x tan(fov_y / 2) * aspect, y tan(fov_y / 2), z near, w far
	float4 effects;      // x bloom strength, y AO radius, z AO strength, w the sky's last mip level
}

// harness: scene::Vertex (48 bytes)
struct SceneVertex {
	float3 position;
	float3 normal;
	float4 tangent;
	float2 uv;
}

// harness: scene::Material (64 bytes)
struct SceneMaterial {
	float4 baseColor;
	uint baseTexture;
	uint normalTexture;
	uint metalRoughTexture;
	float metallic;
	float roughness;
	float alphaCutoff;
	uint flags;
	uint emissiveTexture;
	float3 emissive;      // the emission's scale (0 for none)
	uint padding;
}

static const uint kSceneAlphaMask = 1;
static const uint kSceneDoubleSided = 2;
static const uint kSceneBaseColorLinear = 4;  // sampled from an sRGB format, already linear
static const uint kSceneOcclusionInRed = 8;   // the metallic-roughness texture's red channel is ambient occlusion
static const uint kSceneNormalGreenDown = 16; // the normal map is DirectX's way up
static const uint kSceneEmissiveLinear = 32;  // the emissive texture is sampled from an sRGB format, already linear

// Which of a material's textures ISceneSurface.sample reads
static const uint kSceneBaseColor = 0;
static const uint kSceneNormal = 1;
static const uint kSceneEmissive = 3;  // only sampled for materials whose emissive isn't zero
static const uint kSceneMetalRough = 2;

struct SceneVaryings {
	float4 clip : SV_Position;
	float3 world : WORLDPOS;
	float3 normal : NORMAL;
	float4 tangent : TANGENT;
	float2 uv : TEXCOORD0;
}

interface ISceneFrame {
	float4 getLightViewProj(int r);
	float4 getCameraPos();
	float4 getSunDir();
	float4 getSunColor();
	float4 getAmbient();
	float4 getInvViewProj(int r);
	float4 getViewRow(int r);
	float4 getSh(int i);
	float4 getLighting();
	float4 getProjection();
	float4 getEffects();
}

extension SceneFrame : ISceneFrame {
	float4 getLightViewProj(int r) { return lightViewProj[r]; }
	float4 getCameraPos() { return cameraPos; }
	float4 getSunDir() { return sunDir; }
	float4 getSunColor() { return sunColor; }
	float4 getAmbient() { return ambient; }
	float4 getInvViewProj(int r) { return invViewProj[r]; }
	float4 getViewRow(int r) { return view[r]; }
	float4 getSh(int i) { return sh[i]; }
	float4 getLighting() { return lighting; }
	float4 getProjection() { return projection; }
	float4 getEffects() { return effects; }
}

extension ConstantBuffer<SceneFrame> : ISceneFrame {
	float4 getLightViewProj(int r) { return this.lightViewProj[r]; }
	float4 getCameraPos() { return this.cameraPos; }
	float4 getSunDir() { return this.sunDir; }
	float4 getSunColor() { return this.sunColor; }
	float4 getAmbient() { return this.ambient; }
	float4 getInvViewProj(int r) { return this.invViewProj[r]; }
	float4 getViewRow(int r) { return this.view[r]; }
	float4 getSh(int i) { return this.sh[i]; }
	float4 getLighting() { return this.lighting; }
	float4 getProjection() { return this.projection; }
	float4 getEffects() { return this.effects; }
}

// What the shading needs from a backend: the current material's textures, sampled with anisotropic
// linear filtering and repeat addressing using explicit screen-space UV gradients; the shadow map,
// sampled nearest and clamped at level 0; and the sky's prefiltered levels (nab/environment.h).
interface ISceneSurface {
	float4 sample(uint which, float2 uv, float2 ddx, float2 ddy);
	float4 shadow(float2 uv);
	float4 environment(float2 uv, float lod);
}

float4 sceneTransform(float4 rows[4], float3 p) {
	let h = float4(p, 1.0);
	return float4(dot(rows[0], h), dot(rows[1], h), dot(rows[2], h), dot(rows[3], h));
}

// SceneVaryings without the semantics, for shaders whose stage I/O is a struct of their own: Slang's
// WGSL puts every field of a semantic struct that isn't stage I/O at @location(0), which WGSL rejects
struct ScenePoint {
	float4 clip;
	float3 world;
	float3 normal;
	float4 tangent;
	float2 uv;
}

ScenePoint scenePoint(SceneFrame f, SceneVertex v) {
	ScenePoint o;
	o.clip = sceneTransform(f.viewProj, v.position);
	o.world = v.position;
	o.normal = v.normal;
	o.tangent = v.tangent;
	o.uv = v.uv;
	return o;
}

SceneVaryings sceneVertex(SceneFrame f, SceneVertex v) {
	let p = scenePoint(f, v);
	SceneVaryings o;
	o.clip = p.clip;
	o.world = p.world;
	o.normal = p.normal;
	o.tangent = p.tangent;
	o.uv = p.uv;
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

// Screen-space UV derivatives, evaluated up front in uniform control flow before any discard so
// SampleGrad can drive both mip selection and hardware anisotropic filtering everywhere.
float4 sceneUvGrad(float2 uv) { return float4(ddx(uv), ddy(uv)); }

static const float kScenePi = 3.14159265358979;

float3 sceneToLinear(float3 c) { return pow(c, float3(2.2)); }

// Where a direction lands in the sky's equirectangular image: +y up, u from atan2(x, -z), v = 0 at the zenith
float2 sceneDirToUv(float3 d) { return float2(atan2(d.x, -d.z) / (2.0 * kScenePi) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / kScenePi); }

// The sky's irradiance arriving at a surface facing n (nab/environment.h's 9 coefficients)
float3 sceneShIrradiance<F : ISceneFrame>(F f, float3 n) {
	let basis = float[9](0.282095, 0.488603 * n.y, 0.488603 * n.z, 0.488603 * n.x, 1.092548 * n.x * n.y,
		1.092548 * n.y * n.z, 0.315392 * (3.0 * n.z * n.z - 1.0), 1.092548 * n.x * n.z, 0.546274 * (n.x * n.x - n.y * n.y));
	float3 e = 0.0;
	[ForceUnroll] for(int i = 0; i < 9; ++i) e += f.getSh(i).rgb * basis[i];
	return max(e, 0.0);
}

// The split sum's second factor, scale and bias to F0, by Karis' analytic fit (no lookup texture)
float2 sceneEnvBrdf(float roughness, float nv) {
	let r = roughness * float4(-1.0, -0.0275, -0.572, 0.022) + float4(1.0, 0.0425, 1.04, -0.04);
	let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
	return float2(-1.04, 1.04) * a004 + r.zw;
}

// Khronos PBR Neutral: colors under 0.76 pass through, brighter ones roll off toward white
float3 sceneTonemap(float3 color) {
	let start = 0.76;
	let x = min(color.r, min(color.g, color.b));
	color -= x < 0.08 ? x - 6.25 * x * x : 0.04;
	let peak = max(color.r, max(color.g, color.b));
	if(peak < start) return color;
	let d = 1.0 - start;
	let newPeak = 1.0 - d * d / (peak + d - start);
	color *= newPeak / peak;
	let g = 1.0 - 1.0 / (0.15 * (peak - newPeak) + 1.0);
	return lerp(color, float3(newPeak), g);
}

float3 sceneEncodeSrgb(float3 c) {
	c = saturate(c);
	return select(c <= 0.0031308, c * 12.92, 1.055 * pow(c, float3(1.0 / 2.4)) - 0.055);
}

// A triangle covering the target, for the passes that draw no geometry. ndc is +y up, like clip
// space here; textureUv is ndc as a texture coordinate, v = 0 at the top. At depth 1, so the sky
// fills only what the scene left empty.
struct SceneFullscreen {
	float4 clip : SV_Position;
	float2 ndc : TEXCOORD0;
}

SceneFullscreen sceneFullscreenVertex(uint vertex) {
	let corner = float2(float((vertex << 1) & 2), float(vertex & 2));
	SceneFullscreen o;
	o.ndc = corner * 2.0 - 1.0;
	o.clip = float4(o.ndc, 1.0, 1.0);
	return o;
}

float2 sceneTextureUv(float2 ndc) { return float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5); }

// What the main pass writes: the radiance, and for the passes after it the share of that radiance
// the sky's ambient light makes (what ambient occlusion darkens) with the pixel's view depth
struct SceneOutput {
	float4 radiance : SV_Target0;
	float4 ambientDepth : SV_Target1;
}

SceneOutput sceneOutput(float3 radiance, float3 ambient, float viewDepth) {
	SceneOutput o;
	o.radiance = float4(radiance, 1.0);
	o.ambientDepth = float4(ambient, viewDepth);
	return o;
}

// The sky behind a pixel: the sky image in that direction, and the sun's disc, which nab/environment.h took out of it
SceneOutput sceneSky<S : ISceneSurface, F : ISceneFrame>(S s, F f, float2 ndc) {
	let h = float4(ndc, 1.0, 1.0);
	let far = float4(dot(f.getInvViewProj(0), h), dot(f.getInvViewProj(1), h), dot(f.getInvViewProj(2), h), dot(f.getInvViewProj(3), h));
	let dir = normalize(far.xyz / far.w - f.getCameraPos().xyz);
	let lighting = f.getLighting();
	var radiance = s.environment(sceneDirToUv(dir), 0.0).rgb * lighting.y;
	if(dot(dir, f.getSunDir().xyz) > lighting.z) radiance += f.getSunColor().rgb * 40.0;
	return sceneOutput(radiance, 0.0, f.getProjection().w);
}

// The 2x2 shadow map texels around the point, each a full-or-nothing comparison, blended by how
// close the point is to each (bilinear percentage-closer filtering: soft edges for the same 4 taps).
// The lookup starts ambient.w along the normal and compares sunColor.w closer, against acne.
float sceneShadow<S : ISceneSurface, F : ISceneFrame>(S s, F f, float3 world, float3 n) {
	let size = f.getSunDir().w;
	let h = float4(world + n * f.getAmbient().w, 1.0);
	let clip = float4(dot(f.getLightViewProj(0), h), dot(f.getLightViewProj(1), h), dot(f.getLightViewProj(2), h), dot(f.getLightViewProj(3), h));
	let uv = clip.xy * float2(0.5, -0.5) + 0.5;
	if(any(uv < 0.0) || any(uv > 1.0)) return 1.0;
	let depth = clip.z - f.getSunColor().w;
	let texels = uv * size - 0.5;
	let corner = floor(texels);
	let weight = texels - corner;
	float lit[4];
	for(int i = 0; i < 4; ++i)
		lit[i] = depth <= sceneUnpackDepth(s.shadow((corner + float2(i & 1, i >> 1) + 0.5) / size)) ? 1.0 : 0.0;
	return lerp(lerp(lit[0], lit[1], weight.x), lerp(lit[2], lit[3], weight.x), weight.y);
}

// The whole of the main pass's fragment shader. uvGrad comes from sceneUvGrad, called first; with
// alphaMask, a texel under the material's cutoff is discarded.
SceneOutput sceneShade<S : ISceneSurface, F : ISceneFrame>(S s, F f, SceneMaterial m, SceneVaryings v, float4 uvGrad, bool alphaMask) {
	ScenePoint p;
	p.clip = v.clip;
	p.world = v.world;
	p.normal = v.normal;
	p.tangent = v.tangent;
	p.uv = v.uv;
	return sceneShadePoint(s, f, m, p, uvGrad, alphaMask);
}

SceneOutput sceneShadePoint<S : ISceneSurface, F : ISceneFrame>(S s, F f, SceneMaterial m, ScenePoint v, float4 uvGrad, bool alphaMask) {
	let baseTexel = s.sample(kSceneBaseColor, v.uv, uvGrad.xy, uvGrad.zw);
	let alpha = baseTexel.a * m.baseColor.a;
	if(alphaMask && alpha < m.alphaCutoff) discard;
	let base = ((m.flags & kSceneBaseColorLinear) != 0 ? baseTexel.rgb : sceneToLinear(baseTexel.rgb)) * m.baseColor.rgb;
	// Only x and y are read: z is rebuilt from them, as unit length makes it, since some maps (Bistro's) leave blue empty
	var normalTexel = s.sample(kSceneNormal, v.uv, uvGrad.xy, uvGrad.zw).xyz * 2.0 - 1.0;
	if((m.flags & kSceneNormalGreenDown) != 0) normalTexel.y = -normalTexel.y;
	normalTexel.z = sqrt(saturate(1.0 - dot(normalTexel.xy, normalTexel.xy)));
	let mr = s.sample(kSceneMetalRough, v.uv, uvGrad.xy, uvGrad.zw);
	let roughness = clamp(mr.g * m.roughness, 0.05, 1.0);
	let metallic = saturate(mr.b * m.metallic);

	let camDelta = f.getCameraPos().xyz - v.world;
	let view = normalize(camDelta);
	float3 nGeom = normalize(v.normal);
	if(dot(nGeom, view) < 0.0) nGeom = -nGeom;  // double sided, and the odd flipped face
	let t = normalize(v.tangent.xyz - nGeom * dot(nGeom, v.tangent.xyz));
	let b = cross(nGeom, t) * v.tangent.w;
	let n = normalize(t * normalTexel.x + b * normalTexel.y + nGeom * max(normalTexel.z, 0.0));

	let l = f.getSunDir().xyz;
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

	// The sky: diffuse from its irradiance, specular from its prefiltered levels by the split sum
	let occlusion = (m.flags & kSceneOcclusionInRed) != 0 ? mr.r : 1.0;
	let envBrdf = sceneEnvBrdf(roughness, nv);
	let specularScale = f0 * envBrdf.x + envBrdf.y;
	let prefiltered = s.environment(sceneDirToUv(reflect(-view, n)), roughness * f.getEffects().w).rgb;
	let lighting = f.getLighting();
	let ambient = ((1.0 - specularScale) * (1.0 - metallic) * base * sceneShIrradiance(f, n) / kScenePi + prefiltered * specularScale)
		* lighting.y * occlusion;
	let direct = (diffuse + specular) * f.getSunColor().rgb * nl * shadow;

	// Emission, for materials that have any
	float3 emission = 0.0;
	if(any(m.emissive > 0.0)) {
		let e = s.sample(kSceneEmissive, v.uv, uvGrad.xy, uvGrad.zw).rgb;
		emission = ((m.flags & kSceneEmissiveLinear) != 0 ? e : sceneToLinear(e)) * m.emissive;
	}

	// Fog toward the sky's color at the horizon
	let fog = 1.0 - exp(-lighting.w * length(camDelta));
	let viewDepth = dot(f.getViewRow(2), float4(v.world, 1.0));
	return sceneOutput(lerp(direct + ambient + emission, f.getAmbient().rgb, fog), ambient * (1.0 - fog), viewDepth);
}
