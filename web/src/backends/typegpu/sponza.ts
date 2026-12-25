/// Idiomatic TypeGPU 0.12.12 Sponza and Bistro forward PBR, GTAO, and Bloom pipelines.
/// Authors all shadow, PBR, GPU-driven culling, sky, GTAO, bloom, and composite shaders in 'use gpu' TypeScript.

import {
	type ColorAttachment,
	d,
	std,
	tgpu,
	type TgpuBindGroup,
	type TgpuCommandEncoder,
	type TgpuRenderPipeline,
	type TgpuRoot,
	type TgpuSampler,
} from 'typegpu';
import {
	bistroCullCpu,
	INDIRECT_CMD_BYTES,
	type LoadedRasterScene,
	sceneFrameData,
	type SceneFrameData,
	loadPreparedScene,
	mipCount,
	vkFormatToWebGPU,
} from '../../harness/data.ts';
import { type FrameResult, type GpuSample, type Params, type Test, Unsupported } from '../../harness/types.ts';
import { Frames, readTextureRgba8, type WebGPUContext } from '../../harness/wgpu.ts';

const BLOOM_LEVELS = 6;
const MAX_ANISOTROPY = 4;
const BISTRO_BUCKETS = 12;
const PI = 3.14159265358979;

// --- Schemas and vertex layouts ---

const SceneFrame = d.struct({
	viewProj: d.arrayOf(d.vec4f, 4),
	lightViewProj: d.arrayOf(d.vec4f, 4),
	cameraPos: d.vec4f,
	sunDir: d.vec4f,
	sunColor: d.vec4f,
	ambient: d.vec4f,
	invViewProj: d.arrayOf(d.vec4f, 4),
	view: d.arrayOf(d.vec4f, 4),
	sh: d.arrayOf(d.vec4f, 9),
	lighting: d.vec4f,
	projection: d.vec4f,
	effects: d.vec4f,
});

const SceneMaterial = d.struct({
	baseColor: d.vec4f,
	baseTexture: d.u32,
	normalTexture: d.u32,
	metalRoughTexture: d.u32,
	metallic: d.f32,
	roughness: d.f32,
	alphaCutoff: d.f32,
	flags: d.u32,
	emissiveTexture: d.u32,
	emissive: d.vec3f,
	padding: d.u32,
});

const SceneVertexLayout = tgpu.vertexLayout(
	d.disarrayOf(
		d.unstruct({
			position: d.float32x3,
			normal: d.float32x3,
			tangent: d.float32x4,
			uv: d.float32x2,
		}),
	),
);

const CullDraw = d.struct({
	bmin: d.vec3f,
	indexCount: d.u32,
	bmax: d.vec3f,
	firstIndex: d.u32,
	vertexOffset: d.i32,
	material: d.u32,
	mainSlot: d.u32,
	masked: d.u32,
});

const CullParams = d.struct({
	drawCount: d.u32,
	padding0: d.u32,
	padding1: d.u32,
	padding2: d.u32,
});

const DrawArgs = d.struct({
	indexCount: d.u32,
	instanceCount: d.u32,
	firstIndex: d.u32,
	vertexOffset: d.i32,
	firstInstance: d.u32,
});

// --- Bind group layouts ---

const ShadowFrameLayout = tgpu.bindGroupLayout({
	frame: { uniform: SceneFrame, visibility: ['vertex', 'fragment'] },
});

const MainFrameLayout = tgpu.bindGroupLayout({
	frame: { uniform: SceneFrame, visibility: ['vertex', 'fragment'] },
	shadowMap: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	shadowSampler: { sampler: 'filtering', visibility: ['fragment'] },
	materialSampler: { sampler: 'filtering', visibility: ['fragment'] },
	skyTexture: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
});

const MaterialLayout = tgpu.bindGroupLayout({
	material: { uniform: SceneMaterial, visibility: ['fragment'] },
	baseColorTex: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	normalTex: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	metalRoughTex: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	emissiveTex: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
});

const PostPassLayout = tgpu.bindGroupLayout({
	frame: { uniform: SceneFrame, visibility: ['fragment'] },
	input0: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	input1: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	input2: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	input3: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	linearSampler: { sampler: 'filtering', visibility: ['fragment'] },
	params: { uniform: d.vec4f, visibility: ['fragment'] },
});

const BistroCullLayout = tgpu.bindGroupLayout({
	frame: { uniform: SceneFrame, visibility: ['compute'] },
	cull: { uniform: CullParams, visibility: ['compute'] },
	draws: { storage: d.arrayOf(CullDraw), access: 'readonly', visibility: ['compute'] },
	shadowArgs: { storage: d.arrayOf(DrawArgs), access: 'mutable', visibility: ['compute'] },
	opaqueArgs: { storage: d.arrayOf(DrawArgs), access: 'mutable', visibility: ['compute'] },
	maskedArgs: { storage: d.arrayOf(DrawArgs), access: 'mutable', visibility: ['compute'] },
});

const BistroGpuLayout = tgpu.bindGroupLayout({
	frame: { uniform: SceneFrame, visibility: ['vertex', 'fragment'] },
	shadowMap: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	shadowSampler: { sampler: 'filtering', visibility: ['fragment'] },
	materialSampler: { sampler: 'filtering', visibility: ['fragment'] },
	materials: { storage: d.arrayOf(SceneMaterial), access: 'readonly', visibility: ['fragment'] },
	drawMaterials: { storage: d.arrayOf(d.u32), access: 'readonly', visibility: ['fragment'] },
	textureSlots: { storage: d.arrayOf(d.u32), access: 'readonly', visibility: ['fragment'] },
	bucket0: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket1: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket2: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket3: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket4: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket5: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket6: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket7: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket8: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket9: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket10: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	bucket11: { texture: d.texture2dArray(d.f32), visibility: ['fragment'] },
	skyTexture: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
});

// --- Shared PBR, shadow, sky, GTAO, bloom, and tonemapping shaders ---

const alphaMaskSlot = tgpu.slot<boolean>(false);
const bistroGpuSlot = tgpu.slot<boolean>(false);

const scenePackDepth = tgpu.fn([d.f32], d.vec4f)((depth) => {
	'use gpu';
	const u = d.u32(std.saturate(depth) * d.f32(16777215));
	return (
		d.vec4f(
			d.f32(u & d.u32(0xff)),
			d.f32((u >>> d.u32(8)) & d.u32(0xff)),
			d.f32(u >>> d.u32(16)),
			d.f32(255),
		) / d.f32(255)
	);
});

const sceneUnpackDepth = tgpu.fn([d.vec4f], d.f32)((c) => {
	'use gpu';
	const b = d.vec3u(std.round(c.rgb * d.f32(255)));
	return d.f32(b.x | (b.y << d.u32(8)) | (b.z << d.u32(16))) / d.f32(16777215);
});

const sceneToLinear = tgpu.fn([d.vec3f], d.vec3f)((c) => {
	'use gpu';
	return std.pow(std.max(c, d.vec3f(d.f32(0))), d.vec3f(2.2));
});

const sceneDirToUv = tgpu.fn([d.vec3f], d.vec2f)((dir) => {
	'use gpu';
	return d.vec2f(
		std.atan2(dir.x, -dir.z) / (d.f32(2) * PI) + 0.5,
		std.acos(std.clamp(dir.y, d.f32(-1), d.f32(1))) / PI,
	);
});

const sceneEnvBrdf = tgpu.fn([d.f32, d.f32], d.vec2f)((roughness, nv) => {
	'use gpu';
	const r = roughness * d.vec4f(d.f32(-1), -0.0275, -0.572, 0.022) + d.vec4f(d.f32(1), 0.0425, 1.04, -0.04);
	const a004 = std.min(r.x * r.x, std.exp2(-9.28 * nv)) * r.x + r.y;
	return d.vec2f(-1.04, 1.04) * a004 + r.zw;
});

const sceneTonemap = tgpu.fn([d.vec3f], d.vec3f)((colorIn) => {
	'use gpu';
	const start = 0.76;
	let color = d.vec3f(colorIn);
	const x = std.min(color.x, color.y, color.z);
	let sub = 0.04;
	if (x < 0.08) {
		sub = x - 6.25 * x * x;
	}
	color = color - d.vec3f(sub);
	const peak = std.max(color.x, color.y, color.z);
	if (peak < start) {
		return d.vec3f(color);
	}
	const dd = d.f32(1) - start;
	const newPeak = d.f32(1) - (dd * dd) / (peak + dd - start);
	color = color * (newPeak / peak);
	const g = d.f32(1) - d.f32(1) / (0.15 * (peak - newPeak) + d.f32(1));
	return std.mix(color, d.vec3f(newPeak), g);
});

const encodeSrgb1 = tgpu.fn([d.f32], d.f32)((v) => {
	'use gpu';
	const x = std.saturate(v);
	if (x <= 0.0031308) {
		return x * 12.92;
	}
	return 1.055 * std.pow(x, d.f32(1) / 2.4) - 0.055;
});

const sceneEncodeSrgb = tgpu.fn([d.vec3f], d.vec3f)((c) => {
	'use gpu';
	return d.vec3f(encodeSrgb1(c.x), encodeSrgb1(c.y), encodeSrgb1(c.z));
});

const sceneTextureUv = tgpu.fn([d.vec2f], d.vec2f)((ndc) => {
	'use gpu';
	return d.vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
});

const shIrradianceFromArray = tgpu.fn([d.vec3f, SceneFrame], d.vec3f)((n, f) => {
	'use gpu';
	let e = f.sh[0].xyz * 0.282095;
	e += f.sh[1].xyz * (0.488603 * n.y);
	e += f.sh[2].xyz * (0.488603 * n.z);
	e += f.sh[3].xyz * (0.488603 * n.x);
	e += f.sh[4].xyz * (1.092548 * n.x * n.y);
	e += f.sh[5].xyz * (1.092548 * n.y * n.z);
	e += f.sh[6].xyz * (0.315392 * (d.f32(3) * n.z * n.z - d.f32(1)));
	e += f.sh[7].xyz * (1.092548 * n.x * n.z);
	e += f.sh[8].xyz * (0.546274 * (n.x * n.x - n.y * n.y));
	return std.max(e, d.vec3f(d.f32(0)));
});

const ShadeOut = d.struct({
	radiance: d.vec4f,
	ambientDepth: d.vec4f,
});

const computeShadowPcf = tgpu.fn([SceneFrame, d.vec3f, d.vec3f], d.f32)((f, world, nGeom) => {
	'use gpu';
	const size = f.sunDir.w;
	const h = d.vec4f(world + nGeom * f.ambient.w, d.f32(1));
	const clip = d.vec4f(
		std.dot(f.lightViewProj[0], h),
		std.dot(f.lightViewProj[1], h),
		std.dot(f.lightViewProj[2], h),
		std.dot(f.lightViewProj[3], h),
	);
	const uv = clip.xy * d.vec2f(0.5, -0.5) + d.vec2f(0.5);
	if (uv.x < d.f32(0) || uv.y < d.f32(0) || uv.x > d.f32(1) || uv.y > d.f32(1)) {
		return d.f32(1);
	}
	const depth = clip.z - f.sunColor.w;
	const texels = uv * size - d.vec2f(0.5);
	const corner = std.floor(texels);
	const weight = texels - corner;
	const lit = d.arrayOf(d.f32, 4)();
	for (let i = d.u32(0); i < d.u32(4); i++) {
		const tapUv = (corner + d.vec2f(d.f32(i & d.u32(1)), d.f32(i >>> d.u32(1))) + d.vec2f(0.5)) / size;
		let sample = d.vec4f(d.f32(0));
		if (bistroGpuSlot.$) {
			sample = std.textureSampleLevel(BistroGpuLayout.$.shadowMap, BistroGpuLayout.$.shadowSampler, tapUv, d.f32(0));
		} else {
			sample = std.textureSampleLevel(MainFrameLayout.$.shadowMap, MainFrameLayout.$.shadowSampler, tapUv, d.f32(0));
		}
		if (depth <= sceneUnpackDepth(sample)) {
			lit[i] = d.f32(1);
		} else {
			lit[i] = d.f32(0);
		}
	}
	return std.mix(std.mix(lit[0], lit[1], weight.x), std.mix(lit[2], lit[3], weight.x), weight.y);
});

const shadeSurface = tgpu.fn(
	[
		SceneFrame,
		SceneMaterial,
		d.vec3f,
		d.vec3f,
		d.vec4f,
		d.vec4f,
		d.vec4f,
		d.vec4f,
		d.vec4f,
	],
	ShadeOut,
)((f, m, world, normalIn, tangentIn, baseTexel, normalRaw, mr, emissiveTexel) => {
	'use gpu';
	let baseLinear = d.vec3f(baseTexel.xyz);
	if ((m.flags & d.u32(4)) === d.u32(0)) {
		baseLinear = sceneToLinear(baseTexel.xyz);
	}
	const base = baseLinear * m.baseColor.xyz;

	let normalTexel = normalRaw.xyz * d.f32(2) - d.vec3f(d.f32(1));
	if ((m.flags & d.u32(16)) !== d.u32(0)) {
		normalTexel.y = -normalTexel.y;
	}
	normalTexel.z = std.sqrt(std.saturate(d.f32(1) - std.dot(normalTexel.xy, normalTexel.xy)));

	const roughness = std.clamp(mr.y * m.roughness, 0.05, d.f32(1));
	const metallic = std.saturate(mr.z * m.metallic);

	const camDelta = f.cameraPos.xyz - world;
	const view = std.normalize(camDelta);
	let nGeom = std.normalize(normalIn);
	if (std.dot(nGeom, view) < d.f32(0)) {
		nGeom = -nGeom;
	}
	const t = std.normalize(tangentIn.xyz - nGeom * std.dot(nGeom, tangentIn.xyz));
	const b = std.cross(nGeom, t) * tangentIn.w;
	const n = std.normalize(t * normalTexel.x + b * normalTexel.y + nGeom * std.max(normalTexel.z, d.f32(0)));

	const l = f.sunDir.xyz;
	const h = std.normalize(l + view);
	const nl = std.saturate(std.dot(n, l));
	const nv = std.max(std.dot(n, view), 1e-4);
	const nh = std.saturate(std.dot(n, h));
	const vh = std.saturate(std.dot(view, h));

	const a = roughness * roughness;
	const a2 = a * a;
	const dd = nh * nh * (a2 - d.f32(1)) + d.f32(1);
	const distribution = a2 / (PI * dd * dd);
	const k = ((roughness + d.f32(1)) * (roughness + d.f32(1))) / d.f32(8);
	const visibility = d.f32(1) / ((nl * (d.f32(1) - k) + k) * (nv * (d.f32(1) - k) + k) * d.f32(4));
	const f0 = std.mix(d.vec3f(0.04), base, metallic);
	const fresnel = f0 + (d.vec3f(d.f32(1)) - f0) * std.pow(d.f32(1) - vh, d.f32(5));
	const specular = fresnel * (distribution * visibility);
	const diffuse = ((d.vec3f(d.f32(1)) - fresnel) * (d.f32(1) - metallic) * base) / PI;

	let shadow = d.f32(0);
	if (nl > d.f32(0)) {
		shadow = computeShadowPcf(f, world, nGeom);
	}

	let occlusion = d.f32(1);
	if ((m.flags & d.u32(8)) !== d.u32(0)) {
		occlusion = mr.x;
	}
	const envBrdf = sceneEnvBrdf(roughness, nv);
	const specularScale = f0 * envBrdf.x + d.vec3f(envBrdf.y);
	const reflUv = sceneDirToUv(std.reflect(-view, n));
	const lod = roughness * f.effects.w;
	let prefiltered = d.vec3f(d.f32(0));
	if (bistroGpuSlot.$) {
		prefiltered = std.textureSampleLevel(
			BistroGpuLayout.$.skyTexture,
			BistroGpuLayout.$.materialSampler,
			reflUv,
			lod,
		).xyz;
	} else {
		prefiltered = std.textureSampleLevel(
			MainFrameLayout.$.skyTexture,
			MainFrameLayout.$.materialSampler,
			reflUv,
			lod,
		).xyz;
	}

	const lighting = f.lighting;
	const shIrr = shIrradianceFromArray(n, f);
	const ambient =
		(((d.vec3f(d.f32(1)) - specularScale) * (d.f32(1) - metallic) * base * shIrr) / PI + prefiltered * specularScale) *
		(lighting.y * occlusion);
	const direct = (diffuse + specular) * f.sunColor.xyz * (nl * shadow);

	let emission = d.vec3f(d.f32(0));
	if (m.emissive.x > d.f32(0) || m.emissive.y > d.f32(0) || m.emissive.z > d.f32(0)) {
		let eLin = d.vec3f(emissiveTexel.xyz);
		if ((m.flags & d.u32(32)) === d.u32(0)) {
			eLin = sceneToLinear(emissiveTexel.xyz);
		}
		emission = eLin * m.emissive;
	}

	const fog = d.f32(1) - std.exp(-lighting.w * std.length(camDelta));
	const viewDepth = std.dot(f.view[2], d.vec4f(world, d.f32(1)));
	return ShadeOut({
		radiance: d.vec4f(std.mix(direct + ambient + emission, f.ambient.xyz, fog), d.f32(1)),
		ambientDepth: d.vec4f(ambient * (d.f32(1) - fog), viewDepth),
	});
});

// --- Forward, culling, sky, and post-processing shader entry points ---

const vsShadow = tgpu.vertexFn({
	in: { position: d.vec3f },
	out: { pos: d.builtin.position },
})((inp) => {
	'use gpu';
	const f = ShadowFrameLayout.$.frame;
	const h = d.vec4f(inp.position, d.f32(1));
	return {
		pos: d.vec4f(
			std.dot(f.lightViewProj[0], h),
			std.dot(f.lightViewProj[1], h),
			std.dot(f.lightViewProj[2], h),
			std.dot(f.lightViewProj[3], h),
		),
	};
});

const fsShadow = tgpu.fragmentFn({
	in: { pos: d.builtin.position },
	out: d.vec4f,
})((inp) => {
	'use gpu';
	return scenePackDepth(inp.pos.z);
});

const vsMain = tgpu.vertexFn({
	in: { position: d.vec3f, normal: d.vec3f, tangent: d.vec4f, uv: d.vec2f },
	out: {
		pos: d.builtin.position,
		world: d.vec3f,
		normal: d.vec3f,
		tangent: d.vec4f,
		uv: d.vec2f,
	},
})((inp) => {
	'use gpu';
	const f = MainFrameLayout.$.frame;
	const h = d.vec4f(inp.position, d.f32(1));
	return {
		pos: d.vec4f(
			std.dot(f.viewProj[0], h),
			std.dot(f.viewProj[1], h),
			std.dot(f.viewProj[2], h),
			std.dot(f.viewProj[3], h),
		),
		world: d.vec3f(inp.position),
		normal: d.vec3f(inp.normal),
		tangent: d.vec4f(inp.tangent),
		uv: d.vec2f(inp.uv),
	};
});

const fsMain = tgpu.fragmentFn({
	in: { world: d.vec3f, normal: d.vec3f, tangent: d.vec4f, uv: d.vec2f },
	out: { radiance: d.vec4f, ambientDepth: d.vec4f },
})((inp) => {
	'use gpu';
	const ddx = std.dpdx(inp.uv);
	const ddy = std.dpdy(inp.uv);
	const m = SceneMaterial(MaterialLayout.$.material);
	const samp = MainFrameLayout.$.materialSampler;
	const baseTexel = std.textureSampleGrad(MaterialLayout.$.baseColorTex, samp, inp.uv, ddx, ddy);
	if (alphaMaskSlot.$) {
		if (baseTexel.w * m.baseColor.w < m.alphaCutoff) {
			std.discard();
		}
	}
	const normalRaw = std.textureSampleGrad(MaterialLayout.$.normalTex, samp, inp.uv, ddx, ddy);
	const mr = std.textureSampleGrad(MaterialLayout.$.metalRoughTex, samp, inp.uv, ddx, ddy);
	let emTex = d.vec4f(d.f32(0));
	if (m.emissive.x > d.f32(0) || m.emissive.y > d.f32(0) || m.emissive.z > d.f32(0)) {
		emTex = std.textureSampleGrad(MaterialLayout.$.emissiveTex, samp, inp.uv, ddx, ddy);
	}
	const out = shadeSurface(
		SceneFrame(MainFrameLayout.$.frame),
		m,
		inp.world,
		inp.normal,
		inp.tangent,
		baseTexel,
		normalRaw,
		mr,
		emTex,
	);
	return { radiance: d.vec4f(out.radiance), ambientDepth: d.vec4f(out.ambientDepth) };
});

// Bistro GPU-driven shaders.
const sampleBistroSlot = tgpu.fn([d.u32, d.vec2f, d.vec2f, d.vec2f], d.vec4f)((slot, uv, ddx, ddy) => {
	'use gpu';
	const layer = slot & d.u32(0xffff);
	const bucket = slot >>> d.u32(16);
	const samp = BistroGpuLayout.$.materialSampler;
	switch (bucket) {
		case 0:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket0, samp, uv, layer, ddx, ddy);
		case 1:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket1, samp, uv, layer, ddx, ddy);
		case 2:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket2, samp, uv, layer, ddx, ddy);
		case 3:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket3, samp, uv, layer, ddx, ddy);
		case 4:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket4, samp, uv, layer, ddx, ddy);
		case 5:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket5, samp, uv, layer, ddx, ddy);
		case 6:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket6, samp, uv, layer, ddx, ddy);
		case 7:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket7, samp, uv, layer, ddx, ddy);
		case 8:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket8, samp, uv, layer, ddx, ddy);
		case 9:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket9, samp, uv, layer, ddx, ddy);
		case 10:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket10, samp, uv, layer, ddx, ddy);
		default:
			return std.textureSampleGrad(BistroGpuLayout.$.bucket11, samp, uv, layer, ddx, ddy);
	}
});

const vsBistro = tgpu.vertexFn({
	in: {
		position: d.vec3f,
		normal: d.vec3f,
		tangent: d.vec4f,
		uv: d.vec2f,
		iid: d.builtin.instanceIndex,
	},
	out: {
		pos: d.builtin.position,
		world: d.vec3f,
		normal: d.vec3f,
		tangent: d.vec4f,
		uv: d.vec2f,
		draw: d.interpolate('flat', d.u32),
	},
})((inp) => {
	'use gpu';
	const f = BistroGpuLayout.$.frame;
	const h = d.vec4f(inp.position, d.f32(1));
	return {
		pos: d.vec4f(
			std.dot(f.viewProj[0], h),
			std.dot(f.viewProj[1], h),
			std.dot(f.viewProj[2], h),
			std.dot(f.viewProj[3], h),
		),
		world: d.vec3f(inp.position),
		normal: d.vec3f(inp.normal),
		tangent: d.vec4f(inp.tangent),
		uv: d.vec2f(inp.uv),
		draw: inp.iid,
	};
});

const fsBistro = tgpu.fragmentFn({
	in: {
		world: d.vec3f,
		normal: d.vec3f,
		tangent: d.vec4f,
		uv: d.vec2f,
		draw: d.interpolate('flat', d.u32),
	},
	out: { radiance: d.vec4f, ambientDepth: d.vec4f },
})((inp) => {
	'use gpu';
	const ddx = std.dpdx(inp.uv);
	const ddy = std.dpdy(inp.uv);
	const matIdx = BistroGpuLayout.$.drawMaterials[inp.draw];
	const m = SceneMaterial(BistroGpuLayout.$.materials[matIdx]);
	const baseTexel = sampleBistroSlot(BistroGpuLayout.$.textureSlots[m.baseTexture], inp.uv, ddx, ddy);
	if (alphaMaskSlot.$) {
		if (baseTexel.w * m.baseColor.w < m.alphaCutoff) {
			std.discard();
		}
	}
	const normalRaw = sampleBistroSlot(BistroGpuLayout.$.textureSlots[m.normalTexture], inp.uv, ddx, ddy);
	const mr = sampleBistroSlot(BistroGpuLayout.$.textureSlots[m.metalRoughTexture], inp.uv, ddx, ddy);
	let emTex = d.vec4f(d.f32(0));
	if (m.emissive.x > d.f32(0) || m.emissive.y > d.f32(0) || m.emissive.z > d.f32(0)) {
		emTex = sampleBistroSlot(BistroGpuLayout.$.textureSlots[m.emissiveTexture], inp.uv, ddx, ddy);
	}
	const out = shadeSurface(
		SceneFrame(BistroGpuLayout.$.frame),
		m,
		inp.world,
		inp.normal,
		inp.tangent,
		baseTexel,
		normalRaw,
		mr,
		emTex,
	);
	return { radiance: d.vec4f(out.radiance), ambientDepth: d.vec4f(out.ambientDepth) };
});

const testFrustumPlane = tgpu.fn([d.vec4f, d.vec3f, d.vec3f], d.u32)((p, bmin, bmax) => {
	'use gpu';
	const cx = std.select(bmin.x, bmax.x, p.x >= d.f32(0));
	const cy = std.select(bmin.y, bmax.y, p.y >= d.f32(0));
	const cz = std.select(bmin.z, bmax.z, p.z >= d.f32(0));
	if (std.dot(p.xyz, d.vec3f(cx, cy, cz)) + p.w < d.f32(0)) {
		return d.u32(0);
	}
	return d.u32(1);
});

const bistroInsideRows = tgpu.fn([d.vec4f, d.vec4f, d.vec4f, d.vec4f, d.vec3f, d.vec3f], d.u32)(
	(r0, r1, r2, r3, bmin, bmax) => {
		'use gpu';
		if (testFrustumPlane(r3 + r0, bmin, bmax) === d.u32(0)) {
			return d.u32(0);
		}
		if (testFrustumPlane(r3 - r0, bmin, bmax) === d.u32(0)) {
			return d.u32(0);
		}
		if (testFrustumPlane(r3 + r1, bmin, bmax) === d.u32(0)) {
			return d.u32(0);
		}
		if (testFrustumPlane(r3 - r1, bmin, bmax) === d.u32(0)) {
			return d.u32(0);
		}
		if (testFrustumPlane(r2, bmin, bmax) === d.u32(0)) {
			return d.u32(0);
		}
		if (testFrustumPlane(r3 - r2, bmin, bmax) === d.u32(0)) {
			return d.u32(0);
		}
		return d.u32(1);
	},
);

const csBistroCull = tgpu.computeFn({
	workgroupSize: [64],
	in: { gid: d.builtin.globalInvocationId },
})((inp) => {
	'use gpu';
	const index = inp.gid.x;
	if (index >= BistroCullLayout.$.cull.drawCount) {
		return;
	}
	const dr = CullDraw(BistroCullLayout.$.draws[index]);
	const f = BistroCullLayout.$.frame;
	const visShadow = bistroInsideRows(
		f.lightViewProj[0],
		f.lightViewProj[1],
		f.lightViewProj[2],
		f.lightViewProj[3],
		dr.bmin,
		dr.bmax,
	);
	const visMain = bistroInsideRows(
		f.viewProj[0],
		f.viewProj[1],
		f.viewProj[2],
		f.viewProj[3],
		dr.bmin,
		dr.bmax,
	);
	BistroCullLayout.$.shadowArgs[index] = DrawArgs({
		indexCount: dr.indexCount,
		instanceCount: visShadow,
		firstIndex: dr.firstIndex,
		vertexOffset: dr.vertexOffset,
		firstInstance: index,
	});
	const mainCmd = DrawArgs({
		indexCount: dr.indexCount,
		instanceCount: visMain,
		firstIndex: dr.firstIndex,
		vertexOffset: dr.vertexOffset,
		firstInstance: index,
	});
	if (dr.masked !== d.u32(0)) {
		BistroCullLayout.$.maskedArgs[dr.mainSlot] = DrawArgs(mainCmd);
	} else {
		BistroCullLayout.$.opaqueArgs[dr.mainSlot] = DrawArgs(mainCmd);
	}
});

// Sky and post-processing shaders.
const vsSceneFullscreen = tgpu.vertexFn({
	in: { vid: d.builtin.vertexIndex },
	out: { pos: d.builtin.position, ndc: d.vec2f },
})((inp) => {
	'use gpu';
	const corner = d.vec2f(d.f32((inp.vid << d.u32(1)) & d.u32(2)), d.f32(inp.vid & d.u32(2)));
	const ndc = corner * d.f32(2) - d.vec2f(d.f32(1));
	return { pos: d.vec4f(ndc, d.f32(1), d.f32(1)), ndc: d.vec2f(ndc) };
});

const fsSky = tgpu.fragmentFn({
	in: { ndc: d.vec2f },
	out: { radiance: d.vec4f, ambientDepth: d.vec4f },
})((inp) => {
	'use gpu';
	const f = MainFrameLayout.$.frame;
	const h = d.vec4f(inp.ndc, d.f32(1), d.f32(1));
	const far = d.vec4f(
		std.dot(f.invViewProj[0], h),
		std.dot(f.invViewProj[1], h),
		std.dot(f.invViewProj[2], h),
		std.dot(f.invViewProj[3], h),
	);
	const dir = std.normalize(far.xyz / far.w - f.cameraPos.xyz);
	const lighting = f.lighting;
	let radiance =
		std.textureSampleLevel(MainFrameLayout.$.skyTexture, MainFrameLayout.$.materialSampler, sceneDirToUv(dir), d.f32(0))
			.xyz * lighting.y;
	if (std.dot(dir, f.sunDir.xyz) > lighting.z) {
		radiance += f.sunColor.xyz * d.f32(40);
	}
	return {
		radiance: d.vec4f(radiance, d.f32(1)),
		ambientDepth: d.vec4f(d.f32(0), d.f32(0), d.f32(0), f.projection.w),
	};
});

const postViewPosAt = tgpu.fn([d.vec2f], d.vec3f)((uv) => {
	'use gpu';
	const vd = std.textureSampleLevel(PostPassLayout.$.input0, PostPassLayout.$.linearSampler, uv, d.f32(0)).w;
	const ndc = d.vec2f(uv.x * d.f32(2) - d.f32(1), d.f32(1) - uv.y * d.f32(2));
	return d.vec3f(ndc * PostPassLayout.$.frame.projection.xy * vd, vd);
});

const fsGtao = tgpu.fragmentFn({
	in: { ndc: d.vec2f },
	out: d.vec4f,
})((inp) => {
	'use gpu';
	const uv = sceneTextureUv(inp.ndc);
	const f = PostPassLayout.$.frame;
	const size = PostPassLayout.$.params.zw;
	const texel = d.vec2f(d.f32(1)) / size;
	const center = postViewPosAt(uv);
	if (center.z >= f.projection.w * 0.999) {
		return d.vec4f(d.f32(1));
	}

	const px = postViewPosAt(uv + d.vec2f(texel.x, d.f32(0))) - center;
	const nx = center - postViewPosAt(uv - d.vec2f(texel.x, d.f32(0)));
	const py = postViewPosAt(uv + d.vec2f(d.f32(0), texel.y)) - center;
	const ny = center - postViewPosAt(uv - d.vec2f(d.f32(0), texel.y));
	const dx = std.select(nx, px, std.abs(px.z) < std.abs(nx.z));
	const dy = std.select(ny, py, std.abs(py.z) < std.abs(ny.z));
	let normal = std.normalize(std.cross(dy, dx));
	const view = std.normalize(-center);
	if (std.dot(normal, view) < d.f32(0)) {
		normal = -normal;
	}

	const radius = (f.effects.y / (center.z * f.projection.xy)) * 0.5;
	const pixel = uv * size;
	const noise = std.fract(52.9829189 * std.fract(std.dot(pixel, d.vec2f(0.06711056, 0.00583715))));
	let visibility = d.f32(0);

	for (let slice = 0; slice < 3; slice++) {
		const phi = (d.f32(slice) + noise) * (PI / d.f32(3));
		const direction = d.vec3f(std.cos(phi), std.sin(phi), d.f32(0));
		const omega = d.vec2f(direction.x, -direction.y);
		const orthoDir = direction - view * std.dot(direction, view);
		const axis = std.normalize(std.cross(orthoDir, view));
		const projected = normal - axis * std.dot(normal, axis);
		const projectedLen = std.length(projected) + 1e-4;
		const nAngle =
			std.sign(std.dot(orthoDir, projected)) * std.acos(std.saturate(std.dot(projected, view) / projectedLen));
		let hCos0 = std.cos(nAngle + PI * 0.5);
		let hCos1 = std.cos(nAngle - PI * 0.5);
		const low0 = hCos0;
		const low1 = hCos1;
		for (let step = 1; step <= 6; step++) {
			const t = (d.f32(step) - 0.5 + noise * 0.5) / d.f32(6);
			const offset = omega * radius * (t * t);
			const d0 = postViewPosAt(uv + offset) - center;
			const d1 = postViewPosAt(uv - offset) - center;
			const l0 = std.length(d0);
			const l1 = std.length(d1);
			hCos0 = std.max(
				hCos0,
				std.mix(std.dot(d0 / l0, view), low0, std.saturate((l0 / f.effects.y) * d.f32(2) - d.f32(1))),
			);
			hCos1 = std.max(
				hCos1,
				std.mix(std.dot(d1 / l1, view), low1, std.saturate((l1 / f.effects.y) * d.f32(2) - d.f32(1))),
			);
		}
		const h0 = nAngle + std.clamp(-std.acos(std.clamp(hCos1, d.f32(-1), d.f32(1))) - nAngle, -PI * 0.5, PI * 0.5);
		const h1 = nAngle + std.clamp(std.acos(std.clamp(hCos0, d.f32(-1), d.f32(1))) - nAngle, -PI * 0.5, PI * 0.5);
		const arc0 = (std.cos(nAngle) + d.f32(2) * h0 * std.sin(nAngle) - std.cos(d.f32(2) * h0 - nAngle)) * 0.25;
		const arc1 = (std.cos(nAngle) + d.f32(2) * h1 * std.sin(nAngle) - std.cos(d.f32(2) * h1 - nAngle)) * 0.25;
		visibility += projectedLen * (arc0 + arc1);
	}
	const ao = std.saturate(visibility / d.f32(3));
	return d.vec4f(std.mix(d.f32(1), ao, f.effects.z), d.f32(0), d.f32(0), d.f32(1));
});

const fsBloomDown = tgpu.fragmentFn({
	in: { ndc: d.vec2f },
	out: d.vec4f,
})((inp) => {
	'use gpu';
	const uv = sceneTextureUv(inp.ndc);
	const t = PostPassLayout.$.params.xy;
	const samp = PostPassLayout.$.linearSampler;
	let outer = d.vec3f(d.f32(0));
	let edges = d.vec3f(d.f32(0));
	let inner = d.vec3f(d.f32(0));
	for (let y = -1; y <= 1; y++) {
		for (let x = -1; x <= 1; x++) {
			const tap = std.textureSampleLevel(
				PostPassLayout.$.input0,
				samp,
				uv + t * d.vec2f(d.f32(x * 2), d.f32(y * 2)),
				d.f32(0),
			).xyz;
			if (x !== 0 && y !== 0) {
				outer += tap;
			} else if (x !== 0 || y !== 0) {
				edges += tap;
			}
		}
	}
	for (let y = 0; y < 2; y++) {
		for (let x = 0; x < 2; x++) {
			inner += std.textureSampleLevel(
				PostPassLayout.$.input0,
				samp,
				uv + t * d.vec2f(d.f32(x * 2 - 1), d.f32(y * 2 - 1)),
				d.f32(0),
			).xyz;
		}
	}
	const center = std.textureSampleLevel(PostPassLayout.$.input0, samp, uv, d.f32(0)).xyz;
	const sum = center * 0.125 + outer * 0.03125 + edges * 0.0625 + inner * 0.125;
	return d.vec4f(std.min(sum, d.vec3f(d.f32(64))), d.f32(1));
});

const fsBloomUp = tgpu.fragmentFn({
	in: { ndc: d.vec2f },
	out: d.vec4f,
})((inp) => {
	'use gpu';
	const uv = sceneTextureUv(inp.ndc);
	const t = PostPassLayout.$.params.xy;
	const samp = PostPassLayout.$.linearSampler;
	let sum = d.vec3f(d.f32(0));
	for (let y = -1; y <= 1; y++) {
		for (let x = -1; x <= 1; x++) {
			const wx = std.select(d.f32(1), d.f32(2), x === 0);
			const wy = std.select(d.f32(1), d.f32(2), y === 0);
			const w = (wx * wy) / d.f32(16);
			sum +=
				std.textureSampleLevel(PostPassLayout.$.input1, samp, uv + t * d.vec2f(d.f32(x), d.f32(y)), d.f32(0)).xyz * w;
		}
	}
	const base = std.textureSampleLevel(PostPassLayout.$.input0, samp, uv, d.f32(0)).xyz;
	return d.vec4f(base + sum, d.f32(1));
});

const fsComposite = tgpu.fragmentFn({
	in: { ndc: d.vec2f },
	out: d.vec4f,
})((inp) => {
	'use gpu';
	const uv = sceneTextureUv(inp.ndc);
	const f = PostPassLayout.$.frame;
	const samp = PostPassLayout.$.linearSampler;
	const texel = d.vec2f(d.f32(1)) / PostPassLayout.$.params.zw;
	const ambientDepth = std.textureSampleLevel(PostPassLayout.$.input1, samp, uv, d.f32(0));
	let ao = d.f32(0);
	let weight = d.f32(0);
	for (let y = -2; y < 2; y++) {
		for (let x = -2; x < 2; x++) {
			const at = uv + (d.vec2f(d.f32(x), d.f32(y)) + d.vec2f(0.5)) * texel;
			const sampleDepth = std.textureSampleLevel(PostPassLayout.$.input1, samp, at, d.f32(0)).w;
			const w = d.f32(1) / (1e-3 + (std.abs(sampleDepth - ambientDepth.w) / ambientDepth.w) * d.f32(50));
			ao += std.textureSampleLevel(PostPassLayout.$.input2, samp, at, d.f32(0)).x * w;
			weight += w;
		}
	}
	ao = ao / weight;
	const radiance =
		std.textureSampleLevel(PostPassLayout.$.input0, samp, uv, d.f32(0)).xyz - ambientDepth.xyz * (d.f32(1) - ao);
	const bloom = std.textureSampleLevel(PostPassLayout.$.input3, samp, uv, d.f32(0)).xyz;
	const exposed = (radiance + bloom * f.effects.x) * f.lighting.x;
	return d.vec4f(sceneEncodeSrgb(sceneTonemap(exposed)), d.f32(1));
});

// --- Scene setup helpers ---

type SceneMode = 'sponza' | 'bistro-cpu' | 'bistro-gpu';
type Destroyable = { destroy(): void };
type ResourceTracker = <T extends Destroyable>(resource: T) => T;

function copyView(view: Uint8Array): ArrayBuffer {
	const out = new ArrayBuffer(view.byteLength);
	new Uint8Array(out).set(view);
	return out;
}

function createGeometryBuffers(root: TgpuRoot, scene: LoadedRasterScene, track: ResourceTracker) {
	const vertexCount = Math.floor(scene.verticesBytes.byteLength / 48);
	const indexCount = Math.floor(scene.indicesBytes.byteLength / 4);
	const vertexBuffer = track(root.createBuffer(SceneVertexLayout.schemaForCount(vertexCount)).$usage('vertex'));
	vertexBuffer.write(copyView(scene.verticesBytes));

	const indexBuffer = track(root.createBuffer(d.arrayOf(d.u32, indexCount)).$usage('index'));
	indexBuffer.write(copyView(scene.indicesBytes));
	return { vertexBuffer, indexBuffer };
}

function createFrameUniformBuffer(root: TgpuRoot, constantsBytes: Uint8Array, track: ResourceTracker) {
	const frameBuffer = track(root.createBuffer(SceneFrame).$usage('uniform'));
	frameBuffer.write(copyView(constantsBytes));
	return frameBuffer;
}

function uploadSceneTexture(
	root: TgpuRoot,
	context: WebGPUContext,
	track: ResourceTracker,
	textureWidth: number,
	textureHeight: number,
	vkFormat: number,
	levels: Uint8Array[],
) {
	if (vkFormat !== 0) {
		const { format, feature } = vkFormatToWebGPU(vkFormat);
		if (feature && !context.device.features.has(feature)) {
			throw new Unsupported(`device cannot sample VkFormat ${vkFormat} (${feature})`);
		}
		const compressedTexture = track(
			root.createTexture({ size: [textureWidth, textureHeight], format, mipLevelCount: levels.length }).$usage('sampled'),
		);
		for (let i = 0; i < levels.length; i++) {
			compressedTexture.write(levels[i], i);
		}
		return compressedTexture;
	}
	const mips = mipCount(textureWidth, textureHeight);
	const colorTexture = track(
		root
			.createTexture({ size: [textureWidth, textureHeight], format: 'rgba8unorm', mipLevelCount: mips })
			.$usage('sampled', 'render'),
	);
	colorTexture.write(levels[0], 0);
	if (mips > 1) {
		colorTexture.generateMipmaps();
	}
	return colorTexture;
}

function createBloomPyramid(root: TgpuRoot, width: number, height: number, track: ResourceTracker) {
	const bloomSizes: [number, number][] = [];
	const bloomDown = [];
	const bloomUp = [];
	for (let i = 0; i < BLOOM_LEVELS; i++) {
		const levelWidth = Math.max(width >>> (i + 1), 1);
		const levelHeight = Math.max(height >>> (i + 1), 1);
		bloomSizes.push([levelWidth, levelHeight]);
		bloomDown.push(
			track(root.createTexture({ size: [levelWidth, levelHeight], format: 'rgba16float' }).$usage('render', 'sampled')),
		);
		if (i + 1 < BLOOM_LEVELS) {
			bloomUp.push(
				track(root.createTexture({ size: [levelWidth, levelHeight], format: 'rgba16float' }).$usage('render', 'sampled')),
			);
		}
	}
	return { bloomSizes, bloomDown, bloomUp };
}

function createSceneTargets(root: TgpuRoot, scene: LoadedRasterScene, track: ResourceTracker) {
	const shadowColor = track(
		root.createTexture({ size: [scene.shadowSize, scene.shadowSize], format: 'rgba8unorm' }).$usage('render', 'sampled'),
	);
	const shadowDepth = track(
		root.createTexture({ size: [scene.shadowSize, scene.shadowSize], format: 'depth32float' }).$usage('render'),
	);
	const colorTexture = track(
		root.createTexture({ size: [scene.width, scene.height], format: 'rgba8unorm' }).$usage('render'),
	);
	const rawColorTexture = root.unwrap(colorTexture);
	const depthTexture = track(
		root
			.createTexture({ size: [scene.width, scene.height], format: 'depth32float', sampleCount: scene.samples })
			.$usage('render'),
	);
	const hdrMsaa =
		scene.samples > 1
			? track(
					root
						.createTexture({ size: [scene.width, scene.height], format: 'rgba16float', sampleCount: scene.samples })
						.$usage('render'),
				)
			: null;
	const ambientMsaa =
		scene.samples > 1
			? track(
					root
						.createTexture({ size: [scene.width, scene.height], format: 'rgba16float', sampleCount: scene.samples })
						.$usage('render'),
				)
			: null;
	const hdrTexture = track(
		root.createTexture({ size: [scene.width, scene.height], format: 'rgba16float' }).$usage('render', 'sampled'),
	);
	const ambientTexture = track(
		root.createTexture({ size: [scene.width, scene.height], format: 'rgba16float' }).$usage('render', 'sampled'),
	);
	const aoTexture = track(
		root.createTexture({ size: [scene.width, scene.height], format: 'rgba8unorm' }).$usage('render', 'sampled'),
	);
	const bloom = createBloomPyramid(root, scene.width, scene.height, track);
	return {
		shadowColor,
		shadowDepth,
		colorTexture,
		rawColorTexture,
		depthTexture,
		hdrMsaa,
		ambientMsaa,
		hdrTexture,
		ambientTexture,
		aoTexture,
		...bloom,
	};
}

type GeometryBuffers = ReturnType<typeof createGeometryBuffers>;
type FrameUniformBuffer = ReturnType<typeof createFrameUniformBuffer>;
type UploadedTexture = ReturnType<typeof uploadSceneTexture>;
type SceneTargets = ReturnType<typeof createSceneTargets>;

function createMaterialBindGroups(
	root: TgpuRoot,
	scene: LoadedRasterScene,
	textures: UploadedTexture[],
	track: ResourceTracker,
): TgpuBindGroup[] {
	const materialView = new DataView(
		scene.materialsBytes.buffer,
		scene.materialsBytes.byteOffset,
		scene.materialsBytes.byteLength,
	);
	const materialGroups: TgpuBindGroup[] = [];
	for (let i = 0; i < scene.materialsCount; i++) {
		const offset = i * 64;
		const baseTextureIndex = materialView.getUint32(offset + 16, true);
		const normalTextureIndex = materialView.getUint32(offset + 20, true);
		const metalRoughTextureIndex = materialView.getUint32(offset + 24, true);
		const emissiveTextureIndex = materialView.getUint32(offset + 44, true);
		const materialBuffer = track(root.createBuffer(SceneMaterial).$usage('uniform'));
		materialBuffer.write(copyView(scene.materialsBytes.subarray(offset, offset + 64)));
		materialGroups.push(
			root.createBindGroup(MaterialLayout, {
				material: materialBuffer,
				baseColorTex: textures[baseTextureIndex],
				normalTex: textures[normalTextureIndex],
				metalRoughTex: textures[metalRoughTextureIndex],
				emissiveTex: textures[emissiveTextureIndex],
			}),
		);
	}
	return materialGroups;
}

function createForwardPipelines(root: TgpuRoot, samples: number) {
	const shadow = root.createRenderPipeline({
		attribs: { position: SceneVertexLayout.attrib.position },
		vertex: vsShadow,
		fragment: fsShadow,
		targets: { format: 'rgba8unorm' },
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
	});
	const opaque = root.with(bistroGpuSlot, false).with(alphaMaskSlot, false).createRenderPipeline({
		attribs: { ...SceneVertexLayout.attrib },
		vertex: vsMain,
		fragment: fsMain,
		targets: { radiance: { format: 'rgba16float' }, ambientDepth: { format: 'rgba16float' } },
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
		multisample: { count: samples },
	});
	const masked = root.with(bistroGpuSlot, false).with(alphaMaskSlot, true).createRenderPipeline({
		attribs: { ...SceneVertexLayout.attrib },
		vertex: vsMain,
		fragment: fsMain,
		targets: { radiance: { format: 'rgba16float' }, ambientDepth: { format: 'rgba16float' } },
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
		multisample: { count: samples },
	});
	const sky = root.createRenderPipeline({
		vertex: vsSceneFullscreen,
		fragment: fsSky,
		targets: { radiance: { format: 'rgba16float' }, ambientDepth: { format: 'rgba16float' } },
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
		multisample: { count: samples },
	});
	for (const pipeline of [shadow, opaque, masked, sky]) {
		pipeline.initSync();
	}
	return { shadow, opaque, masked, sky };
}

function createPostPipelines(root: TgpuRoot) {
	const gtao = root.createRenderPipeline({
		vertex: vsSceneFullscreen,
		fragment: fsGtao,
		targets: { format: 'rgba8unorm' },
	});
	const bloomDown = root.createRenderPipeline({
		vertex: vsSceneFullscreen,
		fragment: fsBloomDown,
		targets: { format: 'rgba16float' },
	});
	const bloomUp = root.createRenderPipeline({
		vertex: vsSceneFullscreen,
		fragment: fsBloomUp,
		targets: { format: 'rgba16float' },
	});
	const composite = root.createRenderPipeline({
		vertex: vsSceneFullscreen,
		fragment: fsComposite,
		targets: { format: 'rgba8unorm' },
	});
	for (const pipeline of [gtao, bloomDown, bloomUp, composite]) {
		pipeline.initSync();
	}
	return { gtao, bloomDown, bloomUp, composite };
}

type ForwardPipelines = ReturnType<typeof createForwardPipelines>;
type PostPipelines = ReturnType<typeof createPostPipelines>;

interface PlannedPost {
	pipeline: TgpuRenderPipeline;
	inputs: UploadedTexture[];
	target: ColorAttachment['view'];
	params: [number, number, number, number];
}

function planPostPasses(
	scene: LoadedRasterScene,
	targets: SceneTargets,
	postPipelines: PostPipelines,
): PlannedPost[] {
	const planned: PlannedPost[] = [];
	planned.push({
		pipeline: postPipelines.gtao,
		inputs: [targets.ambientTexture],
		target: targets.aoTexture,
		params: [0, 0, scene.width, scene.height],
	});
	for (let i = 0; i < BLOOM_LEVELS; i++) {
		const sourceWidth = i > 0 ? targets.bloomSizes[i - 1][0] : scene.width;
		const sourceHeight = i > 0 ? targets.bloomSizes[i - 1][1] : scene.height;
		planned.push({
			pipeline: postPipelines.bloomDown,
			inputs: [i > 0 ? targets.bloomDown[i - 1] : targets.hdrTexture],
			target: targets.bloomDown[i],
			params: [1.0 / sourceWidth, 1.0 / sourceHeight, targets.bloomSizes[i][0], targets.bloomSizes[i][1]],
		});
	}
	for (let i = BLOOM_LEVELS - 2; i >= 0; i--) {
		const below = i + 2 < BLOOM_LEVELS ? targets.bloomUp[i + 1] : targets.bloomDown[i + 1];
		planned.push({
			pipeline: postPipelines.bloomUp,
			inputs: [targets.bloomDown[i], below],
			target: targets.bloomUp[i],
			params: [
				1.0 / targets.bloomSizes[i + 1][0],
				1.0 / targets.bloomSizes[i + 1][1],
				targets.bloomSizes[i][0],
				targets.bloomSizes[i][1],
			],
		});
	}
	planned.push({
		pipeline: postPipelines.composite,
		inputs: [targets.hdrTexture, targets.ambientTexture, targets.aoTexture, targets.bloomUp[0]],
		target: targets.colorTexture,
		params: [0, 0, scene.width, scene.height],
	});
	return planned;
}

function createPostPasses(
	root: TgpuRoot,
	scene: LoadedRasterScene,
	frameBuffer: FrameUniformBuffer,
	skyTexture: UploadedTexture,
	targets: SceneTargets,
	postPipelines: PostPipelines,
	track: ResourceTracker,
) {
	const postSampler = root.createSampler({
		magFilter: 'linear',
		minFilter: 'linear',
		addressModeU: 'clamp-to-edge',
		addressModeV: 'clamp-to-edge',
		addressModeW: 'clamp-to-edge',
	});
	const planned = planPostPasses(scene, targets, postPipelines);
	return planned.map((entry) => {
		const paramsBuffer = track(root.createBuffer(d.vec4f).$usage('uniform'));
		paramsBuffer.write(new Float32Array(entry.params));
		return {
			pipeline: entry.pipeline,
			target: entry.target,
			group: root.createBindGroup(PostPassLayout, {
				frame: frameBuffer,
				input0: entry.inputs[0] || skyTexture,
				input1: entry.inputs[1] || skyTexture,
				input2: entry.inputs[2] || skyTexture,
				input3: entry.inputs[3] || skyTexture,
				linearSampler: postSampler,
				params: paramsBuffer,
			}),
		};
	});
}

type PostPassEntry = ReturnType<typeof createPostPasses>[number];

// --- GPU-driven Bistro setup ---

function buildBistroTextureBuckets(
	root: TgpuRoot,
	context: WebGPUContext,
	textures: UploadedTexture[],
	track: ResourceTracker,
) {
	const rawGpuTextures = textures.map((entry) => root.unwrap(entry));
	const shapeMap = new Map<
		string,
		{ width: number; height: number; mips: number; format: GPUTextureFormat; members: number[] }
	>();
	for (let i = 0; i < rawGpuTextures.length; i++) {
		const rawTexture = rawGpuTextures[i];
		const key = `${rawTexture.width}:${rawTexture.height}:${rawTexture.mipLevelCount}:${rawTexture.format}`;
		let entry = shapeMap.get(key);
		if (!entry) {
			entry = {
				width: rawTexture.width,
				height: rawTexture.height,
				mips: rawTexture.mipLevelCount,
				format: rawTexture.format,
				members: [],
			};
			shapeMap.set(key, entry);
		}
		entry.members.push(i);
	}
	if (shapeMap.size > BISTRO_BUCKETS) {
		throw new Unsupported(`scene needs ${shapeMap.size} texture arrays; shader supports ${BISTRO_BUCKETS}`);
	}

	const slots = new Uint32Array(rawGpuTextures.length);
	const bucketViews: GPUTextureView[] = [];
	const copyEncoder = context.device.createCommandEncoder();
	let bucketIndex = 0;
	for (const shape of shapeMap.values()) {
		const arrayTexture = track(
			context.device.createTexture({
				size: { width: shape.width, height: shape.height, depthOrArrayLayers: shape.members.length },
				format: shape.format,
				mipLevelCount: shape.mips,
				usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
			}),
		);
		bucketViews.push(arrayTexture.createView({ dimension: '2d-array' }));
		const block = shape.format.startsWith('bc') ? 4 : 1;
		for (let layer = 0; layer < shape.members.length; layer++) {
			const sourceIndex = shape.members[layer];
			slots[sourceIndex] = ((bucketIndex << 16) | layer) >>> 0;
			for (let mip = 0; mip < shape.mips; mip++) {
				const copyWidth = Math.floor((Math.max(shape.width >>> mip, 1) + block - 1) / block) * block;
				const copyHeight = Math.floor((Math.max(shape.height >>> mip, 1) + block - 1) / block) * block;
				copyEncoder.copyTextureToTexture(
					{ texture: rawGpuTextures[sourceIndex], mipLevel: mip },
					{ texture: arrayTexture, mipLevel: mip, origin: { x: 0, y: 0, z: layer } },
					{ width: copyWidth, height: copyHeight, depthOrArrayLayers: 1 },
				);
			}
		}
		bucketIndex++;
	}
	context.queue.submit([copyEncoder.finish()]);
	while (bucketViews.length < BISTRO_BUCKETS) {
		const filler = track(
			context.device.createTexture({
				size: { width: 1, height: 1, depthOrArrayLayers: 1 },
				format: 'rgba8unorm',
				usage: GPUTextureUsage.TEXTURE_BINDING,
			}),
		);
		bucketViews.push(filler.createView({ dimension: '2d-array' }));
	}
	return { slots, bucketViews };
}

function createBistroGpuPipelines(root: TgpuRoot, samples: number) {
	const cull = root.createComputePipeline({ compute: csBistroCull });
	const opaque = root.with(bistroGpuSlot, true).with(alphaMaskSlot, false).createRenderPipeline({
		attribs: { ...SceneVertexLayout.attrib },
		vertex: vsBistro,
		fragment: fsBistro,
		targets: { radiance: { format: 'rgba16float' }, ambientDepth: { format: 'rgba16float' } },
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
		multisample: { count: samples },
	});
	const masked = root.with(bistroGpuSlot, true).with(alphaMaskSlot, true).createRenderPipeline({
		attribs: { ...SceneVertexLayout.attrib },
		vertex: vsBistro,
		fragment: fsBistro,
		targets: { radiance: { format: 'rgba16float' }, ambientDepth: { format: 'rgba16float' } },
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
		multisample: { count: samples },
	});
	cull.initSync();
	opaque.initSync();
	masked.initSync();
	return { cull, opaque, masked };
}

function createBistroGpuBuffers(
	root: TgpuRoot,
	scene: LoadedRasterScene,
	slots: Uint32Array<ArrayBuffer>,
	track: ResourceTracker,
) {
	const drawCount = scene.draws.length;
	const drawMaterials = new Uint32Array(drawCount);
	for (let i = 0; i < drawCount; i++) {
		drawMaterials[i] = scene.draws[i].material;
	}
	const materialsBuffer = track(root.createBuffer(d.arrayOf(SceneMaterial, scene.materialsCount)).$usage('storage'));
	materialsBuffer.write(copyView(scene.materialsBytes));
	const drawMaterialsBuffer = track(root.createBuffer(d.arrayOf(d.u32, drawCount)).$usage('storage'));
	drawMaterialsBuffer.write(drawMaterials.buffer);
	const textureSlotsBuffer = track(root.createBuffer(d.arrayOf(d.u32, slots.length)).$usage('storage'));
	textureSlotsBuffer.write(slots.buffer);
	const cullParamsBuffer = track(root.createBuffer(CullParams).$usage('uniform'));
	cullParamsBuffer.write(new Uint32Array([drawCount, 0, 0, 0]).buffer);
	const cullDrawsBuffer = track(root.createBuffer(d.arrayOf(CullDraw, drawCount)).$usage('storage'));
	cullDrawsBuffer.write(copyView(scene.cullDrawsBytes));
	const shadowArgsTgpu = track(root.createBuffer(d.arrayOf(DrawArgs, Math.max(1, drawCount))).$usage('storage', 'indirect'));
	const opaqueArgsTgpu = track(
		root.createBuffer(d.arrayOf(DrawArgs, Math.max(1, scene.opaqueDraws))).$usage('storage', 'indirect'),
	);
	const maskedArgsTgpu = track(
		root.createBuffer(d.arrayOf(DrawArgs, Math.max(1, drawCount - scene.opaqueDraws))).$usage('storage', 'indirect'),
	);
	return {
		drawCount,
		materialsBuffer,
		drawMaterialsBuffer,
		textureSlotsBuffer,
		cullParamsBuffer,
		cullDrawsBuffer,
		shadowArgsTgpu,
		opaqueArgsTgpu,
		maskedArgsTgpu,
	};
}

function buildBistroGpuResources(
	root: TgpuRoot,
	context: WebGPUContext,
	scene: LoadedRasterScene,
	frameBuffer: FrameUniformBuffer,
	shadowColor: SceneTargets['shadowColor'],
	shadowSampler: TgpuSampler,
	materialSampler: TgpuSampler,
	skyTexture: UploadedTexture,
	textures: UploadedTexture[],
	track: ResourceTracker,
) {
	const { slots, bucketViews } = buildBistroTextureBuckets(root, context, textures, track);
	const gpuBuffers = createBistroGpuBuffers(root, scene, slots, track);
	const pipelines = createBistroGpuPipelines(root, scene.samples);
	const cullGroup = root.createBindGroup(BistroCullLayout, {
		frame: frameBuffer,
		cull: gpuBuffers.cullParamsBuffer,
		draws: gpuBuffers.cullDrawsBuffer,
		shadowArgs: gpuBuffers.shadowArgsTgpu,
		opaqueArgs: gpuBuffers.opaqueArgsTgpu,
		maskedArgs: gpuBuffers.maskedArgsTgpu,
	});
	const bindGroup = root.createBindGroup(BistroGpuLayout, {
		frame: frameBuffer,
		shadowMap: shadowColor,
		shadowSampler,
		materialSampler,
		materials: gpuBuffers.materialsBuffer,
		drawMaterials: gpuBuffers.drawMaterialsBuffer,
		textureSlots: gpuBuffers.textureSlotsBuffer,
		bucket0: bucketViews[0],
		bucket1: bucketViews[1],
		bucket2: bucketViews[2],
		bucket3: bucketViews[3],
		bucket4: bucketViews[4],
		bucket5: bucketViews[5],
		bucket6: bucketViews[6],
		bucket7: bucketViews[7],
		bucket8: bucketViews[8],
		bucket9: bucketViews[9],
		bucket10: bucketViews[10],
		bucket11: bucketViews[11],
		skyTexture,
	});

	return {
		cullPipeline: pipelines.cull,
		cullGroup,
		cullGroupsCount: Math.ceil(gpuBuffers.drawCount / 64),
		opaquePipeline: pipelines.opaque,
		maskedPipeline: pipelines.masked,
		bindGroup,
		shadowArgsBuffer: root.unwrap(gpuBuffers.shadowArgsTgpu),
		opaqueArgsBuffer: root.unwrap(gpuBuffers.opaqueArgsTgpu),
		maskedArgsBuffer: root.unwrap(gpuBuffers.maskedArgsTgpu),
	};
}

type BistroGpuResources = ReturnType<typeof buildBistroGpuResources>;

// --- Frame recording and test factory ---

interface SceneRuntime {
	scene: SceneFrameData;
	mode: SceneMode;
	geometry: GeometryBuffers;
	targets: SceneTargets;
	forwardPipelines: ForwardPipelines;
	shadowGroup: TgpuBindGroup;
	mainFrameGroup: TgpuBindGroup;
	materialGroups: TgpuBindGroup[];
	postPasses: PostPassEntry[];
	bistroGpu: BistroGpuResources | null;
}

function recordShadowPass(
	encoder: TgpuCommandEncoder,
	frames: Frames,
	runtime: SceneRuntime,
	shadowList: number[],
): void {
	const shadowPass = encoder.beginRenderPass({
		colorAttachments: { view: runtime.targets.shadowColor, loadOp: 'clear', storeOp: 'store', clearValue: [1, 1, 1, 1] },
		depthStencilAttachment: {
			view: runtime.targets.shadowDepth,
			depthLoadOp: 'clear',
			depthStoreOp: 'discard',
			depthClearValue: 1.0,
		},
		timestampWrites: frames.passTimestamps(),
	});
	shadowPass.setPipeline(runtime.forwardPipelines.shadow);
	shadowPass.setBindGroup(runtime.shadowGroup);
	shadowPass.setVertexBuffer(SceneVertexLayout, runtime.geometry.vertexBuffer);
	shadowPass.setIndexBuffer(runtime.geometry.indexBuffer, 'uint32');
	if (runtime.bistroGpu) {
		const total = runtime.scene.draws.length;
		for (let i = 0; i < total; i++) {
			shadowPass.drawIndexedIndirect(runtime.bistroGpu.shadowArgsBuffer, i * INDIRECT_CMD_BYTES);
		}
	} else {
		for (let i = 0; i < shadowList.length; i++) {
			const draw = runtime.scene.draws[shadowList[i]];
			shadowPass.drawIndexed(draw.indexCount, 1, draw.firstIndex, draw.vertexOffset, 0);
		}
	}
	shadowPass.end();
}

function recordMainPass(
	encoder: TgpuCommandEncoder,
	frames: Frames,
	runtime: SceneRuntime,
	mainList: number[],
): void {
	const { scene, targets, forwardPipelines, bistroGpu } = runtime;
	let colorAttachments: ColorAttachment[];
	if (scene.samples > 1 && targets.hdrMsaa && targets.ambientMsaa) {
		colorAttachments = [
			{ view: targets.hdrMsaa, resolveTarget: targets.hdrTexture, loadOp: 'clear', storeOp: 'discard', clearValue: [0, 0, 0, 1] },
			{ view: targets.ambientMsaa, resolveTarget: targets.ambientTexture, loadOp: 'clear', storeOp: 'discard', clearValue: [0, 0, 0, 1] },
		];
	} else {
		colorAttachments = [
			{ view: targets.hdrTexture, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] },
			{ view: targets.ambientTexture, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] },
		];
	}

	const mainPass = encoder.beginRenderPass({
		colorAttachments,
		depthStencilAttachment: {
			view: targets.depthTexture,
			depthLoadOp: 'clear',
			depthStoreOp: 'discard',
			depthClearValue: 1.0,
		},
		timestampWrites: frames.passTimestamps(),
	});
	const mainPipeline = bistroGpu ? bistroGpu.opaquePipeline : forwardPipelines.opaque;
	const mainBindGroup = bistroGpu ? bistroGpu.bindGroup : runtime.mainFrameGroup;
	mainPass.setPipeline(mainPipeline);
	mainPass.setBindGroup(mainBindGroup);
	mainPass.setVertexBuffer(SceneVertexLayout, runtime.geometry.vertexBuffer);
	mainPass.setIndexBuffer(runtime.geometry.indexBuffer, 'uint32');

	if (bistroGpu) {
		for (let i = 0; i < scene.opaqueDraws; i++) {
			mainPass.drawIndexedIndirect(bistroGpu.opaqueArgsBuffer, i * INDIRECT_CMD_BYTES);
		}
		mainPass.setPipeline(bistroGpu.maskedPipeline);
		const maskedCount = scene.draws.length - scene.opaqueDraws;
		for (let i = 0; i < maskedCount; i++) {
			mainPass.drawIndexedIndirect(bistroGpu.maskedArgsBuffer, i * INDIRECT_CMD_BYTES);
		}
	} else {
		let boundMaterial = -1;
		let isMasked = false;
		for (let i = 0; i < mainList.length; i++) {
			const drawIndex = mainList[i];
			const draw = scene.draws[drawIndex];
			if (!isMasked && drawIndex >= scene.opaqueDraws) {
				mainPass.setPipeline(forwardPipelines.masked);
				isMasked = true;
			}
			if (draw.material !== boundMaterial) {
				mainPass.setBindGroup(runtime.materialGroups[draw.material]);
				boundMaterial = draw.material;
			}
			mainPass.drawIndexed(draw.indexCount, 1, draw.firstIndex, draw.vertexOffset, 0);
		}
	}

	mainPass.setPipeline(forwardPipelines.sky);
	mainPass.setBindGroup(runtime.mainFrameGroup);
	mainPass.draw(3, 1, 0, 0);
	mainPass.end();
}

function recordPostPasses(encoder: TgpuCommandEncoder, frames: Frames, postPasses: PostPassEntry[]): void {
	for (let i = 0; i < postPasses.length; i++) {
		const postPass = postPasses[i];
		const renderPass = encoder.beginRenderPass({
			colorAttachments: { view: postPass.target, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] },
			timestampWrites: frames.passTimestamps(),
		});
		renderPass.setPipeline(postPass.pipeline);
		renderPass.setBindGroup(postPass.group);
		renderPass.draw(3, 1, 0, 0);
		renderPass.end();
	}
}

function createSceneSamplers(root: TgpuRoot): { shadowSampler: TgpuSampler; materialSampler: TgpuSampler } {
	const shadowSampler = root.createSampler({
		magFilter: 'nearest',
		minFilter: 'nearest',
		mipmapFilter: 'nearest',
		addressModeU: 'clamp-to-edge',
		addressModeV: 'clamp-to-edge',
		addressModeW: 'clamp-to-edge',
	});
	const materialSampler = root.createSampler({
		magFilter: 'linear',
		minFilter: 'linear',
		mipmapFilter: 'linear',
		addressModeU: 'repeat',
		addressModeV: 'repeat',
		addressModeW: 'repeat',
		lodMaxClamp: 32.0,
		maxAnisotropy: MAX_ANISOTROPY,
	});
	return { shadowSampler, materialSampler };
}

function createSceneRuntime(
	root: TgpuRoot,
	context: WebGPUContext,
	scene: LoadedRasterScene,
	mode: SceneMode,
	track: ResourceTracker,
): SceneRuntime {
	const geometry = createGeometryBuffers(root, scene, track);
	const frameBuffer = createFrameUniformBuffer(root, scene.constantsBytes, track);
	const { shadowSampler, materialSampler } = createSceneSamplers(root);

	const textures = scene.textures.map((entry) =>
		uploadSceneTexture(root, context, track, entry.width, entry.height, entry.vkFormat, entry.levels),
	);
	const skyTexture = uploadSceneTexture(
		root,
		context,
		track,
		scene.skyWidth,
		scene.skyHeight,
		scene.skyVkFormat,
		scene.skyLevels,
	);
	const targets = createSceneTargets(root, scene, track);
	const shadowGroup = root.createBindGroup(ShadowFrameLayout, { frame: frameBuffer });
	const mainFrameGroup = root.createBindGroup(MainFrameLayout, {
		frame: frameBuffer,
		shadowMap: targets.shadowColor,
		shadowSampler,
		materialSampler,
		skyTexture,
	});
	const materialGroups = createMaterialBindGroups(root, scene, textures, track);
	const forwardPipelines = createForwardPipelines(root, scene.samples);
	const postPipelines = createPostPipelines(root);
	const postPasses = createPostPasses(root, scene, frameBuffer, skyTexture, targets, postPipelines, track);

	const bistroGpu =
		mode === 'bistro-gpu'
			? buildBistroGpuResources(
					root,
					context,
					scene,
					frameBuffer,
					targets.shadowColor,
					shadowSampler,
					materialSampler,
					skyTexture,
					textures,
					track,
				)
			: null;

	return {
		scene: sceneFrameData(scene),
		mode,
		geometry,
		targets,
		forwardPipelines,
		shadowGroup,
		mainFrameGroup,
		materialGroups,
		postPasses,
		bistroGpu,
	};
}

function buildTypeGpuScene(root: TgpuRoot, context: WebGPUContext, scene: LoadedRasterScene, mode: SceneMode): Test {
	const destroyables: Destroyable[] = [];
	const track: ResourceTracker = (resource) => {
		destroyables.push(resource);
		return resource;
	};
	const runtime = createSceneRuntime(root, context, scene, mode, track);

	const shadowList: number[] = [];
	const mainList: number[] = [];
	for (let i = 0; i < scene.draws.length; i++) {
		shadowList.push(i);
		mainList.push(i);
	}

	const frames = new Frames(context);
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			await frames.acquire(index, gpu);

			const startMs = performance.now();
			if (mode === 'bistro-cpu') {
				bistroCullCpu(runtime.scene.constantsF32, runtime.scene.draws, shadowList, mainList);
			}

			const rawEncoder = frames.begin();
			const encoder = root.createCommandEncoder(rawEncoder);

			if (runtime.bistroGpu) {
				const cullPass = encoder.beginComputePass({ timestampWrites: frames.passTimestamps() });
				cullPass.setPipeline(runtime.bistroGpu.cullPipeline);
				cullPass.setBindGroup(runtime.bistroGpu.cullGroup);
				cullPass.dispatchWorkgroups(runtime.bistroGpu.cullGroupsCount, 1, 1);
				cullPass.end();
			}

			recordShadowPass(encoder, frames, runtime, shadowList);
			recordMainPass(encoder, frames, runtime, mainList);
			recordPostPasses(encoder, frames, runtime.postPasses);

			frames.submit();
			const cpu_ns = (performance.now() - startMs) * 1e6;
			frames.submitted();
			return { cpu_ns, gpu };
		},
		drain: () => frames.drain(),
		readback: () => readTextureRgba8(context, runtime.targets.rawColorTexture, runtime.scene.width, runtime.scene.height),
		destroy() {
			frames.destroy();
			for (const item of destroyables) {
				item.destroy();
			}
		},
	};
}

export async function createTypeGpuRasterScene(
	root: TgpuRoot,
	context: WebGPUContext,
	which: 'sponza' | 'bistro',
	params: Params,
): Promise<Test> {
	const { scene, bistroVariant } = await loadPreparedScene(which, params);
	let mode: SceneMode = 'sponza';
	if (which === 'bistro') {
		mode = bistroVariant === 'gpu' ? 'bistro-gpu' : 'bistro-cpu';
	}
	if (mode === 'bistro-gpu' && !context.device.features.has('indirect-first-instance')) {
		throw new Unsupported('device lacks indirect-first-instance');
	}
	return buildTypeGpuScene(root, context, scene, mode);
}
