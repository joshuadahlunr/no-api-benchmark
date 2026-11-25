// The passes after sponza's and bistro's main pass (harness/include/nab/tests/sponza.h), each a
// fullscreen triangle (sceneFullscreenVertex) reading up to four textures through IPostInputs:
//   GTAO       t0 = the main pass's ambient-and-depth target; writes the ambient occlusion (r)
//   bloom down t0 = the level above (the radiance, the first time); writes the next level down
//   bloom up   t0 = this level of the down chain, t1 = the level below of the up chain; writes this level
//   composite  t0 = radiance, t1 = ambient-and-depth, t2 = ambient occlusion, t3 = bloom; writes the image
// Every backend binds the same: the frame constants, the four textures, a linear clamped sampler, and
// a float4 of parameters (params) per pass.

__exported import scene_common;

interface IPostInputs {
	// Sampled linearly, clamped, at level 0
	float4 sample(uint which, float2 uv);
	// x, y: one texel of t0 in uv, for bloom; z, w: the target's size in texels
	float4 params();
}

// ---------------------------------------------------------------------------
// Ground truth ambient occlusion (Jimenez et al. 2016): per pixel, a few slices through the view
// direction, each searched both ways for the highest horizon within effects.y world units; the
// visible arc between the two horizons, weighted by the cosine to the normal, is the visibility.
// Normals come from the depth. The noise turning the slices is interleaved gradient noise, the same
// on every backend, which the composite's depth-aware blur averages out.
// ---------------------------------------------------------------------------

static const int kPostAoSlices = 3;
static const int kPostAoSteps = 6;

float3 postViewPosition(SceneFrame f, float2 uv, float viewDepth) {
	let ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
	return float3(ndc * f.projection.xy * viewDepth, viewDepth);
}

float3 postViewPositionAt<P : IPostInputs>(P p, SceneFrame f, float2 uv) { return postViewPosition(f, uv, p.sample(0, uv).w); }

float postInterleavedNoise(float2 pixel) { return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715)))); }

float4 postGtao<P : IPostInputs>(P p, SceneFrame f, float2 uv) {
	let size = p.params().zw;
	let texel = 1.0 / size;
	let center = postViewPositionAt(p, f, uv);
	if(center.z >= f.projection.w * 0.999) return 1.0;  // the sky

	// The normal from the depth: of the two neighbours along each axis, the nearer one in depth
	let px = postViewPositionAt(p, f, uv + float2(texel.x, 0.0)) - center;
	let nx = center - postViewPositionAt(p, f, uv - float2(texel.x, 0.0));
	let py = postViewPositionAt(p, f, uv + float2(0.0, texel.y)) - center;
	let ny = center - postViewPositionAt(p, f, uv - float2(0.0, texel.y));
	let dx = abs(px.z) < abs(nx.z) ? px : nx;
	let dy = abs(py.z) < abs(ny.z) ? py : ny;
	var normal = normalize(cross(dy, dx));
	let view = normalize(-center);
	if(dot(normal, view) < 0.0) normal = -normal;

	// The search radius in uv: effects.y world units at this depth
	let radius = f.effects.y / (center.z * f.projection.xy) * 0.5;
	let noise = postInterleavedNoise(uv * size);
	var visibility = 0.0;
	[ForceUnroll] for(int slice = 0; slice < kPostAoSlices; ++slice) {
		// The slice: phi in view space (+y up), its screen direction with v down; XeGTAO's formulation
		let phi = (float(slice) + noise) * (kScenePi / float(kPostAoSlices));
		let direction = float3(cos(phi), sin(phi), 0.0);
		let omega = float2(direction.x, -direction.y);
		let orthoDirection = direction - dot(direction, view) * view;
		let axis = normalize(cross(orthoDirection, view));
		let projected = normal - axis * dot(normal, axis);
		let projectedLength = length(projected) + 1e-4;
		let n = sign(dot(orthoDirection, projected)) * acos(saturate(dot(projected, view) / projectedLength));
		// The highest horizon each way, starting from the surface's own tangent plane
		var horizonCos0 = cos(n + kScenePi * 0.5);
		var horizonCos1 = cos(n - kScenePi * 0.5);
		let low0 = horizonCos0;
		let low1 = horizonCos1;
		[ForceUnroll] for(int step = 1; step <= kPostAoSteps; ++step) {
			let t = (float(step) - 0.5 + noise * 0.5) / float(kPostAoSteps);
			let offset = omega * radius * t * t;
			let delta0 = postViewPositionAt(p, f, uv + offset) - center;
			let delta1 = postViewPositionAt(p, f, uv - offset) - center;
			let length0 = length(delta0);
			let length1 = length(delta1);
			// Past the radius a sample fades back to the tangent plane, so far geometry stops occluding
			horizonCos0 = max(horizonCos0, lerp(dot(delta0 / length0, view), low0, saturate(length0 / f.effects.y * 2.0 - 1.0)));
			horizonCos1 = max(horizonCos1, lerp(dot(delta1 / length1, view), low1, saturate(length1 / f.effects.y * 2.0 - 1.0)));
		}
		let h0 = n + clamp(-acos(clamp(horizonCos1, -1.0, 1.0)) - n, -kScenePi * 0.5, kScenePi * 0.5);
		let h1 = n + clamp(acos(clamp(horizonCos0, -1.0, 1.0)) - n, -kScenePi * 0.5, kScenePi * 0.5);
		let arc0 = (cos(n) + 2.0 * h0 * sin(n) - cos(2.0 * h0 - n)) * 0.25;
		let arc1 = (cos(n) + 2.0 * h1 * sin(n) - cos(2.0 * h1 - n)) * 0.25;
		visibility += projectedLength * (arc0 + arc1);
	}
	let ao = saturate(visibility / float(kPostAoSlices));
	return float4(lerp(1.0, ao, f.effects.z), 0.0, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Bloom (Jimenez 2014): a chain of half sized levels, each a 13 tap filter of the one above, then
// back up, each level the one below (a 3x3 tent) added to the down chain's level of its size
// ---------------------------------------------------------------------------

float4 postBloomDown<P : IPostInputs>(P p, float2 uv) {
	let t = p.params().xy;
	// The 13 taps: a 3x3 grid two texels apart, and a 2x2 one a texel apart around the center
	float3 outer = 0.0, edges = 0.0, inner = 0.0;
	[ForceUnroll] for(int y = -1; y <= 1; ++y)
		[ForceUnroll] for(int x = -1; x <= 1; ++x) {
			let tap = p.sample(0, uv + t * float2(x * 2, y * 2)).rgb;
			if(x != 0 && y != 0) outer += tap;
			else if(x != 0 || y != 0) edges += tap;
		}
	[ForceUnroll] for(int y = 0; y < 2; ++y)
		[ForceUnroll] for(int x = 0; x < 2; ++x) inner += p.sample(0, uv + t * float2(x * 2 - 1, y * 2 - 1)).rgb;
	let sum = p.sample(0, uv).rgb * 0.125 + outer * 0.03125 + edges * 0.0625 + inner * 0.125;
	return float4(min(sum, 64.0), 1.0);  // clamped, so a lone very bright texel doesn't flicker into a square
}

float4 postBloomUp<P : IPostInputs>(P p, float2 uv) {
	let t = p.params().xy;
	float3 sum = 0.0;
	[ForceUnroll] for(int y = -1; y <= 1; ++y)
		[ForceUnroll] for(int x = -1; x <= 1; ++x) sum += p.sample(1, uv + t * float2(x, y)).rgb * ((x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0) / 16.0);
	return float4(p.sample(0, uv).rgb + sum, 1.0);
}

// ---------------------------------------------------------------------------
// Composite: the ambient light's occluded share taken out (the AO blurred 4x4 among texels of a
// similar depth), the bloom added, then exposed, tone mapped and sRGB encoded
// ---------------------------------------------------------------------------

float4 postComposite<P : IPostInputs>(P p, SceneFrame f, float2 uv) {
	let texel = 1.0 / p.params().zw;
	let ambientDepth = p.sample(1, uv);
	float ao = 0.0, weight = 0.0;
	[ForceUnroll] for(int y = -2; y < 2; ++y)
		[ForceUnroll] for(int x = -2; x < 2; ++x) {
			let at = uv + (float2(x, y) + 0.5) * texel;
			let w = 1.0 / (1e-3 + abs(p.sample(1, at).w - ambientDepth.w) / ambientDepth.w * 50.0);
			ao += p.sample(2, at).r * w;
			weight += w;
		}
	ao /= weight;
	let radiance = p.sample(0, uv).rgb - ambientDepth.rgb * (1.0 - ao);
	let bloom = p.sample(3, uv).rgb;
	return float4(sceneEncodeSrgb(sceneTonemap((radiance + bloom * f.effects.x) * f.lighting.x)), 1.0);
}
