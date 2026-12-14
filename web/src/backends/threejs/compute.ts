/// Three.js r187 WebGPURenderer and TSL compute workloads for dispatch_chain, reduce, scan, sort, sgemm, cornell, and gpt2.
/// Authors all 18 kernels in TSL and dispatches each plan in one batched compute pass via renderer.compute(stepNodes).

import * as THREE from 'three/webgpu';
import {
	abs,
	array,
	bitcast,
	bool,
	Break,
	clamp,
	compute,
	Continue,
	cos,
	cross,
	dot,
	exp,
	float,
	Fn,
	If,
	inverseSqrt,
	localId,
	Loop,
	max,
	min,
	normalize,
	Return,
	round,
	saturate,
	sin,
	sqrt,
	storage,
	uint,
	uniform,
	vec3,
	vec4,
	workgroupArray,
	workgroupBarrier,
	workgroupId,
} from 'three/tsl';
import { buildComputePlan, type ComputePlan, KernelId } from '../../harness/data.ts';
import type { FrameResult, GpuSample, Image, Params, Test } from '../../harness/types.ts';
import { alignUp, FrameSlot, type WebGPUContext, wordsImage } from '../../harness/wgpu.ts';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type TslNode = any;

const GROUP = 256;
const GPT_C = 768;
const GPT_C4 = 192;
const GPT_QKV4 = 576;
const GPT_VOCAB = 50257;
const PT_STACK = 32;
const PT_NONE = 0xffffffff;
const PT_LIGHT = 3;
const PT_MISS = 1e30;
const PT_PI = 3.14159265358979;
const PT_LIGHT_AREA = (0.6 - 0.4) * (0.6 - 0.4);

interface BufferViews {
	attribute: THREE.StorageBufferAttribute;
	words: number;
	u32RO: TslNode;
	u32RW: TslNode;
	f32RO: TslNode;
	f32RW: TslNode;
	v4RO: TslNode;
	v4RW: TslNode;
}

interface KernelBuildInput {
	slots: readonly [number, number, number, number];
	buffers: BufferViews[];
	p0: TslNode;
	p1: TslNode;
	p2: TslNode;
	p3: TslNode;
	groupsX: number;
	groupsY: number;
}

// Hash matching shaders/common/nab_common.slang.
const nabHashTsl = Fn(([inputWord]: [TslNode]) => {
	const hash = uint(inputWord).add(uint(0x9e3779b9)).toVar();
	hash.assign(hash.bitXor(hash.shiftRight(uint(16))).mul(uint(0x7feb352d)));
	hash.assign(hash.bitXor(hash.shiftRight(uint(15))).mul(uint(0x846ca68b)));
	return hash.bitXor(hash.shiftRight(uint(16)));
});

const nabPackColorTsl = Fn(([color]: [TslNode]) => {
	const quantized = round(saturate(color).mul(255.0));
	const r = uint(quantized.x);
	const g = uint(quantized.y);
	const b = uint(quantized.z);
	const a = uint(quantized.w);
	return r
		.bitOr(g.shiftLeft(uint(8)))
		.bitOr(b.shiftLeft(uint(16)))
		.bitOr(a.shiftLeft(uint(24)));
});

const gptGeluTsl = Fn(([x]: [TslNode]) => {
	const scaled = clamp(x.add(x.mul(x).mul(x).mul(0.044715)).mul(0.7978845608028654), -15.0, 15.0);
	const tanhApprox = float(1.0).sub(float(2.0).div(exp(scaled.mul(2.0)).add(1.0)));
	return x.mul(0.5).mul(tanhApprox.add(1.0));
});

const ptAlbedoTsl = Fn(([materialId]: [TslNode]) => {
	const out = vec3(0.725, 0.71, 0.68).toVar();
	If(materialId.equal(uint(1)), () => {
		out.assign(vec3(0.63, 0.065, 0.05));
	})
		.ElseIf(materialId.equal(uint(2)), () => {
			out.assign(vec3(0.14, 0.45, 0.091));
		})
		.ElseIf(materialId.equal(uint(4)), () => {
			out.assign(vec3(0.25, 0.35, 0.7));
		});
	return out;
});

const ptSafe1Tsl = Fn(([value]: [TslNode]) => {
	return abs(value).lessThan(1e-7).select(value.lessThan(0.0).select(float(-1e-7), float(1e-7)), value);
});

const ptSafeTsl = Fn(([direction]: [TslNode]) => {
	return vec3(ptSafe1Tsl(direction.x), ptSafe1Tsl(direction.y), ptSafe1Tsl(direction.z));
});

const ptTriangleTsl = Fn(([origin, direction, v0, e1, e2]: [TslNode, TslNode, TslNode, TslNode, TslNode]) => {
	const result = float(PT_MISS).toVar();
	const pVec = cross(direction, e2);
	const det = dot(e1, pVec);
	If(abs(det).greaterThanEqual(1e-12), () => {
		const invDet = float(1.0).div(det);
		const tVec = origin.sub(v0);
		const u = dot(tVec, pVec).mul(invDet);
		If(u.greaterThanEqual(0.0).and(u.lessThanEqual(1.0)), () => {
			const qVec = cross(tVec, e1);
			const v = dot(direction, qVec).mul(invDet);
			If(v.greaterThanEqual(0.0).and(u.add(v).lessThanEqual(1.0)), () => {
				const tHit = dot(e2, qVec).mul(invDet);
				If(tHit.greaterThan(1e-5), () => {
					result.assign(tHit);
				});
			});
		});
	});
	return result;
});

function makeBufferViews(bytes: number, initial: Uint8Array | null): BufferViews {
	const alignedBytes = alignUp(Math.max(48, bytes), 16);
	const words = alignedBytes >>> 2;
	const wordArray = new Uint32Array(words);
	if (initial && initial.byteLength > 0) {
		new Uint8Array(wordArray.buffer).set(initial.subarray(0, Math.min(initial.byteLength, alignedBytes)));
	}
	const attribute = new THREE.StorageBufferAttribute(wordArray, 1);
	return {
		attribute,
		words,
		u32RO: storage(attribute, 'uint', words).toReadOnly(),
		u32RW: storage(attribute, 'uint', words),
		f32RO: storage(attribute, 'float', words).toReadOnly(),
		f32RW: storage(attribute, 'float', words),
		v4RO: storage(attribute, 'vec4', words >>> 2).toReadOnly(),
		v4RW: storage(attribute, 'vec4', words >>> 2),
	};
}

function slotBuffer(input: KernelBuildInput, slotIndex: number): BufferViews {
	return input.buffers[input.slots[slotIndex]];
}

function emitWorkgroupSum256(shared: TslNode, threadIndex: TslNode): void {
	for (let stride = 128; stride > 0; stride >>= 1) {
		If(threadIndex.lessThan(uint(stride)), () => {
			shared.element(threadIndex).addAssign(shared.element(threadIndex.add(uint(stride))));
		});
		workgroupBarrier();
	}
}

function emitWorkgroupMax256(shared: TslNode, threadIndex: TslNode): void {
	for (let stride = 128; stride > 0; stride >>= 1) {
		If(threadIndex.lessThan(uint(stride)), () => {
			shared.element(threadIndex).assign(max(shared.element(threadIndex), shared.element(threadIndex.add(uint(stride)))));
		});
		workgroupBarrier();
	}
}

// --- Dispatch chain, reduce, scan, sort, and sgemm kernels ---

function buildChainDependentNode(input: KernelBuildInput): TslNode {
	const data = slotBuffer(input, 0).u32RW;
	const kernel = Fn(() => {
		const threadIndex = localId.x;
		const nextValue = input.p0.equal(uint(0)).select(threadIndex, data.element(threadIndex).mul(uint(3)).add(input.p0));
		data.element(threadIndex).assign(nextValue);
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildChainIndependentNode(input: KernelBuildInput): TslNode {
	const output = slotBuffer(input, 0).u32RW;
	const kernel = Fn(() => {
		const index = input.p0.mul(uint(GROUP)).add(localId.x);
		output.element(index).assign(nabHashTsl(index));
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildReducePartialNode(input: KernelBuildInput): TslNode {
	const source = slotBuffer(input, 0).u32RO;
	const partials = slotBuffer(input, 1).u32RW;
	const sharedWords = workgroupArray('uint', GROUP);
	const kernel = Fn(() => {
		const threadIndex = localId.x;
		const base = workgroupId.x.mul(uint(4096));
		const sum = uint(0).toVar();
		Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i }) => {
			const elementIndex = base.add(i.mul(uint(GROUP))).add(threadIndex);
			If(elementIndex.lessThan(input.p0), () => {
				sum.addAssign(source.element(elementIndex));
			});
		});
		sharedWords.element(threadIndex).assign(sum);
		workgroupBarrier();
		emitWorkgroupSum256(sharedWords, threadIndex);
		If(threadIndex.equal(uint(0)), () => {
			partials.element(workgroupId.x).assign(sharedWords.element(uint(0)));
		});
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildReduceFinalNode(input: KernelBuildInput): TslNode {
	const partials = slotBuffer(input, 1).u32RO;
	const output = slotBuffer(input, 2).u32RW;
	const sharedWords = workgroupArray('uint', GROUP);
	const kernel = Fn(() => {
		const threadIndex = localId.x;
		const sum = uint(0).toVar();
		const i = uint(threadIndex).toVar();
		Loop(i.lessThan(input.p0), () => {
			sum.addAssign(partials.element(i));
			i.addAssign(uint(GROUP));
		});
		sharedWords.element(threadIndex).assign(sum);
		workgroupBarrier();
		emitWorkgroupSum256(sharedWords, threadIndex);
		If(threadIndex.equal(uint(0)), () => {
			output.element(uint(0)).assign(sharedWords.element(uint(0)));
		});
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildScanBlockNode(kernelId: KernelId, input: KernelBuildInput): TslNode {
	const isInPlace = kernelId === KernelId.ScanBlockInPlace;
	const isSums = kernelId === KernelId.ScanSums;
	let inputBuffer: TslNode;
	if (isSums) {
		inputBuffer = slotBuffer(input, 2).u32RW;
	} else if (isInPlace) {
		inputBuffer = slotBuffer(input, 1).u32RW;
	} else {
		inputBuffer = slotBuffer(input, 0).u32RO;
	}
	const outputBuffer = isSums ? slotBuffer(input, 2).u32RW : slotBuffer(input, 1).u32RW;
	const sumsBuffer = slotBuffer(input, 2).u32RW;
	const sharedWords = workgroupArray('uint', GROUP);
	const kernel = Fn(() => {
		const threadIndex = localId.x;
		const block = isSums ? uint(0) : workgroupId.x;
		const base = block.mul(uint(1024)).add(threadIndex.mul(uint(4)));
		const v0 = base.lessThan(input.p0).select(inputBuffer.element(base), uint(0)).toConst();
		const v1 = base.add(uint(1)).lessThan(input.p0).select(inputBuffer.element(base.add(uint(1))), uint(0)).toConst();
		const v2 = base.add(uint(2)).lessThan(input.p0).select(inputBuffer.element(base.add(uint(2))), uint(0)).toConst();
		const v3 = base.add(uint(3)).lessThan(input.p0).select(inputBuffer.element(base.add(uint(3))), uint(0)).toConst();
		const localSum = v0.add(v1).add(v2).add(v3).toConst();
		sharedWords.element(threadIndex).assign(localSum);
		workgroupBarrier();
		for (let offset = 1; offset < GROUP; offset <<= 1) {
			const add = threadIndex
				.greaterThanEqual(uint(offset))
				.select(sharedWords.element(threadIndex.sub(uint(offset))), uint(0))
				.toConst();
			workgroupBarrier();
			sharedWords.element(threadIndex).addAssign(add);
			workgroupBarrier();
		}
		const total = sharedWords.element(uint(GROUP - 1)).toConst();
		const prefix = sharedWords.element(threadIndex).sub(localSum).toVar();
		workgroupBarrier();
		If(base.lessThan(input.p0), () => {
			outputBuffer.element(base).assign(prefix);
		});
		prefix.addAssign(v0);
		If(base.add(uint(1)).lessThan(input.p0), () => {
			outputBuffer.element(base.add(uint(1))).assign(prefix);
		});
		prefix.addAssign(v1);
		If(base.add(uint(2)).lessThan(input.p0), () => {
			outputBuffer.element(base.add(uint(2))).assign(prefix);
		});
		prefix.addAssign(v2);
		If(base.add(uint(3)).lessThan(input.p0), () => {
			outputBuffer.element(base.add(uint(3))).assign(prefix);
		});
		if (!isSums) {
			If(threadIndex.equal(uint(0)), () => {
				sumsBuffer.element(block).assign(total);
			});
		}
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildScanAddNode(input: KernelBuildInput): TslNode {
	const data = slotBuffer(input, 1).u32RW;
	const sums = slotBuffer(input, 2).u32RO;
	const kernel = Fn(() => {
		const offset = sums.element(workgroupId.x).toConst();
		const base = workgroupId.x.mul(uint(1024)).add(localId.x.mul(uint(4)));
		Loop({ start: uint(0), end: uint(4), type: 'uint', condition: '<' }, ({ i }) => {
			const elementIndex = base.add(i);
			If(elementIndex.lessThan(input.p0), () => {
				data.element(elementIndex).addAssign(offset);
			});
		});
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildSortHistogramNode(input: KernelBuildInput): TslNode {
	const keys = slotBuffer(input, 0).u32RO;
	const histogram = slotBuffer(input, 1).u32RW;
	const sharedWords = workgroupArray('uint', GROUP);
	const kernel = Fn(() => {
		const threadIndex = localId.x;
		const tile = workgroupId.x;
		sharedWords.element(threadIndex).assign(keys.element(tile.mul(uint(GROUP)).add(threadIndex)).shiftRight(input.p1).bitAnd(uint(15)));
		workgroupBarrier();
		If(threadIndex.lessThan(uint(16)), () => {
			const count = uint(0).toVar();
			Loop({ start: uint(0), end: uint(GROUP), type: 'uint', condition: '<' }, ({ i }) => {
				count.addAssign(sharedWords.element(i).equal(threadIndex).select(uint(1), uint(0)));
			});
			histogram.element(threadIndex.mul(input.p2).add(tile)).assign(count);
		});
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildSortScatterNode(input: KernelBuildInput): TslNode {
	const keysIn = slotBuffer(input, 0).u32RO;
	const histogram = slotBuffer(input, 1).u32RO;
	const keysOut = slotBuffer(input, 3).u32RW;
	const sharedCounts = workgroupArray('uint', 8 * GROUP);
	const kernel = Fn(() => {
		const threadIndex = localId.x;
		const tile = workgroupId.x;
		const key = keysIn.element(tile.mul(uint(GROUP)).add(threadIndex)).toConst();
		const digit = key.shiftRight(input.p1).bitAnd(uint(15)).toConst();
		const word = digit.shiftRight(uint(1)).toConst();
		const half = digit.bitAnd(uint(1)).mul(uint(16)).toConst();
		const oneHot = uint(1).shiftLeft(half).toConst();
		for (let i = 0; i < 8; i++) {
			sharedCounts.element(uint(i * GROUP).add(threadIndex)).assign(word.equal(uint(i)).select(oneHot, uint(0)));
		}
		workgroupBarrier();
		for (let offset = 1; offset < GROUP; offset <<= 1) {
			const adds: TslNode[] = [];
			for (let i = 0; i < 8; i++) {
				adds.push(
					threadIndex
						.greaterThanEqual(uint(offset))
						.select(sharedCounts.element(uint(i * GROUP).add(threadIndex.sub(uint(offset)))), uint(0))
						.toConst(),
				);
			}
			workgroupBarrier();
			for (let i = 0; i < 8; i++) {
				sharedCounts.element(uint(i * GROUP).add(threadIndex)).addAssign(adds[i]);
			}
			workgroupBarrier();
		}
		const rank = sharedCounts
			.element(word.mul(uint(GROUP)).add(threadIndex))
			.shiftRight(half)
			.bitAnd(uint(0xffff))
			.sub(uint(1));
		keysOut.element(histogram.element(digit.mul(input.p2).add(tile)).add(rank)).assign(key);
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildSgemmNode(input: KernelBuildInput): TslNode {
	const matrixA = slotBuffer(input, 0).u32RO;
	const matrixB = slotBuffer(input, 1).u32RO;
	const matrixC = slotBuffer(input, 2).u32RW;
	const tileA = workgroupArray('float', 256);
	const tileB = workgroupArray('float', 256);
	const kernel = Fn(() => {
		const tx = localId.x;
		const ty = localId.y;
		const row = workgroupId.y.mul(uint(16)).add(ty);
		const col = workgroupId.x.mul(uint(16)).add(tx);
		const acc = float(0.0).toVar();
		const k0 = uint(0).toVar();
		Loop(k0.lessThan(input.p0), () => {
			tileA.element(ty.mul(uint(16)).add(tx)).assign(bitcast(matrixA.element(row.mul(input.p0).add(k0).add(tx)), 'float'));
			tileB.element(ty.mul(uint(16)).add(tx)).assign(bitcast(matrixB.element(k0.add(ty).mul(input.p0).add(col)), 'float'));
			workgroupBarrier();
			Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i }) => {
				acc.addAssign(tileA.element(ty.mul(uint(16)).add(i)).mul(tileB.element(i.mul(uint(16)).add(tx))));
			});
			workgroupBarrier();
			k0.addAssign(uint(16));
		});
		matrixC.element(row.mul(input.p0).add(col)).assign(bitcast(acc, 'uint'));
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [16, 16, 1]);
}

// --- Path trace kernel ---

function makePtNodeBoxFn(nodesV4: TslNode): TslNode {
	return Fn(([nodeIndex, origin, invDir, tMax]: [TslNode, TslNode, TslNode, TslNode]) => {
		const loNode = nodesV4.element(nodeIndex.mul(uint(2)));
		const hiNode = nodesV4.element(nodeIndex.mul(uint(2)).add(uint(1)));
		const t0 = loNode.xyz.sub(origin).mul(invDir);
		const t1 = hiNode.xyz.sub(origin).mul(invDir);
		const lo = min(t0, t1);
		const hi = max(t0, t1);
		const tNear = max(max(lo.x, lo.y), max(lo.z, 0.0));
		const tFar = min(min(hi.x, hi.y), min(hi.z, tMax));
		return tNear.lessThanEqual(tFar).select(tNear, float(PT_MISS));
	});
}

function emitPtLeafStep(
	trisV4: TslNode,
	origin: TslNode,
	direction: TslNode,
	firstTriangle: TslNode,
	count: TslNode,
	best: TslNode,
	hit: TslNode,
	anyHit: TslNode,
	done: TslNode,
): void {
	Loop({ start: uint(0), end: count, type: 'uint', condition: '<' }, ({ i }) => {
		const triIndex = firstTriangle.add(i);
		const base = triIndex.mul(uint(3));
		const v0 = trisV4.element(base).xyz;
		const e1 = trisV4.element(base.add(uint(1))).xyz;
		const e2 = trisV4.element(base.add(uint(2))).xyz;
		const tHit = ptTriangleTsl(origin, direction, v0, e1, e2);
		If(tHit.lessThan(best), () => {
			best.assign(tHit);
			hit.assign(triIndex);
			If(anyHit, () => {
				done.assign(true);
				Break();
			});
		});
	});
	If(done, () => {
		Break();
	});
}

function emitPtInternalStep(
	ptNodeBox: TslNode,
	firstChild: TslNode,
	origin: TslNode,
	invDir: TslNode,
	best: TslNode,
	stack: TslNode,
	stackPointer: TslNode,
	node: TslNode,
): void {
	const tLeft = ptNodeBox(firstChild, origin, invDir, best).toVar();
	const tRight = ptNodeBox(firstChild.add(uint(1)), origin, invDir, best).toVar();
	const nearer = uint(firstChild).toVar();
	const farther = firstChild.add(uint(1)).toVar();
	If(tRight.lessThan(tLeft), () => {
		const swap = float(tLeft).toConst();
		tLeft.assign(tRight);
		tRight.assign(swap);
		nearer.assign(firstChild.add(uint(1)));
		farther.assign(firstChild);
	});
	If(tLeft.lessThan(float(PT_MISS)), () => {
		If(tRight.lessThan(float(PT_MISS)).and(stackPointer.lessThan(uint(PT_STACK))), () => {
			stack.element(stackPointer).assign(farther);
			stackPointer.addAssign(uint(1));
		});
		node.assign(nearer);
		Continue();
	});
}

function makePtTraceFn(nodesV4: TslNode, trisV4: TslNode): TslNode {
	const ptNodeBox = makePtNodeBoxFn(nodesV4);
	return Fn(([origin, direction, tMax, anyHit]: [TslNode, TslNode, TslNode, TslNode]) => {
		const invDir = vec3(1.0).div(direction);
		const stack = array('uint', PT_STACK).toVar();
		const stackPointer = uint(0).toVar();
		const node = uint(0).toVar();
		const hit = uint(PT_NONE).toVar();
		const best = float(tMax).toVar();
		const done = bool(false).toVar();
		Loop(done.not(), () => {
			const loNode = nodesV4.element(node.mul(uint(2)));
			const hiNode = nodesV4.element(node.mul(uint(2)).add(uint(1)));
			const first = bitcast(loNode.w, 'uint');
			const count = bitcast(hiNode.w, 'uint');
			If(count.greaterThan(uint(0)), () => {
				emitPtLeafStep(trisV4, origin, direction, first, count, best, hit, anyHit, done);
			}).Else(() => {
				emitPtInternalStep(ptNodeBox, first, origin, invDir, best, stack, stackPointer, node);
			});
			If(stackPointer.equal(uint(0)), () => {
				Break();
			});
			stackPointer.subAssign(uint(1));
			node.assign(stack.element(stackPointer));
		});
		// Pack the bitcast hit index and best distance into vec4.
		return vec4(bitcast(hit, 'float'), best, 0.0, 0.0);
	});
}

function emitPtDirectLight(
	ptTrace: TslNode,
	nextRand: () => TslNode,
	lightEmission: TslNode,
	hitPoint: TslNode,
	normal: TslNode,
	albedo: TslNode,
	throughput: TslNode,
	radiance: TslNode,
): void {
	const lu = nextRand();
	const lv = nextRand();
	const lightPoint = vec3(float(0.4).add(lu.mul(0.2)), 0.998, float(0.4).add(lv.mul(0.2)));
	const toLight = lightPoint.sub(hitPoint);
	const dist2 = dot(toLight, toLight);
	const dist = sqrt(dist2);
	const wi = toLight.div(dist);
	const cosSurface = dot(normal, wi);
	const cosLight = wi.y;
	If(cosSurface.greaterThan(0.0).and(cosLight.greaterThan(0.0)), () => {
		const shadowResult = ptTrace(hitPoint, ptSafeTsl(wi), dist.mul(0.999), bool(true));
		const shadowHit = bitcast(shadowResult.x, 'uint');
		If(shadowHit.equal(uint(PT_NONE)), () => {
			radiance.addAssign(
				throughput.mul(albedo).mul(lightEmission).mul(cosSurface.mul(cosLight).mul(PT_LIGHT_AREA).div(dist2.mul(PT_PI))),
			);
		});
	});
}

function samplePtHemisphereDirection(nextRand: () => TslNode, normal: TslNode): TslNode {
	const r1 = nextRand();
	const r2 = nextRand();
	const phi = r1.mul(2.0 * PT_PI);
	const radius = sqrt(r2);
	const sign = normal.z.greaterThanEqual(0.0).select(float(1.0), float(-1.0));
	const ka = float(-1.0).div(sign.add(normal.z));
	const kb = normal.x.mul(normal.y).mul(ka);
	const tangentX = vec3(float(1.0).add(sign.mul(normal.x).mul(normal.x).mul(ka)), sign.mul(kb), sign.negate().mul(normal.x));
	const tangentY = vec3(kb, sign.add(normal.y.mul(normal.y).mul(ka)), normal.y.negate());
	return normalize(
		tangentX
			.mul(radius.mul(cos(phi)))
			.add(tangentY.mul(radius.mul(sin(phi))))
			.add(normal.mul(sqrt(max(0.0, float(1.0).sub(r2))))),
	);
}

function emitPtPathBounces(
	trisV4: TslNode,
	ptTrace: TslNode,
	nextRand: () => TslNode,
	lightEmission: TslNode,
	bounces: TslNode,
	origin: TslNode,
	direction: TslNode,
	radiance: TslNode,
): void {
	const throughput = vec3(1.0, 1.0, 1.0).toVar();
	const bounce = uint(0).toVar();
	Loop(bounce.lessThanEqual(bounces), () => {
		direction.assign(ptSafeTsl(direction));
		const traceResult = ptTrace(origin, direction, float(PT_MISS), bool(false));
		const triIndex = bitcast(traceResult.x, 'uint');
		const tHit = traceResult.y;
		If(triIndex.equal(uint(PT_NONE)), () => {
			Break();
		});
		const base = triIndex.mul(uint(3));
		const tv0 = trisV4.element(base);
		const te1 = trisV4.element(base.add(uint(1))).xyz;
		const te2 = trisV4.element(base.add(uint(2))).xyz;
		const materialId = bitcast(tv0.w, 'uint');
		If(materialId.equal(uint(PT_LIGHT)), () => {
			If(bounce.equal(uint(0)), () => {
				radiance.addAssign(throughput.mul(lightEmission));
			});
			Break();
		});
		const normal = normalize(cross(te1, te2)).toVar();
		If(dot(normal, direction).greaterThan(0.0), () => {
			normal.assign(normal.negate());
		});
		const hitPoint = origin.add(direction.mul(tHit)).add(normal.mul(1e-4)).toConst();
		const albedo = ptAlbedoTsl(materialId).toConst();
		emitPtDirectLight(ptTrace, nextRand, lightEmission, hitPoint, normal, albedo, throughput, radiance);
		If(bounce.equal(bounces), () => {
			Break();
		});
		throughput.mulAssign(albedo);
		direction.assign(samplePtHemisphereDirection(nextRand, normal));
		origin.assign(hitPoint);
		bounce.addAssign(uint(1));
	});
}

function buildPathTraceNode(input: KernelBuildInput): TslNode {
	const nodesV4 = slotBuffer(input, 0).v4RO;
	const trisV4 = slotBuffer(input, 1).v4RO;
	const outPixels = slotBuffer(input, 2).u32RW;
	const ptTrace = makePtTraceFn(nodesV4, trisV4);

	const kernel = Fn(() => {
		const size = input.p0;
		const spp = input.p1;
		const bounces = input.p2;
		const x = workgroupId.x.mul(uint(16)).add(localId.x);
		const y = workgroupId.y.mul(uint(16)).add(localId.y);
		If(x.greaterThanEqual(size).or(y.greaterThanEqual(size)), () => {
			Return();
		});
		const rng = nabHashTsl(y.mul(size).add(x)).toVar();
		const nextRand = () => {
			rng.assign(nabHashTsl(rng));
			return float(rng.shiftRight(uint(8))).mul(1.0 / 16777216.0).toConst();
		};
		const sum = vec3(0.0, 0.0, 0.0).toVar();
		const lightEmission = vec3(17.0, 12.0, 4.0);
		Loop({ start: uint(0), end: spp, type: 'uint', condition: '<' }, () => {
			const rx = nextRand();
			const ry = nextRand();
			const px = float(x).add(rx).div(float(size));
			const py = float(y).add(ry).div(float(size));
			const origin = vec3(0.5, 0.5, 2.0).toVar();
			const direction = normalize(vec3(px.mul(2.0).sub(1.0).mul(0.5), float(1.0).sub(py.mul(2.0)).mul(0.5), -1.0)).toVar();
			const radiance = vec3(0.0, 0.0, 0.0).toVar();
			emitPtPathBounces(trisV4, ptTrace, nextRand, lightEmission, bounces, origin, direction, radiance);
			sum.addAssign(radiance);
		});
		const mean = sum.div(float(spp));
		outPixels.element(y.mul(size).add(x)).assign(nabPackColorTsl(vec4(sqrt(saturate(mean)), 1.0)));
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [16, 16, 1]);
}

// --- GPT-2 124M fp32 kernels ---

function buildGptEmbedNode(input: KernelBuildInput): TslNode {
	const tokens = slotBuffer(input, 0).u32RO;
	const wte = slotBuffer(input, 1).v4RO;
	const wpe = slotBuffer(input, 2).v4RO;
	const outX = slotBuffer(input, 3).v4RW;
	const kernel = Fn(() => {
		const row = input.p0.add(workgroupId.x);
		const threadIndex = localId.x;
		If(threadIndex.greaterThanEqual(uint(GPT_C4)), () => {
			Return();
		});
		const token = tokens.element(row);
		outX
			.element(row.mul(uint(GPT_C4)).add(threadIndex))
			.assign(wte.element(token.mul(uint(GPT_C4)).add(threadIndex)).add(wpe.element(row.mul(uint(GPT_C4)).add(threadIndex))));
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildGptLayerNormNode(input: KernelBuildInput): TslNode {
	const source = slotBuffer(input, 0).v4RO;
	const gain = slotBuffer(input, 1).v4RO;
	const bias = slotBuffer(input, 2).v4RO;
	const output = slotBuffer(input, 3).v4RW;
	const sharedFloats = workgroupArray('float', GROUP);
	const kernel = Fn(() => {
		const row = input.p0.add(workgroupId.x);
		const threadIndex = localId.x;
		const active = threadIndex.lessThan(uint(GPT_C4));
		const value = active.select(source.element(row.mul(uint(GPT_C4)).add(threadIndex)), vec4(0.0)).toConst();

		sharedFloats.element(threadIndex).assign(value.x.add(value.y).add(value.z).add(value.w));
		workgroupBarrier();
		emitWorkgroupSum256(sharedFloats, threadIndex);
		const mean = sharedFloats.element(uint(0)).div(float(GPT_C)).toConst();
		workgroupBarrier();

		const delta = active.select(value.sub(vec4(mean)), vec4(0.0)).toConst();
		sharedFloats.element(threadIndex).assign(dot(delta, delta));
		workgroupBarrier();
		emitWorkgroupSum256(sharedFloats, threadIndex);
		const variance = sharedFloats.element(uint(0)).div(float(GPT_C)).toConst();
		workgroupBarrier();

		If(active, () => {
			output
				.element(row.mul(uint(GPT_C4)).add(threadIndex))
				.assign(delta.mul(inverseSqrt(variance.add(1e-5))).mul(gain.element(threadIndex)).add(bias.element(threadIndex)));
		});
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildGptMatmulNode(input: KernelBuildInput): TslNode {
	const source = slotBuffer(input, 0).v4RO;
	const weights = slotBuffer(input, 1).v4RO;
	const bias = slotBuffer(input, 2).v4RO;
	const output = slotBuffer(input, 3).v4RW;
	const tileA = workgroupArray('float', 256);
	const tileB = workgroupArray('vec4', 256);
	const kernel = Fn(() => {
		const k = input.p0;
		const n4 = input.p1.shiftRight(uint(2));
		const flags = input.p2;
		const k4 = k.shiftRight(uint(2));
		const tx = localId.x;
		const ty = localId.y;
		const id = ty.mul(uint(16)).add(tx);
		const row = workgroupId.y.mul(uint(16)).add(ty);
		const col4 = workgroupId.x.mul(uint(16)).add(tx);
		const acc = vec4(0.0).toVar();
		const k0 = uint(0).toVar();
		Loop(k0.lessThan(k), () => {
			If(id.lessThan(uint(64)), () => {
				const r = id.shiftRight(uint(2));
				const q = id.bitAnd(uint(3));
				const loaded = source.element(workgroupId.y.mul(uint(16)).add(r).mul(k4).add(k0.shiftRight(uint(2))).add(q));
				const rowBase = r.mul(uint(16)).add(q.mul(uint(4)));
				tileA.element(rowBase).assign(loaded.x);
				tileA.element(rowBase.add(uint(1))).assign(loaded.y);
				tileA.element(rowBase.add(uint(2))).assign(loaded.z);
				tileA.element(rowBase.add(uint(3))).assign(loaded.w);
			});
			tileB.element(ty.mul(uint(16)).add(tx)).assign(weights.element(k0.add(ty).mul(n4).add(col4)));
			workgroupBarrier();
			Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i }) => {
				acc.addAssign(tileB.element(i.mul(uint(16)).add(tx)).mul(tileA.element(ty.mul(uint(16)).add(i))));
			});
			workgroupBarrier();
			k0.addAssign(uint(16));
		});
		const outIndex = row.mul(n4).add(col4);
		acc.addAssign(bias.element(col4));
		If(flags.bitAnd(uint(1)).notEqual(uint(0)), () => {
			acc.assign(gptGeluTsl(acc));
		});
		If(flags.bitAnd(uint(2)).notEqual(uint(0)), () => {
			acc.addAssign(output.element(outIndex));
		});
		output.element(outIndex).assign(acc);
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [16, 16, 1]);
}

function buildGptMatvecNode(input: KernelBuildInput): TslNode {
	const source = slotBuffer(input, 0).f32RO;
	const weights = slotBuffer(input, 1).v4RO;
	const bias = slotBuffer(input, 2).v4RO;
	const output = slotBuffer(input, 3).v4RW;
	const sharedVec4 = workgroupArray('vec4', GROUP);
	const kernel = Fn(() => {
		const k = input.p0;
		const n4 = input.p1.shiftRight(uint(2));
		const flags = input.p2;
		const row = input.p3;
		const threadIndex = localId.x;
		const q = threadIndex.bitAnd(uint(15));
		const slice = threadIndex.shiftRight(uint(4));
		const col4 = workgroupId.x.mul(uint(16)).add(q);
		const acc = vec4(0.0).toVar();
		const i = uint(slice).toVar();
		Loop(i.lessThan(k), () => {
			acc.addAssign(weights.element(i.mul(n4).add(col4)).mul(source.element(row.mul(k).add(i))));
			i.addAssign(uint(16));
		});
		sharedVec4.element(threadIndex).assign(acc);
		workgroupBarrier();
		If(slice.notEqual(uint(0)), () => {
			Return();
		});
		const sum = vec4(0.0).toVar();
		Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i: sliceIndex }) => {
			sum.addAssign(sharedVec4.element(sliceIndex.mul(uint(16)).add(q)));
		});
		const outIndex = row.mul(n4).add(col4);
		sum.addAssign(bias.element(col4));
		If(flags.bitAnd(uint(1)).notEqual(uint(0)), () => {
			sum.assign(gptGeluTsl(sum));
		});
		If(flags.bitAnd(uint(2)).notEqual(uint(0)), () => {
			sum.addAssign(output.element(outIndex));
		});
		output.element(outIndex).assign(sum);
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildGptAttentionNode(input: KernelBuildInput): TslNode {
	const qkv = slotBuffer(input, 0).v4RO;
	const output = slotBuffer(input, 1).v4RW;
	const sharedQ = workgroupArray('vec4', 16);
	const sharedFloats = workgroupArray('float', GROUP);
	const sharedProbs = workgroupArray('float', GROUP);
	const sharedVec4 = workgroupArray('vec4', GROUP);
	const kernel = Fn(() => {
		const query = input.p0.add(workgroupId.x);
		const head4 = workgroupId.y.mul(uint(16));
		const threadIndex = localId.x;
		If(threadIndex.lessThan(uint(16)), () => {
			sharedQ.element(threadIndex).assign(qkv.element(query.mul(uint(GPT_QKV4)).add(head4).add(threadIndex)));
		});
		workgroupBarrier();
		const score = float(-1e30).toVar();
		If(threadIndex.lessThanEqual(query), () => {
			const dotSum = float(0.0).toVar();
			Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i }) => {
				dotSum.addAssign(
					dot(sharedQ.element(i), qkv.element(threadIndex.mul(uint(GPT_QKV4)).add(uint(GPT_C4)).add(head4).add(i))),
				);
			});
			score.assign(dotSum.mul(0.125));
		});
		sharedFloats.element(threadIndex).assign(score);
		workgroupBarrier();
		emitWorkgroupMax256(sharedFloats, threadIndex);
		const top = sharedFloats.element(uint(0)).toConst();
		workgroupBarrier();

		const weight = threadIndex.lessThanEqual(query).select(exp(score.sub(top)), float(0.0)).toConst();
		sharedFloats.element(threadIndex).assign(weight);
		workgroupBarrier();
		emitWorkgroupSum256(sharedFloats, threadIndex);
		const total = sharedFloats.element(uint(0)).toConst();
		workgroupBarrier();

		sharedProbs.element(threadIndex).assign(weight.div(total));
		workgroupBarrier();

		const laneDim = threadIndex.bitAnd(uint(15));
		const slice = threadIndex.shiftRight(uint(4));
		const acc = vec4(0.0).toVar();
		const key = uint(slice).toVar();
		Loop(key.lessThanEqual(query), () => {
			acc.addAssign(
				qkv.element(key.mul(uint(GPT_QKV4)).add(uint(2 * GPT_C4)).add(head4).add(laneDim)).mul(sharedProbs.element(key)),
			);
			key.addAssign(uint(16));
		});
		sharedVec4.element(threadIndex).assign(acc);
		workgroupBarrier();
		If(slice.notEqual(uint(0)), () => {
			Return();
		});
		const sum = vec4(0.0).toVar();
		Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i }) => {
			sum.addAssign(sharedVec4.element(i.mul(uint(16)).add(laneDim)));
		});
		output.element(query.mul(uint(GPT_C4)).add(head4).add(laneDim)).assign(sum);
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildGptLogitsNode(input: KernelBuildInput): TslNode {
	const hidden = slotBuffer(input, 0).v4RO;
	const wte = slotBuffer(input, 1).v4RO;
	const logits = slotBuffer(input, 2).f32RW;
	const sharedFloats = workgroupArray('float', GROUP);
	const kernel = Fn(() => {
		const row = input.p0;
		const outRow = input.p1;
		const threadIndex = localId.x;
		const lane = threadIndex.bitAnd(uint(31));
		const token = workgroupId.x.mul(uint(8)).add(threadIndex.shiftRight(uint(5)));
		const acc = float(0.0).toVar();
		If(token.lessThan(uint(GPT_VOCAB)), () => {
			const j = uint(lane).toVar();
			Loop(j.lessThan(uint(GPT_C4)), () => {
				acc.addAssign(dot(hidden.element(row.mul(uint(GPT_C4)).add(j)), wte.element(token.mul(uint(GPT_C4)).add(j))));
				j.addAssign(uint(32));
			});
		});
		sharedFloats.element(threadIndex).assign(acc);
		workgroupBarrier();
		for (let stride = 16; stride > 0; stride >>= 1) {
			If(lane.lessThan(uint(stride)), () => {
				sharedFloats.element(threadIndex).addAssign(sharedFloats.element(threadIndex.add(uint(stride))));
			});
			workgroupBarrier();
		}
		If(lane.equal(uint(0)).and(token.lessThan(uint(GPT_VOCAB))), () => {
			logits.element(outRow.mul(uint(GPT_VOCAB)).add(token)).assign(sharedFloats.element(threadIndex));
		});
	});
	return compute(kernel(), [input.groupsX, input.groupsY, 1], [GROUP, 1, 1]);
}

function buildKernelComputeNode(kernelId: KernelId, input: KernelBuildInput): TslNode {
	switch (kernelId) {
		case KernelId.ChainDependent:
			return buildChainDependentNode(input);
		case KernelId.ChainIndependent:
			return buildChainIndependentNode(input);
		case KernelId.ReducePartial:
			return buildReducePartialNode(input);
		case KernelId.ReduceFinal:
			return buildReduceFinalNode(input);
		case KernelId.ScanBlock:
		case KernelId.ScanBlockInPlace:
		case KernelId.ScanSums:
			return buildScanBlockNode(kernelId, input);
		case KernelId.ScanAdd:
			return buildScanAddNode(input);
		case KernelId.SortHistogram:
			return buildSortHistogramNode(input);
		case KernelId.SortScatter:
			return buildSortScatterNode(input);
		case KernelId.Sgemm:
			return buildSgemmNode(input);
		case KernelId.PathTrace:
			return buildPathTraceNode(input);
		case KernelId.GptEmbed:
			return buildGptEmbedNode(input);
		case KernelId.GptLayerNorm:
			return buildGptLayerNormNode(input);
		case KernelId.GptMatmul:
			return buildGptMatmulNode(input);
		case KernelId.GptMatvec:
			return buildGptMatvecNode(input);
		case KernelId.GptAttention:
			return buildGptAttentionNode(input);
		case KernelId.GptLogits:
			return buildGptLogitsNode(input);
	}
}

function createComputeTestRunner(
	context: WebGPUContext,
	renderer: THREE.WebGPURenderer,
	plan: ComputePlan,
	buffers: BufferViews[],
	stepNodes: TslNode[],
): Test {
	const slots: [FrameSlot, FrameSlot] = [new FrameSlot(context.device), new FrameSlot(context.device)];
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			const slot = slots[index % 2];
			if (slot.pending) {
				const previousFrame = slot.frame;
				const ns = await slot.collect();
				gpu.push({ frame: previousFrame, ns });
			}
			slot.frame = index;

			const startMs = performance.now();

			const beginEncoder = context.device.createCommandEncoder();
			slot.begin(beginEncoder);
			context.queue.submit([beginEncoder.finish()]);

			renderer.compute(stepNodes);

			const endEncoder = context.device.createCommandEncoder();
			slot.end(endEncoder);
			context.queue.submit([endEncoder.finish()]);

			const cpu_ns = (performance.now() - startMs) * 1e6;
			slot.submitted();
			return { cpu_ns, gpu };
		},
		async drain(): Promise<GpuSample[]> {
			const samples: GpuSample[] = [];
			const ordered = [...slots].sort((a, b) => a.frame - b.frame);
			for (const slot of ordered) {
				if (slot.pending) {
					const frameIndex = slot.frame;
					const ns = await slot.collect();
					samples.push({ frame: frameIndex, ns });
				}
			}
			return samples;
		},
		async readback(): Promise<Image> {
			const arrayBuffer = await renderer.getArrayBufferAsync(buffers[plan.result].attribute);
			return wordsImage(new Uint8Array(arrayBuffer, 0, plan.resultBytes));
		},
		destroy() {
			for (const slot of slots) {
				slot.destroy();
			}
			for (const node of stepNodes) {
				node.dispose();
			}
			renderer.dispose();
		},
	};
}

export async function createThreeJsComputeTest(
	context: WebGPUContext,
	test: string,
	params: Params,
): Promise<Test> {
	const plan = await buildComputePlan(test, params);

	const canvas = document.createElement('canvas');
	canvas.width = 1;
	canvas.height = 1;
	const renderer = new THREE.WebGPURenderer({
		canvas,
		device: context.device,
		antialias: false,
		samples: 0,
		depth: false,
		stencil: false,
	});
	await renderer.init();

	const buffers = plan.buffers.map((buffer) => makeBufferViews(buffer.bytes, buffer.init));

	// Build one ComputeNode per dispatch step so Three.js shares pipelines across one compute pass.
	const stepNodes: TslNode[] = plan.steps.map((step) =>
		buildKernelComputeNode(step.kernel, {
			slots: step.slots,
			buffers,
			p0: uniform(step.params[0], 'uint'),
			p1: uniform(step.params[1], 'uint'),
			p2: uniform(step.params[2], 'uint'),
			p3: uniform(step.params[3], 'uint'),
			groupsX: step.groupsX,
			groupsY: step.groupsY,
		}),
	);

	// Precompile every ComputeNode pipeline and bind group during setup.
	await renderer.compileComputeAsync(stepNodes);
	await context.queue.onSubmittedWorkDone();

	return createComputeTestRunner(context, renderer, plan, buffers, stepNodes);
}
