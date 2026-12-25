/// Helpers shared by every Three.js backend file: the timed-frame protocol, and TSL ports of shaders/common/nab_common.slang.

import { Fn, round, saturate, uint } from 'three/tsl';
import type { FrameResult, GpuSample } from '../../harness/types.ts';
import type { FrameSlot, WebGPUContext } from '../../harness/wgpu.ts';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type TslNode = any;

// Hash matching shaders/common/nab_common.slang.
export const nabHashTsl = Fn(([inputWord]: [TslNode]) => {
	const hash = uint(inputWord).add(uint(0x9e3779b9)).toVar();
	hash.assign(hash.bitXor(hash.shiftRight(uint(16))).mul(uint(0x7feb352d)));
	hash.assign(hash.bitXor(hash.shiftRight(uint(15))).mul(uint(0x846ca68b)));
	return hash.bitXor(hash.shiftRight(uint(16)));
});

export const nabPackColorTsl = Fn(([color]: [TslNode]) => {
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

// Three.js owns its command encoders, so separate submits before and after the work carry the timestamps.
export async function runTimedThreeFrame(
	context: WebGPUContext,
	slots: readonly [FrameSlot, FrameSlot],
	index: number,
	advanceFrame: () => void,
	renderWork: () => void,
): Promise<FrameResult> {
	const gpu: GpuSample[] = [];
	const slot = slots[index % 2];
	if (slot.pending) {
		const previousFrame = slot.frame;
		const ns = await slot.collect();
		gpu.push({ frame: previousFrame, ns });
	}
	slot.frame = index;

	const startMs = performance.now();
	advanceFrame();

	const beginEncoder = context.device.createCommandEncoder();
	slot.begin(beginEncoder);
	context.queue.submit([beginEncoder.finish()]);

	renderWork();

	const endEncoder = context.device.createCommandEncoder();
	slot.end(endEncoder);
	context.queue.submit([endEncoder.finish()]);

	const cpu_ns = (performance.now() - startMs) * 1e6;
	slot.submitted();
	return { cpu_ns, gpu };
}

export async function drainFrameSlots(slots: readonly [FrameSlot, FrameSlot]): Promise<GpuSample[]> {
	const samples: GpuSample[] = [];
	const ordered = [...slots].sort((a, b) => a.frame - b.frame);
	for (const slot of ordered) {
		if (slot.pending) {
			samples.push({ frame: slot.frame, ns: await slot.collect() });
		}
	}
	return samples;
}
