/// Helpers shared by the raw WebGPU JS test files.

import { alignUp, type WebGPUContext } from '../../harness/wgpu.ts';

export function uploadBuffer(context: WebGPUContext, bytes: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
	const size = alignUp(Math.max(4, bytes.byteLength), 4);
	const buffer = context.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
	context.queue.writeBuffer(buffer, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength);
	return buffer;
}
