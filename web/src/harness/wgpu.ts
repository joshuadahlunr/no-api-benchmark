// Shared browser WebGPU device creation, GPU timestamp ring buffer, and readback helpers.
// Mirrors backends/common/wgpu_device.cpp and backends/webgpu-dawn/util.cpp.

import type { BackendOptions, DeviceInfo, GpuSample, Image } from './types.ts';

const OPTIONAL_FEATURES: GPUFeatureName[] = [
	'depth32float-stencil8',
	'dual-source-blending',
	'indirect-first-instance',
	'rg11b10ufloat-renderable',
	'bgra8unorm-storage',
	'float32-filterable',
	'texture-compression-bc',
	'texture-compression-etc2',
	'texture-compression-astc',
];

interface TimestampCommandEncoder {
	writeTimestamp(querySet: GPUQuerySet, queryIndex: number): void;
}

export interface WebGPUContext {
	adapter: GPUAdapter;
	device: GPUDevice;
	queue: GPUQueue;
	info: DeviceInfo;
	checkErrors(): void;
	destroy(): void;
}

export function alignUp(value: number, alignment: number): number {
	return Math.ceil(value / alignment) * alignment;
}

function collectRequiredFeatures(adapter: GPUAdapter): GPUFeatureName[] {
	const requiredFeatures: GPUFeatureName[] = ['timestamp-query'];
	for (const feature of OPTIONAL_FEATURES) {
		if (adapter.features.has(feature)) {
			requiredFeatures.push(feature);
		}
	}
	return requiredFeatures;
}

function collectRequiredLimits(adapter: GPUAdapter): Record<string, number> {
	const requiredLimits: Record<string, number> = {};
	const limitsRecord = adapter.limits as unknown as Record<string, unknown>;
	for (const key in adapter.limits) {
		const value = limitsRecord[key];
		// Subgroup min/max limits are read-only capabilities, not requestable limits.
		if (typeof value === 'number' && !key.includes('Subgroup')) {
			requiredLimits[key] = value;
		}
	}
	return requiredLimits;
}

function buildDeviceInfo(
	adapterInfo: GPUAdapterInfo,
	device: GPUDevice,
	deviceName: string,
	rawDevice: string,
	apiVersion: string,
	requiredFeatures: GPUFeatureName[],
): DeviceInfo {
	const fallbackAdapter = (adapterInfo as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter;
	return {
		api: 'webgpu',
		api_version: apiVersion,
		device_name: deviceName,
		driver_name: adapterInfo.architecture || '',
		driver_info: adapterInfo.description || '',
		driver_version: '',
		vendor_id: 0,
		device_id: 0,
		extra: {
			adapter_type: fallbackAdapter ? 'cpu' : 'unknown',
			adapter_vendor: adapterInfo.vendor || '',
			browser_device: rawDevice,
			indirect_first_instance: device.features.has('indirect-first-instance') ? 'true' : 'false',
			webgpu_features: requiredFeatures.join(','),
		},
	};
}

export async function createWebGPUContext(
	options: BackendOptions,
	apiVersion = 'browser-js',
): Promise<WebGPUContext> {
	if (!navigator.gpu) {
		throw new Error('navigator.gpu is unavailable in this browser');
	}
	const adapter = await navigator.gpu.requestAdapter({
		powerPreference: 'high-performance',
	});
	if (!adapter) {
		throw new Error('no WebGPU adapter available');
	}

	const adapterInfo = adapter.info;
	const rawDevice = adapterInfo.device || '';
	const deviceName = adapterInfo.description || rawDevice || 'WebGPU Adapter';
	if (options.device && !deviceName.includes(options.device)) {
		throw new Error(`the high-performance adapter is '${deviceName}', not '${options.device}'; WebGPU cannot pick another one`);
	}
	if (!adapter.features.has('timestamp-query')) {
		throw new Error('adapter lacks timestamp-query, so GPU time cannot be measured');
	}

	const requiredFeatures = collectRequiredFeatures(adapter);
	const device = await adapter.requestDevice({
		requiredFeatures,
		requiredLimits: collectRequiredLimits(adapter),
	});

	let errorCount = 0;
	let firstError = '';
	const recordError = (kind: string, message: string) => {
		console.error(`[webgpu ${kind}] ${message}`);
		if (errorCount++ === 0) {
			firstError = `${kind}: ${message}`;
		}
	};

	device.addEventListener('uncapturederror', (event: Event) => {
		const error = (event as GPUUncapturedErrorEvent).error;
		recordError('error', error ? error.message : String(event));
	});
	device.lost.then(lost => {
		if (lost.reason === 'destroyed') {
			return;
		}
		recordError('device lost', lost.message || String(lost.reason));
	});

	const info = buildDeviceInfo(adapterInfo, device, deviceName, rawDevice, apiVersion, requiredFeatures);
	return {
		adapter,
		device,
		queue: device.queue,
		info,
		checkErrors() {
			if (errorCount > 0) {
				throw new Error(`WebGPU reported ${errorCount} error(s); first: ${firstError}`);
			}
		},
		destroy() {
			device.destroy();
		},
	};
}

// Double-buffered GPU timestamp slots matching backends/webgpu-dawn/util.cpp.
// Uses encoder.writeTimestamp when available and falls back to pass timestampWrites.
export class FrameSlot {
	readonly querySet: GPUQuerySet;
	readonly resolveBuf: GPUBuffer;
	readonly readbackBuf: GPUBuffer;
	readonly hasEncoderTimestamps: boolean;
	pending = false;
	frame = 0;
	mapPromise: Promise<void> | null = null;
	wroteBegin = false;
	passCount = 0;

	constructor(device: GPUDevice) {
		this.querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
		this.resolveBuf = device.createBuffer({
			size: 16,
			usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
		});
		this.readbackBuf = device.createBuffer({
			size: 16,
			usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
		});
		const encoderProto = GPUCommandEncoder.prototype as unknown as { writeTimestamp?: unknown };
		this.hasEncoderTimestamps = typeof encoderProto.writeTimestamp === 'function';
	}

	begin(encoder: GPUCommandEncoder): void {
		this.wroteBegin = false;
		this.passCount = 0;
		if (this.hasEncoderTimestamps) {
			(encoder as unknown as TimestampCommandEncoder).writeTimestamp(this.querySet, 0);
			this.wroteBegin = true;
		}
	}

	// First pass writes slots 0 and 1; subsequent passes overwrite slot 1 so the last pass ends timing.
	passTimestamps(): GPURenderPassTimestampWrites | GPUComputePassTimestampWrites | undefined {
		if (this.hasEncoderTimestamps) {
			return undefined;
		}
		const isFirst = this.passCount++ === 0;
		this.wroteBegin = true;
		if (isFirst) {
			return { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
		}
		return { querySet: this.querySet, endOfPassWriteIndex: 1 };
	}

	end(encoder: GPUCommandEncoder): void {
		if (this.hasEncoderTimestamps) {
			(encoder as unknown as TimestampCommandEncoder).writeTimestamp(this.querySet, 1);
		}
		if (this.wroteBegin) {
			encoder.resolveQuerySet(this.querySet, 0, 2, this.resolveBuf, 0);
			encoder.copyBufferToBuffer(this.resolveBuf, 0, this.readbackBuf, 0, 16);
		}
	}

	submitted(): void {
		if (!this.wroteBegin) {
			return;
		}
		this.pending = true;
		this.mapPromise = this.readbackBuf.mapAsync(GPUMapMode.READ, 0, 16);
	}

	async collect(): Promise<number> {
		if (!this.pending || !this.mapPromise) {
			return 0;
		}
		await this.mapPromise;
		this.mapPromise = null;
		this.pending = false;
		const view = new BigUint64Array(this.readbackBuf.getMappedRange(0, 16));
		const startTimestamp = view[0];
		const endTimestamp = view[1];
		const ns = endTimestamp >= startTimestamp ? Number(endTimestamp - startTimestamp) : 0;
		this.readbackBuf.unmap();
		return ns;
	}

	destroy(): void {
		this.readbackBuf.destroy();
		this.resolveBuf.destroy();
		this.querySet.destroy();
	}
}

export class Frames {
	static readonly IN_FLIGHT = 2;
	readonly context: WebGPUContext;
	readonly slots: [FrameSlot, FrameSlot];
	current!: FrameSlot;
	encoder: GPUCommandEncoder | null = null;

	constructor(context: WebGPUContext) {
		this.context = context;
		this.slots = [new FrameSlot(context.device), new FrameSlot(context.device)];
	}

	async acquire(index: number, out: GpuSample[]): Promise<void> {
		this.current = this.slots[index % Frames.IN_FLIGHT];
		if (this.current.pending) {
			const frameIndex = this.current.frame;
			const ns = await this.current.collect();
			out.push({ frame: frameIndex, ns });
		}
		this.current.frame = index;
	}

	begin(): GPUCommandEncoder {
		this.encoder = this.context.device.createCommandEncoder();
		this.current.begin(this.encoder);
		return this.encoder;
	}

	passTimestamps(): GPURenderPassTimestampWrites | GPUComputePassTimestampWrites | undefined {
		return this.current.passTimestamps();
	}

	submit(): void {
		if (!this.encoder) {
			throw new Error('Frames.submit called without begin');
		}
		this.current.end(this.encoder);
		const commandBuffer = this.encoder.finish();
		this.encoder = null;
		this.context.queue.submit([commandBuffer]);
	}

	submitted(): void {
		this.current.submitted();
	}

	async drain(): Promise<GpuSample[]> {
		const out: GpuSample[] = [];
		const ordered = [...this.slots].sort((a, b) => a.frame - b.frame);
		for (const slot of ordered) {
			if (slot.pending) {
				const frameIndex = slot.frame;
				const ns = await slot.collect();
				out.push({ frame: frameIndex, ns });
			}
		}
		return out;
	}

	destroy(): void {
		for (const slot of this.slots) {
			slot.destroy();
		}
	}
}

export function wordsImage(bytes: Uint8Array): Image {
	return {
		width: Math.floor(bytes.byteLength / 4),
		height: 1,
		rgba: bytes,
	};
}

export async function readBufferBytes(
	context: WebGPUContext,
	buffer: GPUBuffer,
	size: number,
): Promise<Uint8Array> {
	const staging = context.device.createBuffer({
		size,
		usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
	});
	const encoder = context.device.createCommandEncoder();
	encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
	context.queue.submit([encoder.finish()]);
	await staging.mapAsync(GPUMapMode.READ, 0, size);
	const out = new Uint8Array(size);
	out.set(new Uint8Array(staging.getMappedRange(0, size)));
	staging.unmap();
	staging.destroy();
	context.checkErrors();
	return out;
}

export async function readTextureRgba8(
	context: WebGPUContext,
	texture: GPUTexture,
	width: number,
	height: number,
): Promise<Image> {
	const rowBytes = width * 4;
	const paddedRow = alignUp(rowBytes, 256);
	const totalBytes = paddedRow * height;
	const staging = context.device.createBuffer({
		size: totalBytes,
		usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
	});
	const encoder = context.device.createCommandEncoder();
	encoder.copyTextureToBuffer(
		{ texture },
		{ buffer: staging, bytesPerRow: paddedRow, rowsPerImage: height },
		{ width, height, depthOrArrayLayers: 1 },
	);
	context.queue.submit([encoder.finish()]);
	await staging.mapAsync(GPUMapMode.READ, 0, totalBytes);
	const mapped = new Uint8Array(staging.getMappedRange(0, totalBytes));
	const rgba = new Uint8Array(rowBytes * height);
	const isBgra = texture.format === 'bgra8unorm' || texture.format === 'bgra8unorm-srgb';
	for (let y = 0; y < height; y++) {
		const sourceOffset = y * paddedRow;
		const destinationOffset = y * rowBytes;
		if (isBgra) {
			for (let x = 0; x < width; x++) {
				rgba[destinationOffset + x * 4 + 0] = mapped[sourceOffset + x * 4 + 2];
				rgba[destinationOffset + x * 4 + 1] = mapped[sourceOffset + x * 4 + 1];
				rgba[destinationOffset + x * 4 + 2] = mapped[sourceOffset + x * 4 + 0];
				rgba[destinationOffset + x * 4 + 3] = mapped[sourceOffset + x * 4 + 3];
			}
		} else {
			rgba.set(mapped.subarray(sourceOffset, sourceOffset + rowBytes), destinationOffset);
		}
	}
	staging.unmap();
	staging.destroy();
	context.checkErrors();
	return { width, height, rgba };
}
