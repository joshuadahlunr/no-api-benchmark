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

export async function createWebGPUContext(options: BackendOptions, apiVersion = 'browser-js'): Promise<WebGPUContext> {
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

  const requiredFeatures: GPUFeatureName[] = ['timestamp-query'];
  for (const feat of OPTIONAL_FEATURES) {
    if (adapter.features.has(feat)) {
      requiredFeatures.push(feat);
    }
  }

  const requiredLimits: Record<string, number> = {};
  const limitsObj = adapter.limits as unknown as Record<string, unknown>;
  for (const key in adapter.limits) {
    const val = limitsObj[key];
    // Subgroup min/max limits are read-only capabilities, not requestable limits
    if (typeof val === 'number' && !key.includes('Subgroup')) {
      requiredLimits[key] = val;
    }
  }

  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits,
  });

  let errorCount = 0;
  let firstError = '';
  const recordError = (kind: string, message: string) => {
    console.error(`[webgpu ${kind}] ${message}`);
    if (errorCount++ === 0) firstError = `${kind}: ${message}`;
  };

  device.addEventListener('uncapturederror', (ev: Event) => {
    const err = (ev as GPUUncapturedErrorEvent).error;
    recordError('error', err ? err.message : String(ev));
  });
  device.lost.then(lost => {
    if (lost.reason === 'destroyed') return;
    recordError('device lost', lost.message || String(lost.reason));
  });

  const info: DeviceInfo = {
    api: 'webgpu',
    api_version: apiVersion,
    device_name: deviceName,
    driver_name: adapterInfo.architecture || '',
    driver_info: adapterInfo.description || '',
    driver_version: '',
    vendor_id: 0,
    device_id: 0,
    extra: {
      adapter_type: (adapterInfo as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter ? 'cpu' : 'unknown',
      adapter_vendor: adapterInfo.vendor || '',
      browser_device: rawDevice,
      indirect_first_instance: device.features.has('indirect-first-instance') ? 'true' : 'false',
      webgpu_features: requiredFeatures.join(','),
    },
  };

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

// Double-buffered GPU timestamp slots (kInFlight = 2), matching backends/webgpu-dawn/util.cpp.
// Supports encoder.writeTimestamp when Chrome exposes it via allow_unsafe_apis, and falls back
// cleanly to pass-level timestampWrites across multi-pass frames.
export class FrameSlot {
  readonly querySet: GPUQuerySet;
  readonly resolveBuf: GPUBuffer;
  readonly readbackBuf: GPUBuffer;
  readonly hasEncoderTimestamps: boolean;
  pending = false;
  frame = 0;
  private mapPromise: Promise<void> | null = null;
  private wroteBegin = false;
  private passCount = 0;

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
    this.hasEncoderTimestamps = typeof (GPUCommandEncoder.prototype as unknown as { writeTimestamp?: unknown }).writeTimestamp === 'function';
  }

  begin(encoder: GPUCommandEncoder): void {
    this.wroteBegin = false;
    this.passCount = 0;
    if (this.hasEncoderTimestamps) {
      (encoder as unknown as { writeTimestamp(qs: GPUQuerySet, idx: number): void }).writeTimestamp(this.querySet, 0);
      this.wroteBegin = true;
    }
  }

  // For standard WebGPU pass timestampWrites when encoder.writeTimestamp is absent.
  // Every pass writes end index 1 so the last pass in the frame leaves the final timestamp at slot 1;
  // only the first pass writes begin index 0.
  passTimestamps(): GPURenderPassTimestampWrites | GPUComputePassTimestampWrites | undefined {
    if (this.hasEncoderTimestamps) return undefined;
    const isFirst = this.passCount++ === 0;
    this.wroteBegin = true;
    return isFirst
      ? { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 }
      : { querySet: this.querySet, endOfPassWriteIndex: 1 };
  }

  end(encoder: GPUCommandEncoder): void {
    if (this.hasEncoderTimestamps) {
      (encoder as unknown as { writeTimestamp(qs: GPUQuerySet, idx: number): void }).writeTimestamp(this.querySet, 1);
    }
    if (this.wroteBegin) {
      encoder.resolveQuerySet(this.querySet, 0, 2, this.resolveBuf, 0);
      encoder.copyBufferToBuffer(this.resolveBuf, 0, this.readbackBuf, 0, 16);
    }
  }

  submitted(): void {
    if (!this.wroteBegin) return;
    this.pending = true;
    this.mapPromise = this.readbackBuf.mapAsync(GPUMapMode.READ, 0, 16);
  }

  async collect(): Promise<number> {
    if (!this.pending || !this.mapPromise) return 0;
    await this.mapPromise;
    this.mapPromise = null;
    this.pending = false;
    const view = new BigUint64Array(this.readbackBuf.getMappedRange(0, 16));
    const t0 = view[0];
    const t1 = view[1];
    const ns = t1 >= t0 ? Number(t1 - t0) : 0;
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
  private readonly ctx: WebGPUContext;
  private readonly slots: [FrameSlot, FrameSlot];
  private current!: FrameSlot;
  private encoder: GPUCommandEncoder | null = null;

  constructor(ctx: WebGPUContext) {
    this.ctx = ctx;
    this.slots = [new FrameSlot(ctx.device), new FrameSlot(ctx.device)];
  }

  async acquire(index: number, out: GpuSample[]): Promise<void> {
    this.current = this.slots[index % Frames.IN_FLIGHT];
    if (this.current.pending) {
      const f = this.current.frame;
      const ns = await this.current.collect();
      out.push({ frame: f, ns });
    }
    this.current.frame = index;
  }

  begin(): GPUCommandEncoder {
    this.encoder = this.ctx.device.createCommandEncoder();
    this.current.begin(this.encoder);
    return this.encoder;
  }

  passTimestamps(): GPURenderPassTimestampWrites | GPUComputePassTimestampWrites | undefined {
    return this.current.passTimestamps();
  }

  submit(): void {
    if (!this.encoder) throw new Error('Frames.submit called without begin');
    this.current.end(this.encoder);
    const cmd = this.encoder.finish();
    this.encoder = null;
    this.ctx.queue.submit([cmd]);
  }

  submitted(): void {
    this.current.submitted();
  }

  async drain(): Promise<GpuSample[]> {
    const out: GpuSample[] = [];
    const ordered = [...this.slots].sort((a, b) => a.frame - b.frame);
    for (const s of ordered) {
      if (s.pending) {
        const f = s.frame;
        const ns = await s.collect();
        out.push({ frame: f, ns });
      }
    }
    return out;
  }

  destroy(): void {
    for (const s of this.slots) s.destroy();
  }
}

export function wordsImage(bytes: Uint8Array): Image {
  return {
    width: Math.floor(bytes.byteLength / 4),
    height: 1,
    rgba: bytes,
  };
}

export async function readBufferBytes(ctx: WebGPUContext, buffer: GPUBuffer, size: number): Promise<Uint8Array> {
  const staging = ctx.device.createBuffer({
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const encoder = ctx.device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
  ctx.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ, 0, size);
  const out = new Uint8Array(size);
  out.set(new Uint8Array(staging.getMappedRange(0, size)));
  staging.unmap();
  staging.destroy();
  ctx.checkErrors();
  return out;
}

export async function readTextureRgba8(
  ctx: WebGPUContext,
  texture: GPUTexture,
  width: number,
  height: number,
): Promise<Image> {
  const rowBytes = width * 4;
  const paddedRow = alignUp(rowBytes, 256);
  const totalBytes = paddedRow * height;
  const staging = ctx.device.createBuffer({
    size: totalBytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const encoder = ctx.device.createCommandEncoder();
  encoder.copyTextureToBuffer(
    { texture },
    { buffer: staging, bytesPerRow: paddedRow, rowsPerImage: height },
    { width, height, depthOrArrayLayers: 1 },
  );
  ctx.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ, 0, totalBytes);
  const mapped = new Uint8Array(staging.getMappedRange(0, totalBytes));
  const rgba = new Uint8Array(rowBytes * height);
  const isBgra = texture.format === 'bgra8unorm' || texture.format === 'bgra8unorm-srgb';
  for (let y = 0; y < height; y++) {
    const srcOff = y * paddedRow;
    const dstOff = y * rowBytes;
    if (isBgra) {
      for (let x = 0; x < width; x++) {
        rgba[dstOff + x * 4 + 0] = mapped[srcOff + x * 4 + 2];
        rgba[dstOff + x * 4 + 1] = mapped[srcOff + x * 4 + 1];
        rgba[dstOff + x * 4 + 2] = mapped[srcOff + x * 4 + 0];
        rgba[dstOff + x * 4 + 3] = mapped[srcOff + x * 4 + 3];
      }
    } else {
      rgba.set(mapped.subarray(srcOff, srcOff + rowBytes), dstOff);
    }
  }
  staging.unmap();
  staging.destroy();
  ctx.checkErrors();
  return { width, height, rgba };
}
