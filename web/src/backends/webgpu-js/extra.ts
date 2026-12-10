// Remaining WebGPU JS backend tests:
//   postprocess, create_destroy, transfer, pipeline_create, and all 7 compute tests
//   (dispatch_chain, reduce, scan, sort, sgemm, cornell, gpt2).
// Mirrors backends/webgpu-dawn/{graphics,resources,compute}.cpp using the identical
// Slang-compiled WGSL shaders and explicit bind-group layouts.

import {
  buildComputePlan,
  COMPUTE_SLOTS,
  KernelId,
  makeCreateDestroyPattern,
  makeTransferPattern,
  parseCreateDestroy,
  parsePipelineCreate,
  parsePostprocess,
  parseTransfer,
  PIPELINE_COMPUTE_WORDS,
  PIPELINE_GRAPHICS_EDGE,
  pipelineSalt,
  postprocessFinalTarget,
} from '../../harness/data.ts';
import type { FrameResult, GpuSample, Image, Params, Test } from '../../harness/types.ts';
import {
  alignUp,
  Frames,
  readBufferBytes,
  readTextureRgba8,
  type WebGPUContext,
  wordsImage,
} from '../../harness/wgpu.ts';
import * as wgsl from '../../../../build-js/shaders/wgsl.ts';

function uploadBuf(ctx: WebGPUContext, bytes: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
  const size = alignUp(Math.max(4, bytes.byteLength), 4);
  const buf = ctx.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
  ctx.queue.writeBuffer(buf, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return buf;
}

// ---------------------------------------------------------------------------
// postprocess
// ---------------------------------------------------------------------------

export function createPostprocessTest(ctx: WebGPUContext, params: Params): Test {
  const cfg = parsePostprocess(params);
  const usage =
    GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
  const targets = [
    ctx.device.createTexture({ size: { width: cfg.width, height: cfg.height }, format: 'rgba8unorm', usage }),
    ctx.device.createTexture({ size: { width: cfg.width, height: cfg.height }, format: 'rgba8unorm', usage }),
  ];
  const views = [targets[0].createView(), targets[1].createView()];
  const sampler = ctx.device.createSampler({
    magFilter: 'nearest',
    minFilter: 'nearest',
    mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
  });
  const texBgl = ctx.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  });
  const emptyLayout = ctx.device.createPipelineLayout({ bindGroupLayouts: [] });
  const stepLayout = ctx.device.createPipelineLayout({ bindGroupLayouts: [texBgl] });
  const groups = [
    ctx.device.createBindGroup({
      layout: texBgl,
      entries: [
        { binding: 0, resource: views[0] },
        { binding: 1, resource: sampler },
      ],
    }),
    ctx.device.createBindGroup({
      layout: texBgl,
      entries: [
        { binding: 0, resource: views[1] },
        { binding: 1, resource: sampler },
      ],
    }),
  ];

  const vs = ctx.device.createShaderModule({ code: wgsl.postprocess_vs });
  const fsPattern = ctx.device.createShaderModule({ code: wgsl.postprocess_fs_pattern });
  const fsStep = ctx.device.createShaderModule({ code: wgsl.postprocess_fs_step });
  const patternPipe = ctx.device.createRenderPipeline({
    layout: emptyLayout,
    vertex: { module: vs },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    fragment: { module: fsPattern, targets: [{ format: 'rgba8unorm' }] },
  });
  const stepPipe = ctx.device.createRenderPipeline({
    layout: stepLayout,
    vertex: { module: vs },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    fragment: { module: fsStep, targets: [{ format: 'rgba8unorm' }] },
  });

  const frames = new Frames(ctx);
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      await frames.acquire(index, gpu);

      const t0 = performance.now();
      const encoder = frames.begin();
      for (let p = 0; p < cfg.passes; p++) {
        const dst = p % 2;
        const src = 1 - dst;
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            { view: views[dst], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
          ],
          timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
        });
        if (p === 0) {
          pass.setPipeline(patternPipe);
        } else {
          pass.setPipeline(stepPipe);
          pass.setBindGroup(0, groups[src]);
        }
        pass.draw(3, 1, 0, 0);
        pass.end();
      }
      frames.submit();
      const cpu_ns = (performance.now() - t0) * 1e6;
      frames.submitted();
      return { cpu_ns, gpu };
    },
    drain: () => frames.drain(),
    readback: () => readTextureRgba8(ctx, targets[postprocessFinalTarget(cfg)], cfg.width, cfg.height),
    destroy() {
      frames.destroy();
      targets[0].destroy();
      targets[1].destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// create_destroy
// ---------------------------------------------------------------------------

export function createCreateDestroyTest(ctx: WebGPUContext, params: Params): Test {
  const cfg = parseCreateDestroy(params);
  const bufUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const texUsage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
  const slots: (Promise<void> | null)[] = [null, null];

  return {
    async frame(index: number): Promise<FrameResult> {
      const slot = index % 2;
      if (slots[slot]) {
        await slots[slot];
        slots[slot] = null;
      }
      const t0 = performance.now();
      if (cfg.texture) {
        const list: GPUTexture[] = new Array(cfg.count);
        for (let i = 0; i < cfg.count; i++) {
          const t = ctx.device.createTexture({
            size: { width: cfg.edge, height: cfg.edge },
            format: 'rgba8unorm',
            usage: texUsage,
          });
          t.createView();
          list[i] = t;
        }
        for (let i = 0; i < cfg.count; i++) list[i].destroy();
      } else {
        const list: GPUBuffer[] = new Array(cfg.count);
        for (let i = 0; i < cfg.count; i++) {
          list[i] = ctx.device.createBuffer({ size: cfg.bytes, usage: bufUsage });
        }
        for (let i = 0; i < cfg.count; i++) list[i].destroy();
      }
      ctx.queue.submit([]);
      const cpu_ns = (performance.now() - t0) * 1e6;
      slots[slot] = ctx.queue.onSubmittedWorkDone();
      return { cpu_ns, gpu: [] };
    },
    async drain(): Promise<GpuSample[]> {
      for (let i = 0; i < slots.length; i++) {
        if (slots[i]) {
          await slots[i];
          slots[i] = null;
        }
      }
      return [];
    },
    async readback(): Promise<Image> {
      const data = makeCreateDestroyPattern(cfg);
      if (cfg.texture) {
        const tex = ctx.device.createTexture({
          size: { width: cfg.edge, height: cfg.edge },
          format: 'rgba8unorm',
          usage: texUsage,
        });
        ctx.queue.writeTexture(
          { texture: tex },
          data.buffer,
          { offset: data.byteOffset, bytesPerRow: cfg.edge * 4, rowsPerImage: cfg.edge },
          { width: cfg.edge, height: cfg.edge },
        );
        const img = await readTextureRgba8(ctx, tex, cfg.edge, cfg.edge);
        tex.destroy();
        return wordsImage(img.rgba);
      }
      const buf = uploadBuf(ctx, data, bufUsage);
      const out = await readBufferBytes(ctx, buf, cfg.bytes);
      buf.destroy();
      return wordsImage(out);
    },
    destroy() {},
  };
}

// ---------------------------------------------------------------------------
// transfer
// ---------------------------------------------------------------------------

export async function createTransferTest(ctx: WebGPUContext, params: Params): Promise<Test> {
  const cfg = parseTransfer(params);
  const host = makeTransferPattern(cfg);
  const bufUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  let deviceBuf: GPUBuffer;
  let staging: GPUBuffer;

  if (cfg.upload) {
    deviceBuf = ctx.device.createBuffer({ size: cfg.bytes, usage: bufUsage });
    staging = ctx.device.createBuffer({
      size: cfg.bytes,
      usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
    });
  } else {
    deviceBuf = uploadBuf(ctx, host, bufUsage);
    host.fill(0);
    staging = ctx.device.createBuffer({
      size: cfg.bytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }
  ctx.queue.submit([]);
  await ctx.queue.onSubmittedWorkDone();
  ctx.checkErrors();

  return {
    async frame(): Promise<FrameResult> {
      const t0 = performance.now();
      if (cfg.upload) {
        await staging.mapAsync(GPUMapMode.WRITE, 0, cfg.bytes);
        new Uint8Array(staging.getMappedRange(0, cfg.bytes)).set(host);
        staging.unmap();
        const enc = ctx.device.createCommandEncoder();
        enc.copyBufferToBuffer(staging, 0, deviceBuf, 0, cfg.bytes);
        ctx.queue.submit([enc.finish()]);
        await ctx.queue.onSubmittedWorkDone();
      } else {
        const enc = ctx.device.createCommandEncoder();
        enc.copyBufferToBuffer(deviceBuf, 0, staging, 0, cfg.bytes);
        ctx.queue.submit([enc.finish()]);
        await staging.mapAsync(GPUMapMode.READ, 0, cfg.bytes);
        host.set(new Uint8Array(staging.getMappedRange(0, cfg.bytes)));
        staging.unmap();
      }
      return { cpu_ns: (performance.now() - t0) * 1e6, gpu: [] };
    },
    async drain(): Promise<GpuSample[]> {
      await ctx.queue.onSubmittedWorkDone();
      return [];
    },
    async readback(): Promise<Image> {
      ctx.checkErrors();
      if (!cfg.upload) return wordsImage(host);
      const out = await readBufferBytes(ctx, deviceBuf, cfg.bytes);
      return wordsImage(out);
    },
    destroy() {
      deviceBuf.destroy();
      staging.destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// pipeline_create
// ---------------------------------------------------------------------------

export function createPipelineCreateTest(ctx: WebGPUContext, params: Params): Test {
  const cfg = parsePipelineCreate(params);
  const groupLayout = ctx.device.createBindGroupLayout({
    entries: cfg.graphics
      ? []
      : [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }],
  });
  const pipelineLayout = ctx.device.createPipelineLayout({ bindGroupLayouts: [groupLayout] });

  const createCompute = (salt: number): GPUComputePipeline => {
    const mod = ctx.device.createShaderModule({ code: wgsl.pipeline_create_cs });
    return ctx.device.createComputePipeline({
      layout: pipelineLayout,
      compute: { module: mod, constants: { '0': salt } },
    });
  };
  const createGraphics = (salt: number): GPURenderPipeline => {
    const vs = ctx.device.createShaderModule({ code: wgsl.pipeline_create_vs });
    const fs = ctx.device.createShaderModule({ code: wgsl.pipeline_create_fs });
    return ctx.device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: { module: vs },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      fragment: {
        module: fs,
        constants: { '0': salt },
        targets: [{ format: 'rgba8unorm' }],
      },
    });
  };

  let sink: GPUComputePipeline | GPURenderPipeline | null = null;

  return {
    async frame(index: number): Promise<FrameResult> {
      const salt = pipelineSalt(cfg, index);
      const t0 = performance.now();
      sink = cfg.graphics ? createGraphics(salt) : createCompute(salt);
      const cpu_ns = (performance.now() - t0) * 1e6;
      return { cpu_ns, gpu: [] };
    },
    async drain(): Promise<GpuSample[]> {
      void sink;
      sink = null;
      await ctx.queue.onSubmittedWorkDone();
      return [];
    },
    async readback(): Promise<Image> {
      const enc = ctx.device.createCommandEncoder();
      if (cfg.graphics) {
        const pipe = createGraphics(0);
        const target = ctx.device.createTexture({
          size: { width: PIPELINE_GRAPHICS_EDGE, height: PIPELINE_GRAPHICS_EDGE },
          format: 'rgba8unorm',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        const pass = enc.beginRenderPass({
          colorAttachments: [
            { view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
          ],
        });
        pass.setPipeline(pipe);
        pass.draw(3, 1, 0, 0);
        pass.end();
        ctx.queue.submit([enc.finish()]);
        const img = await readTextureRgba8(ctx, target, PIPELINE_GRAPHICS_EDGE, PIPELINE_GRAPHICS_EDGE);
        target.destroy();
        return img;
      }
      const pipe = createCompute(0);
      const buf = ctx.device.createBuffer({
        size: PIPELINE_COMPUTE_WORDS * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const group = ctx.device.createBindGroup({
        layout: groupLayout,
        entries: [{ binding: 0, resource: { buffer: buf } }],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(1, 1, 1);
      pass.end();
      ctx.queue.submit([enc.finish()]);
      const bytes = await readBufferBytes(ctx, buf, PIPELINE_COMPUTE_WORDS * 4);
      buf.destroy();
      return wordsImage(bytes);
    },
    destroy() {
      sink = null;
    },
  };
}

// ---------------------------------------------------------------------------
// Generic compute executor (dispatch_chain, reduce, scan, sort, sgemm, cornell, gpt2)
// ---------------------------------------------------------------------------

type SlotAccess = 0 | 1 | 2; // 0 = None, 1 = ReadOnlyStorage, 2 = Storage

function kernelSlots(k: KernelId): readonly [SlotAccess, SlotAccess, SlotAccess, SlotAccess] {
  switch (k) {
    case KernelId.ChainDependent:
    case KernelId.ChainIndependent:
      return [2, 0, 0, 0];
    case KernelId.ReducePartial:
    case KernelId.SortHistogram:
      return [1, 2, 0, 0];
    case KernelId.ReduceFinal:
      return [0, 1, 2, 0];
    case KernelId.ScanBlock:
      return [1, 2, 2, 0];
    case KernelId.ScanBlockInPlace:
      return [0, 2, 2, 0];
    case KernelId.ScanSums:
      return [0, 0, 2, 0];
    case KernelId.ScanAdd:
      return [0, 2, 1, 0];
    case KernelId.SortScatter:
      return [1, 1, 0, 2];
    case KernelId.Sgemm:
    case KernelId.PathTrace:
    case KernelId.GptLogits:
      return [1, 1, 2, 0];
    case KernelId.GptEmbed:
    case KernelId.GptLayerNorm:
    case KernelId.GptMatmul:
    case KernelId.GptMatvec:
      return [1, 1, 1, 2];
    case KernelId.GptAttention:
      return [1, 2, 0, 0];
  }
}

function kernelWgsl(k: KernelId): string {
  switch (k) {
    case KernelId.ChainDependent: return wgsl.kernel_chainDependent;
    case KernelId.ChainIndependent: return wgsl.kernel_chainIndependent;
    case KernelId.ReducePartial: return wgsl.kernel_reducePartial;
    case KernelId.ReduceFinal: return wgsl.kernel_reduceFinal;
    case KernelId.ScanBlock: return wgsl.kernel_scanBlock;
    case KernelId.ScanBlockInPlace: return wgsl.kernel_scanBlockInPlace;
    case KernelId.ScanSums: return wgsl.kernel_scanSums;
    case KernelId.ScanAdd: return wgsl.kernel_scanAdd;
    case KernelId.SortHistogram: return wgsl.kernel_sortHistogram;
    case KernelId.SortScatter: return wgsl.kernel_sortScatter;
    case KernelId.Sgemm: return wgsl.kernel_sgemm;
    case KernelId.PathTrace: return wgsl.kernel_pathTrace;
    case KernelId.GptEmbed: return wgsl.kernel_gptEmbed;
    case KernelId.GptLayerNorm: return wgsl.kernel_gptLayerNorm;
    case KernelId.GptMatmul: return wgsl.kernel_gptMatmul;
    case KernelId.GptMatvec: return wgsl.kernel_gptMatvec;
    case KernelId.GptAttention: return wgsl.kernel_gptAttention;
    case KernelId.GptLogits: return wgsl.kernel_gptLogits;
  }
}

export async function createComputeTest(
  ctx: WebGPUContext,
  test: string,
  params: Params,
): Promise<Test> {
  const plan = await buildComputePlan(test, params);
  const storageUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const buffers: GPUBuffer[] = plan.buffers.map((b) => {
    const size = alignUp(Math.max(16, b.bytes), 4);
    const buf = ctx.device.createBuffer({ size, usage: storageUsage });
    if (b.init && b.init.byteLength > 0) {
      ctx.queue.writeBuffer(buf, 0, b.init.buffer, b.init.byteOffset, b.init.byteLength);
    }
    return buf;
  });

  const paramsBgl = ctx.device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 },
      },
    ],
  });

  const layoutCache = new Map<string, { bgl: GPUBindGroupLayout; pl: GPUPipelineLayout }>();
  const layoutFor = (slots: readonly [SlotAccess, SlotAccess, SlotAccess, SlotAccess]) => {
    const key = slots.join(',');
    let pair = layoutCache.get(key);
    if (!pair) {
      const entries: GPUBindGroupLayoutEntry[] = [];
      for (let i = 0; i < COMPUTE_SLOTS; i++) {
        if (slots[i] === 0) continue;
        entries.push({
          binding: i,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: slots[i] === 1 ? 'read-only-storage' : 'storage' },
        });
      }
      const bgl = ctx.device.createBindGroupLayout({ entries });
      const pl = ctx.device.createPipelineLayout({ bindGroupLayouts: [bgl, paramsBgl] });
      pair = { bgl, pl };
      layoutCache.set(key, pair);
    }
    return pair;
  };

  const pipelines = new Map<KernelId, GPUComputePipeline>();
  for (const k of plan.kernels) {
    const { pl } = layoutFor(kernelSlots(k));
    const mod = ctx.device.createShaderModule({ code: kernelWgsl(k) });
    pipelines.set(
      k,
      ctx.device.createComputePipeline({
        layout: pl,
        compute: { module: mod },
      }),
    );
  }

  const stride = alignUp(16, ctx.device.limits.minUniformBufferOffsetAlignment);
  const paramsBytes = new Uint8Array(Math.max(stride, stride * plan.steps.length));
  const paramsDv = new DataView(paramsBytes.buffer);
  for (let i = 0; i < plan.steps.length; i++) {
    const base = i * stride;
    const p = plan.steps[i].params;
    for (let k = 0; k < 4; k++) paramsDv.setUint32(base + k * 4, p[k], true);
  }
  const paramsBuf = uploadBuf(ctx, paramsBytes, GPUBufferUsage.UNIFORM);
  const paramsGroup = ctx.device.createBindGroup({
    layout: paramsBgl,
    entries: [{ binding: 0, resource: { buffer: paramsBuf, size: 16 } }],
  });

  const groupCache = new Map<string, GPUBindGroup>();
  const stepPipelines: GPUComputePipeline[] = new Array(plan.steps.length);
  const stepGroups: GPUBindGroup[] = new Array(plan.steps.length);
  for (let i = 0; i < plan.steps.length; i++) {
    const s = plan.steps[i];
    const access = kernelSlots(s.kernel);
    const key = `${access.join(',')}|${s.slots.join(',')}`;
    let group = groupCache.get(key);
    if (!group) {
      const { bgl } = layoutFor(access);
      const entries: GPUBindGroupEntry[] = [];
      for (let slot = 0; slot < COMPUTE_SLOTS; slot++) {
        if (access[slot] === 0) continue;
        entries.push({ binding: slot, resource: { buffer: buffers[s.slots[slot]] } });
      }
      group = ctx.device.createBindGroup({ layout: bgl, entries });
      groupCache.set(key, group);
    }
    stepPipelines[i] = pipelines.get(s.kernel)!;
    stepGroups[i] = group;
  }

  const frames = new Frames(ctx);
  const dynOffset = new Uint32Array(1);
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      await frames.acquire(index, gpu);

      const t0 = performance.now();
      const encoder = frames.begin();
      const pass = encoder.beginComputePass({
        timestampWrites: frames.passTimestamps() as GPUComputePassTimestampWrites | undefined,
      });
      let boundPipe: GPUComputePipeline | null = null;
      let boundGroup: GPUBindGroup | null = null;
      const steps = plan.steps;
      for (let i = 0; i < steps.length; i++) {
        const p = stepPipelines[i];
        if (p !== boundPipe) {
          pass.setPipeline(p);
          boundPipe = p;
        }
        const g = stepGroups[i];
        if (g !== boundGroup) {
          pass.setBindGroup(0, g);
          boundGroup = g;
        }
        dynOffset[0] = i * stride;
        pass.setBindGroup(1, paramsGroup, dynOffset, 0, 1);
        pass.dispatchWorkgroups(steps[i].groupsX, steps[i].groupsY, 1);
      }
      pass.end();
      frames.submit();
      const cpu_ns = (performance.now() - t0) * 1e6;
      frames.submitted();
      return { cpu_ns, gpu };
    },
    drain: () => frames.drain(),
    async readback(): Promise<Image> {
      const bytes = await readBufferBytes(ctx, buffers[plan.result], plan.resultBytes);
      return wordsImage(bytes);
    },
    destroy() {
      frames.destroy();
      paramsBuf.destroy();
      for (const b of buffers) b.destroy();
    },
  };
}
