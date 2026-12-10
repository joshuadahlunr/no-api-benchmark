// Hand-written JavaScript/TypeScript WebGPU subset backend (drawcalls, binding_changes, sponza).
// Isolates C++/wasm64/Emscripten binding overhead (webgpu-dawn-chrome) from direct V8 navigator.gpu
// calls while running identical Slang-compiled WGSL shaders and bind-group layouts.

import {
  bistroCullCpu,
  BINDING_TEXTURE_SIZE,
  bindingPipelineOf,
  bindingTextureOf,
  INDIRECT_CMD_BYTES,
  INDICES_PER_DRAW,
  type LoadedRasterScene,
  loadPreparedScene,
  makeBindingTexture,
  makeDrawcallsIndirect,
  makeDrawcallsIndices,
  makeDrawcallsObjects,
  makeDrawcallsSpacedObjects,
  makeDrawcallsVertices,
  mipCount,
  OBJECT_BYTES,
  parseBindingChanges,
  parseDrawcalls,
  VERTICES_PER_DRAW,
  vkFormatToWebGPU,
} from '../../harness/data.ts';
import { type FrameResult, type GpuSample, type Image, type Params, type Test, Unsupported } from '../../harness/types.ts';
import { alignUp, Frames, readTextureRgba8, type WebGPUContext } from '../../harness/wgpu.ts';
import * as wgsl from '../../../../build-js/shaders/wgsl.ts';

function uploadBuffer(ctx: WebGPUContext, bytes: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
  const size = alignUp(Math.max(4, bytes.byteLength), 4);
  const buf = ctx.device.createBuffer({
    size,
    usage: usage | GPUBufferUsage.COPY_DST,
  });
  ctx.queue.writeBuffer(buf, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return buf;
}

// ---------------------------------------------------------------------------
// drawcalls
// ---------------------------------------------------------------------------

export function createDrawcallsTest(ctx: WebGPUContext, params: Params): Test {
  const cfg = parseDrawcalls(params);
  if (cfg.variant === 'push') {
    throw new Unsupported('core WebGPU has no push constants; its per-draw data is a dynamic offset (variant native)');
  }
  const isDynamic = cfg.variant === 'native';
  const isIndirect = cfg.variant === 'indirect';
  if (isIndirect && !ctx.device.features.has('indirect-first-instance')) {
    throw new Unsupported('device lacks indirect-first-instance');
  }

  const vertices = uploadBuffer(ctx, makeDrawcallsVertices(cfg), GPUBufferUsage.VERTEX);
  const indices = uploadBuffer(ctx, makeDrawcallsIndices(), GPUBufferUsage.INDEX);
  const objectStride = isDynamic
    ? alignUp(OBJECT_BYTES, ctx.device.limits.minUniformBufferOffsetAlignment)
    : OBJECT_BYTES;
  const objects = isDynamic
    ? uploadBuffer(ctx, makeDrawcallsSpacedObjects(cfg, objectStride), GPUBufferUsage.UNIFORM)
    : uploadBuffer(ctx, makeDrawcallsObjects(cfg), GPUBufferUsage.STORAGE);
  const indirect = isIndirect
    ? uploadBuffer(ctx, makeDrawcallsIndirect(cfg), GPUBufferUsage.INDIRECT)
    : null;

  const bgl = ctx.device.createBindGroupLayout({
    entries: [
      isDynamic
        ? {
            binding: 1,
            visibility: GPUShaderStage.VERTEX,
            buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: OBJECT_BYTES },
          }
        : {
            binding: 0,
            visibility: GPUShaderStage.VERTEX,
            buffer: { type: 'read-only-storage' },
          },
    ],
  });
  const bindGroup = ctx.device.createBindGroup({
    layout: bgl,
    entries: [
      {
        binding: isDynamic ? 1 : 0,
        resource: isDynamic ? { buffer: objects, size: OBJECT_BYTES } : { buffer: objects },
      },
    ],
  });
  const pipelineLayout = ctx.device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const vs = ctx.device.createShaderModule({
    code: isDynamic ? wgsl.drawcalls_vs_dynamic : wgsl.drawcalls_vs_instance,
  });
  const fs = ctx.device.createShaderModule({ code: wgsl.drawcalls_fs });
  const pipeline = ctx.device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: {
      module: vs,
      buffers: [
        {
          arrayStride: 8,
          stepMode: 'vertex',
          attributes: [{ format: 'float32x2', offset: 0, shaderLocation: 0 }],
        },
      ],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    fragment: { module: fs, targets: [{ format: 'rgba8unorm' }] },
  });

  const target = ctx.device.createTexture({
    size: { width: cfg.width, height: cfg.height },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const targetView = target.createView();
  const frames = new Frames(ctx);
  // Preallocated typed array avoids per-draw JS Array allocations in setBindGroup
  const dynOffset = new Uint32Array(1);
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      await frames.acquire(index, gpu);

      const t0 = performance.now();
      const encoder = frames.begin();
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          { view: targetView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        ],
        timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
      });
      pass.setPipeline(pipeline);
      pass.setVertexBuffer(0, vertices);
      pass.setIndexBuffer(indices, 'uint32');

      const n = cfg.draws;
      if (isDynamic) {
        for (let i = 0; i < n; i++) {
          dynOffset[0] = i * objectStride;
          pass.setBindGroup(0, bindGroup, dynOffset, 0, 1);
          pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, 0);
        }
      } else if (isIndirect && indirect) {
        pass.setBindGroup(0, bindGroup);
        for (let i = 0; i < n; i++) {
          pass.drawIndexedIndirect(indirect, i * INDIRECT_CMD_BYTES);
        }
      } else {
        pass.setBindGroup(0, bindGroup);
        for (let i = 0; i < n; i++) {
          pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, i);
        }
      }

      pass.end();
      frames.submit();
      const cpu_ns = (performance.now() - t0) * 1e6;
      frames.submitted();
      return { cpu_ns, gpu };
    },
    drain: () => frames.drain(),
    readback: () => readTextureRgba8(ctx, target, cfg.width, cfg.height),
    destroy() {
      frames.destroy();
      target.destroy();
      vertices.destroy();
      indices.destroy();
      objects.destroy();
      indirect?.destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// binding_changes
// ---------------------------------------------------------------------------

export function createBindingChangesTest(ctx: WebGPUContext, params: Params): Test {
  const cfg = parseBindingChanges(params);
  const g = cfg.grid;
  const vertices = uploadBuffer(ctx, makeDrawcallsVertices(g), GPUBufferUsage.VERTEX);
  const indices = uploadBuffer(ctx, makeDrawcallsIndices(), GPUBufferUsage.INDEX);
  const objects = uploadBuffer(ctx, makeDrawcallsObjects(g), GPUBufferUsage.STORAGE);

  const sampler = ctx.device.createSampler({
    magFilter: 'nearest',
    minFilter: 'nearest',
    mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
  });

  const target = ctx.device.createTexture({
    size: { width: g.width, height: g.height },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const targetView = target.createView();

  const objectLayout = ctx.device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'read-only-storage' },
      },
    ],
  });
  const texLayout = ctx.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  });
  const pipelineLayout = ctx.device.createPipelineLayout({ bindGroupLayouts: [objectLayout, texLayout] });
  const objectGroup = ctx.device.createBindGroup({
    layout: objectLayout,
    entries: [{ binding: 0, resource: { buffer: objects } }],
  });

  const textures: GPUTexture[] = [];
  const texGroups: GPUBindGroup[] = [];
  for (let t = 0; t < cfg.distinct; t++) {
    const tex = ctx.device.createTexture({
      size: { width: BINDING_TEXTURE_SIZE, height: BINDING_TEXTURE_SIZE },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const pixels = makeBindingTexture(t);
    ctx.queue.writeTexture(
      { texture: tex },
      pixels.buffer,
      { offset: pixels.byteOffset, bytesPerRow: BINDING_TEXTURE_SIZE * 4, rowsPerImage: BINDING_TEXTURE_SIZE },
      { width: BINDING_TEXTURE_SIZE, height: BINDING_TEXTURE_SIZE },
    );
    textures.push(tex);
    texGroups.push(
      ctx.device.createBindGroup({
        layout: texLayout,
        entries: [
          { binding: 0, resource: tex.createView() },
          { binding: 1, resource: sampler },
        ],
      }),
    );
  }

  const vs = ctx.device.createShaderModule({ code: wgsl.binding_changes_vs });
  const fs = ctx.device.createShaderModule({ code: wgsl.binding_changes_fs });
  const pipelines: GPURenderPipeline[] = [];
  for (let p = 0; p < cfg.distinct; p++) {
    pipelines.push(
      ctx.device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: {
          module: vs,
          buffers: [
            {
              arrayStride: 8,
              stepMode: 'vertex',
              attributes: [{ format: 'float32x2', offset: 0, shaderLocation: 0 }],
            },
          ],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        fragment: {
          module: fs,
          constants: { '0': p },
          targets: [{ format: 'rgba8unorm' }],
        },
      }),
    );
  }

  const frames = new Frames(ctx);
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      await frames.acquire(index, gpu);

      const t0 = performance.now();
      const encoder = frames.begin();
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          { view: targetView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        ],
        timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
      });
      pass.setBindGroup(0, objectGroup);
      pass.setVertexBuffer(0, vertices);
      pass.setIndexBuffer(indices, 'uint32');

      let boundPipeline = -1;
      let boundTexture = -1;
      const n = g.draws;
      for (let i = 0; i < n; i++) {
        const p = bindingPipelineOf(cfg, i);
        const t = bindingTextureOf(cfg, i);
        if (p !== boundPipeline) {
          pass.setPipeline(pipelines[p]);
          boundPipeline = p;
        }
        if (t !== boundTexture) {
          pass.setBindGroup(1, texGroups[t]);
          boundTexture = t;
        }
        pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, i);
      }
      pass.end();
      frames.submit();
      const cpu_ns = (performance.now() - t0) * 1e6;
      frames.submitted();
      return { cpu_ns, gpu };
    },
    drain: () => frames.drain(),
    readback: () => readTextureRgba8(ctx, target, g.width, g.height),
    destroy() {
      frames.destroy();
      for (const tex of textures) tex.destroy();
      target.destroy();
      vertices.destroy();
      indices.destroy();
      objects.destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// Sponza (& Bistro) forward PBR + shadow + sky + GTAO + 6-level Bloom + composite
// ---------------------------------------------------------------------------

const BLOOM_LEVELS = 6;
const MAX_ANISOTROPY = 4;

interface TargetTex {
  texture: GPUTexture;
  view: GPUTextureView;
}

export async function createRasterSceneTest(
  ctx: WebGPUContext,
  which: 'sponza' | 'bistro',
  params: Params,
): Promise<Test> {
  const { scene, bistroVariant } = await loadPreparedScene(which, params);
  const gpuDriven = which === 'bistro' && bistroVariant === 'gpu';
  const cpuCulled = which === 'bistro' && !gpuDriven;
  if (gpuDriven && !ctx.device.features.has('indirect-first-instance')) {
    throw new Unsupported('device lacks indirect-first-instance');
  }

  return buildWebGPURasterScene(ctx, scene, gpuDriven, cpuCulled);
}

function buildWebGPURasterScene(
  ctx: WebGPUContext,
  scene: LoadedRasterScene,
  gpuDriven: boolean,
  cpuCulled: boolean,
): Test {
  const ownedTextures: GPUTexture[] = [];
  const ownedBuffers: GPUBuffer[] = [];
  const trackTex = (t: GPUTexture) => { ownedTextures.push(t); return t; };
  const trackBuf = (b: GPUBuffer) => { ownedBuffers.push(b); return b; };

  const makeTarget = (w: number, h: number, format: GPUTextureFormat, usage: GPUTextureUsageFlags, mips = 1, samples = 1): TargetTex => {
    const texture = trackTex(ctx.device.createTexture({
      size: { width: w, height: h },
      format,
      usage,
      mipLevelCount: mips,
      sampleCount: samples,
    }));
    return { texture, view: texture.createView() };
  };

  const vertices = trackBuf(uploadBuffer(ctx, scene.verticesBytes, GPUBufferUsage.VERTEX));
  const indices = trackBuf(uploadBuffer(ctx, scene.indicesBytes, GPUBufferUsage.INDEX));
  const constants = trackBuf(uploadBuffer(ctx, scene.constantsBytes, GPUBufferUsage.UNIFORM));

  const matStride = alignUp(64, ctx.device.limits.minUniformBufferOffsetAlignment);
  const spacedMats = new Uint8Array(matStride * scene.materialsCount);
  for (let i = 0; i < scene.materialsCount; i++) {
    spacedMats.set(scene.materialsBytes.subarray(i * 64, (i + 1) * 64), i * matStride);
  }
  const materials = trackBuf(uploadBuffer(ctx, spacedMats, GPUBufferUsage.UNIFORM));

  const shadowSampler = ctx.device.createSampler({
    magFilter: 'nearest',
    minFilter: 'nearest',
    mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
  });
  const materialSampler = ctx.device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    addressModeW: 'repeat',
    lodMaxClamp: 32.0,
    maxAnisotropy: MAX_ANISOTROPY,
  });

  // Mipmap generator pipeline for uncompressed RGBA8 textures
  const mipgenLayout = ctx.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  });
  const mipgenPipeline = ctx.device.createRenderPipeline({
    layout: ctx.device.createPipelineLayout({ bindGroupLayouts: [mipgenLayout] }),
    vertex: { module: ctx.device.createShaderModule({ code: wgsl.mipgen_vs }) },
    primitive: { topology: 'triangle-list' },
    fragment: {
      module: ctx.device.createShaderModule({ code: wgsl.mipgen_fs }),
      targets: [{ format: 'rgba8unorm' }],
    },
  });
  const mipgenSampler = ctx.device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
  });

  const arraySourceUsage = gpuDriven ? GPUTextureUsage.COPY_SRC : 0;

  const uploadSceneTex = (
    tw: number,
    th: number,
    vkFormat: number,
    blockW: number,
    blockH: number,
    blockBytes: number,
    levels: Uint8Array[],
  ): TargetTex => {
    if (vkFormat !== 0) {
      const { format, feature } = vkFormatToWebGPU(vkFormat);
      if (feature && !ctx.device.features.has(feature)) {
        throw new Unsupported(`device cannot sample VkFormat ${vkFormat} (${feature})`);
      }
      const mips = levels.length;
      const target = makeTarget(tw, th, format, GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | arraySourceUsage, mips);
      const bw = blockW || 1;
      const bh = blockH || 1;
      const bb = blockBytes || 8;
      for (let m = 0; m < mips; m++) {
        const blocksX = Math.floor((Math.max(tw >>> m, 1) + bw - 1) / bw);
        const blocksY = Math.floor((Math.max(th >>> m, 1) + bh - 1) / bh);
        const lvl = levels[m];
        ctx.queue.writeTexture(
          { texture: target.texture, mipLevel: m },
          lvl.buffer,
          { offset: lvl.byteOffset, bytesPerRow: blocksX * bb, rowsPerImage: blocksY },
          { width: blocksX * bw, height: blocksY * bh, depthOrArrayLayers: 1 },
        );
      }
      return target;
    }

    const mips = mipCount(tw, th);
    const target = makeTarget(
      tw,
      th,
      'rgba8unorm',
      GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | arraySourceUsage,
      mips,
    );
    const lvl0 = levels[0];
    ctx.queue.writeTexture(
      { texture: target.texture, mipLevel: 0 },
      lvl0.buffer,
      { offset: lvl0.byteOffset, bytesPerRow: tw * 4, rowsPerImage: th },
      { width: tw, height: th, depthOrArrayLayers: 1 },
    );
    if (mips > 1) {
      const enc = ctx.device.createCommandEncoder();
      const views: GPUTextureView[] = [];
      for (let m = 0; m < mips; m++) views.push(target.texture.createView({ baseMipLevel: m, mipLevelCount: 1 }));
      for (let m = 1; m < mips; m++) {
        const bg = ctx.device.createBindGroup({
          layout: mipgenLayout,
          entries: [
            { binding: 0, resource: views[m - 1] },
            { binding: 1, resource: mipgenSampler },
          ],
        });
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: views[m], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
        });
        pass.setPipeline(mipgenPipeline);
        pass.setBindGroup(0, bg);
        pass.draw(3, 1, 0, 0);
        pass.end();
      }
      ctx.queue.submit([enc.finish()]);
    }
    return target;
  };

  const gpuTextures = scene.textures.map(t =>
    uploadSceneTex(t.width, t.height, t.vkFormat, t.blockWidth, t.blockHeight, t.blockBytes, t.levels),
  );
  const sky = uploadSceneTex(scene.skyWidth, scene.skyHeight, scene.skyVkFormat, 1, 1, 8, scene.skyLevels);

  const shadowColor = makeTarget(scene.shadowSize, scene.shadowSize, 'rgba8unorm', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING);
  const shadowDepth = makeTarget(scene.shadowSize, scene.shadowSize, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT);
  const color = makeTarget(scene.width, scene.height, 'rgba8unorm', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
  const depth = makeTarget(scene.width, scene.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT, 1, scene.samples);
  const hdrMsaa = scene.samples > 1
    ? makeTarget(scene.width, scene.height, 'rgba16float', GPUTextureUsage.RENDER_ATTACHMENT, 1, scene.samples)
    : null;
  const ambientMsaa = scene.samples > 1
    ? makeTarget(scene.width, scene.height, 'rgba16float', GPUTextureUsage.RENDER_ATTACHMENT, 1, scene.samples)
    : null;

  const postUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
  const hdr = makeTarget(scene.width, scene.height, 'rgba16float', postUsage);
  const ambient = makeTarget(scene.width, scene.height, 'rgba16float', postUsage);
  const ao = makeTarget(scene.width, scene.height, 'rgba8unorm', postUsage);
  const bloomSize: [number, number][] = [];
  const bloomDown: TargetTex[] = [];
  const bloomUp: TargetTex[] = [];
  for (let i = 0; i < BLOOM_LEVELS; i++) {
    const bw = Math.max(scene.width >>> (i + 1), 1);
    const bh = Math.max(scene.height >>> (i + 1), 1);
    bloomSize.push([bw, bh]);
    bloomDown.push(makeTarget(bw, bh, 'rgba16float', postUsage));
    if (i + 1 < BLOOM_LEVELS) bloomUp.push(makeTarget(bw, bh, 'rgba16float', postUsage));
  }

  const bothVis = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
  const frameBgl = ctx.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: bothVis, buffer: { type: 'uniform', minBindingSize: 512 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    ],
  });
  const materialBgl = ctx.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    ],
  });
  const shadowBgl = ctx.device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: bothVis, buffer: { type: 'uniform', minBindingSize: 512 } }],
  });

  const mainLayout = ctx.device.createPipelineLayout({ bindGroupLayouts: [frameBgl, materialBgl] });
  const shadowLayout = ctx.device.createPipelineLayout({ bindGroupLayouts: [shadowBgl] });
  const skyLayout = ctx.device.createPipelineLayout({ bindGroupLayouts: [frameBgl] });

  const frameGroup = ctx.device.createBindGroup({
    layout: frameBgl,
    entries: [
      { binding: 0, resource: { buffer: constants, size: 512 } },
      { binding: 1, resource: shadowColor.view },
      { binding: 2, resource: shadowSampler },
      { binding: 3, resource: materialSampler },
      { binding: 4, resource: sky.view },
    ],
  });
  const shadowGroup = ctx.device.createBindGroup({
    layout: shadowBgl,
    entries: [{ binding: 0, resource: { buffer: constants, size: 512 } }],
  });

  const matDv = new DataView(scene.materialsBytes.buffer, scene.materialsBytes.byteOffset, scene.materialsBytes.byteLength);
  const materialGroups: GPUBindGroup[] = [];
  for (let m = 0; m < scene.materialsCount; m++) {
    const mOff = m * 64;
    const baseTex = matDv.getUint32(mOff + 16, true);
    const normTex = matDv.getUint32(mOff + 20, true);
    const mrTex = matDv.getUint32(mOff + 24, true);
    const emTex = matDv.getUint32(mOff + 44, true);
    materialGroups.push(
      ctx.device.createBindGroup({
        layout: materialBgl,
        entries: [
          { binding: 0, resource: { buffer: materials, offset: m * matStride, size: 64 } },
          { binding: 1, resource: gpuTextures[baseTex].view },
          { binding: 2, resource: gpuTextures[normTex].view },
          { binding: 3, resource: gpuTextures[mrTex].view },
          { binding: 4, resource: gpuTextures[emTex].view },
        ],
      }),
    );
  }

  const makeScenePipeline = (
    layout: GPUPipelineLayout,
    vsCode: string,
    fsCode: string,
    verts: 'full' | 'position' | 'none',
    colorFormat: GPUTextureFormat,
    depthMode: 'write' | 'sky' | 'none',
    samples = 1,
    colorTargets = 1,
  ): GPURenderPipeline => {
    const attrs: GPUVertexAttribute[] = [
      { format: 'float32x3', offset: 0, shaderLocation: 0 },
      { format: 'float32x3', offset: 12, shaderLocation: 1 },
      { format: 'float32x4', offset: 24, shaderLocation: 2 },
      { format: 'float32x2', offset: 40, shaderLocation: 3 },
    ];
    return ctx.device.createRenderPipeline({
      layout,
      vertex: {
        module: ctx.device.createShaderModule({ code: vsCode }),
        buffers:
          verts === 'none'
            ? []
            : [
                {
                  arrayStride: 48,
                  stepMode: 'vertex',
                  attributes: verts === 'full' ? attrs : [attrs[0]],
                },
              ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil:
        depthMode === 'none'
          ? undefined
          : {
              format: 'depth32float',
              depthWriteEnabled: depthMode === 'write',
              depthCompare: depthMode === 'sky' ? 'less-equal' : 'less',
            },
      multisample: { count: samples },
      fragment: {
        module: ctx.device.createShaderModule({ code: fsCode }),
        targets: Array.from({ length: colorTargets }, () => ({ format: colorFormat })),
      },
    });
  };

  const shadowPipeline = makeScenePipeline(shadowLayout, wgsl.sponza_vs_shadow, wgsl.sponza_fs_shadow, 'position', 'rgba8unorm', 'write', 1, 1);
  const opaquePipeline = makeScenePipeline(mainLayout, wgsl.sponza_vs, wgsl.sponza_fs_opaque, 'full', 'rgba16float', 'write', scene.samples, 2);
  const maskedPipeline = makeScenePipeline(mainLayout, wgsl.sponza_vs, wgsl.sponza_fs_masked, 'full', 'rgba16float', 'write', scene.samples, 2);
  const skyPipeline = makeScenePipeline(skyLayout, wgsl.sponza_vs_fullscreen, wgsl.sponza_fs_sky, 'none', 'rgba16float', 'sky', scene.samples, 2);

  // Post-process chain: GTAO -> 6 bloom down -> 5 bloom up -> composite
  const postBgl = ctx.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 512 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 16 } },
    ],
  });
  const postLayout = ctx.device.createPipelineLayout({ bindGroupLayouts: [postBgl] });
  const postSampler = ctx.device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
  });
  const gtaoPipeline = makeScenePipeline(postLayout, wgsl.post_vs, wgsl.post_fs_gtao, 'none', 'rgba8unorm', 'none');
  const downPipeline = makeScenePipeline(postLayout, wgsl.post_vs, wgsl.post_fs_bloom_down, 'none', 'rgba16float', 'none');
  const upPipeline = makeScenePipeline(postLayout, wgsl.post_vs, wgsl.post_fs_bloom_up, 'none', 'rgba16float', 'none');
  const compositePipeline = makeScenePipeline(postLayout, wgsl.post_vs, wgsl.post_fs_composite, 'none', 'rgba8unorm', 'none');

  interface PlannedPost {
    pipeline: GPURenderPipeline;
    inputs: (GPUTextureView | null)[];
    target: GPUTextureView;
    params: [number, number, number, number];
  }
  const planned: PlannedPost[] = [];
  planned.push({ pipeline: gtaoPipeline, inputs: [ambient.view], target: ao.view, params: [0, 0, scene.width, scene.height] });
  for (let i = 0; i < BLOOM_LEVELS; i++) {
    const sw = i > 0 ? bloomSize[i - 1][0] : scene.width;
    const sh = i > 0 ? bloomSize[i - 1][1] : scene.height;
    planned.push({
      pipeline: downPipeline,
      inputs: [i > 0 ? bloomDown[i - 1].view : hdr.view],
      target: bloomDown[i].view,
      params: [1.0 / sw, 1.0 / sh, bloomSize[i][0], bloomSize[i][1]],
    });
  }
  for (let i = BLOOM_LEVELS - 2; i >= 0; i--) {
    const below = i + 2 < BLOOM_LEVELS ? bloomUp[i + 1] : bloomDown[i + 1];
    planned.push({
      pipeline: upPipeline,
      inputs: [bloomDown[i].view, below.view],
      target: bloomUp[i].view,
      params: [1.0 / bloomSize[i + 1][0], 1.0 / bloomSize[i + 1][1], bloomSize[i][0], bloomSize[i][1]],
    });
  }
  planned.push({
    pipeline: compositePipeline,
    inputs: [hdr.view, ambient.view, ao.view, bloomUp[0].view],
    target: color.view,
    params: [0, 0, scene.width, scene.height],
  });

  const postStride = alignUp(16, ctx.device.limits.minUniformBufferOffsetAlignment);
  const postParamsBytes = new Uint8Array(postStride * planned.length);
  const postParamsDv = new DataView(postParamsBytes.buffer);
  for (let i = 0; i < planned.length; i++) {
    const base = i * postStride;
    for (let k = 0; k < 4; k++) postParamsDv.setFloat32(base + k * 4, planned[i].params[k], true);
  }
  const postParamsBuf = trackBuf(uploadBuffer(ctx, postParamsBytes, GPUBufferUsage.UNIFORM));
  const postPasses = planned.map((p, i) => ({
    pipeline: p.pipeline,
    target: p.target,
    group: ctx.device.createBindGroup({
      layout: postBgl,
      entries: [
        { binding: 0, resource: { buffer: constants, size: 512 } },
        { binding: 1, resource: p.inputs[0] || sky.view },
        { binding: 2, resource: p.inputs[1] || sky.view },
        { binding: 3, resource: p.inputs[2] || sky.view },
        { binding: 4, resource: p.inputs[3] || sky.view },
        { binding: 5, resource: postSampler },
        { binding: 6, resource: { buffer: postParamsBuf, offset: i * postStride, size: 16 } },
      ],
    }),
  }));

  // Optional GPU-driven Bistro path (compute frustum culling + 12 texture_2d_array buckets)
  let cullPipeline: GPUComputePipeline | null = null;
  let cullGroup: GPUBindGroup | null = null;
  let cullGroups = 0;
  let gdOpaque: GPURenderPipeline | null = null;
  let gdMasked: GPURenderPipeline | null = null;
  let gdGroup: GPUBindGroup | null = null;
  let shadowArgs: GPUBuffer | null = null;
  let opaqueArgs: GPUBuffer | null = null;
  let maskedArgs: GPUBuffer | null = null;

  if (gpuDriven) {
    const BUCKETS = 12;
    const shapeMap = new Map<string, { w: number; h: number; mips: number; format: GPUTextureFormat; members: number[] }>();
    for (let i = 0; i < gpuTextures.length; i++) {
      const t = gpuTextures[i].texture;
      const key = `${t.width}:${t.height}:${t.mipLevelCount}:${t.format}`;
      let entry = shapeMap.get(key);
      if (!entry) {
        entry = { w: t.width, h: t.height, mips: t.mipLevelCount, format: t.format, members: [] };
        shapeMap.set(key, entry);
      }
      entry.members.push(i);
    }
    if (shapeMap.size > BUCKETS) {
      throw new Unsupported(`scene needs ${shapeMap.size} texture arrays; shader supports ${BUCKETS}`);
    }
    const slots = new Uint32Array(gpuTextures.length);
    const bucketViews: GPUTextureView[] = [];
    const copyEnc = ctx.device.createCommandEncoder();
    let bucketIdx = 0;
    for (const shape of shapeMap.values()) {
      const arrTex = trackTex(ctx.device.createTexture({
        size: { width: shape.w, height: shape.h, depthOrArrayLayers: shape.members.length },
        format: shape.format,
        mipLevelCount: shape.mips,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      }));
      bucketViews.push(arrTex.createView({ dimension: '2d-array' }));
      const isBc = shape.format.startsWith('bc');
      const block = isBc ? 4 : 1;
      for (let layer = 0; layer < shape.members.length; layer++) {
        const srcIdx = shape.members[layer];
        slots[srcIdx] = ((bucketIdx << 16) | layer) >>> 0;
        const srcTex = gpuTextures[srcIdx].texture;
        for (let m = 0; m < shape.mips; m++) {
          const cw = Math.floor((Math.max(shape.w >>> m, 1) + block - 1) / block) * block;
          const ch = Math.floor((Math.max(shape.h >>> m, 1) + block - 1) / block) * block;
          copyEnc.copyTextureToTexture(
            { texture: srcTex, mipLevel: m },
            { texture: arrTex, mipLevel: m, origin: { x: 0, y: 0, z: layer } },
            { width: cw, height: ch, depthOrArrayLayers: 1 },
          );
        }
      }
      bucketIdx++;
    }
    ctx.queue.submit([copyEnc.finish()]);
    while (bucketViews.length < BUCKETS) {
      const filler = makeTarget(1, 1, 'rgba8unorm', GPUTextureUsage.TEXTURE_BINDING);
      bucketViews.push(filler.texture.createView({ dimension: '2d-array' }));
    }

    const n = scene.draws.length;
    const drawMaterials = new Uint32Array(n);
    for (let i = 0; i < n; i++) drawMaterials[i] = scene.draws[i].material;
    const cullParamsArr = new Uint32Array([n, 0, 0, 0]);
    const gdMaterials = trackBuf(uploadBuffer(ctx, scene.materialsBytes, GPUBufferUsage.STORAGE));
    const drawMaterialsBuf = trackBuf(uploadBuffer(ctx, drawMaterials, GPUBufferUsage.STORAGE));
    const textureSlotsBuf = trackBuf(uploadBuffer(ctx, slots, GPUBufferUsage.STORAGE));
    const cullParamsBuf = trackBuf(uploadBuffer(ctx, cullParamsArr, GPUBufferUsage.UNIFORM));
    const cullDrawsBuf = trackBuf(uploadBuffer(ctx, scene.cullDrawsBytes, GPUBufferUsage.STORAGE));

    const argsUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT;
    shadowArgs = trackBuf(ctx.device.createBuffer({ size: Math.max(1, n) * INDIRECT_CMD_BYTES, usage: argsUsage }));
    opaqueArgs = trackBuf(ctx.device.createBuffer({ size: Math.max(1, scene.opaqueDraws) * INDIRECT_CMD_BYTES, usage: argsUsage }));
    maskedArgs = trackBuf(ctx.device.createBuffer({ size: Math.max(1, n - scene.opaqueDraws) * INDIRECT_CMD_BYTES, usage: argsUsage }));
    cullGroups = Math.ceil(n / 64);

    const gdBglEntries: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: bothVis, buffer: { type: 'uniform', minBindingSize: 512 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
    ];
    for (let k = 0; k < BUCKETS; k++) {
      gdBglEntries.push({
        binding: 7 + k,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: '2d-array' },
      });
    }
    gdBglEntries.push({
      binding: 7 + BUCKETS,
      visibility: GPUShaderStage.FRAGMENT,
      texture: { sampleType: 'float', viewDimension: '2d' },
    });
    const gdBgl = ctx.device.createBindGroupLayout({ entries: gdBglEntries });
    const gdLayout = ctx.device.createPipelineLayout({ bindGroupLayouts: [gdBgl] });
    gdGroup = ctx.device.createBindGroup({
      layout: gdBgl,
      entries: [
        { binding: 0, resource: { buffer: constants, size: 512 } },
        { binding: 1, resource: shadowColor.view },
        { binding: 2, resource: shadowSampler },
        { binding: 3, resource: materialSampler },
        { binding: 4, resource: { buffer: gdMaterials } },
        { binding: 5, resource: { buffer: drawMaterialsBuf } },
        { binding: 6, resource: { buffer: textureSlotsBuf } },
        ...bucketViews.map((v, k) => ({ binding: 7 + k, resource: v })),
        { binding: 7 + BUCKETS, resource: sky.view },
      ],
    });

    const cullBgl = ctx.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    cullPipeline = ctx.device.createComputePipeline({
      layout: ctx.device.createPipelineLayout({ bindGroupLayouts: [cullBgl] }),
      compute: { module: ctx.device.createShaderModule({ code: wgsl.bistro_cs_cull }) },
    });
    cullGroup = ctx.device.createBindGroup({
      layout: cullBgl,
      entries: [
        { binding: 0, resource: { buffer: constants, size: 512 } },
        { binding: 1, resource: { buffer: cullParamsBuf } },
        { binding: 2, resource: { buffer: cullDrawsBuf } },
        { binding: 3, resource: { buffer: shadowArgs } },
        { binding: 4, resource: { buffer: opaqueArgs } },
        { binding: 5, resource: { buffer: maskedArgs } },
      ],
    });
    gdOpaque = makeScenePipeline(gdLayout, wgsl.bistro_vs, wgsl.bistro_fs_opaque, 'full', 'rgba16float', 'write', scene.samples, 2);
    gdMasked = makeScenePipeline(gdLayout, wgsl.bistro_vs, wgsl.bistro_fs_masked, 'full', 'rgba16float', 'write', scene.samples, 2);
  }

  const shadowList: number[] = [];
  const mainList: number[] = [];
  for (let i = 0; i < scene.draws.length; i++) {
    shadowList.push(i);
    mainList.push(i);
  }

  const frames = new Frames(ctx);
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      await frames.acquire(index, gpu);

      const t0 = performance.now();
      if (cpuCulled) {
        bistroCullCpu(scene.constantsF32, scene.draws, shadowList, mainList);
      }

      const encoder = frames.begin();
      if (gpuDriven && cullPipeline && cullGroup) {
        const cull = encoder.beginComputePass({
          timestampWrites: frames.passTimestamps() as GPUComputePassTimestampWrites | undefined,
        });
        cull.setPipeline(cullPipeline);
        cull.setBindGroup(0, cullGroup);
        cull.dispatchWorkgroups(cullGroups, 1, 1);
        cull.end();
      }

      // 1. Shadow pass
      const sp = encoder.beginRenderPass({
        colorAttachments: [
          { view: shadowColor.view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 1, g: 1, b: 1, a: 1 } },
        ],
        depthStencilAttachment: {
          view: shadowDepth.view,
          depthLoadOp: 'clear',
          depthStoreOp: 'discard',
          depthClearValue: 1.0,
        },
        timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
      });
      sp.setPipeline(shadowPipeline);
      sp.setBindGroup(0, shadowGroup);
      sp.setVertexBuffer(0, vertices);
      sp.setIndexBuffer(indices, 'uint32');
      if (gpuDriven && shadowArgs) {
        const total = scene.draws.length;
        for (let i = 0; i < total; i++) sp.drawIndexedIndirect(shadowArgs, i * INDIRECT_CMD_BYTES);
      } else {
        for (let k = 0; k < shadowList.length; k++) {
          const d = scene.draws[shadowList[k]];
          sp.drawIndexed(d.indexCount, 1, d.firstIndex, d.vertexOffset, 0);
        }
      }
      sp.end();

      // 2. Main PBR + sky pass
      const mp = encoder.beginRenderPass({
        colorAttachments:
          scene.samples > 1 && hdrMsaa && ambientMsaa
            ? [
                { view: hdrMsaa.view, resolveTarget: hdr.view, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
                { view: ambientMsaa.view, resolveTarget: ambient.view, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
              ]
            : [
                { view: hdr.view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
                { view: ambient.view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
              ],
        depthStencilAttachment: {
          view: depth.view,
          depthLoadOp: 'clear',
          depthStoreOp: 'discard',
          depthClearValue: 1.0,
        },
        timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
      });
      mp.setPipeline(gpuDriven && gdOpaque ? gdOpaque : opaquePipeline);
      mp.setBindGroup(0, gpuDriven && gdGroup ? gdGroup : frameGroup);
      mp.setVertexBuffer(0, vertices);
      mp.setIndexBuffer(indices, 'uint32');

      if (gpuDriven && opaqueArgs && maskedArgs && gdMasked) {
        for (let i = 0; i < scene.opaqueDraws; i++) mp.drawIndexedIndirect(opaqueArgs, i * INDIRECT_CMD_BYTES);
        mp.setPipeline(gdMasked);
        const maskedCount = scene.draws.length - scene.opaqueDraws;
        for (let i = 0; i < maskedCount; i++) mp.drawIndexedIndirect(maskedArgs, i * INDIRECT_CMD_BYTES);
      } else {
        let boundMat = -1;
        let isMasked = false;
        for (let k = 0; k < mainList.length; k++) {
          const idx = mainList[k];
          const d = scene.draws[idx];
          if (!isMasked && idx >= scene.opaqueDraws) {
            mp.setPipeline(maskedPipeline);
            isMasked = true;
          }
          if (d.material !== boundMat) {
            mp.setBindGroup(1, materialGroups[d.material]);
            boundMat = d.material;
          }
          mp.drawIndexed(d.indexCount, 1, d.firstIndex, d.vertexOffset, 0);
        }
      }
      mp.setPipeline(skyPipeline);
      mp.setBindGroup(0, frameGroup);
      mp.draw(3, 1, 0, 0);
      mp.end();

      // 3. GTAO, Bloom down/up, Composite
      for (let p = 0; p < postPasses.length; p++) {
        const pp = postPasses[p];
        const rpass = encoder.beginRenderPass({
          colorAttachments: [
            { view: pp.target, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
          ],
          timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
        });
        rpass.setPipeline(pp.pipeline);
        rpass.setBindGroup(0, pp.group);
        rpass.draw(3, 1, 0, 0);
        rpass.end();
      }

      frames.submit();
      const cpu_ns = (performance.now() - t0) * 1e6;
      frames.submitted();
      return { cpu_ns, gpu };
    },
    drain: () => frames.drain(),
    readback: () => readTextureRgba8(ctx, color.texture, scene.width, scene.height),
    destroy() {
      frames.destroy();
      for (const t of ownedTextures) t.destroy();
      for (const b of ownedBuffers) b.destroy();
    },
  };
}
