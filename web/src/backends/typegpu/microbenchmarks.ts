// Idiomatic TypeGPU 0.12.12 microbenchmark implementations:
//   drawcalls, binding_changes, postprocess, create_destroy, transfer, pipeline_create
//
// Follows Software Mansion's TypeGPU reference patterns (node_modules/typegpu/skills/typegpu/):
// - Typed schemas (d.struct, d.arrayOf, d.unstruct), tgpu.vertexLayout, tgpu.bindGroupLayout, tgpu.slot
// - 'use gpu' TypeScript shaders compiled by unplugin-typegpu
// - TgpuCommandEncoder / TgpuRenderPass / TgpuComputePass state tracking

import { d, std, tgpu, type TgpuBindGroup, type TgpuRenderPipeline, type TgpuRoot, type TgpuTexture } from 'typegpu';
import {
  BINDING_TEXTURE_SIZE,
  bindingPipelineOf,
  bindingTextureOf,
  INDIRECT_CMD_BYTES,
  INDICES_PER_DRAW,
  makeBindingTexture,
  makeCreateDestroyPattern,
  makeDrawcallsIndirect,
  makeDrawcallsIndices,
  makeDrawcallsObjects,
  makeDrawcallsVertices,
  makeTransferPattern,
  OBJECT_BYTES,
  parseBindingChanges,
  parseCreateDestroy,
  parseDrawcalls,
  parsePipelineCreate,
  parsePostprocess,
  parseTransfer,
  PIPELINE_COMPUTE_WORDS,
  PIPELINE_GRAPHICS_EDGE,
  pipelineSalt,
  postprocessFinalTarget,
  VERTICES_PER_DRAW,
} from '../../harness/data.ts';
import { type FrameResult, type GpuSample, type Image, type Params, type Test, Unsupported } from '../../harness/types.ts';
import { Frames, readBufferBytes, readTextureRgba8, type WebGPUContext, wordsImage } from '../../harness/wgpu.ts';

// ---------------------------------------------------------------------------
// Shared 'use gpu' helpers (shaders/common/nab_common.slang)
// ---------------------------------------------------------------------------

export const nabHashGpu = tgpu.fn([d.u32], d.u32)((x) => {
  'use gpu';
  let v = x + d.u32(0x9e3779b9);
  v = (v ^ (v >>> d.u32(16))) * d.u32(0x7feb352d);
  v = (v ^ (v >>> d.u32(15))) * d.u32(0x846ca68b);
  return v ^ (v >>> d.u32(16));
});

export const nabUnpackColorGpu = tgpu.fn([d.u32], d.vec4f)((c) => {
  'use gpu';
  return (
    d.vec4f(
      d.f32(c & d.u32(0xff)),
      d.f32((c >>> d.u32(8)) & d.u32(0xff)),
      d.f32((c >>> d.u32(16)) & d.u32(0xff)),
      d.f32(c >>> d.u32(24)),
    ) / d.f32(255)
  );
});

export const nabPackColorGpu = tgpu.fn([d.vec4f], d.u32)((c) => {
  'use gpu';
  const b = d.vec4u(std.round(std.saturate(c) * d.f32(255)));
  return b.x | (b.y << d.u32(8)) | (b.z << d.u32(16)) | (b.w << d.u32(24));
});

// ---------------------------------------------------------------------------
// Shared schemas & vertex layouts for drawcalls and binding_changes
// ---------------------------------------------------------------------------

const DrawcallsObject = d.struct({
  rect: d.vec4f,
  color: d.vec4u,
});

const QuadCornerLayout = tgpu.vertexLayout(d.arrayOf(d.vec2f));

// Per-object 32-byte layout (rect: float32x4, color: uint32x4) bound with 'instance' stepMode
const ObjectInstanceLayout = tgpu.vertexLayout(
  d.disarrayOf(
    d.unstruct({
      rect: d.float32x4,
      color: d.uint32x4,
    }),
  ),
  'instance',
);

const ObjectStorageLayout = tgpu.bindGroupLayout({
  objects: { storage: d.arrayOf(DrawcallsObject), access: 'readonly', visibility: ['vertex'] },
});

const vsObjectAttrib = tgpu.vertexFn({
  in: {
    corner: d.vec2f,
    rect: d.vec4f,
    color: d.vec4u,
  },
  out: {
    pos: d.builtin.position,
    color: d.interpolate('flat', d.u32),
  },
})((inp) => {
  'use gpu';
  return {
    pos: d.vec4f(inp.rect.xy + inp.corner * inp.rect.zw, d.f32(0), d.f32(1)),
    color: inp.color.x,
  };
});

const vsObjectStorage = tgpu.vertexFn({
  in: {
    corner: d.vec2f,
    iid: d.builtin.instanceIndex,
  },
  out: {
    pos: d.builtin.position,
    color: d.interpolate('flat', d.u32),
  },
})((inp) => {
  'use gpu';
  const obj = ObjectStorageLayout.$.objects[inp.iid];
  return {
    pos: d.vec4f(obj.rect.xy + inp.corner * obj.rect.zw, d.f32(0), d.f32(1)),
    color: obj.color.x,
  };
});

const fsDrawcalls = tgpu.fragmentFn({
  in: {
    color: d.interpolate('flat', d.u32),
  },
  out: d.vec4f,
})((inp) => {
  'use gpu';
  return nabUnpackColorGpu(inp.color);
});

// ---------------------------------------------------------------------------
// 1. drawcalls
// ---------------------------------------------------------------------------

export function createTypeGpuDrawcalls(root: TgpuRoot, ctx: WebGPUContext, params: Params): Test {
  const cfg = parseDrawcalls(params);

  const hasImmediates = root.enabledWgslLanguageFeatures.has('immediate_address_space');
  if (cfg.variant === 'push' && !hasImmediates) {
    throw new Unsupported('core WebGPU / TypeGPU lacks immediate_address_space on this browser/adapter');
  }
  if (cfg.variant === 'indirect' && !ctx.device.features.has('indirect-first-instance')) {
    throw new Unsupported('device lacks indirect-first-instance');
  }

  const vertData = makeDrawcallsVertices(cfg);
  const idxData = makeDrawcallsIndices();
  const objData = makeDrawcallsObjects(cfg);

  const vertexBuf = root.createBuffer(d.arrayOf(d.vec2f, cfg.draws * VERTICES_PER_DRAW)).$usage('vertex');
  vertexBuf.write(vertData.buffer as ArrayBuffer);

  const indexBuf = root.createBuffer(d.arrayOf(d.u32, INDICES_PER_DRAW)).$usage('index');
  indexBuf.write(idxData.buffer as ArrayBuffer);

  const target = root
    .createTexture({ size: [cfg.width, cfg.height], format: 'rgba8unorm' })
    .$usage('render');
  const rawTarget = root.unwrap(target);

  const isNative = cfg.variant === 'native';
  const isPush = cfg.variant === 'push';
  const isIndirect = cfg.variant === 'indirect';

  const objectInstanceBuf = isNative
    ? (() => {
        const b = root.createBuffer(ObjectInstanceLayout.schemaForCount(cfg.draws)).$usage('vertex');
        b.write(objData.buffer as ArrayBuffer);
        return b;
      })()
    : null;

  const objectStorageBuf = !isNative
    ? (() => {
        const b = root.createBuffer(d.arrayOf(DrawcallsObject, cfg.draws)).$usage('storage');
        b.write(objData.buffer as ArrayBuffer);
        return b;
      })()
    : null;

  const storageGroup = objectStorageBuf
    ? root.createBindGroup(ObjectStorageLayout, { objects: objectStorageBuf })
    : null;

  const indirectBuf = isIndirect
    ? (() => {
        const rawBytes = makeDrawcallsIndirect(cfg);
        const b = root.createBuffer(d.arrayOf(d.u32, cfg.draws * 5)).$usage('indirect');
        b.write(rawBytes.buffer as ArrayBuffer);
        return b;
      })()
    : null;

  const drawIdxImmediate = isPush ? tgpu['~unstable'].immediateVar(d.u32, 0) : null;
  const vsPush = drawIdxImmediate
    ? tgpu.vertexFn({
        in: { corner: d.vec2f },
        out: { pos: d.builtin.position, color: d.interpolate('flat', d.u32) },
      })((inp) => {
        'use gpu';
        const obj = ObjectStorageLayout.$.objects[drawIdxImmediate.$];
        return {
          pos: d.vec4f(obj.rect.xy + inp.corner * obj.rect.zw, d.f32(0), d.f32(1)),
          color: obj.color.x,
        };
      })
    : null;

  const pipeline = isNative
    ? root.createRenderPipeline({
        attribs: { corner: QuadCornerLayout.attrib, ...ObjectInstanceLayout.attrib },
        vertex: vsObjectAttrib,
        fragment: fsDrawcalls,
        targets: { format: 'rgba8unorm' },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      })
    : root.createRenderPipeline({
        attribs: { corner: QuadCornerLayout.attrib },
        vertex: vsPush || vsObjectStorage,
        fragment: fsDrawcalls,
        targets: { format: 'rgba8unorm' },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });

  pipeline.initSync();
  const frames = new Frames(ctx);
  const pushWord = new Uint32Array(1);
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      await frames.acquire(index, gpu);

      const t0 = performance.now();
      const rawEnc = frames.begin();
      const encoder = root.createCommandEncoder(rawEnc);
      const pass = encoder.beginRenderPass({
        colorAttachments: {
          view: target,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: [0, 0, 0, 0],
        },
        timestampWrites: frames.passTimestamps(),
      });

      pass.setPipeline(pipeline);
      pass.setVertexBuffer(QuadCornerLayout, vertexBuf);
      pass.setIndexBuffer(indexBuf, 'uint32');

      const n = cfg.draws;
      if (isNative && objectInstanceBuf) {
        for (let i = 0; i < n; i++) {
          pass.setVertexBuffer(ObjectInstanceLayout, objectInstanceBuf, i * OBJECT_BYTES, OBJECT_BYTES);
          pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, 0);
        }
      } else if (isPush && drawIdxImmediate && storageGroup) {
        pass.setBindGroup(storageGroup);
        for (let i = 0; i < n; i++) {
          pushWord[0] = i;
          pass.setImmediates(drawIdxImmediate, pushWord);
          pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, 0);
        }
      } else if (isIndirect && indirectBuf && storageGroup) {
        pass.setBindGroup(storageGroup);
        for (let i = 0; i < n; i++) {
          pass.drawIndexedIndirect(indirectBuf, i * INDIRECT_CMD_BYTES);
        }
      } else if (storageGroup) {
        pass.setBindGroup(storageGroup);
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
    readback: () => readTextureRgba8(ctx, rawTarget, cfg.width, cfg.height),
    destroy() {
      frames.destroy();
      target.destroy();
      vertexBuf.destroy();
      indexBuf.destroy();
      objectInstanceBuf?.destroy();
      objectStorageBuf?.destroy();
      indirectBuf?.destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// 2. binding_changes
// ---------------------------------------------------------------------------

const BindingTexLayout = tgpu.bindGroupLayout({
  tex: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
  samp: { sampler: 'filtering', visibility: ['fragment'] },
});

const pipelineIndexSlot = tgpu.slot<number>(0);

const fsBindingChanges = tgpu.fragmentFn({
  in: {
    color: d.interpolate('flat', d.u32),
  },
  out: d.vec4f,
})((inp) => {
  'use gpu';
  const texel =
    nabPackColorGpu(std.textureSample(BindingTexLayout.$.tex, BindingTexLayout.$.samp, d.vec2f(0.5, 0.5))) &
    d.u32(0x00ffffff);
  const pipe = nabHashGpu(d.u32(0x91000000) + d.u32(pipelineIndexSlot.$)) & d.u32(0x00ffffff);
  return nabUnpackColorGpu(inp.color ^ texel ^ pipe);
});

export function createTypeGpuBindingChanges(root: TgpuRoot, ctx: WebGPUContext, params: Params): Test {
  const cfg = parseBindingChanges(params);
  const g = cfg.grid;

  const vertexBuf = root.createBuffer(d.arrayOf(d.vec2f, g.draws * VERTICES_PER_DRAW)).$usage('vertex');
  vertexBuf.write(makeDrawcallsVertices(g).buffer as ArrayBuffer);

  const indexBuf = root.createBuffer(d.arrayOf(d.u32, INDICES_PER_DRAW)).$usage('index');
  indexBuf.write(makeDrawcallsIndices().buffer as ArrayBuffer);

  const objectBuf = root.createBuffer(d.arrayOf(DrawcallsObject, g.draws)).$usage('storage');
  objectBuf.write(makeDrawcallsObjects(g).buffer as ArrayBuffer);
  const objectGroup = root.createBindGroup(ObjectStorageLayout, { objects: objectBuf });

  const sampler = root.createSampler({
    magFilter: 'nearest',
    minFilter: 'nearest',
    mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
  });

  const target = root.createTexture({ size: [g.width, g.height], format: 'rgba8unorm' }).$usage('render');
  const rawTarget = root.unwrap(target);

  const textures: TgpuTexture[] = [];
  const texGroups: TgpuBindGroup[] = [];
  for (let t = 0; t < cfg.distinct; t++) {
    const tex = root
      .createTexture({ size: [BINDING_TEXTURE_SIZE, BINDING_TEXTURE_SIZE], format: 'rgba8unorm' })
      .$usage('sampled');
    tex.write(makeBindingTexture(t));
    textures.push(tex);
    texGroups.push(root.createBindGroup(BindingTexLayout, { tex, samp: sampler }));
  }

  const pipelines: TgpuRenderPipeline[] = [];
  for (let p = 0; p < cfg.distinct; p++) {
    const pipe = root.with(pipelineIndexSlot, p).createRenderPipeline({
      attribs: { corner: QuadCornerLayout.attrib },
      vertex: vsObjectStorage,
      fragment: fsBindingChanges,
      targets: { format: 'rgba8unorm' },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    pipe.initSync();
    pipelines.push(pipe);
  }

  const frames = new Frames(ctx);
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      await frames.acquire(index, gpu);

      const t0 = performance.now();
      const rawEnc = frames.begin();
      const encoder = root.createCommandEncoder(rawEnc);
      const pass = encoder.beginRenderPass({
        colorAttachments: { view: target, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] },
        timestampWrites: frames.passTimestamps(),
      });
      pass.setBindGroup(objectGroup);
      pass.setVertexBuffer(QuadCornerLayout, vertexBuf);
      pass.setIndexBuffer(indexBuf, 'uint32');

      let boundPipe = -1;
      let boundTex = -1;
      const n = g.draws;
      for (let i = 0; i < n; i++) {
        const p = bindingPipelineOf(cfg, i);
        const t = bindingTextureOf(cfg, i);
        if (p !== boundPipe) {
          pass.setPipeline(pipelines[p]);
          boundPipe = p;
        }
        if (t !== boundTex) {
          pass.setBindGroup(texGroups[t]);
          boundTex = t;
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
    readback: () => readTextureRgba8(ctx, rawTarget, g.width, g.height),
    destroy() {
      frames.destroy();
      for (const tex of textures) tex.destroy();
      target.destroy();
      vertexBuf.destroy();
      indexBuf.destroy();
      objectBuf.destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// 3. postprocess
// ---------------------------------------------------------------------------

const PostSourceLayout = tgpu.bindGroupLayout({
  source: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
  samp: { sampler: 'filtering', visibility: ['fragment'] },
});

const vsPostFullscreen = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex },
  out: { pos: d.builtin.position },
})((inp) => {
  'use gpu';
  const uv = d.vec2f(d.f32((inp.vid << d.u32(1)) & d.u32(2)), d.f32(inp.vid & d.u32(2)));
  return { pos: d.vec4f(uv * d.f32(2) - d.f32(1), d.f32(0), d.f32(1)) };
});

const fsPostPattern = tgpu.fragmentFn({
  in: { pos: d.builtin.position },
  out: d.vec4f,
})((inp) => {
  'use gpu';
  const x = d.u32(inp.pos.x);
  const y = d.u32(inp.pos.y);
  const r = (x * d.u32(7) + y * d.u32(13)) & d.u32(0xff);
  const g = (x ^ y) & d.u32(0xff);
  const b = (x + y * d.u32(3)) & d.u32(0xff);
  return nabUnpackColorGpu(r | (g << d.u32(8)) | (b << d.u32(16)) | d.u32(0xff000000));
});

const fsPostStep = tgpu.fragmentFn({
  in: { pos: d.builtin.position },
  out: d.vec4f,
})((inp) => {
  'use gpu';
  const dims = d.vec2f(std.textureDimensions(PostSourceLayout.$.source));
  const uv = inp.pos.xy / dims;
  const prev = std.textureSample(PostSourceLayout.$.source, PostSourceLayout.$.samp, uv);
  const c = nabPackColorGpu(prev);
  const r = ((c & d.u32(0xff)) + d.u32(1)) & d.u32(0xff);
  const g = (((c >>> d.u32(8)) & d.u32(0xff)) + d.u32(1)) & d.u32(0xff);
  const b = (((c >>> d.u32(16)) & d.u32(0xff)) + d.u32(1)) & d.u32(0xff);
  return nabUnpackColorGpu(r | (g << d.u32(8)) | (b << d.u32(16)) | (c & d.u32(0xff000000)));
});

export function createTypeGpuPostprocess(root: TgpuRoot, ctx: WebGPUContext, params: Params): Test {
  const cfg = parsePostprocess(params);
  const targets = [
    root.createTexture({ size: [cfg.width, cfg.height], format: 'rgba8unorm' }).$usage('render', 'sampled'),
    root.createTexture({ size: [cfg.width, cfg.height], format: 'rgba8unorm' }).$usage('render', 'sampled'),
  ];
  const sampler = root.createSampler({
    magFilter: 'nearest',
    minFilter: 'nearest',
    mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
  });
  const groups = [
    root.createBindGroup(PostSourceLayout, { source: targets[0], samp: sampler }),
    root.createBindGroup(PostSourceLayout, { source: targets[1], samp: sampler }),
  ];

  const patternPipe = root.createRenderPipeline({
    vertex: vsPostFullscreen,
    fragment: fsPostPattern,
    targets: { format: 'rgba8unorm' },
  });
  const stepPipe = root.createRenderPipeline({
    vertex: vsPostFullscreen,
    fragment: fsPostStep,
    targets: { format: 'rgba8unorm' },
  });
  patternPipe.initSync();
  stepPipe.initSync();

  const frames = new Frames(ctx);
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      await frames.acquire(index, gpu);

      const t0 = performance.now();
      const rawEnc = frames.begin();
      const encoder = root.createCommandEncoder(rawEnc);
      for (let p = 0; p < cfg.passes; p++) {
        const dst = p % 2;
        const src = 1 - dst;
        const pass = encoder.beginRenderPass({
          colorAttachments: { view: targets[dst], loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] },
          timestampWrites: frames.passTimestamps(),
        });
        if (p === 0) {
          pass.setPipeline(patternPipe);
        } else {
          pass.setPipeline(stepPipe);
          pass.setBindGroup(groups[src]);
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
    readback: () => readTextureRgba8(ctx, root.unwrap(targets[postprocessFinalTarget(cfg)]), cfg.width, cfg.height),
    destroy() {
      frames.destroy();
      targets[0].destroy();
      targets[1].destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// 4. create_destroy
// ---------------------------------------------------------------------------

export function createTypeGpuCreateDestroy(root: TgpuRoot, ctx: WebGPUContext, params: Params): Test {
  const cfg = parseCreateDestroy(params);
  const words = Math.floor(cfg.bytes / 4);
  const bufSchema = d.arrayOf(d.u32, Math.max(1, words));
  const buffers = new Array(cfg.count);
  const textures = new Array(cfg.count);

  return {
    frame(): FrameResult {
      const t0 = performance.now();
      if (cfg.texture) {
        for (let i = 0; i < cfg.count; i++) {
          const t = root.createTexture({ size: [cfg.edge, cfg.edge], format: 'rgba8unorm' }).$usage('sampled');
          root.unwrap(t);
          root.unwrap(t.createView());
          textures[i] = t;
        }
        for (let i = 0; i < cfg.count; i++) {
          textures[i].destroy();
          textures[i] = null;
        }
      } else {
        for (let i = 0; i < cfg.count; i++) {
          const b = root.createBuffer(bufSchema).$usage('storage');
          root.unwrap(b);
          buffers[i] = b;
        }
        for (let i = 0; i < cfg.count; i++) {
          buffers[i].destroy();
          buffers[i] = null;
        }
      }
      const cpu_ns = (performance.now() - t0) * 1e6;
      return { cpu_ns, gpu: [] };
    },
    async drain() {
      return [];
    },
    async readback(): Promise<Image> {
      const pattern = makeCreateDestroyPattern(cfg);
      if (cfg.texture) {
        const t = root.createTexture({ size: [cfg.edge, cfg.edge], format: 'rgba8unorm' }).$usage('sampled');
        t.write(pattern);
        const img = await readTextureRgba8(ctx, root.unwrap(t), cfg.edge, cfg.edge);
        t.destroy();
        return wordsImage(img.rgba);
      }
      const b = root.createBuffer(bufSchema).$usage('storage');
      b.write(pattern.buffer as ArrayBuffer);
      const out = await readBufferBytes(ctx, root.unwrap(b), cfg.bytes);
      b.destroy();
      return wordsImage(out);
    },
  };
}

// ---------------------------------------------------------------------------
// 5. transfer
// ---------------------------------------------------------------------------

export function createTypeGpuTransfer(root: TgpuRoot, ctx: WebGPUContext, params: Params): Test {
  const cfg = parseTransfer(params);
  const host = makeTransferPattern(cfg);
  const hostBuf = host.buffer as ArrayBuffer;
  const schema = d.arrayOf(d.u32, Math.floor(cfg.bytes / 4));
  const deviceBuf = root.createBuffer(schema).$usage('storage');
  const stagingBuf = !cfg.upload ? root.createBuffer(schema).$addFlags(GPUBufferUsage.MAP_READ) : null;

  if (!cfg.upload) {
    deviceBuf.write(hostBuf);
    host.fill(0);
  }
  root.unwrap(deviceBuf);
  if (stagingBuf) root.unwrap(stagingBuf);

  return {
    async frame(): Promise<FrameResult> {
      const t0 = performance.now();
      if (cfg.upload) {
        deviceBuf.write(hostBuf);
        await ctx.queue.onSubmittedWorkDone();
      } else if (stagingBuf) {
        const enc = root.createCommandEncoder();
        stagingBuf.copyFrom(deviceBuf, enc);
        enc.submit();
        const rawStaging = root.unwrap(stagingBuf);
        await rawStaging.mapAsync(GPUMapMode.READ, 0, cfg.bytes);
        host.set(new Uint8Array(rawStaging.getMappedRange(0, cfg.bytes)));
        rawStaging.unmap();
      }
      const cpu_ns = (performance.now() - t0) * 1e6;
      return { cpu_ns, gpu: [] };
    },
    async drain() {
      return [];
    },
    async readback(): Promise<Image> {
      ctx.checkErrors();
      if (!cfg.upload) return wordsImage(host.slice());
      const out = await readBufferBytes(ctx, root.unwrap(deviceBuf), cfg.bytes);
      return wordsImage(out);
    },
    destroy() {
      deviceBuf.destroy();
      stagingBuf?.destroy();
    },
  };
}

// ---------------------------------------------------------------------------
// 6. pipeline_create
// ---------------------------------------------------------------------------

const PipelineCreateLayout = tgpu.bindGroupLayout({
  output: { storage: d.arrayOf(d.u32), access: 'mutable', visibility: ['compute'] },
});

const saltSlot = tgpu.slot<number>(0);

const csSalted = tgpu.computeFn({
  workgroupSize: [64],
  in: { lid: d.builtin.localInvocationId },
})((inp) => {
  'use gpu';
  const t = inp.lid.x;
  const v = t * d.u32(2) + d.u32(1);
  if (v === d.u32(saltSlot.$)) {
    PipelineCreateLayout.$.output[t] = d.u32(0);
  } else {
    PipelineCreateLayout.$.output[t] = v;
  }
});

const fsSalted = tgpu.fragmentFn({
  in: { pos: d.builtin.position },
  out: d.vec4f,
})((inp) => {
  'use gpu';
  if (inp.pos.x === d.f32(saltSlot.$) + 100000.5) {
    return d.vec4f(d.f32(0));
  }
  return nabUnpackColorGpu(d.u32(0xff3366cc));
});

export function createTypeGpuPipelineCreate(root: TgpuRoot, ctx: WebGPUContext, params: Params): Test {
  const cfg = parsePipelineCreate(params);

  const buildCompute = (salt: number) => {
    const magic = ((Math.imul(salt, 0x9e3779b1) + 0x7fffffff) >>> 0);
    const p = root.with(saltSlot, magic).createComputePipeline({ compute: csSalted });
    p.initSync();
    return p;
  };
  const buildGraphics = (salt: number) => {
    const p = root.with(saltSlot, salt).createRenderPipeline({
      vertex: vsPostFullscreen,
      fragment: fsSalted,
      targets: { format: 'rgba8unorm' },
    });
    p.initSync();
    return p;
  };

  return {
    frame(index: number): FrameResult {
      const salt = pipelineSalt(cfg, index);
      const t0 = performance.now();
      if (cfg.graphics) buildGraphics(salt);
      else buildCompute(salt);
      const cpu_ns = (performance.now() - t0) * 1e6;
      return { cpu_ns, gpu: [] };
    },
    async drain() {
      return [];
    },
    async readback(): Promise<Image> {
      if (cfg.graphics) {
        const pipe = buildGraphics(0);
        const target = root
          .createTexture({ size: [PIPELINE_GRAPHICS_EDGE, PIPELINE_GRAPHICS_EDGE], format: 'rgba8unorm' })
          .$usage('render');
        const enc = root.createCommandEncoder();
        const pass = enc.beginRenderPass({ colorAttachments: { view: target } });
        pass.setPipeline(pipe);
        pass.draw(3, 1, 0, 0);
        pass.end();
        enc.submit();
        const img = await readTextureRgba8(ctx, root.unwrap(target), PIPELINE_GRAPHICS_EDGE, PIPELINE_GRAPHICS_EDGE);
        target.destroy();
        return img;
      }
      const pipe = buildCompute(0);
      const buf = root.createBuffer(d.arrayOf(d.u32, PIPELINE_COMPUTE_WORDS)).$usage('storage');
      const bg = root.createBindGroup(PipelineCreateLayout, { output: buf });
      const enc = root.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(bg);
      pass.dispatchWorkgroups(1, 1, 1);
      pass.end();
      enc.submit();
      const bytes = await readBufferBytes(ctx, root.unwrap(buf), PIPELINE_COMPUTE_WORDS * 4);
      buf.destroy();
      return wordsImage(bytes);
    },
  };
}
