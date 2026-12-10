// Idiomatic Three.js r187 (WebGPURenderer + TSL) graphics & resource microbenchmarks:
//   drawcalls, binding_changes, postprocess, create_destroy, transfer, pipeline_create

import * as THREE from 'three/webgpu';
import {
  attribute,
  bitcast,
  compute,
  float,
  Fn,
  If,
  instanceIndex,
  localId,
  modelWorldMatrix,
  round,
  saturate,
  screenCoordinate,
  storage,
  texture,
  uint,
  uv,
  vec2,
  vec4,
} from 'three/tsl';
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
import {
  type FrameResult,
  type GpuSample,
  type Image,
  type Params,
  type Test,
  Unsupported,
} from '../../harness/types.ts';
import { FrameSlot, readTextureRgba8, type WebGPUContext, wordsImage } from '../../harness/wgpu.ts';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type TslNode = any;

const nabHashTsl = Fn(([xIn]: [TslNode]) => {
  const h = uint(xIn).add(uint(0x9e3779b9)).toVar();
  h.assign(h.bitXor(h.shiftRight(uint(16))).mul(uint(0x7feb352d)));
  h.assign(h.bitXor(h.shiftRight(uint(15))).mul(uint(0x846ca68b)));
  return h.bitXor(h.shiftRight(uint(16)));
});

const nabUnpackColorTsl = Fn(([c]: [TslNode]) => {
  const r = float(c.bitAnd(uint(0xff)));
  const g = float(c.shiftRight(uint(8)).bitAnd(uint(0xff)));
  const b = float(c.shiftRight(uint(16)).bitAnd(uint(0xff)));
  const a = float(c.shiftRight(uint(24)));
  return vec4(r, g, b, a).div(255.0);
});

const nabPackColorTsl = Fn(([c]: [TslNode]) => {
  const q = round(saturate(c).mul(255.0));
  const r = uint(q.x);
  const g = uint(q.y);
  const b = uint(q.z);
  const a = uint(q.w);
  return r
    .bitOr(g.shiftLeft(uint(8)))
    .bitOr(b.shiftLeft(uint(16)))
    .bitOr(a.shiftLeft(uint(24)));
});

async function makeRenderer(ctx: WebGPUContext, width = 1, height = 1): Promise<THREE.WebGPURenderer> {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const renderer = new THREE.WebGPURenderer({
    canvas,
    device: ctx.device,
    antialias: false,
    samples: 0,
    alpha: true,
    depth: false,
    stencil: false,
  });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.sortObjects = false;
  await renderer.init();
  return renderer;
}

function makeRgba8Target(width: number, height: number): THREE.RenderTarget {
  return new THREE.RenderTarget(width, height, {
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    colorSpace: THREE.NoColorSpace,
    depthBuffer: false,
    stencilBuffer: false,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    generateMipmaps: false,
  });
}

function getGpuTexture(renderer: THREE.WebGPURenderer, tex: THREE.Texture): GPUTexture {
  const backend = renderer.backend as unknown as { get(t: THREE.Texture): { texture: GPUTexture } };
  return backend.get(tex).texture;
}

function makeNodeFrameUpdater(renderer: THREE.WebGPURenderer): () => void {
  const nf = (renderer as unknown as { _nodes: { nodeFrame: { update(): void } } })._nodes.nodeFrame;
  return () => nf.update();
}

// ---------------------------------------------------------------------------
// 1. drawcalls (native = N THREE.Mesh, baseinstance = THREE.BatchedMesh, indirect = setIndirect)
// ---------------------------------------------------------------------------

export async function createThreeJsDrawcallsTest(ctx: WebGPUContext, params: Params): Promise<Test> {
  const cfg = parseDrawcalls(params);
  if (cfg.variant === 'push') {
    throw new Unsupported('Three.js WebGPURenderer has no push-constants / immediates API');
  }
  if (cfg.variant === 'indirect' && !ctx.device.features.has('indirect-first-instance')) {
    throw new Unsupported('device lacks indirect-first-instance');
  }

  const renderer = await makeRenderer(ctx, 1, 1);
  const advanceFrame = makeNodeFrameUpdater(renderer);
  const target = makeRgba8Target(cfg.width, cfg.height);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -1, 1);
  const scene = new THREE.Scene();

  const objBytes = makeDrawcallsObjects(cfg);
  const objF32 = new Float32Array(objBytes.buffer, objBytes.byteOffset, objBytes.byteLength >>> 2);
  const objU32 = new Uint32Array(objBytes.buffer, objBytes.byteOffset, objBytes.byteLength >>> 2);
  const objAttr = new THREE.StorageBufferAttribute(objU32, 1);
  const objectsV4 = storage(objAttr, 'vec4', cfg.draws * 2).toReadOnly();
  const objectsU32 = storage(objAttr, 'uint', cfg.draws * 8).toReadOnly();

  const ownedGeos: THREE.BufferGeometry[] = [];
  const ownedMats: THREE.Material[] = [];

  if (cfg.variant === 'indirect') {
    const verts = makeDrawcallsVertices(cfg);
    const idxs = makeDrawcallsIndices();
    const indBytes = makeDrawcallsIndirect(cfg);
    const indU32 = new Uint32Array(indBytes.buffer, indBytes.byteOffset, indBytes.byteLength >>> 2);
    const indirectAttr = new THREE.IndirectStorageBufferAttribute(indU32, 5);
    const offsets: number[] = new Array(cfg.draws);
    for (let i = 0; i < cfg.draws; i++) offsets[i] = i * INDIRECT_CMD_BYTES;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(verts, 2));
    geo.setIndex(new THREE.BufferAttribute(idxs, 1));
    geo.setIndirect(indirectAttr, offsets);
    ownedGeos.push(geo);

    const mat = new THREE.NodeMaterial();
    mat.side = THREE.DoubleSide;
    mat.depthTest = false;
    mat.depthWrite = false;
    const rect = objectsV4.element(instanceIndex.mul(uint(2)));
    const corner = attribute('position', 'vec2');
    mat.vertexNode = vec4(rect.xy.add(corner.mul(rect.zw)), 0.0, 1.0);
    const colorWord = objectsU32.element(instanceIndex.mul(uint(8)).add(uint(4)));
    mat.colorNode = nabUnpackColorTsl(colorWord).toVertexStage();
    ownedMats.push(mat);

    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    mesh.matrixAutoUpdate = false;
    scene.add(mesh);
  } else if (cfg.variant === 'baseinstance') {
    const mat = new THREE.NodeMaterial();
    mat.side = THREE.DoubleSide;
    mat.depthTest = false;
    mat.depthWrite = false;
    const rect = objectsV4.element(instanceIndex.mul(uint(2)));
    const corner = attribute('position', 'vec2');
    mat.vertexNode = vec4(rect.xy.add(corner.mul(rect.zw)), 0.0, 1.0);
    const colorWord = objectsU32.element(instanceIndex.mul(uint(8)).add(uint(4)));
    mat.colorNode = nabUnpackColorTsl(colorWord).toVertexStage();
    ownedMats.push(mat);

    const batched = new THREE.BatchedMesh(cfg.draws, cfg.draws * VERTICES_PER_DRAW, cfg.draws * INDICES_PER_DRAW, mat);
    batched.frustumCulled = false;
    batched.perObjectFrustumCulled = false;
    batched.sortObjects = false;
    batched.matrixAutoUpdate = false;

    const quadGeo = new THREE.BufferGeometry();
    quadGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), 2));
    quadGeo.setIndex(new THREE.BufferAttribute(new Uint32Array([0, 1, 2, 2, 1, 3]), 1));
    ownedGeos.push(quadGeo);

    const identity = new THREE.Matrix4();
    for (let i = 0; i < cfg.draws; i++) {
      const gid = batched.addGeometry(quadGeo);
      const iid = batched.addInstance(gid);
      batched.setMatrixAt(iid, identity);
    }
    scene.add(batched);
  } else {
    // variant === 'native': N separate THREE.Mesh objects sharing 1 geometry & 1 NodeMaterial;
    // each Mesh's built-in Object3D modelWorldMatrix carries its (x, y, objIndex) & (sx, sy, 1).
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), 2));
    geo.setIndex(new THREE.BufferAttribute(new Uint32Array([0, 1, 2, 2, 1, 3]), 1));
    ownedGeos.push(geo);

    const mat = new THREE.NodeMaterial();
    mat.side = THREE.DoubleSide;
    mat.depthTest = false;
    mat.depthWrite = false;
    const corner = attribute('position', 'vec2');
    const ox = modelWorldMatrix[3].x;
    const oy = modelWorldMatrix[3].y;
    const sx = modelWorldMatrix[0].x;
    const sy = modelWorldMatrix[1].y;
    const objIdx = uint(modelWorldMatrix[3].z.add(0.5));
    mat.vertexNode = vec4(ox.add(corner.x.mul(sx)), oy.add(corner.y.mul(sy)), 0.0, 1.0);
    const colorWord = objectsU32.element(objIdx.mul(uint(8)).add(uint(4)));
    mat.colorNode = nabUnpackColorTsl(colorWord).toVertexStage();
    ownedMats.push(mat);

    for (let i = 0; i < cfg.draws; i++) {
      const m = new THREE.Mesh(geo, mat);
      const base = i * 8;
      m.position.set(objF32[base + 0], objF32[base + 1], i);
      m.scale.set(objF32[base + 2], objF32[base + 3], 1);
      m.matrixAutoUpdate = false;
      m.updateMatrix();
      m.matrixWorld.copy(m.matrix);
      m.frustumCulled = false;
      scene.add(m);
    }
  }

  renderer.setRenderTarget(target);
  renderer.setClearColor(0x000000, 0);
  await renderer.compileAsync(scene, camera);
  advanceFrame();
  renderer.render(scene, camera);
  await ctx.queue.onSubmittedWorkDone();

  const slots: [FrameSlot, FrameSlot] = [new FrameSlot(ctx.device), new FrameSlot(ctx.device)];
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      const slot = slots[index % 2];
      if (slot.pending) {
        const prevFrame = slot.frame;
        const ns = await slot.collect();
        gpu.push({ frame: prevFrame, ns });
      }
      slot.frame = index;

      const t0 = performance.now();
      advanceFrame();

      const beginEnc = ctx.device.createCommandEncoder();
      slot.begin(beginEnc);
      ctx.queue.submit([beginEnc.finish()]);

      renderer.setRenderTarget(target);
      renderer.setClearColor(0x000000, 0);
      renderer.render(scene, camera);

      const endEnc = ctx.device.createCommandEncoder();
      slot.end(endEnc);
      ctx.queue.submit([endEnc.finish()]);

      const cpu_ns = (performance.now() - t0) * 1e6;
      slot.submitted();
      return { cpu_ns, gpu };
    },
    async drain(): Promise<GpuSample[]> {
      const out: GpuSample[] = [];
      for (const s of [...slots].sort((a, b) => a.frame - b.frame)) {
        if (s.pending) out.push({ frame: s.frame, ns: await s.collect() });
      }
      return out;
    },
    async readback(): Promise<Image> {
      return readTextureRgba8(ctx, getGpuTexture(renderer, target.texture), cfg.width, cfg.height);
    },
    destroy() {
      for (const s of slots) s.destroy();
      for (const g of ownedGeos) g.dispose();
      for (const m of ownedMats) m.dispose();
      target.dispose();
      renderer.dispose();
    },
  };
}

// ---------------------------------------------------------------------------
// 2. binding_changes (pipeline, texture, both)
// ---------------------------------------------------------------------------

export async function createThreeJsBindingChangesTest(ctx: WebGPUContext, params: Params): Promise<Test> {
  const cfg = parseBindingChanges(params);
  const g = cfg.grid;

  const renderer = await makeRenderer(ctx, 1, 1);
  const advanceFrame = makeNodeFrameUpdater(renderer);
  const target = makeRgba8Target(g.width, g.height);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -1, 1);
  const scene = new THREE.Scene();

  const objBytes = makeDrawcallsObjects(g);
  const objF32 = new Float32Array(objBytes.buffer, objBytes.byteOffset, objBytes.byteLength >>> 2);
  const objU32 = new Uint32Array(objBytes.buffer, objBytes.byteOffset, objBytes.byteLength >>> 2);
  const objAttr = new THREE.StorageBufferAttribute(objU32, 1);
  const objectsU32 = storage(objAttr, 'uint', g.draws * 8).toReadOnly();

  const textures: THREE.DataTexture[] = [];
  for (let t = 0; t < cfg.distinct; t++) {
    const tex = new THREE.DataTexture(
      makeBindingTexture(t),
      BINDING_TEXTURE_SIZE,
      BINDING_TEXTURE_SIZE,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    tex.colorSpace = THREE.NoColorSpace;
    tex.minFilter = THREE.NearestFilter;
    tex.magFilter = THREE.NearestFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.flipY = false;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    textures.push(tex);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), 2));
  geo.setIndex(new THREE.BufferAttribute(new Uint32Array([0, 1, 2, 2, 1, 3]), 1));

  // Build one NodeMaterial per distinct (pipelineIndex, textureIndex) combination actually used.
  // When only textures switch, every material shares the exact same TSL shader program (so Three.js
  // caches one GPURenderPipeline and swaps only the texture bind group); when pipelines switch, each
  // material bakes its own uint(p) constant into WGSL so Three.js switches GPURenderPipelines.
  const materials = new Map<string, THREE.NodeMaterial>();
  const getMaterial = (p: number, t: number): THREE.NodeMaterial => {
    const key = `${p}:${t}`;
    let mat = materials.get(key);
    if (!mat) {
      mat = new THREE.NodeMaterial();
      mat.side = THREE.DoubleSide;
      mat.depthTest = false;
      mat.depthWrite = false;
      const corner = attribute('position', 'vec2');
      const ox = modelWorldMatrix[3].x;
      const oy = modelWorldMatrix[3].y;
      const sx = modelWorldMatrix[0].x;
      const sy = modelWorldMatrix[1].y;
      const objIdx = uint(modelWorldMatrix[3].z.add(0.5));
      mat.vertexNode = vec4(ox.add(corner.x.mul(sx)), oy.add(corner.y.mul(sy)), 0.0, 1.0);
      const baseColor = nabUnpackColorTsl(objectsU32.element(objIdx.mul(uint(8)).add(uint(4)))).toVertexStage();
      const sampled = texture(textures[t], vec2(0.5, 0.5));
      const basePacked = nabPackColorTsl(baseColor);
      const texPacked = nabPackColorTsl(sampled).bitAnd(uint(0x00ffffff));
      const pipeMask = nabHashTsl(uint((0x91000000 + p) >>> 0)).bitAnd(uint(0x00ffffff));
      mat.colorNode = nabUnpackColorTsl(basePacked.bitXor(texPacked).bitXor(pipeMask));
      materials.set(key, mat);
    }
    return mat;
  };

  for (let i = 0; i < g.draws; i++) {
    const p = bindingPipelineOf(cfg, i);
    const t = bindingTextureOf(cfg, i);
    const m = new THREE.Mesh(geo, getMaterial(p, t));
    const base = i * 8;
    m.position.set(objF32[base + 0], objF32[base + 1], i);
    m.scale.set(objF32[base + 2], objF32[base + 3], 1);
    m.matrixAutoUpdate = false;
    m.updateMatrix();
    m.matrixWorld.copy(m.matrix);
    m.frustumCulled = false;
    scene.add(m);
  }

  renderer.setRenderTarget(target);
  renderer.setClearColor(0x000000, 0);
  await renderer.compileAsync(scene, camera);
  advanceFrame();
  renderer.render(scene, camera);
  await ctx.queue.onSubmittedWorkDone();

  const slots: [FrameSlot, FrameSlot] = [new FrameSlot(ctx.device), new FrameSlot(ctx.device)];
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      const slot = slots[index % 2];
      if (slot.pending) {
        const prevFrame = slot.frame;
        const ns = await slot.collect();
        gpu.push({ frame: prevFrame, ns });
      }
      slot.frame = index;

      const t0 = performance.now();
      advanceFrame();

      const beginEnc = ctx.device.createCommandEncoder();
      slot.begin(beginEnc);
      ctx.queue.submit([beginEnc.finish()]);

      renderer.setRenderTarget(target);
      renderer.setClearColor(0x000000, 0);
      renderer.render(scene, camera);

      const endEnc = ctx.device.createCommandEncoder();
      slot.end(endEnc);
      ctx.queue.submit([endEnc.finish()]);

      const cpu_ns = (performance.now() - t0) * 1e6;
      slot.submitted();
      return { cpu_ns, gpu };
    },
    async drain(): Promise<GpuSample[]> {
      const out: GpuSample[] = [];
      for (const s of [...slots].sort((a, b) => a.frame - b.frame)) {
        if (s.pending) out.push({ frame: s.frame, ns: await s.collect() });
      }
      return out;
    },
    async readback(): Promise<Image> {
      return readTextureRgba8(ctx, getGpuTexture(renderer, target.texture), g.width, g.height);
    },
    destroy() {
      for (const s of slots) s.destroy();
      for (const m of materials.values()) m.dispose();
      for (const t of textures) t.dispose();
      geo.dispose();
      target.dispose();
      renderer.dispose();
    },
  };
}

// ---------------------------------------------------------------------------
// 3. postprocess (ping-pong RenderTargets + QuadMesh)
// ---------------------------------------------------------------------------

export async function createThreeJsPostprocessTest(ctx: WebGPUContext, params: Params): Promise<Test> {
  const cfg = parsePostprocess(params);
  const renderer = await makeRenderer(ctx, 1, 1);
  const advanceFrame = makeNodeFrameUpdater(renderer);
  const targets = [makeRgba8Target(cfg.width, cfg.height), makeRgba8Target(cfg.width, cfg.height)];

  const patternMat = new THREE.NodeMaterial();
  patternMat.depthTest = false;
  patternMat.depthWrite = false;
  patternMat.fragmentNode = Fn(() => {
    const x = uint(screenCoordinate.x);
    const y = uint(screenCoordinate.y);
    const r = x.mul(uint(7)).add(y.mul(uint(13))).bitAnd(uint(0xff));
    const g = x.bitXor(y).bitAnd(uint(0xff));
    const b = x.add(y.mul(uint(3))).bitAnd(uint(0xff));
    return nabUnpackColorTsl(
      r
        .bitOr(g.shiftLeft(uint(8)))
        .bitOr(b.shiftLeft(uint(16)))
        .bitOr(uint(0xff000000)),
    );
  })();

  const makeStepMat = (srcTex: THREE.Texture) => {
    const mat = new THREE.NodeMaterial();
    mat.depthTest = false;
    mat.depthWrite = false;
    mat.fragmentNode = Fn(() => {
      const prev = texture(srcTex, uv());
      const c = nabPackColorTsl(prev);
      const r = c.bitAnd(uint(0xff)).add(uint(1)).bitAnd(uint(0xff));
      const g = c.shiftRight(uint(8)).bitAnd(uint(0xff)).add(uint(1)).bitAnd(uint(0xff));
      const b = c.shiftRight(uint(16)).bitAnd(uint(0xff)).add(uint(1)).bitAnd(uint(0xff));
      return nabUnpackColorTsl(
        r
          .bitOr(g.shiftLeft(uint(8)))
          .bitOr(b.shiftLeft(uint(16)))
          .bitOr(c.bitAnd(uint(0xff000000))),
      );
    })();
    return mat;
  };
  const stepMats = [makeStepMat(targets[0].texture), makeStepMat(targets[1].texture)];
  const quad = new THREE.QuadMesh(patternMat);

  const runPasses = () => {
    for (let p = 0; p < cfg.passes; p++) {
      const dst = p % 2;
      const src = 1 - dst;
      renderer.setRenderTarget(targets[dst]);
      quad.material = p === 0 ? patternMat : stepMats[src];
      quad.render(renderer);
    }
  };

  advanceFrame();
  runPasses();
  await ctx.queue.onSubmittedWorkDone();

  const slots: [FrameSlot, FrameSlot] = [new FrameSlot(ctx.device), new FrameSlot(ctx.device)];
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      const slot = slots[index % 2];
      if (slot.pending) {
        const prevFrame = slot.frame;
        const ns = await slot.collect();
        gpu.push({ frame: prevFrame, ns });
      }
      slot.frame = index;

      const t0 = performance.now();
      advanceFrame();

      const beginEnc = ctx.device.createCommandEncoder();
      slot.begin(beginEnc);
      ctx.queue.submit([beginEnc.finish()]);

      runPasses();

      const endEnc = ctx.device.createCommandEncoder();
      slot.end(endEnc);
      ctx.queue.submit([endEnc.finish()]);

      const cpu_ns = (performance.now() - t0) * 1e6;
      slot.submitted();
      return { cpu_ns, gpu };
    },
    async drain(): Promise<GpuSample[]> {
      const out: GpuSample[] = [];
      for (const s of [...slots].sort((a, b) => a.frame - b.frame)) {
        if (s.pending) out.push({ frame: s.frame, ns: await s.collect() });
      }
      return out;
    },
    async readback(): Promise<Image> {
      const dst = targets[postprocessFinalTarget(cfg)];
      return readTextureRgba8(ctx, getGpuTexture(renderer, dst.texture), cfg.width, cfg.height);
    },
    destroy() {
      for (const s of slots) s.destroy();
      patternMat.dispose();
      stepMats[0].dispose();
      stepMats[1].dispose();
      targets[0].dispose();
      targets[1].dispose();
      renderer.dispose();
    },
  };
}

// ---------------------------------------------------------------------------
// 4. create_destroy (StorageBufferAttribute / DataTexture materialized through WebGPUBackend)
// ---------------------------------------------------------------------------

export async function createThreeJsCreateDestroyTest(ctx: WebGPUContext, params: Params): Promise<Test> {
  const cfg = parseCreateDestroy(params);
  const renderer = await makeRenderer(ctx, 1, 1);
  const backend = renderer.backend as unknown as {
    createStorageAttribute(attr: THREE.BufferAttribute): void;
    destroyAttribute(attr: THREE.BufferAttribute): void;
    createTexture(tex: THREE.Texture, options: Record<string, unknown>): void;
    destroyTexture(tex: THREE.Texture): void;
    get(obj: unknown): { texture?: GPUTexture };
  };
  const words = cfg.bytes >>> 2;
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
        const list: THREE.DataTexture[] = new Array(cfg.count);
        for (let i = 0; i < cfg.count; i++) {
          const t = new THREE.DataTexture(null, cfg.edge, cfg.edge, THREE.RGBAFormat, THREE.UnsignedByteType);
          t.generateMipmaps = false;
          backend.createTexture(t, { width: cfg.edge, height: cfg.edge, needsMipmaps: false, levels: 1, depth: 1 });
          list[i] = t;
        }
        for (let i = 0; i < cfg.count; i++) {
          backend.destroyTexture(list[i]);
          list[i].dispose();
        }
      } else {
        const list: THREE.StorageBufferAttribute[] = new Array(cfg.count);
        for (let i = 0; i < cfg.count; i++) {
          const a = new THREE.StorageBufferAttribute(words, 1, Uint32Array);
          backend.createStorageAttribute(a);
          list[i] = a;
        }
        for (let i = 0; i < cfg.count; i++) {
          backend.destroyAttribute(list[i]);
        }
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
        const t = new THREE.DataTexture(data, cfg.edge, cfg.edge, THREE.RGBAFormat, THREE.UnsignedByteType);
        t.colorSpace = THREE.NoColorSpace;
        t.flipY = false;
        t.generateMipmaps = false;
        t.needsUpdate = true;
        // Materialize + upload through Three.js's texture pipeline via a 1-pass copy to RenderTarget
        const rt = makeRgba8Target(cfg.edge, cfg.edge);
        const mat = new THREE.NodeMaterial();
        mat.fragmentNode = texture(t, uv());
        const quad = new THREE.QuadMesh(mat);
        renderer.setRenderTarget(rt);
        quad.render(renderer);
        await ctx.queue.onSubmittedWorkDone();
        const img = await readTextureRgba8(ctx, getGpuTexture(renderer, rt.texture), cfg.edge, cfg.edge);
        mat.dispose();
        rt.dispose();
        t.dispose();
        return wordsImage(img.rgba);
      }
      const u32 = new Uint32Array(data.buffer, data.byteOffset, data.byteLength >>> 2);
      const attr = new THREE.StorageBufferAttribute(u32, 1);
      backend.createStorageAttribute(attr);
      const ab = await renderer.getArrayBufferAsync(attr);
      backend.destroyAttribute(attr);
      return wordsImage(new Uint8Array(ab, 0, cfg.bytes));
    },
    destroy() {
      renderer.dispose();
    },
  };
}

// ---------------------------------------------------------------------------
// 5. transfer (upload via StorageBufferAttribute update, readback via getArrayBufferAsync)
// ---------------------------------------------------------------------------

export async function createThreeJsTransferTest(ctx: WebGPUContext, params: Params): Promise<Test> {
  const cfg = parseTransfer(params);
  const renderer = await makeRenderer(ctx, 1, 1);
  const backend = renderer.backend as unknown as {
    createStorageAttribute(attr: THREE.BufferAttribute): void;
    updateAttribute(attr: THREE.BufferAttribute): void;
    destroyAttribute(attr: THREE.BufferAttribute): void;
  };

  const patternBytes = makeTransferPattern(cfg);
  const words = cfg.bytes >>> 2;
  const hostBytes = new Uint8Array(cfg.bytes);
  let attr: THREE.StorageBufferAttribute;

  if (cfg.upload) {
    hostBytes.set(patternBytes);
    attr = new THREE.StorageBufferAttribute(new Uint32Array(hostBytes.buffer), 1);
    backend.createStorageAttribute(attr);
  } else {
    const initCopy = new Uint32Array(words);
    new Uint8Array(initCopy.buffer).set(patternBytes);
    attr = new THREE.StorageBufferAttribute(initCopy, 1);
    backend.createStorageAttribute(attr);
  }
  await ctx.queue.onSubmittedWorkDone();
  ctx.checkErrors();

  return {
    async frame(): Promise<FrameResult> {
      const t0 = performance.now();
      if (cfg.upload) {
        attr.needsUpdate = true;
        backend.updateAttribute(attr);
        await ctx.queue.onSubmittedWorkDone();
      } else {
        const ab = await renderer.getArrayBufferAsync(attr);
        hostBytes.set(new Uint8Array(ab, 0, cfg.bytes));
      }
      return { cpu_ns: (performance.now() - t0) * 1e6, gpu: [] };
    },
    async drain(): Promise<GpuSample[]> {
      await ctx.queue.onSubmittedWorkDone();
      return [];
    },
    async readback(): Promise<Image> {
      ctx.checkErrors();
      if (!cfg.upload) return wordsImage(hostBytes);
      const ab = await renderer.getArrayBufferAsync(attr);
      return wordsImage(new Uint8Array(ab, 0, cfg.bytes));
    },
    destroy() {
      backend.destroyAttribute(attr);
      renderer.dispose();
    },
  };
}

// ---------------------------------------------------------------------------
// 6. pipeline_create (compute / graphics, cold / warm through Three.js TSL -> WGSL -> GPU*Pipeline)
// ---------------------------------------------------------------------------

export async function createThreeJsPipelineCreateTest(ctx: WebGPUContext, params: Params): Promise<Test> {
  const cfg = parsePipelineCreate(params);
  const renderer = await makeRenderer(ctx, 1, 1);
  const advanceFrame = makeNodeFrameUpdater(renderer);

  const outAttr = new THREE.StorageBufferAttribute(new Uint32Array(PIPELINE_COMPUTE_WORDS), 1);
  const outStorage = storage(outAttr, 'uint', PIPELINE_COMPUTE_WORDS);
  const gfxTarget = cfg.graphics ? makeRgba8Target(PIPELINE_GRAPHICS_EDGE, PIPELINE_GRAPHICS_EDGE) : null;
  const quad = cfg.graphics ? new THREE.QuadMesh() : null;

  const buildComputeNode = (salt: number) => {
    const magic = (Math.imul(salt, 0x9e3779b1) + 0x7fffffff) >>> 0;
    const fn = Fn(() => {
      const t = localId.x;
      const v = t.mul(uint(2)).add(uint(1));
      outStorage.element(t).assign(v.equal(uint(magic)).select(uint(0), v));
    });
    return compute(fn(), [1, 1, 1], [64, 1, 1]);
  };

  const buildGraphicsMat = (salt: number) => {
    const mat = new THREE.NodeMaterial();
    mat.depthTest = false;
    mat.depthWrite = false;
    mat.fragmentNode = Fn(() => {
      const out = nabUnpackColorTsl(uint(0xff3366cc)).toVar();
      If(screenCoordinate.x.equal(float(salt + 100000.5)), () => {
        out.assign(vec4(0.0));
      });
      return out;
    })();
    return mat;
  };

  return {
    async frame(index: number): Promise<FrameResult> {
      const salt = pipelineSalt(cfg, index);
      const t0 = performance.now();
      if (cfg.graphics && gfxTarget && quad) {
        advanceFrame();
        const mat = buildGraphicsMat(salt);
        quad.material = mat;
        renderer.setRenderTarget(gfxTarget);
        quad.render(renderer);
        mat.dispose();
      } else {
        const node = buildComputeNode(salt);
        renderer.compute(node);
        node.dispose();
      }
      return { cpu_ns: (performance.now() - t0) * 1e6, gpu: [] };
    },
    async drain(): Promise<GpuSample[]> {
      await ctx.queue.onSubmittedWorkDone();
      return [];
    },
    async readback(): Promise<Image> {
      if (cfg.graphics && gfxTarget && quad) {
        advanceFrame();
        const mat = buildGraphicsMat(0);
        quad.material = mat;
        renderer.setRenderTarget(gfxTarget);
        quad.render(renderer);
        await ctx.queue.onSubmittedWorkDone();
        const img = await readTextureRgba8(
          ctx,
          getGpuTexture(renderer, gfxTarget.texture),
          PIPELINE_GRAPHICS_EDGE,
          PIPELINE_GRAPHICS_EDGE,
        );
        mat.dispose();
        return img;
      }
      const node = buildComputeNode(0);
      renderer.compute(node);
      await ctx.queue.onSubmittedWorkDone();
      const ab = await renderer.getArrayBufferAsync(outAttr);
      node.dispose();
      return wordsImage(new Uint8Array(ab, 0, PIPELINE_COMPUTE_WORDS * 4));
    },
    destroy() {
      gfxTarget?.dispose();
      renderer.dispose();
    },
  };
}
