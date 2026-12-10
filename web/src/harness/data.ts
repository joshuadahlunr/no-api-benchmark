// Test configuration parsers, procedural generators, and binary scene/plan loaders.
// Bit-for-bit identical to harness/tests/*.cpp.

import { Params, paramChoice, paramRange } from './types.ts';

export function hash32(x: number): number {
  let h = (x + 0x9e3779b9) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x7feb352d) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x846ca68b) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

export function ceilDiv(a: number, b: number): number {
  return Math.floor((a + b - 1) / b);
}

// ---------------------------------------------------------------------------
// drawcalls
// ---------------------------------------------------------------------------

export const VERTICES_PER_DRAW = 4;
export const INDICES_PER_DRAW = 6;
export const OBJECT_BYTES = 32;
export const INDIRECT_CMD_BYTES = 20;

export interface DrawcallsConfig {
  draws: number;
  variant: 'push' | 'baseinstance' | 'indirect' | 'native';
  grid: number;
  cellPx: number;
  width: number;
  height: number;
}

export function parseDrawcalls(params: Params): DrawcallsConfig {
  const draws = paramRange(params, 'draws', 10000, 1, 1 << 24);
  const variant = paramChoice(params, 'variant', 'push', ['push', 'baseinstance', 'indirect', 'native'] as const);
  const target = paramRange(params, 'target', 1024, 1, 8192);
  let grid = Math.ceil(Math.sqrt(draws));
  while (grid * grid < draws) grid++;
  const cellPx = Math.max(1, Math.floor(target / grid));
  const width = grid * cellPx;
  return { draws, variant, grid, cellPx, width, height: width };
}

export function drawcallsColorOf(object: number): number {
  return ((hash32(object) & 0x00ffffff) | 0xff000000) >>> 0;
}

export function makeDrawcallsObjects(cfg: DrawcallsConfig): Uint8Array {
  const buf = new ArrayBuffer(cfg.draws * OBJECT_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  const sx = (2.0 * cfg.cellPx) / cfg.width;
  const sy = (2.0 * cfg.cellPx) / cfg.height;
  for (let i = 0; i < cfg.draws; i++) {
    const col = i % cfg.grid;
    const row = Math.floor(i / cfg.grid);
    const base = i * 8;
    f32[base + 0] = -1.0 + sx * col;
    f32[base + 1] = 1.0 - sy * (row + 1);
    f32[base + 2] = sx;
    f32[base + 3] = sy;
    u32[base + 4] = drawcallsColorOf(i);
    u32[base + 5] = 0;
    u32[base + 6] = 0;
    u32[base + 7] = 0;
  }
  return new Uint8Array(buf);
}

export function makeDrawcallsSpacedObjects(cfg: DrawcallsConfig, stride: number): Uint8Array {
  const raw = makeDrawcallsObjects(cfg);
  const spaced = new Uint8Array(stride * cfg.draws);
  for (let i = 0; i < cfg.draws; i++) {
    spaced.set(raw.subarray(i * OBJECT_BYTES, (i + 1) * OBJECT_BYTES), i * stride);
  }
  return spaced;
}

export function makeDrawcallsVertices(cfg: DrawcallsConfig): Float32Array {
  const quad = [0, 0, 1, 0, 0, 1, 1, 1];
  const out = new Float32Array(cfg.draws * VERTICES_PER_DRAW * 2);
  for (let i = 0; i < cfg.draws; i++) {
    out.set(quad, i * 8);
  }
  return out;
}

export function makeDrawcallsIndices(): Uint32Array {
  return new Uint32Array([0, 1, 2, 2, 1, 3]);
}

export function makeDrawcallsIndirect(cfg: DrawcallsConfig): Uint8Array {
  const buf = new ArrayBuffer(cfg.draws * INDIRECT_CMD_BYTES);
  const dv = new DataView(buf);
  for (let i = 0; i < cfg.draws; i++) {
    const off = i * INDIRECT_CMD_BYTES;
    dv.setUint32(off + 0, INDICES_PER_DRAW, true);
    dv.setUint32(off + 4, 1, true);
    dv.setUint32(off + 8, 0, true);
    dv.setInt32(off + 12, i * VERTICES_PER_DRAW, true);
    dv.setUint32(off + 16, i, true);
  }
  return new Uint8Array(buf);
}

// ---------------------------------------------------------------------------
// binding_changes
// ---------------------------------------------------------------------------

export const BINDING_TEXTURE_SIZE = 4;

export interface BindingChangesConfig {
  grid: DrawcallsConfig;
  variant: 'pipeline' | 'texture' | 'both';
  distinct: number;
  switchPipeline: boolean;
  switchTexture: boolean;
}

export function parseBindingChanges(params: Params): BindingChangesConfig {
  const gridParams = params.clone();
  gridParams.values['variant'] = 'native';
  const grid = parseDrawcalls(gridParams);
  params.get('draws', '');
  params.get('target', '');
  const variant = paramChoice(params, 'variant', 'both', ['pipeline', 'texture', 'both'] as const);
  const distinct = paramRange(params, 'distinct', 16, 1, 256);
  return {
    grid,
    variant,
    distinct,
    switchPipeline: variant !== 'texture',
    switchTexture: variant !== 'pipeline',
  };
}

export function bindingTextureColor(texture: number): number {
  return (hash32((0x7e000000 + texture) >>> 0) & 0x00ffffff) >>> 0;
}

export function bindingPipelineOf(cfg: BindingChangesConfig, draw: number): number {
  return cfg.switchPipeline ? draw % cfg.distinct : 0;
}

export function bindingTextureOf(cfg: BindingChangesConfig, draw: number): number {
  return cfg.switchTexture ? draw % cfg.distinct : 0;
}

export function makeBindingTexture(texture: number): Uint8Array {
  const words = new Uint32Array(BINDING_TEXTURE_SIZE * BINDING_TEXTURE_SIZE);
  words.fill((bindingTextureColor(texture) | 0xff000000) >>> 0);
  return new Uint8Array(words.buffer);
}

// ---------------------------------------------------------------------------
// create_destroy, transfer, postprocess, pipeline_create
// ---------------------------------------------------------------------------

export interface CreateDestroyConfig {
  texture: boolean;
  count: number;
  bytes: number;
  edge: number;
}

export function parseCreateDestroy(params: Params): CreateDestroyConfig {
  const texture = paramChoice(params, 'kind', 'buffer', ['buffer', 'texture'] as const) === 'texture';
  const count = paramRange(params, 'count', 100, 1, 100000);
  const bytes = paramRange(params, 'bytes', 65536, 256, 1024 * 1024 * 1024);
  if (bytes % 256 !== 0) throw new Error('bytes must be a multiple of 256');
  const edge = paramRange(params, 'edge', 256, 1, 8192);
  if (texture) params.get('bytes', '');
  else params.get('edge', '');
  return { texture, count, bytes, edge };
}

export function makeCreateDestroyPattern(cfg: CreateDestroyConfig): Uint8Array {
  const words = cfg.texture ? cfg.edge * cfg.edge : Math.floor(cfg.bytes / 4);
  const out = new Uint32Array(words);
  for (let i = 0; i < words; i++) out[i] = hash32((i ^ 0x5a5a0000) >>> 0);
  return new Uint8Array(out.buffer);
}

export interface TransferConfig {
  upload: boolean;
  bytes: number;
}

export function parseTransfer(params: Params): TransferConfig {
  const upload = paramChoice(params, 'direction', 'upload', ['upload', 'readback'] as const) === 'upload';
  const bytes = paramRange(params, 'bytes', 1 << 20, 256, 1024 * 1024 * 1024);
  if (bytes % 256 !== 0) throw new Error('bytes must be a multiple of 256');
  return { upload, bytes };
}

export function makeTransferPattern(cfg: TransferConfig): Uint8Array {
  const words = Math.floor(cfg.bytes / 4);
  const out = new Uint32Array(words);
  for (let i = 0; i < words; i++) out[i] = hash32(i);
  return new Uint8Array(out.buffer);
}

export interface PostprocessConfig {
  passes: number;
  width: number;
  height: number;
}

export function parsePostprocess(params: Params): PostprocessConfig {
  const passes = paramRange(params, 'passes', 8, 1, 4096);
  const target = paramRange(params, 'target', 1024, 1, 8192);
  return { passes, width: target, height: target };
}

export function postprocessFinalTarget(cfg: PostprocessConfig): number {
  return (cfg.passes - 1) % 2;
}

export const PIPELINE_COMPUTE_WORDS = 64;
export const PIPELINE_GRAPHICS_EDGE = 16;

export interface PipelineCreateConfig {
  graphics: boolean;
  cold: boolean;
}

export function parsePipelineCreate(params: Params): PipelineCreateConfig {
  const graphics = paramChoice(params, 'kind', 'compute', ['compute', 'graphics'] as const) === 'graphics';
  const cold = paramChoice(params, 'cache', 'cold', ['cold', 'warm'] as const) === 'cold';
  return { graphics, cold };
}

export function pipelineSalt(cfg: PipelineCreateConfig, index: number): number {
  return cfg.cold ? (index + 1) >>> 0 : 0;
}

// ---------------------------------------------------------------------------
// compute_plan (procedural kernels + server-prepared Cornell / GPT-2)
// ---------------------------------------------------------------------------

export const enum KernelId {
  ChainDependent = 0,
  ChainIndependent = 1,
  ReducePartial = 2,
  ReduceFinal = 3,
  ScanBlock = 4,
  ScanBlockInPlace = 5,
  ScanSums = 6,
  ScanAdd = 7,
  SortHistogram = 8,
  SortScatter = 9,
  Sgemm = 10,
  PathTrace = 11,
  GptEmbed = 12,
  GptLayerNorm = 13,
  GptMatmul = 14,
  GptMatvec = 15,
  GptAttention = 16,
  GptLogits = 17,
}

export const COMPUTE_SLOTS = 4;

export interface PlanBuffer {
  bytes: number;
  init: Uint8Array | null;
}

export interface PlanStep {
  kernel: KernelId;
  slots: [number, number, number, number];
  params: [number, number, number, number];
  groupsX: number;
  groupsY: number;
  barrierBefore: boolean;
}

export interface ComputePlan {
  buffers: PlanBuffer[];
  steps: PlanStep[];
  kernels: KernelId[];
  result: number;
  resultBytes: number;
}

export function isComputeTest(test: string): boolean {
  return (
    test === 'dispatch_chain' ||
    test === 'reduce' ||
    test === 'scan' ||
    test === 'sort' ||
    test === 'sgemm' ||
    test === 'cornell' ||
    test === 'gpt2'
  );
}

const REDUCE_TILE = 4096;
const SCAN_BLOCK = 1024;
const SORT_TILE = 256;
const SORT_BITS = 4;
const SORT_PASSES = 8;
const SORT_DIGITS = 16;
const SGEMM_TILE = 16;

function makeKernelInput(n: number, isSort: boolean): Uint8Array {
  const out = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const h = hash32((i ^ 0x13570000) >>> 0);
    out[i] = isSort ? h : h & 0xff;
  }
  return new Uint8Array(out.buffer);
}

function makeSgemmMatrix(n: number, which: number): Uint8Array {
  const len = n * n;
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    const h = hash32(((i * 2 + which) >>> 0));
    out[i] = (h % 5) - 2;
  }
  return new Uint8Array(out.buffer);
}

function parseBinaryPlan(buf: ArrayBuffer): ComputePlan {
  const dv = new DataView(buf);
  let off = 0;
  const u32 = () => { const v = dv.getUint32(off, true); off += 4; return v; };
  const i32 = () => { const v = dv.getInt32(off, true); off += 4; return v; };
  const magic = u32();
  if (magic !== 0x5042414e) throw new Error(`bad NABP magic: 0x${magic.toString(16)}`);
  const result = i32();
  const resultBytes = u32();
  const kernelsCount = u32();
  const buffersCount = u32();
  const stepsCount = u32();

  const kernels: KernelId[] = [];
  for (let i = 0; i < kernelsCount; i++) kernels.push(u32() as KernelId);

  const buffers: PlanBuffer[] = [];
  for (let i = 0; i < buffersCount; i++) {
    const bytes = u32();
    const initWords = u32();
    const initBytes = initWords * 4;
    const init = initWords > 0 ? new Uint8Array(buf, off, initBytes) : null;
    off += initBytes;
    buffers.push({ bytes, init });
  }

  const steps: PlanStep[] = [];
  for (let i = 0; i < stepsCount; i++) {
    const kernel = u32() as KernelId;
    const s0 = i32(), s1 = i32(), s2 = i32(), s3 = i32();
    const p0 = u32(), p1 = u32(), p2 = u32(), p3 = u32();
    const groupsX = u32();
    const groupsY = u32();
    const barrierBefore = u32() !== 0;
    steps.push({
      kernel,
      slots: [s0, s1, s2, s3],
      params: [p0, p1, p2, p3],
      groupsX,
      groupsY,
      barrierBefore,
    });
  }
  return { buffers, steps, kernels, result, resultBytes };
}

export async function buildComputePlan(test: string, params: Params): Promise<ComputePlan> {
  if (test === 'cornell') {
    const detail = paramRange(params, 'detail', 4, 0, 7);
    const size = paramRange(params, 'size', 512, 16, 4096);
    if (size % 16 !== 0) throw new Error('cornell: size must be a multiple of 16');
    const spp = paramRange(params, 'spp', 4, 1, 1024);
    const bounces = paramRange(params, 'bounces', 4, 1, 16);
    const qs = new URLSearchParams({
      test: 'cornell',
      detail: String(detail),
      size: String(size),
      spp: String(spp),
      bounces: String(bounces),
    });
    const resp = await fetch(`/prep/plan?${qs.toString()}`);
    if (!resp.ok) throw new Error(`prep/plan cornell failed: ${await resp.text()}`);
    return parseBinaryPlan(await resp.arrayBuffer());
  }

  if (test === 'gpt2') {
    const tokens = paramRange(params, 'tokens', 64, 32, 224);
    if (tokens % 32 !== 0) throw new Error('gpt2: tokens must be a multiple of 32');
    const qs = new URLSearchParams({ test: 'gpt2', tokens: String(tokens) });
    const resp = await fetch(`/prep/plan?${qs.toString()}`);
    if (!resp.ok) throw new Error(`prep/plan gpt2 failed: ${await resp.text()}`);
    return parseBinaryPlan(await resp.arrayBuffer());
  }

  const buffers: PlanBuffer[] = [];
  const steps: PlanStep[] = [];
  let result = 0;
  let resultBytes = 0;

  if (test === 'dispatch_chain') {
    const dispatches = paramRange(params, 'dispatches', 100, 1, 1 << 16);
    const dependent = paramChoice(params, 'variant', 'dependent', ['dependent', 'independent'] as const) === 'dependent';
    const words = dependent ? 256 : dispatches * 256;
    buffers.push({ bytes: words * 4, init: null });
    const kernel = dependent ? KernelId.ChainDependent : KernelId.ChainIndependent;
    for (let i = 0; i < dispatches; i++) {
      steps.push({
        kernel,
        slots: [0, -1, -1, -1],
        params: [i, 0, 0, 0],
        groupsX: 1,
        groupsY: 1,
        barrierBefore: dependent && i > 0,
      });
    }
    result = 0;
    resultBytes = words * 4;
  } else if (test === 'reduce') {
    const n = paramRange(params, 'n', 1 << 20, 1, REDUCE_TILE * 65535);
    const partials = ceilDiv(n, REDUCE_TILE);
    if (partials > 256 * 64) throw new Error('reduce: n / kReduceTile partials must fit the final pass');
    buffers.push({ bytes: n * 4, init: makeKernelInput(n, false) });
    buffers.push({ bytes: partials * 4, init: null });
    buffers.push({ bytes: 256, init: null });
    steps.push({ kernel: KernelId.ReducePartial, slots: [0, 1, -1, -1], params: [n, 0, 0, 0], groupsX: partials, groupsY: 1, barrierBefore: false });
    steps.push({ kernel: KernelId.ReduceFinal, slots: [-1, 1, 2, -1], params: [partials, 0, 0, 0], groupsX: 1, groupsY: 1, barrierBefore: true });
    result = 2;
    resultBytes = 4;
  } else if (test === 'scan') {
    const n = paramRange(params, 'n', 1 << 20, 1, SCAN_BLOCK * SCAN_BLOCK);
    const blocks = ceilDiv(n, SCAN_BLOCK);
    buffers.push({ bytes: n * 4, init: makeKernelInput(n, false) });
    buffers.push({ bytes: n * 4, init: null });
    buffers.push({ bytes: Math.max(blocks, 64) * 4, init: null });
    steps.push({ kernel: KernelId.ScanBlock, slots: [0, 1, 2, -1], params: [n, 0, 0, 0], groupsX: blocks, groupsY: 1, barrierBefore: false });
    steps.push({ kernel: KernelId.ScanSums, slots: [-1, -1, 2, -1], params: [blocks, 0, 0, 0], groupsX: 1, groupsY: 1, barrierBefore: true });
    steps.push({ kernel: KernelId.ScanAdd, slots: [-1, 1, 2, -1], params: [n, 0, 0, 0], groupsX: blocks, groupsY: 1, barrierBefore: true });
    result = 1;
    resultBytes = n * 4;
  } else if (test === 'sort') {
    const n = paramRange(params, 'n', 1 << 18, SORT_TILE, 1 << 24);
    if (n % SORT_TILE !== 0) throw new Error('sort: n must be a multiple of 256');
    const tiles = Math.floor(n / SORT_TILE);
    const hist = tiles * SORT_DIGITS;
    const blocks = ceilDiv(hist, SCAN_BLOCK);
    if (blocks > SCAN_BLOCK) throw new Error('sort: too many keys for a two-level histogram scan');
    buffers.push({ bytes: n * 4, init: makeKernelInput(n, true) });
    buffers.push({ bytes: n * 4, init: null });
    buffers.push({ bytes: n * 4, init: null });
    buffers.push({ bytes: hist * 4, init: null });
    buffers.push({ bytes: Math.max(blocks, 64) * 4, init: null });
    for (let pass = 0; pass < SORT_PASSES; pass++) {
      const inp = pass === 0 ? 0 : 1 + ((pass - 1) % 2);
      const out = 1 + (pass % 2);
      const shift = pass * SORT_BITS;
      steps.push({ kernel: KernelId.SortHistogram, slots: [inp, 3, -1, -1], params: [n, shift, tiles, 0], groupsX: tiles, groupsY: 1, barrierBefore: pass > 0 });
      steps.push({ kernel: KernelId.ScanBlockInPlace, slots: [-1, 3, 4, -1], params: [hist, 0, 0, 0], groupsX: blocks, groupsY: 1, barrierBefore: true });
      steps.push({ kernel: KernelId.ScanSums, slots: [-1, -1, 4, -1], params: [blocks, 0, 0, 0], groupsX: 1, groupsY: 1, barrierBefore: true });
      steps.push({ kernel: KernelId.ScanAdd, slots: [-1, 3, 4, -1], params: [hist, 0, 0, 0], groupsX: blocks, groupsY: 1, barrierBefore: true });
      steps.push({ kernel: KernelId.SortScatter, slots: [inp, 3, -1, out], params: [n, shift, tiles, 0], groupsX: tiles, groupsY: 1, barrierBefore: true });
    }
    result = 1 + ((SORT_PASSES - 1) % 2);
    resultBytes = n * 4;
  } else if (test === 'sgemm') {
    const n = paramRange(params, 'n', 512, SGEMM_TILE, 4096);
    if (n % SGEMM_TILE !== 0) throw new Error('sgemm: n must be a multiple of 16');
    const tiles = Math.floor(n / SGEMM_TILE);
    buffers.push({ bytes: n * n * 4, init: makeSgemmMatrix(n, 0) });
    buffers.push({ bytes: n * n * 4, init: makeSgemmMatrix(n, 1) });
    buffers.push({ bytes: n * n * 4, init: null });
    steps.push({ kernel: KernelId.Sgemm, slots: [0, 1, 2, -1], params: [n, 0, 0, 0], groupsX: tiles, groupsY: tiles, barrierBefore: false });
    result = 2;
    resultBytes = n * n * 4;
  } else {
    throw new Error(`unknown compute test: ${test}`);
  }

  const kernels: KernelId[] = [];
  for (const s of steps) {
    if (!kernels.includes(s.kernel)) kernels.push(s.kernel);
  }
  return { buffers, steps, kernels, result, resultBytes };
}

// ---------------------------------------------------------------------------
// Sponza / Bistro scene binary loader & CPU frustum culler
// ---------------------------------------------------------------------------

export interface SceneDraw {
  firstIndex: number;
  indexCount: number;
  vertexOffset: number;
  material: number;
  bmin: [number, number, number];
  bmax: [number, number, number];
}

export interface SceneTexture {
  width: number;
  height: number;
  srgb: boolean;
  vkFormat: number;
  blockWidth: number;
  blockHeight: number;
  blockBytes: number;
  levels: Uint8Array[];
}

export interface LoadedRasterScene {
  width: number;
  height: number;
  shadowSize: number;
  samples: number;
  opaqueDraws: number;
  constantsBytes: Uint8Array;
  constantsF32: Float32Array;
  verticesBytes: Uint8Array;
  indicesBytes: Uint8Array;
  materialsBytes: Uint8Array;
  materialsCount: number;
  draws: SceneDraw[];
  cullDrawsBytes: Uint8Array;
  textures: SceneTexture[];
  skyWidth: number;
  skyHeight: number;
  skyVkFormat: number;
  skyLevels: Uint8Array[];
}

export async function loadPreparedScene(
  which: 'sponza' | 'bistro',
  params: Params,
): Promise<{ scene: LoadedRasterScene; bistroVariant: 'cpu' | 'gpu' }> {
  const height = paramRange(params, 'height', 1080, 64, 4320);
  const samples = Number(paramChoice(params, 'samples', '4', ['1', '4'] as const));
  let bistroVariant: 'cpu' | 'gpu' = 'cpu';
  if (which === 'bistro') {
    bistroVariant = paramChoice(params, 'variant', 'gpu', ['gpu', 'cpu'] as const);
  }
  const qs = new URLSearchParams({
    which,
    height: String(height),
    samples: String(samples),
  });
  const resp = await fetch(`/prep/scene?${qs.toString()}`);
  if (!resp.ok) throw new Error(`prep/scene ${which} failed: ${await resp.text()}`);
  const buf = await resp.arrayBuffer();
  const dv = new DataView(buf);
  let off = 0;
  const u32 = () => { const v = dv.getUint32(off, true); off += 4; return v; };
  const i32 = () => { const v = dv.getInt32(off, true); off += 4; return v; };
  const f32 = () => { const v = dv.getFloat32(off, true); off += 4; return v; };
  const sliceAligned = (len: number) => {
    const view = new Uint8Array(buf, off, len);
    off += len + ((4 - (len & 3)) & 3);
    return view;
  };
  const blob = () => {
    const len = u32();
    return sliceAligned(len);
  };

  const magic = u32();
  if (magic !== 0x5342414e) throw new Error(`bad NABS magic: 0x${magic.toString(16)}`);
  const width = u32();
  const parsedHeight = u32();
  const shadowSize = u32();
  const parsedSamples = u32();
  const opaqueDraws = u32();
  const verticesCount = u32();
  const indicesCount = u32();
  const materialsCount = u32();
  const drawsCount = u32();
  const texturesCount = u32();
  const skyWidth = u32();
  const skyHeight = u32();
  const skyVkFormat = u32();
  const skyLevelsCount = u32();
  u32(); // reserved

  const constantsOffset = off;
  const constantsBytes = sliceAligned(512);
  const constantsF32 = new Float32Array(buf, constantsOffset, 128);
  const verticesBytes = sliceAligned(verticesCount * 48);
  const indicesBytes = sliceAligned(indicesCount * 4);
  const materialsBytes = sliceAligned(materialsCount * 64);

  const draws: SceneDraw[] = new Array(drawsCount);
  for (let i = 0; i < drawsCount; i++) {
    const firstIndex = u32();
    const indexCount = u32();
    const vertexOffset = i32();
    const material = u32();
    const bmin: [number, number, number] = [f32(), f32(), f32()];
    const bmax: [number, number, number] = [f32(), f32(), f32()];
    draws[i] = { firstIndex, indexCount, vertexOffset, material, bmin, bmax };
  }
  const cullDrawsBytes = sliceAligned(drawsCount * 48);

  const textures: SceneTexture[] = new Array(texturesCount);
  for (let i = 0; i < texturesCount; i++) {
    const tw = u32();
    const th = u32();
    const srgb = u32() !== 0;
    const vkFormat = u32();
    const blockWidth = u32();
    const blockHeight = u32();
    const blockBytes = u32();
    const levelsCount = u32();
    const levels: Uint8Array[] = new Array(levelsCount);
    for (let m = 0; m < levelsCount; m++) levels[m] = blob();
    textures[i] = { width: tw, height: th, srgb, vkFormat, blockWidth, blockHeight, blockBytes, levels };
  }

  const skyLevels: Uint8Array[] = new Array(skyLevelsCount);
  for (let m = 0; m < skyLevelsCount; m++) skyLevels[m] = blob();

  return {
    bistroVariant,
    scene: {
      width,
      height: parsedHeight,
      shadowSize,
      samples: parsedSamples,
      opaqueDraws,
      constantsBytes,
      constantsF32,
      verticesBytes,
      indicesBytes,
      materialsBytes,
      materialsCount,
      draws,
      cullDrawsBytes,
      textures,
      skyWidth,
      skyHeight,
      skyVkFormat,
      skyLevels,
    },
  };
}

function frustumInside(rowsF32: Float32Array, matOff: number, bmin: [number, number, number], bmax: [number, number, number]): boolean {
  // rowsF32[matOff + r*4 + k] matches FrameConstants float[4][4]
  const r0 = matOff, r1 = matOff + 4, r2 = matOff + 8, r3 = matOff + 12;
  for (let p = 0; p < 6; p++) {
    let p0: number, p1: number, p2: number, p3: number;
    switch (p) {
      case 0: p0 = rowsF32[r3] + rowsF32[r0]; p1 = rowsF32[r3 + 1] + rowsF32[r0 + 1]; p2 = rowsF32[r3 + 2] + rowsF32[r0 + 2]; p3 = rowsF32[r3 + 3] + rowsF32[r0 + 3]; break;
      case 1: p0 = rowsF32[r3] - rowsF32[r0]; p1 = rowsF32[r3 + 1] - rowsF32[r0 + 1]; p2 = rowsF32[r3 + 2] - rowsF32[r0 + 2]; p3 = rowsF32[r3 + 3] - rowsF32[r0 + 3]; break;
      case 2: p0 = rowsF32[r3] + rowsF32[r1]; p1 = rowsF32[r3 + 1] + rowsF32[r1 + 1]; p2 = rowsF32[r3 + 2] + rowsF32[r1 + 2]; p3 = rowsF32[r3 + 3] + rowsF32[r1 + 3]; break;
      case 3: p0 = rowsF32[r3] - rowsF32[r1]; p1 = rowsF32[r3 + 1] - rowsF32[r1 + 1]; p2 = rowsF32[r3 + 2] - rowsF32[r1 + 2]; p3 = rowsF32[r3 + 3] - rowsF32[r1 + 3]; break;
      case 4: p0 = rowsF32[r2]; p1 = rowsF32[r2 + 1]; p2 = rowsF32[r2 + 2]; p3 = rowsF32[r2 + 3]; break;
      default: p0 = rowsF32[r3] - rowsF32[r2]; p1 = rowsF32[r3 + 1] - rowsF32[r2 + 1]; p2 = rowsF32[r3 + 2] - rowsF32[r2 + 2]; p3 = rowsF32[r3 + 3] - rowsF32[r2 + 3]; break;
    }
    const d =
      p3 +
      p0 * (p0 >= 0 ? bmax[0] : bmin[0]) +
      p1 * (p1 >= 0 ? bmax[1] : bmin[1]) +
      p2 * (p2 >= 0 ? bmax[2] : bmin[2]);
    if (d < 0) return false;
  }
  return true;
}

export function bistroCullCpu(
  constantsF32: Float32Array,
  draws: SceneDraw[],
  shadowOut: number[],
  mainOut: number[],
): void {
  shadowOut.length = 0;
  mainOut.length = 0;
  // FrameConstants: view_proj at float offset 0, light_view_proj at float offset 16
  for (let i = 0; i < draws.length; i++) {
    const d = draws[i];
    if (frustumInside(constantsF32, 16, d.bmin, d.bmax)) shadowOut.push(i);
    if (frustumInside(constantsF32, 0, d.bmin, d.bmax)) mainOut.push(i);
  }
}

export function vkFormatToWebGPU(vkFormat: number): { format: GPUTextureFormat; feature?: GPUFeatureName } {
  const bc: GPUTextureFormat[] = [
    'bc1-rgba-unorm', 'bc1-rgba-unorm-srgb',
    'bc2-rgba-unorm', 'bc2-rgba-unorm-srgb',
    'bc3-rgba-unorm', 'bc3-rgba-unorm-srgb',
    'bc4-r-unorm', 'bc4-r-snorm',
    'bc5-rg-unorm', 'bc5-rg-snorm',
    'bc6h-rgb-ufloat', 'bc6h-rgb-float',
    'bc7-rgba-unorm', 'bc7-rgba-unorm-srgb',
  ];
  if (vkFormat >= 133 && vkFormat <= 146) {
    return { format: bc[vkFormat - 133], feature: 'texture-compression-bc' };
  }
  if (vkFormat === 97) {
    return { format: 'rgba16float' };
  }
  throw new Error(`no WebGPU format mapped for VkFormat ${vkFormat}`);
}

export function mipCount(width: number, height: number): number {
  let n = 1;
  while ((Math.max(width, height) >>> n) > 0) n++;
  return n;
}
