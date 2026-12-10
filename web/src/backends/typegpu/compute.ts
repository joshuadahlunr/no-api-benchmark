// Idiomatic TypeGPU 0.12.12 compute workloads:
//   dispatch_chain, reduce, scan, sort, sgemm, cornell (SAH BVH path tracer), gpt2 (124M fp32)
//
// All 18 compute kernels are written in 'use gpu' TypeScript against TypeGPU schemas, workgroupVars,
// and bindGroupLayouts, executed through TgpuCommandEncoder / TgpuComputePass.

import { d, std, tgpu, type TgpuBindGroup, type TgpuComputeFn, type TgpuComputePipeline, type TgpuRoot } from 'typegpu';
import { buildComputePlan, COMPUTE_SLOTS, KernelId } from '../../harness/data.ts';
import type { FrameResult, GpuSample, Image, Params, Test } from '../../harness/types.ts';
import { alignUp, Frames, readBufferBytes, type WebGPUContext, wordsImage } from '../../harness/wgpu.ts';
import { nabHashGpu, nabPackColorGpu } from './microbenchmarks.ts';

// ---------------------------------------------------------------------------
// Bind group layouts (4 storage slots + uniform vec4u params)
// ---------------------------------------------------------------------------

const WordSlotsLayout = tgpu.bindGroupLayout({
  slot0: { storage: d.arrayOf(d.u32), access: 'mutable', visibility: ['compute'] },
  slot1: { storage: d.arrayOf(d.u32), access: 'mutable', visibility: ['compute'] },
  slot2: { storage: d.arrayOf(d.u32), access: 'mutable', visibility: ['compute'] },
  slot3: { storage: d.arrayOf(d.u32), access: 'mutable', visibility: ['compute'] },
});

const PtNode = d.struct({
  lo: d.vec4f,
  hi: d.vec4f,
});

const PtTri = d.struct({
  v0: d.vec4f,
  e1: d.vec4f,
  e2: d.vec4f,
});

const PathTraceSlotsLayout = tgpu.bindGroupLayout({
  nodes: { storage: d.arrayOf(PtNode), access: 'mutable', visibility: ['compute'] },
  tris: { storage: d.arrayOf(PtTri), access: 'mutable', visibility: ['compute'] },
  output: { storage: d.arrayOf(d.u32), access: 'mutable', visibility: ['compute'] },
  unused3: { storage: d.arrayOf(d.u32), access: 'mutable', visibility: ['compute'] },
});

const GptSlotsLayout = tgpu.bindGroupLayout({
  v0: { storage: d.arrayOf(d.vec4f), access: 'mutable', visibility: ['compute'] },
  v1: { storage: d.arrayOf(d.vec4f), access: 'mutable', visibility: ['compute'] },
  v2: { storage: d.arrayOf(d.vec4f), access: 'mutable', visibility: ['compute'] },
  v3: { storage: d.arrayOf(d.vec4f), access: 'mutable', visibility: ['compute'] },
});

const KernelParamsLayout = tgpu.bindGroupLayout({
  p: { uniform: d.vec4u, visibility: ['compute'] },
});

// ---------------------------------------------------------------------------
// Workgroup shared memory
// ---------------------------------------------------------------------------

const gsU = tgpu.workgroupVar(d.arrayOf(d.u32, 256));
const gsTotal = tgpu.workgroupVar(d.u32);
const gsCounts = tgpu.workgroupVar(d.arrayOf(d.u32, 8 * 256));
const gsA = tgpu.workgroupVar(d.arrayOf(d.f32, 256));
const gsB = tgpu.workgroupVar(d.arrayOf(d.f32, 256));
const gsN = tgpu.workgroupVar(d.u32);

const gsGptF = tgpu.workgroupVar(d.arrayOf(d.f32, 256));
const gsGptF4 = tgpu.workgroupVar(d.arrayOf(d.vec4f, 256));
const gsGptA = tgpu.workgroupVar(d.arrayOf(d.f32, 256));
const gsGptB = tgpu.workgroupVar(d.arrayOf(d.vec4f, 256));
const gsGptQ = tgpu.workgroupVar(d.arrayOf(d.vec4f, 16));
const gsGptP = tgpu.workgroupVar(d.arrayOf(d.f32, 256));
const gsGptK = tgpu.workgroupVar(d.u32);

// ---------------------------------------------------------------------------
// 1. dispatch_chain
// ---------------------------------------------------------------------------

const csChainDependent = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId },
})((inp) => {
  'use gpu';
  const i = KernelParamsLayout.$.p.x;
  const t = inp.lid.x;
  if (i === d.u32(0)) {
    WordSlotsLayout.$.slot0[t] = t;
  } else {
    WordSlotsLayout.$.slot0[t] = WordSlotsLayout.$.slot0[t] * d.u32(3) + i;
  }
});

const csChainIndependent = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId },
})((inp) => {
  'use gpu';
  const idx = KernelParamsLayout.$.p.x * d.u32(256) + inp.lid.x;
  WordSlotsLayout.$.slot0[idx] = nabHashGpu(idx);
});

// ---------------------------------------------------------------------------
// 2. reduce
// ---------------------------------------------------------------------------

const reduceShared = tgpu.fn([d.u32])((t) => {
  'use gpu';
  let stride = d.u32(128);
  while (stride > d.u32(0)) {
    if (t < stride) {
      gsU.$[t] = gsU.$[t] + gsU.$[t + stride];
    }
    std.workgroupBarrier();
    stride = stride >>> d.u32(1);
  }
});

const csReducePartial = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const n = KernelParamsLayout.$.p.x;
  const t = inp.lid.x;
  const base = inp.wgid.x * d.u32(4096);
  let sum = d.u32(0);
  for (let k = d.u32(0); k < d.u32(16); k++) {
    const idx = base + k * d.u32(256) + t;
    if (idx < n) {
      sum += WordSlotsLayout.$.slot0[idx];
    }
  }
  gsU.$[t] = sum;
  std.workgroupBarrier();
  reduceShared(t);
  if (t === d.u32(0)) {
    WordSlotsLayout.$.slot1[inp.wgid.x] = gsU.$[0];
  }
});

const csReduceFinal = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId },
})((inp) => {
  'use gpu';
  const count = KernelParamsLayout.$.p.x;
  const t = inp.lid.x;
  let sum = d.u32(0);
  for (let i = t; i < count; i += d.u32(256)) {
    sum += WordSlotsLayout.$.slot1[i];
  }
  gsU.$[t] = sum;
  std.workgroupBarrier();
  reduceShared(t);
  if (t === d.u32(0)) {
    WordSlotsLayout.$.slot2[0] = gsU.$[0];
  }
});

// ---------------------------------------------------------------------------
// 3. scan
// ---------------------------------------------------------------------------

const workgroupExclusiveScan = tgpu.fn([d.u32, d.u32], d.u32)((t, value) => {
  'use gpu';
  gsU.$[t] = value;
  std.workgroupBarrier();
  let offset = d.u32(1);
  while (offset < d.u32(256)) {
    let add = d.u32(0);
    if (t >= offset) {
      add = gsU.$[t - offset];
    }
    std.workgroupBarrier();
    gsU.$[t] = gsU.$[t] + add;
    std.workgroupBarrier();
    offset = offset << d.u32(1);
  }
  if (t === d.u32(0)) {
    gsTotal.$ = gsU.$[255];
  }
  const result = gsU.$[t] - value;
  std.workgroupBarrier();
  return result;
});

const csScanBlock = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const n = KernelParamsLayout.$.p.x;
  const t = inp.lid.x;
  const block = inp.wgid.x;
  const base = block * d.u32(1024) + t * d.u32(4);
  const values = d.arrayOf(d.u32, 4)();
  let local = d.u32(0);
  for (let k = d.u32(0); k < d.u32(4); k++) {
    const i = base + k;
    let v = d.u32(0);
    if (i < n) {
      v = WordSlotsLayout.$.slot0[i];
    }
    values[k] = v;
    local += v;
  }
  let prefix = workgroupExclusiveScan(t, local);
  for (let k = d.u32(0); k < d.u32(4); k++) {
    const i = base + k;
    if (i < n) {
      WordSlotsLayout.$.slot1[i] = prefix;
    }
    prefix += values[k];
  }
  if (t === d.u32(0)) {
    WordSlotsLayout.$.slot2[block] = gsTotal.$;
  }
});

const csScanBlockInPlace = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const n = KernelParamsLayout.$.p.x;
  const t = inp.lid.x;
  const block = inp.wgid.x;
  const base = block * d.u32(1024) + t * d.u32(4);
  const values = d.arrayOf(d.u32, 4)();
  let local = d.u32(0);
  for (let k = d.u32(0); k < d.u32(4); k++) {
    const i = base + k;
    let v = d.u32(0);
    if (i < n) {
      v = WordSlotsLayout.$.slot1[i];
    }
    values[k] = v;
    local += v;
  }
  let prefix = workgroupExclusiveScan(t, local);
  for (let k = d.u32(0); k < d.u32(4); k++) {
    const i = base + k;
    if (i < n) {
      WordSlotsLayout.$.slot1[i] = prefix;
    }
    prefix += values[k];
  }
  if (t === d.u32(0)) {
    WordSlotsLayout.$.slot2[block] = gsTotal.$;
  }
});

const csScanSums = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId },
})((inp) => {
  'use gpu';
  const n = KernelParamsLayout.$.p.x;
  const t = inp.lid.x;
  const base = t * d.u32(4);
  const values = d.arrayOf(d.u32, 4)();
  let local = d.u32(0);
  for (let k = d.u32(0); k < d.u32(4); k++) {
    const i = base + k;
    let v = d.u32(0);
    if (i < n) {
      v = WordSlotsLayout.$.slot2[i];
    }
    values[k] = v;
    local += v;
  }
  let prefix = workgroupExclusiveScan(t, local);
  for (let k = d.u32(0); k < d.u32(4); k++) {
    const i = base + k;
    if (i < n) {
      WordSlotsLayout.$.slot2[i] = prefix;
    }
    prefix += values[k];
  }
});

const csScanAdd = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const n = KernelParamsLayout.$.p.x;
  const offset = WordSlotsLayout.$.slot2[inp.wgid.x];
  const base = inp.wgid.x * d.u32(1024) + inp.lid.x * d.u32(4);
  for (let k = d.u32(0); k < d.u32(4); k++) {
    const i = base + k;
    if (i < n) {
      WordSlotsLayout.$.slot1[i] = WordSlotsLayout.$.slot1[i] + offset;
    }
  }
});

// ---------------------------------------------------------------------------
// 4. sort
// ---------------------------------------------------------------------------

const csSortHistogram = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const shift = KernelParamsLayout.$.p.y;
  const tiles = KernelParamsLayout.$.p.z;
  const t = inp.lid.x;
  const tile = inp.wgid.x;
  gsU.$[t] = (WordSlotsLayout.$.slot0[tile * d.u32(256) + t] >>> shift) & d.u32(15);
  std.workgroupBarrier();
  if (t < d.u32(16)) {
    let count = d.u32(0);
    for (let i = d.u32(0); i < d.u32(256); i++) {
      if (gsU.$[i] === t) {
        count += d.u32(1);
      }
    }
    WordSlotsLayout.$.slot1[t * tiles + tile] = count;
  }
});

const csSortScatter = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const shift = KernelParamsLayout.$.p.y;
  const tiles = KernelParamsLayout.$.p.z;
  const t = inp.lid.x;
  const tile = inp.wgid.x;
  const key = WordSlotsLayout.$.slot0[tile * d.u32(256) + t];
  const digit = (key >>> shift) & d.u32(15);
  const word = digit >>> d.u32(1);
  const half = (digit & d.u32(1)) * d.u32(16);

  for (let w = d.u32(0); w < d.u32(8); w++) {
    if (w === word) {
      gsCounts.$[w * d.u32(256) + t] = d.u32(1) << half;
    } else {
      gsCounts.$[w * d.u32(256) + t] = d.u32(0);
    }
  }
  std.workgroupBarrier();

  let offset = d.u32(1);
  while (offset < d.u32(256)) {
    const add = d.arrayOf(d.u32, 8)();
    for (let w = d.u32(0); w < d.u32(8); w++) {
      if (t >= offset) {
        add[w] = gsCounts.$[w * d.u32(256) + t - offset];
      } else {
        add[w] = d.u32(0);
      }
    }
    std.workgroupBarrier();
    for (let w = d.u32(0); w < d.u32(8); w++) {
      gsCounts.$[w * d.u32(256) + t] = gsCounts.$[w * d.u32(256) + t] + add[w];
    }
    std.workgroupBarrier();
    offset = offset << d.u32(1);
  }

  const rank = ((gsCounts.$[word * d.u32(256) + t] >>> half) & d.u32(0xffff)) - d.u32(1);
  const dstIdx = WordSlotsLayout.$.slot1[digit * tiles + tile] + rank;
  WordSlotsLayout.$.slot3[dstIdx] = key;
});

// ---------------------------------------------------------------------------
// 5. sgemm (16x16 tiled shared-memory GEMM)
// ---------------------------------------------------------------------------

const csSgemm = tgpu.computeFn({
  workgroupSize: [16, 16],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const tx = inp.lid.x;
  const ty = inp.lid.y;
  if (tx === d.u32(0) && ty === d.u32(0)) {
    gsN.$ = KernelParamsLayout.$.p.x;
  }
  const n = std.workgroupUniformLoad(gsN.$);
  const row = inp.wgid.y * d.u32(16) + ty;
  const col = inp.wgid.x * d.u32(16) + tx;
  let acc = d.f32(0);
  for (let k0 = d.u32(0); k0 < n; k0 += d.u32(16)) {
    gsA.$[ty * d.u32(16) + tx] = std.bitcast(d.u32, d.f32)(WordSlotsLayout.$.slot0[row * n + k0 + tx]);
    gsB.$[ty * d.u32(16) + tx] = std.bitcast(d.u32, d.f32)(WordSlotsLayout.$.slot1[(k0 + ty) * n + col]);
    std.workgroupBarrier();
    for (let k = d.u32(0); k < d.u32(16); k++) {
      acc += gsA.$[ty * d.u32(16) + k] * gsB.$[k * d.u32(16) + tx];
    }
    std.workgroupBarrier();
  }
  WordSlotsLayout.$.slot2[row * n + col] = std.bitcast(d.f32, d.u32)(acc);
});

// ---------------------------------------------------------------------------
// 6. cornell (SAH BVH compute path tracer)
// ---------------------------------------------------------------------------

const ptAlbedo = tgpu.fn([d.u32], d.vec3f)((m) => {
  'use gpu';
  if (m === d.u32(1)) {
    return d.vec3f(0.63, 0.065, 0.05);
  }
  if (m === d.u32(2)) {
    return d.vec3f(0.14, 0.45, 0.091);
  }
  if (m === d.u32(4)) {
    return d.vec3f(0.25, 0.35, 0.7);
  }
  return d.vec3f(0.725, 0.71, 0.68);
});

const ptSafe1 = tgpu.fn([d.f32], d.f32)((v) => {
  'use gpu';
  if (std.abs(v) < 1e-7) {
    if (v < d.f32(0)) {
      return -1e-7;
    }
    return 1e-7;
  }
  return v;
});

const ptSafe = tgpu.fn([d.vec3f], d.vec3f)((dir) => {
  'use gpu';
  return d.vec3f(ptSafe1(dir.x), ptSafe1(dir.y), ptSafe1(dir.z));
});

const ptNodeBox = tgpu.fn([d.u32, d.vec3f, d.vec3f, d.f32], d.f32)((index, o, inv, tmax) => {
  'use gpu';
  const node = PtNode(PathTraceSlotsLayout.$.nodes[index]);
  const t0 = (node.lo.xyz - o) * inv;
  const t1 = (node.hi.xyz - o) * inv;
  const lo = std.min(t0, t1);
  const hi = std.max(t0, t1);
  const tn = std.max(std.max(lo.x, lo.y), std.max(lo.z, d.f32(0)));
  const tf = std.min(std.min(hi.x, hi.y), std.min(hi.z, tmax));
  if (tn <= tf) {
    return tn;
  }
  return 1e30;
});

const ptTriangle = tgpu.fn([d.vec3f, d.vec3f, d.vec3f, d.vec3f, d.vec3f], d.f32)((o, dir, v0, e1, e2) => {
  'use gpu';
  const p = std.cross(dir, e2);
  const det = std.dot(e1, p);
  if (std.abs(det) < 1e-12) {
    return 1e30;
  }
  const inv = d.f32(1) / det;
  const s = o - v0;
  const u = std.dot(s, p) * inv;
  if (u < d.f32(0) || u > d.f32(1)) {
    return 1e30;
  }
  const q = std.cross(s, e1);
  const v = std.dot(dir, q) * inv;
  if (v < d.f32(0) || u + v > d.f32(1)) {
    return 1e30;
  }
  const t = std.dot(e2, q) * inv;
  if (t > 1e-5) {
    return t;
  }
  return 1e30;
});

const PtHitResult = d.struct({
  hit: d.u32,
  tHit: d.f32,
});

const ptTrace = tgpu.fn([d.vec3f, d.vec3f, d.f32, d.u32], PtHitResult)((o, dir, tmax, anyHit) => {
  'use gpu';
  const inv = d.vec3f(d.f32(1)) / dir;
  const stack = d.arrayOf(d.u32, 32)();
  let sp = d.u32(0);
  let nodeIdx = d.u32(0);
  let hit = d.u32(0xffffffff);
  let best = tmax;

  while (true) {
    const n = PtNode(PathTraceSlotsLayout.$.nodes[nodeIdx]);
    const a = std.bitcast(d.f32, d.u32)(n.lo.w);
    const count = std.bitcast(d.f32, d.u32)(n.hi.w);
    let descended = d.u32(0);

    if (count > d.u32(0)) {
      for (let i = d.u32(0); i < count; i++) {
        const tri = PtTri(PathTraceSlotsLayout.$.tris[a + i]);
        const t = ptTriangle(o, dir, tri.v0.xyz, tri.e1.xyz, tri.e2.xyz);
        if (t < best) {
          best = t;
          hit = a + i;
          if (anyHit !== d.u32(0)) {
            return PtHitResult({ hit, tHit: best });
          }
        }
      }
    } else {
      let tl = ptNodeBox(a, o, inv, best);
      let tr = ptNodeBox(a + d.u32(1), o, inv, best);
      let nearer = a;
      let farther = a + d.u32(1);
      if (tr < tl) {
        const tt = tl;
        tl = tr;
        tr = tt;
        nearer = a + d.u32(1);
        farther = a;
      }
      if (tl < 1e30) {
        if (tr < 1e30 && sp < d.u32(32)) {
          stack[sp] = farther;
          sp += d.u32(1);
        }
        nodeIdx = nearer;
        descended = d.u32(1);
      }
    }

    if (descended === d.u32(0)) {
      if (sp === d.u32(0)) {
        break;
      }
      sp -= d.u32(1);
      nodeIdx = stack[sp];
    }
  }
  return PtHitResult({ hit, tHit: best });
});

const csPathTrace = tgpu.computeFn({
  workgroupSize: [16, 16],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const size = KernelParamsLayout.$.p.x;
  const spp = KernelParamsLayout.$.p.y;
  const bounces = KernelParamsLayout.$.p.z;
  const x = inp.wgid.x * d.u32(16) + inp.lid.x;
  const y = inp.wgid.y * d.u32(16) + inp.lid.y;
  if (x >= size || y >= size) {
    return;
  }

  let rng = nabHashGpu(y * size + x);
  let sum = d.vec3f(d.f32(0));
  const lightEmission = d.vec3f(d.f32(17), d.f32(12), d.f32(4));
  const lightArea = 0.04;
  const pi = 3.14159265358979;

  for (let s = d.u32(0); s < spp; s++) {
    rng = nabHashGpu(rng);
    const rx = d.f32(rng >>> d.u32(8)) * (d.f32(1) / d.f32(16777216));
    rng = nabHashGpu(rng);
    const ry = d.f32(rng >>> d.u32(8)) * (d.f32(1) / d.f32(16777216));

    const px = (d.f32(x) + rx) / d.f32(size);
    const py = (d.f32(y) + ry) / d.f32(size);
    let o = d.vec3f(0.5, 0.5, d.f32(2));
    let dir = std.normalize(d.vec3f((px * d.f32(2) - d.f32(1)) * 0.5, (d.f32(1) - py * d.f32(2)) * 0.5, d.f32(-1)));
    let thr = d.vec3f(d.f32(1));
    let rad = d.vec3f(d.f32(0));

    for (let b = d.u32(0); b <= bounces; b++) {
      dir = ptSafe(dir);
      const res = ptTrace(o, dir, 1e30, d.u32(0));
      if (res.hit === d.u32(0xffffffff)) {
        break;
      }
      const hitTri = PtTri(PathTraceSlotsLayout.$.tris[res.hit]);
      const e1 = d.vec3f(hitTri.e1.xyz);
      const e2 = d.vec3f(hitTri.e2.xyz);
      const mat = std.bitcast(d.f32, d.u32)(hitTri.v0.w);
      if (mat === d.u32(3)) {
        if (b === d.u32(0)) {
          rad += thr * lightEmission;
        }
        break;
      }

      let n = std.normalize(std.cross(e1, e2));
      if (std.dot(n, dir) > d.f32(0)) {
        n = -n;
      }
      const p = o + dir * res.tHit + n * 1e-4;
      const alb = ptAlbedo(mat);

      rng = nabHashGpu(rng);
      const lu = d.f32(rng >>> d.u32(8)) * (d.f32(1) / d.f32(16777216));
      rng = nabHashGpu(rng);
      const lv = d.f32(rng >>> d.u32(8)) * (d.f32(1) / d.f32(16777216));
      const lp = d.vec3f(0.4 + 0.2 * lu, 0.998, 0.4 + 0.2 * lv);
      const l = lp - p;
      const dist2 = std.dot(l, l);
      const dist = std.sqrt(dist2);
      const wi = l / dist;
      const cs = std.dot(n, wi);
      const cl = wi.y;
      if (cs > d.f32(0) && cl > d.f32(0)) {
        const shadowRes = ptTrace(p, ptSafe(wi), dist * 0.999, d.u32(1));
        if (shadowRes.hit === d.u32(0xffffffff)) {
          rad += thr * alb * lightEmission * ((cs * cl * lightArea) / (dist2 * pi));
        }
      }
      if (b === bounces) {
        break;
      }
      thr *= alb;

      rng = nabHashGpu(rng);
      const r1 = d.f32(rng >>> d.u32(8)) * (d.f32(1) / d.f32(16777216));
      rng = nabHashGpu(rng);
      const r2 = d.f32(rng >>> d.u32(8)) * (d.f32(1) / d.f32(16777216));
      const phi = d.f32(2) * pi * r1;
      const r = std.sqrt(r2);
      let sgn = d.f32(1);
      if (n.z < d.f32(0)) {
        sgn = d.f32(-1);
      }
      const ka = d.f32(-1) / (sgn + n.z);
      const kb = n.x * n.y * ka;
      const tx = d.vec3f(d.f32(1) + sgn * n.x * n.x * ka, sgn * kb, -sgn * n.x);
      const ty = d.vec3f(kb, sgn + n.y * n.y * ka, -n.y);
      dir = std.normalize(
        tx * (r * std.cos(phi)) + ty * (r * std.sin(phi)) + n * std.sqrt(std.max(d.f32(0), d.f32(1) - r2)),
      );
      o = d.vec3f(p);
    }
    sum += rad;
  }

  const mean = sum / d.f32(spp);
  PathTraceSlotsLayout.$.output[y * size + x] = nabPackColorGpu(d.vec4f(std.sqrt(std.saturate(mean)), d.f32(1)));
});

// ---------------------------------------------------------------------------
// 7. GPT-2 124M fp32 kernels
// ---------------------------------------------------------------------------

const gptSum = tgpu.fn([d.u32, d.f32], d.f32)((t, v) => {
  'use gpu';
  gsGptF.$[t] = v;
  std.workgroupBarrier();
  let stride = d.u32(128);
  while (stride > d.u32(0)) {
    if (t < stride) {
      gsGptF.$[t] = gsGptF.$[t] + gsGptF.$[t + stride];
    }
    std.workgroupBarrier();
    stride = stride >>> d.u32(1);
  }
  const r = gsGptF.$[0];
  std.workgroupBarrier();
  return r;
});

const gptMax = tgpu.fn([d.u32, d.f32], d.f32)((t, v) => {
  'use gpu';
  gsGptF.$[t] = v;
  std.workgroupBarrier();
  let stride = d.u32(128);
  while (stride > d.u32(0)) {
    if (t < stride) {
      gsGptF.$[t] = std.max(gsGptF.$[t], gsGptF.$[t + stride]);
    }
    std.workgroupBarrier();
    stride = stride >>> d.u32(1);
  }
  const r = gsGptF.$[0];
  std.workgroupBarrier();
  return r;
});

const gptGelu = tgpu.fn([d.vec4f], d.vec4f)((x) => {
  'use gpu';
  const u = std.clamp(0.7978845608028654 * (x + 0.044715 * x * x * x), d.vec4f(d.f32(-15)), d.vec4f(d.f32(15)));
  const th = d.vec4f(d.f32(1)) - d.vec4f(d.f32(2)) / (std.exp(d.f32(2) * u) + d.vec4f(d.f32(1)));
  return 0.5 * x * (d.vec4f(d.f32(1)) + th);
});

const gptFinish = tgpu.fn([d.vec4f, d.u32, d.u32, d.u32], d.vec4f)((accIn, col4, outIdx, flags) => {
  'use gpu';
  let acc = accIn + GptSlotsLayout.$.v2[col4];
  if ((flags & d.u32(1)) !== d.u32(0)) {
    acc = gptGelu(acc);
  }
  if ((flags & d.u32(2)) !== d.u32(0)) {
    acc += GptSlotsLayout.$.v3[outIdx];
  }
  return d.vec4f(acc);
});

const gptScalarLoad0 = tgpu.fn([d.u32], d.f32)((index) => {
  'use gpu';
  const vec = GptSlotsLayout.$.v0[index >>> d.u32(2)];
  const comp = index & d.u32(3);
  if (comp === d.u32(0)) {
    return vec.x;
  }
  if (comp === d.u32(1)) {
    return vec.y;
  }
  if (comp === d.u32(2)) {
    return vec.z;
  }
  return vec.w;
});

const csGptEmbed = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const row = KernelParamsLayout.$.p.x + inp.wgid.x;
  const t = inp.lid.x;
  if (t >= d.u32(192)) {
    return;
  }
  const token = std.bitcast(d.f32, d.u32)(gptScalarLoad0(row));
  GptSlotsLayout.$.v3[row * d.u32(192) + t] =
    GptSlotsLayout.$.v1[token * d.u32(192) + t] + GptSlotsLayout.$.v2[row * d.u32(192) + t];
});

const csGptLayerNorm = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const row = KernelParamsLayout.$.p.x + inp.wgid.x;
  const t = inp.lid.x;
  let v = d.vec4f(d.f32(0));
  if (t < d.u32(192)) {
    v = d.vec4f(GptSlotsLayout.$.v0[row * d.u32(192) + t]);
  }
  const mean = gptSum(t, v.x + v.y + v.z + v.w) / d.f32(768);
  let dv = d.vec4f(d.f32(0));
  if (t < d.u32(192)) {
    dv = v - d.vec4f(mean);
  }
  const variance = gptSum(t, std.dot(dv, dv)) / d.f32(768);
  if (t < d.u32(192)) {
    GptSlotsLayout.$.v3[row * d.u32(192) + t] =
      dv * std.inverseSqrt(variance + 1e-5) * GptSlotsLayout.$.v1[t] + GptSlotsLayout.$.v2[t];
  }
});

const csGptMatmul = tgpu.computeFn({
  workgroupSize: [16, 16],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const tx = inp.lid.x;
  const ty = inp.lid.y;
  if (tx === d.u32(0) && ty === d.u32(0)) {
    gsGptK.$ = KernelParamsLayout.$.p.x;
  }
  const k = std.workgroupUniformLoad(gsGptK.$);
  const n4 = KernelParamsLayout.$.p.y >>> d.u32(2);
  const flags = KernelParamsLayout.$.p.z;
  const k4 = k >>> d.u32(2);
  const id = ty * d.u32(16) + tx;
  const row = inp.wgid.y * d.u32(16) + ty;
  const col4 = inp.wgid.x * d.u32(16) + tx;
  let acc = d.vec4f(d.f32(0));

  for (let k0 = d.u32(0); k0 < k; k0 += d.u32(16)) {
    if (id < d.u32(64)) {
      const r = id >>> d.u32(2);
      const q = id & d.u32(3);
      const a = GptSlotsLayout.$.v0[(inp.wgid.y * d.u32(16) + r) * k4 + (k0 >>> d.u32(2)) + q];
      const base = r * d.u32(16) + q * d.u32(4);
      gsGptA.$[base] = a.x;
      gsGptA.$[base + d.u32(1)] = a.y;
      gsGptA.$[base + d.u32(2)] = a.z;
      gsGptA.$[base + d.u32(3)] = a.w;
    }
    gsGptB.$[ty * d.u32(16) + tx] = d.vec4f(GptSlotsLayout.$.v1[(k0 + ty) * n4 + col4]);
    std.workgroupBarrier();
    for (let j = d.u32(0); j < d.u32(16); j++) {
      acc += gsGptA.$[ty * d.u32(16) + j] * gsGptB.$[j * d.u32(16) + tx];
    }
    std.workgroupBarrier();
  }
  const outIdx = row * n4 + col4;
  GptSlotsLayout.$.v3[outIdx] = gptFinish(acc, col4, outIdx, flags);
});

const csGptMatvec = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const k = KernelParamsLayout.$.p.x;
  const n4 = KernelParamsLayout.$.p.y >>> d.u32(2);
  const flags = KernelParamsLayout.$.p.z;
  const row = KernelParamsLayout.$.p.w;
  const t = inp.lid.x;
  const q = t & d.u32(15);
  const slice = t >>> d.u32(4);
  const col4 = inp.wgid.x * d.u32(16) + q;
  let acc = d.vec4f(d.f32(0));
  for (let i = slice; i < k; i += d.u32(16)) {
    acc += gptScalarLoad0(row * k + i) * GptSlotsLayout.$.v1[i * n4 + col4];
  }
  gsGptF4.$[t] = d.vec4f(acc);
  std.workgroupBarrier();
  if (slice !== d.u32(0)) {
    return;
  }
  let sum = d.vec4f(d.f32(0));
  for (let s = d.u32(0); s < d.u32(16); s++) {
    sum += gsGptF4.$[s * d.u32(16) + q];
  }
  const outIdx = row * n4 + col4;
  GptSlotsLayout.$.v3[outIdx] = gptFinish(sum, col4, outIdx, flags);
});

const csGptAttention = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const query = KernelParamsLayout.$.p.x + inp.wgid.x;
  const head4 = inp.wgid.y * d.u32(16);
  const t = inp.lid.x;
  if (t < d.u32(16)) {
    gsGptQ.$[t] = d.vec4f(GptSlotsLayout.$.v0[query * d.u32(576) + head4 + t]);
  }
  std.workgroupBarrier();

  let score = -1e30;
  if (t <= query) {
    let s = d.f32(0);
    for (let j = d.u32(0); j < d.u32(16); j++) {
      s += std.dot(gsGptQ.$[j], GptSlotsLayout.$.v0[t * d.u32(576) + d.u32(192) + head4 + j]);
    }
    score = s * 0.125;
  }
  const top = gptMax(t, score);
  let e = d.f32(0);
  if (t <= query) {
    e = std.exp(score - top);
  }
  const total = gptSum(t, e);
  gsGptP.$[t] = e / total;
  std.workgroupBarrier();

  const dim = t & d.u32(15);
  const slice = t >>> d.u32(4);
  let acc = d.vec4f(d.f32(0));
  for (let key = slice; key <= query; key += d.u32(16)) {
    acc += gsGptP.$[key] * GptSlotsLayout.$.v0[key * d.u32(576) + d.u32(384) + head4 + dim];
  }
  gsGptF4.$[t] = d.vec4f(acc);
  std.workgroupBarrier();
  if (slice !== d.u32(0)) {
    return;
  }
  let sum = d.vec4f(d.f32(0));
  for (let s = d.u32(0); s < d.u32(16); s++) {
    sum += gsGptF4.$[s * d.u32(16) + dim];
  }
  GptSlotsLayout.$.v1[query * d.u32(192) + head4 + dim] = d.vec4f(sum);
});

const csGptLogits = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const row = KernelParamsLayout.$.p.x;
  const outRow = KernelParamsLayout.$.p.y;
  const t = inp.lid.x;
  const lane = t & d.u32(31);
  const token = inp.wgid.x * d.u32(8) + (t >>> d.u32(5));
  let acc = d.f32(0);
  if (token < d.u32(50257)) {
    for (let j = lane; j < d.u32(192); j += d.u32(32)) {
      acc += std.dot(GptSlotsLayout.$.v0[row * d.u32(192) + j], GptSlotsLayout.$.v1[token * d.u32(192) + j]);
    }
  }
  gsGptF.$[t] = acc;
  std.workgroupBarrier();
  let stride = d.u32(16);
  while (stride > d.u32(0)) {
    if (lane < stride) {
      gsGptF.$[t] = gsGptF.$[t] + gsGptF.$[t + stride];
    }
    std.workgroupBarrier();
    stride = stride >>> d.u32(1);
  }
  if (lane === d.u32(0) && token < d.u32(50257)) {
    // Store scalar float into WordSlotsLayout.slot2 as bitcast u32 (avoids vec4 component race across 8 tokens/group!)
    WordSlotsLayout.$.slot2[outRow * d.u32(50257) + token] = std.bitcast(d.f32, d.u32)(gsGptF.$[t]);
  }
});

//WAIT: Check csGptLogits bindings!
// csGptLogits reads GptSlotsLayout.v0 (slot 0) and GptSlotsLayout.v1 (slot 1), and writes slot 2!
// In WebGPU/TypeGPU, all 4 slots of a single group must be in ONE bindGroupLayout (group 0).
// So let's define a dedicated GptLogitsLayout with v0 (vec4f), v1 (vec4f), logits (f32), unused3 (u32)!
const GptLogitsLayout = tgpu.bindGroupLayout({
  v0: { storage: d.arrayOf(d.vec4f), access: 'mutable', visibility: ['compute'] },
  v1: { storage: d.arrayOf(d.vec4f), access: 'mutable', visibility: ['compute'] },
  logits: { storage: d.arrayOf(d.f32), access: 'mutable', visibility: ['compute'] },
  unused3: { storage: d.arrayOf(d.u32), access: 'mutable', visibility: ['compute'] },
});

const csGptLogitsClean = tgpu.computeFn({
  workgroupSize: [256],
  in: { lid: d.builtin.localInvocationId, wgid: d.builtin.workgroupId },
})((inp) => {
  'use gpu';
  const row = KernelParamsLayout.$.p.x;
  const outRow = KernelParamsLayout.$.p.y;
  const t = inp.lid.x;
  const lane = t & d.u32(31);
  const token = inp.wgid.x * d.u32(8) + (t >>> d.u32(5));
  let acc = d.f32(0);
  if (token < d.u32(50257)) {
    for (let j = lane; j < d.u32(192); j += d.u32(32)) {
      acc += std.dot(GptLogitsLayout.$.v0[row * d.u32(192) + j], GptLogitsLayout.$.v1[token * d.u32(192) + j]);
    }
  }
  gsGptF.$[t] = acc;
  std.workgroupBarrier();
  let stride = d.u32(16);
  while (stride > d.u32(0)) {
    if (lane < stride) {
      gsGptF.$[t] = gsGptF.$[t] + gsGptF.$[t + stride];
    }
    std.workgroupBarrier();
    stride = stride >>> d.u32(1);
  }
  if (lane === d.u32(0) && token < d.u32(50257)) {
    GptLogitsLayout.$.logits[outRow * d.u32(50257) + token] = gsGptF.$[t];
  }
});
void csGptLogits;

function kernelFnAndLayoutKind(k: KernelId): {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  fn: TgpuComputeFn<any>;
  layoutKind: 'words' | 'pt' | 'gpt' | 'gptLogits';
} {
  switch (k) {
    case KernelId.ChainDependent: return { fn: csChainDependent, layoutKind: 'words' };
    case KernelId.ChainIndependent: return { fn: csChainIndependent, layoutKind: 'words' };
    case KernelId.ReducePartial: return { fn: csReducePartial, layoutKind: 'words' };
    case KernelId.ReduceFinal: return { fn: csReduceFinal, layoutKind: 'words' };
    case KernelId.ScanBlock: return { fn: csScanBlock, layoutKind: 'words' };
    case KernelId.ScanBlockInPlace: return { fn: csScanBlockInPlace, layoutKind: 'words' };
    case KernelId.ScanSums: return { fn: csScanSums, layoutKind: 'words' };
    case KernelId.ScanAdd: return { fn: csScanAdd, layoutKind: 'words' };
    case KernelId.SortHistogram: return { fn: csSortHistogram, layoutKind: 'words' };
    case KernelId.SortScatter: return { fn: csSortScatter, layoutKind: 'words' };
    case KernelId.Sgemm: return { fn: csSgemm, layoutKind: 'words' };
    case KernelId.PathTrace: return { fn: csPathTrace, layoutKind: 'pt' };
    case KernelId.GptEmbed: return { fn: csGptEmbed, layoutKind: 'gpt' };
    case KernelId.GptLayerNorm: return { fn: csGptLayerNorm, layoutKind: 'gpt' };
    case KernelId.GptMatmul: return { fn: csGptMatmul, layoutKind: 'gpt' };
    case KernelId.GptMatvec: return { fn: csGptMatvec, layoutKind: 'gpt' };
    case KernelId.GptAttention: return { fn: csGptAttention, layoutKind: 'gpt' };
    case KernelId.GptLogits: return { fn: csGptLogitsClean, layoutKind: 'gptLogits' };
  }
}

export async function createTypeGpuCompute(
  root: TgpuRoot,
  ctx: WebGPUContext,
  test: string,
  params: Params,
): Promise<Test> {
  const plan = await buildComputePlan(test, params);

  // Allocate storage buffers (padded up to 16 bytes so vec4f / PtNode / PtTri views always align cleanly)
  const rawBuffers: GPUBuffer[] = [];
  for (const b of plan.buffers) {
    const size = alignUp(Math.max(48, b.bytes), 16);
    const gpuBuf = ctx.device.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    if (b.init && b.init.byteLength > 0) {
      ctx.queue.writeBuffer(gpuBuf, 0, b.init.buffer, b.init.byteOffset, b.init.byteLength);
    }
    rawBuffers.push(gpuBuf);
  }
  const dummies: GPUBuffer[] = [];
  for (let i = 0; i < COMPUTE_SLOTS; i++) {
    dummies.push(
      ctx.device.createBuffer({
        size: 256,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      }),
    );
  }

  const pipelines = new Map<KernelId, TgpuComputePipeline>();
  for (const k of plan.kernels) {
    const { fn } = kernelFnAndLayoutKind(k);
    const p = root.createComputePipeline({ compute: fn });
    p.initSync();
    pipelines.set(k, p);
  }

  // Deduplicate storage bind groups and uniform parameter bind groups at setup
  const slotGroups = new Map<string, TgpuBindGroup>();
  const paramGroups = new Map<string, TgpuBindGroup>();
  const ownedUniforms: { destroy(): void }[] = [];

  const stepPipelines: TgpuComputePipeline[] = [];
  const stepSlotGroups: TgpuBindGroup[] = [];
  const stepParamGroups: TgpuBindGroup[] = [];

  for (const s of plan.steps) {
    const { layoutKind } = kernelFnAndLayoutKind(s.kernel);
    const slotKey = `${layoutKind}:${s.slots.join(',')}`;
    let sg = slotGroups.get(slotKey);
    if (!sg) {
      const b0 = s.slots[0] >= 0 ? rawBuffers[s.slots[0]] : dummies[0];
      const b1 = s.slots[1] >= 0 ? rawBuffers[s.slots[1]] : dummies[1];
      const b2 = s.slots[2] >= 0 ? rawBuffers[s.slots[2]] : dummies[2];
      const b3 = s.slots[3] >= 0 ? rawBuffers[s.slots[3]] : dummies[3];
      if (layoutKind === 'pt') {
        sg = root.createBindGroup(PathTraceSlotsLayout, { nodes: b0, tris: b1, output: b2, unused3: b3 });
      } else if (layoutKind === 'gpt') {
        sg = root.createBindGroup(GptSlotsLayout, { v0: b0, v1: b1, v2: b2, v3: b3 });
      } else if (layoutKind === 'gptLogits') {
        sg = root.createBindGroup(GptLogitsLayout, { v0: b0, v1: b1, logits: b2, unused3: b3 });
      } else {
        sg = root.createBindGroup(WordSlotsLayout, { slot0: b0, slot1: b1, slot2: b2, slot3: b3 });
      }
      slotGroups.set(slotKey, sg);
    }

    const paramKey = s.params.join(',');
    let pg = paramGroups.get(paramKey);
    if (!pg) {
      const uBuf = root.createBuffer(d.vec4u).$usage('uniform');
      uBuf.write(new Uint32Array(s.params));
      root.unwrap(uBuf);
      ownedUniforms.push(uBuf);
      pg = root.createBindGroup(KernelParamsLayout, { p: uBuf });
      paramGroups.set(paramKey, pg);
    }

    stepPipelines.push(pipelines.get(s.kernel)!);
    stepSlotGroups.push(sg);
    stepParamGroups.push(pg);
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
      const pass = encoder.beginComputePass({
        timestampWrites: frames.passTimestamps(),
      });

      let boundPipe: TgpuComputePipeline | null = null;
      let boundSlots: TgpuBindGroup | null = null;
      let boundParams: TgpuBindGroup | null = null;

      const count = plan.steps.length;
      for (let i = 0; i < count; i++) {
        const pipe = stepPipelines[i];
        const sg = stepSlotGroups[i];
        const pg = stepParamGroups[i];
        if (pipe !== boundPipe) {
          pass.setPipeline(pipe);
          boundPipe = pipe;
        }
        if (sg !== boundSlots) {
          pass.setBindGroup(sg);
          boundSlots = sg;
        }
        if (pg !== boundParams) {
          pass.setBindGroup(pg);
          boundParams = pg;
        }
        const step = plan.steps[i];
        pass.dispatchWorkgroups(step.groupsX, step.groupsY, 1);
      }

      pass.end();
      frames.submit();
      const cpu_ns = (performance.now() - t0) * 1e6;
      frames.submitted();
      return { cpu_ns, gpu };
    },
    drain: () => frames.drain(),
    async readback(): Promise<Image> {
      const bytes = await readBufferBytes(ctx, rawBuffers[plan.result], plan.resultBytes);
      return wordsImage(bytes);
    },
    destroy() {
      frames.destroy();
      for (const u of ownedUniforms) u.destroy();
      for (const b of rawBuffers) b.destroy();
      for (const dBuf of dummies) dBuf.destroy();
    },
  };
}
