// Idiomatic Three.js r187 (WebGPURenderer + TSL) compute workloads:
//   dispatch_chain, reduce, scan, sort, sgemm, cornell (SAH BVH path tracer), gpt2 (124M fp32)
//
// All 18 kernels are authored in TSL (three/tsl: Fn, storage, workgroupArray, workgroupBarrier,
// Loop, If, bitcast, localId, workgroupId) and dispatched in a single batched compute pass via
// renderer.compute(stepNodes) with readback via renderer.getArrayBufferAsync().

import * as THREE from 'three/webgpu';
import {
  abs,
  array,
  bitcast,
  bool,
  Break,
  clamp,
  compute,
  Continue,
  cos,
  cross,
  dot,
  exp,
  float,
  Fn,
  If,
  inverseSqrt,
  length,
  localId,
  Loop,
  max,
  min,
  normalize,
  Return,
  round,
  saturate,
  sin,
  sqrt,
  storage,
  uint,
  uniform,
  vec3,
  vec4,
  workgroupArray,
  workgroupBarrier,
  workgroupId,
} from 'three/tsl';
import { buildComputePlan, KernelId } from '../../harness/data.ts';
import type { FrameResult, GpuSample, Image, Params, Test } from '../../harness/types.ts';
import { alignUp, FrameSlot, type WebGPUContext, wordsImage } from '../../harness/wgpu.ts';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type TslNode = any;

const GROUP = 256;
const GPT_C = 768;
const GPT_C4 = 192;
const GPT_QKV4 = 576;
const GPT_VOCAB = 50257;
const PT_STACK = 32;
const PT_NONE = 0xffffffff;
const PT_LIGHT = 3;
const PT_MISS = 1e30;
const PT_PI = 3.14159265358979;
const PT_LIGHT_AREA = (0.6 - 0.4) * (0.6 - 0.4);

// Hash matching shaders/common/nab_common.slang
const nabHashTsl = Fn(([xIn]: [TslNode]) => {
  const h = uint(xIn).add(uint(0x9e3779b9)).toVar();
  h.assign(h.bitXor(h.shiftRight(uint(16))).mul(uint(0x7feb352d)));
  h.assign(h.bitXor(h.shiftRight(uint(15))).mul(uint(0x846ca68b)));
  return h.bitXor(h.shiftRight(uint(16)));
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

const gptGeluTsl = Fn(([x]: [TslNode]) => {
  const u = clamp(x.add(x.mul(x).mul(x).mul(0.044715)).mul(0.7978845608028654), -15.0, 15.0);
  const th = float(1.0).sub(float(2.0).div(exp(u.mul(2.0)).add(1.0)));
  return x.mul(0.5).mul(th.add(1.0));
});

const ptAlbedoTsl = Fn(([m]: [TslNode]) => {
  const out = vec3(0.725, 0.71, 0.68).toVar();
  If(m.equal(uint(1)), () => {
    out.assign(vec3(0.63, 0.065, 0.05));
  })
    .ElseIf(m.equal(uint(2)), () => {
      out.assign(vec3(0.14, 0.45, 0.091));
    })
    .ElseIf(m.equal(uint(4)), () => {
      out.assign(vec3(0.25, 0.35, 0.7));
    });
  return out;
});

const ptSafe1Tsl = Fn(([v]: [TslNode]) => {
  return abs(v).lessThan(1e-7).select(v.lessThan(0.0).select(float(-1e-7), float(1e-7)), v);
});

const ptSafeTsl = Fn(([d]: [TslNode]) => {
  return vec3(ptSafe1Tsl(d.x), ptSafe1Tsl(d.y), ptSafe1Tsl(d.z));
});

const ptTriangleTsl = Fn(([o, d, v0, e1, e2]: [TslNode, TslNode, TslNode, TslNode, TslNode]) => {
  const res = float(PT_MISS).toVar();
  const p = cross(d, e2);
  const det = dot(e1, p);
  If(abs(det).greaterThanEqual(1e-12), () => {
    const inv = float(1.0).div(det);
    const s = o.sub(v0);
    const u = dot(s, p).mul(inv);
    If(u.greaterThanEqual(0.0).and(u.lessThanEqual(1.0)), () => {
      const q = cross(s, e1);
      const v = dot(d, q).mul(inv);
      If(v.greaterThanEqual(0.0).and(u.add(v).lessThanEqual(1.0)), () => {
        const t = dot(e2, q).mul(inv);
        If(t.greaterThan(1e-5), () => {
          res.assign(t);
        });
      });
    });
  });
  return res;
});

interface BufferViews {
  attr: THREE.StorageBufferAttribute;
  words: number;
  u32RO: TslNode;
  u32RW: TslNode;
  f32RO: TslNode;
  f32RW: TslNode;
  v4RO: TslNode;
  v4RW: TslNode;
}

function makeBufferViews(bytes: number, init: Uint8Array | null): BufferViews {
  const alignedBytes = alignUp(Math.max(48, bytes), 16);
  const words = alignedBytes >>> 2;
  const arr = new Uint32Array(words);
  if (init && init.byteLength > 0) {
    new Uint8Array(arr.buffer).set(init.subarray(0, Math.min(init.byteLength, alignedBytes)));
  }
  const attr = new THREE.StorageBufferAttribute(arr, 1);
  return {
    attr,
    words,
    u32RO: storage(attr, 'uint', words).toReadOnly(),
    u32RW: storage(attr, 'uint', words),
    f32RO: storage(attr, 'float', words).toReadOnly(),
    f32RW: storage(attr, 'float', words),
    v4RO: storage(attr, 'vec4', words >>> 2).toReadOnly(),
    v4RW: storage(attr, 'vec4', words >>> 2),
  };
}

function buildKernelComputeNode(
  kernel: KernelId,
  slots: readonly [number, number, number, number],
  bufs: BufferViews[],
  p0: TslNode,
  p1: TslNode,
  p2: TslNode,
  p3: TslNode,
  groupsX: number,
  groupsY: number,
): TslNode {
  const s = (idx: number) => bufs[slots[idx]];

  switch (kernel) {
    case KernelId.ChainDependent: {
      const data = s(0).u32RW;
      const fn = Fn(() => {
        const t = localId.x;
        const nextVal = p0.equal(uint(0)).select(t, data.element(t).mul(uint(3)).add(p0));
        data.element(t).assign(nextVal);
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.ChainIndependent: {
      const out = s(0).u32RW;
      const fn = Fn(() => {
        const index = p0.mul(uint(GROUP)).add(localId.x);
        out.element(index).assign(nabHashTsl(index));
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.ReducePartial: {
      const inp = s(0).u32RO;
      const partials = s(1).u32RW;
      const gsU = workgroupArray('uint', GROUP);
      const fn = Fn(() => {
        const t = localId.x;
        const base = workgroupId.x.mul(uint(4096));
        const sum = uint(0).toVar();
        Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i }) => {
          const idx = base.add(i.mul(uint(GROUP))).add(t);
          If(idx.lessThan(p0), () => {
            sum.addAssign(inp.element(idx));
          });
        });
        gsU.element(t).assign(sum);
        workgroupBarrier();
        for (let stride = 128; stride > 0; stride >>= 1) {
          If(t.lessThan(uint(stride)), () => {
            gsU.element(t).addAssign(gsU.element(t.add(uint(stride))));
          });
          workgroupBarrier();
        }
        If(t.equal(uint(0)), () => {
          partials.element(workgroupId.x).assign(gsU.element(uint(0)));
        });
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.ReduceFinal: {
      const partials = s(1).u32RO;
      const out = s(2).u32RW;
      const gsU = workgroupArray('uint', GROUP);
      const fn = Fn(() => {
        const t = localId.x;
        const sum = uint(0).toVar();
        const i = uint(t).toVar();
        Loop(i.lessThan(p0), () => {
          sum.addAssign(partials.element(i));
          i.addAssign(uint(GROUP));
        });
        gsU.element(t).assign(sum);
        workgroupBarrier();
        for (let stride = 128; stride > 0; stride >>= 1) {
          If(t.lessThan(uint(stride)), () => {
            gsU.element(t).addAssign(gsU.element(t.add(uint(stride))));
          });
          workgroupBarrier();
        }
        If(t.equal(uint(0)), () => {
          out.element(uint(0)).assign(gsU.element(uint(0)));
        });
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.ScanBlock:
    case KernelId.ScanBlockInPlace:
    case KernelId.ScanSums: {
      const isInPlace = kernel === KernelId.ScanBlockInPlace;
      const isSums = kernel === KernelId.ScanSums;
      const inBuf = isSums ? s(2).u32RW : isInPlace ? s(1).u32RW : s(0).u32RO;
      const outBuf = isSums ? s(2).u32RW : s(1).u32RW;
      const sumsBuf = s(2).u32RW;
      const gsU = workgroupArray('uint', GROUP);
      const fn = Fn(() => {
        const t = localId.x;
        const block = isSums ? uint(0) : workgroupId.x;
        const base = block.mul(uint(1024)).add(t.mul(uint(4)));
        const v0 = base.lessThan(p0).select(inBuf.element(base), uint(0)).toConst();
        const v1 = base.add(uint(1)).lessThan(p0).select(inBuf.element(base.add(uint(1))), uint(0)).toConst();
        const v2 = base.add(uint(2)).lessThan(p0).select(inBuf.element(base.add(uint(2))), uint(0)).toConst();
        const v3 = base.add(uint(3)).lessThan(p0).select(inBuf.element(base.add(uint(3))), uint(0)).toConst();
        const local = v0.add(v1).add(v2).add(v3).toConst();
        gsU.element(t).assign(local);
        workgroupBarrier();
        for (let offset = 1; offset < GROUP; offset <<= 1) {
          const add = t.greaterThanEqual(uint(offset)).select(gsU.element(t.sub(uint(offset))), uint(0)).toConst();
          workgroupBarrier();
          gsU.element(t).addAssign(add);
          workgroupBarrier();
        }
        const total = gsU.element(uint(GROUP - 1)).toConst();
        const prefix = gsU.element(t).sub(local).toVar();
        workgroupBarrier();
        If(base.lessThan(p0), () => { outBuf.element(base).assign(prefix); });
        prefix.addAssign(v0);
        If(base.add(uint(1)).lessThan(p0), () => { outBuf.element(base.add(uint(1))).assign(prefix); });
        prefix.addAssign(v1);
        If(base.add(uint(2)).lessThan(p0), () => { outBuf.element(base.add(uint(2))).assign(prefix); });
        prefix.addAssign(v2);
        If(base.add(uint(3)).lessThan(p0), () => { outBuf.element(base.add(uint(3))).assign(prefix); });
        if (!isSums) {
          If(t.equal(uint(0)), () => {
            sumsBuf.element(block).assign(total);
          });
        }
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.ScanAdd: {
      const data = s(1).u32RW;
      const sums = s(2).u32RO;
      const fn = Fn(() => {
        const offset = sums.element(workgroupId.x).toConst();
        const base = workgroupId.x.mul(uint(1024)).add(localId.x.mul(uint(4)));
        Loop({ start: uint(0), end: uint(4), type: 'uint', condition: '<' }, ({ i }) => {
          const idx = base.add(i);
          If(idx.lessThan(p0), () => {
            data.element(idx).addAssign(offset);
          });
        });
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.SortHistogram: {
      const keys = s(0).u32RO;
      const hist = s(1).u32RW;
      const gsU = workgroupArray('uint', GROUP);
      const fn = Fn(() => {
        const t = localId.x;
        const tile = workgroupId.x;
        gsU.element(t).assign(keys.element(tile.mul(uint(GROUP)).add(t)).shiftRight(p1).bitAnd(uint(15)));
        workgroupBarrier();
        If(t.lessThan(uint(16)), () => {
          const count = uint(0).toVar();
          Loop({ start: uint(0), end: uint(GROUP), type: 'uint', condition: '<' }, ({ i }) => {
            count.addAssign(gsU.element(i).equal(t).select(uint(1), uint(0)));
          });
          hist.element(t.mul(p2).add(tile)).assign(count);
        });
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.SortScatter: {
      const keysIn = s(0).u32RO;
      const hist = s(1).u32RO;
      const keysOut = s(3).u32RW;
      const gsCounts = workgroupArray('uint', 8 * GROUP);
      const fn = Fn(() => {
        const t = localId.x;
        const tile = workgroupId.x;
        const key = keysIn.element(tile.mul(uint(GROUP)).add(t)).toConst();
        const digit = key.shiftRight(p1).bitAnd(uint(15)).toConst();
        const word = digit.shiftRight(uint(1)).toConst();
        const half = digit.bitAnd(uint(1)).mul(uint(16)).toConst();
        const oneHot = uint(1).shiftLeft(half).toConst();
        for (let w = 0; w < 8; w++) {
          gsCounts.element(uint(w * GROUP).add(t)).assign(word.equal(uint(w)).select(oneHot, uint(0)));
        }
        workgroupBarrier();
        for (let offset = 1; offset < GROUP; offset <<= 1) {
          const adds: TslNode[] = [];
          for (let w = 0; w < 8; w++) {
            adds.push(
              t
                .greaterThanEqual(uint(offset))
                .select(gsCounts.element(uint(w * GROUP).add(t.sub(uint(offset)))), uint(0))
                .toConst(),
            );
          }
          workgroupBarrier();
          for (let w = 0; w < 8; w++) {
            gsCounts.element(uint(w * GROUP).add(t)).addAssign(adds[w]);
          }
          workgroupBarrier();
        }
        const rank = gsCounts
          .element(word.mul(uint(GROUP)).add(t))
          .shiftRight(half)
          .bitAnd(uint(0xffff))
          .sub(uint(1));
        keysOut.element(hist.element(digit.mul(p2).add(tile)).add(rank)).assign(key);
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.Sgemm: {
      const matA = s(0).u32RO;
      const matB = s(1).u32RO;
      const matC = s(2).u32RW;
      const gsA = workgroupArray('float', 256);
      const gsB = workgroupArray('float', 256);
      const fn = Fn(() => {
        const tx = localId.x;
        const ty = localId.y;
        const row = workgroupId.y.mul(uint(16)).add(ty);
        const col = workgroupId.x.mul(uint(16)).add(tx);
        const acc = float(0.0).toVar();
        const k0 = uint(0).toVar();
        Loop(k0.lessThan(p0), () => {
          gsA.element(ty.mul(uint(16)).add(tx)).assign(bitcast(matA.element(row.mul(p0).add(k0).add(tx)), 'float'));
          gsB.element(ty.mul(uint(16)).add(tx)).assign(bitcast(matB.element(k0.add(ty).mul(p0).add(col)), 'float'));
          workgroupBarrier();
          Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i }) => {
            acc.addAssign(gsA.element(ty.mul(uint(16)).add(i)).mul(gsB.element(i.mul(uint(16)).add(tx))));
          });
          workgroupBarrier();
          k0.addAssign(uint(16));
        });
        matC.element(row.mul(p0).add(col)).assign(bitcast(acc, 'uint'));
      });
      return compute(fn(), [groupsX, groupsY, 1], [16, 16, 1]);
    }

    case KernelId.PathTrace: {
      const nodesV4 = s(0).v4RO;
      const trisV4 = s(1).v4RO;
      const outPixels = s(2).u32RW;

      const ptNodeBox = Fn(([idx, o, inv, tmax]: [TslNode, TslNode, TslNode, TslNode]) => {
        const loN = nodesV4.element(idx.mul(uint(2)));
        const hiN = nodesV4.element(idx.mul(uint(2)).add(uint(1)));
        const t0 = loN.xyz.sub(o).mul(inv);
        const t1 = hiN.xyz.sub(o).mul(inv);
        const lo = min(t0, t1);
        const hi = max(t0, t1);
        const tn = max(max(lo.x, lo.y), max(lo.z, 0.0));
        const tf = min(min(hi.x, hi.y), min(hi.z, tmax));
        return tn.lessThanEqual(tf).select(tn, float(PT_MISS));
      });

      const ptTrace = Fn(([o, d, tmax, anyHit]: [TslNode, TslNode, TslNode, TslNode]) => {
        const inv = vec3(1.0).div(d);
        const stack = array('uint', PT_STACK).toVar();
        const sp = uint(0).toVar();
        const node = uint(0).toVar();
        const hit = uint(PT_NONE).toVar();
        const best = float(tmax).toVar();
        const done = bool(false).toVar();
        Loop(done.not(), () => {
          const loN = nodesV4.element(node.mul(uint(2)));
          const hiN = nodesV4.element(node.mul(uint(2)).add(uint(1)));
          const a = bitcast(loN.w, 'uint');
          const count = bitcast(hiN.w, 'uint');
          If(count.greaterThan(uint(0)), () => {
            Loop({ start: uint(0), end: count, type: 'uint', condition: '<' }, ({ i }) => {
              const ti = a.add(i);
              const base = ti.mul(uint(3));
              const tv0 = trisV4.element(base).xyz;
              const te1 = trisV4.element(base.add(uint(1))).xyz;
              const te2 = trisV4.element(base.add(uint(2))).xyz;
              const t = ptTriangleTsl(o, d, tv0, te1, te2);
              If(t.lessThan(best), () => {
                best.assign(t);
                hit.assign(ti);
                If(anyHit, () => {
                  done.assign(true);
                  Break();
                });
              });
            });
            If(done, () => {
              Break();
            });
          }).Else(() => {
            const tl = ptNodeBox(a, o, inv, best).toVar();
            const tr = ptNodeBox(a.add(uint(1)), o, inv, best).toVar();
            const nearer = uint(a).toVar();
            const farther = a.add(uint(1)).toVar();
            If(tr.lessThan(tl), () => {
              const tt = float(tl).toConst();
              tl.assign(tr);
              tr.assign(tt);
              nearer.assign(a.add(uint(1)));
              farther.assign(a);
            });
            If(tl.lessThan(float(PT_MISS)), () => {
              If(tr.lessThan(float(PT_MISS)).and(sp.lessThan(uint(PT_STACK))), () => {
                stack.element(sp).assign(farther);
                sp.addAssign(uint(1));
              });
              node.assign(nearer);
              Continue();
            });
          });
          If(sp.equal(uint(0)), () => {
            Break();
          });
          sp.subAssign(uint(1));
          node.assign(stack.element(sp));
        });
        // Pack (hit as float bits, best t) into vec2
        return vec4(bitcast(hit, 'float'), best, 0.0, 0.0);
      });

      const fn = Fn(() => {
        const size = p0;
        const spp = p1;
        const bounces = p2;
        const x = workgroupId.x.mul(uint(16)).add(localId.x);
        const y = workgroupId.y.mul(uint(16)).add(localId.y);
        If(x.greaterThanEqual(size).or(y.greaterThanEqual(size)), () => {
          Return();
        });
        const rng = nabHashTsl(y.mul(size).add(x)).toVar();
        const nextRand = () => {
          rng.assign(nabHashTsl(rng));
          return float(rng.shiftRight(uint(8))).mul(1.0 / 16777216.0).toConst();
        };
        const sum = vec3(0.0, 0.0, 0.0).toVar();
        const lightEmission = vec3(17.0, 12.0, 4.0);
        Loop({ start: uint(0), end: spp, type: 'uint', condition: '<' }, () => {
          const rx = nextRand();
          const ry = nextRand();
          const px = float(x).add(rx).div(float(size));
          const py = float(y).add(ry).div(float(size));
          const o = vec3(0.5, 0.5, 2.0).toVar();
          const d = normalize(vec3(px.mul(2.0).sub(1.0).mul(0.5), float(1.0).sub(py.mul(2.0)).mul(0.5), -1.0)).toVar();
          const thr = vec3(1.0, 1.0, 1.0).toVar();
          const rad = vec3(0.0, 0.0, 0.0).toVar();
          const b = uint(0).toVar();
          Loop(b.lessThanEqual(bounces), () => {
            d.assign(ptSafeTsl(d));
            const res = ptTrace(o, d, float(PT_MISS), bool(false));
            const tri = bitcast(res.x, 'uint');
            const tHit = res.y;
            If(tri.equal(uint(PT_NONE)), () => {
              Break();
            });
            const base = tri.mul(uint(3));
            const tv0 = trisV4.element(base);
            const te1 = trisV4.element(base.add(uint(1))).xyz;
            const te2 = trisV4.element(base.add(uint(2))).xyz;
            const mat = bitcast(tv0.w, 'uint');
            If(mat.equal(uint(PT_LIGHT)), () => {
              If(b.equal(uint(0)), () => {
                rad.addAssign(thr.mul(lightEmission));
              });
              Break();
            });
            const n = normalize(cross(te1, te2)).toVar();
            If(dot(n, d).greaterThan(0.0), () => {
              n.assign(n.negate());
            });
            const p = o.add(d.mul(tHit)).add(n.mul(1e-4)).toConst();
            const alb = ptAlbedoTsl(mat).toConst();

            const lu = nextRand();
            const lv = nextRand();
            const lp = vec3(float(0.4).add(lu.mul(0.2)), 0.998, float(0.4).add(lv.mul(0.2)));
            const l = lp.sub(p);
            const dist2 = dot(l, l);
            const dist = sqrt(dist2);
            const wi = l.div(dist);
            const cs = dot(n, wi);
            const cl = wi.y;
            If(cs.greaterThan(0.0).and(cl.greaterThan(0.0)), () => {
              const sres = ptTrace(p, ptSafeTsl(wi), dist.mul(0.999), bool(true));
              const shit = bitcast(sres.x, 'uint');
              If(shit.equal(uint(PT_NONE)), () => {
                rad.addAssign(thr.mul(alb).mul(lightEmission).mul(cs.mul(cl).mul(PT_LIGHT_AREA).div(dist2.mul(PT_PI))));
              });
            });
            If(b.equal(bounces), () => {
              Break();
            });
            thr.mulAssign(alb);

            const r1 = nextRand();
            const r2 = nextRand();
            const phi = r1.mul(2.0 * PT_PI);
            const r = sqrt(r2);
            const sgn = n.z.greaterThanEqual(0.0).select(float(1.0), float(-1.0));
            const ka = float(-1.0).div(sgn.add(n.z));
            const kb = n.x.mul(n.y).mul(ka);
            const tx = vec3(float(1.0).add(sgn.mul(n.x).mul(n.x).mul(ka)), sgn.mul(kb), sgn.negate().mul(n.x));
            const ty = vec3(kb, sgn.add(n.y.mul(n.y).mul(ka)), n.y.negate());
            d.assign(
              normalize(
                tx
                  .mul(r.mul(cos(phi)))
                  .add(ty.mul(r.mul(sin(phi))))
                  .add(n.mul(sqrt(max(0.0, float(1.0).sub(r2))))),
              ),
            );
            o.assign(p);
            b.addAssign(uint(1));
          });
          sum.addAssign(rad);
        });
        const m = sum.div(float(spp));
        outPixels.element(y.mul(size).add(x)).assign(nabPackColorTsl(vec4(sqrt(saturate(m)), 1.0)));
      });
      return compute(fn(), [groupsX, groupsY, 1], [16, 16, 1]);
    }

    case KernelId.GptEmbed: {
      const tokens = s(0).u32RO;
      const wte = s(1).v4RO;
      const wpe = s(2).v4RO;
      const outX = s(3).v4RW;
      const fn = Fn(() => {
        const row = p0.add(workgroupId.x);
        const t = localId.x;
        If(t.greaterThanEqual(uint(GPT_C4)), () => {
          Return();
        });
        const token = tokens.element(row);
        outX
          .element(row.mul(uint(GPT_C4)).add(t))
          .assign(wte.element(token.mul(uint(GPT_C4)).add(t)).add(wpe.element(row.mul(uint(GPT_C4)).add(t))));
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.GptLayerNorm: {
      const inp = s(0).v4RO;
      const gain = s(1).v4RO;
      const bias = s(2).v4RO;
      const out = s(3).v4RW;
      const gsF = workgroupArray('float', GROUP);
      const fn = Fn(() => {
        const row = p0.add(workgroupId.x);
        const t = localId.x;
        const active = t.lessThan(uint(GPT_C4));
        const v = active.select(inp.element(row.mul(uint(GPT_C4)).add(t)), vec4(0.0)).toConst();

        gsF.element(t).assign(v.x.add(v.y).add(v.z).add(v.w));
        workgroupBarrier();
        for (let stride = 128; stride > 0; stride >>= 1) {
          If(t.lessThan(uint(stride)), () => {
            gsF.element(t).addAssign(gsF.element(t.add(uint(stride))));
          });
          workgroupBarrier();
        }
        const mean = gsF.element(uint(0)).div(float(GPT_C)).toConst();
        workgroupBarrier();

        const d = active.select(v.sub(vec4(mean)), vec4(0.0)).toConst();
        gsF.element(t).assign(dot(d, d));
        workgroupBarrier();
        for (let stride = 128; stride > 0; stride >>= 1) {
          If(t.lessThan(uint(stride)), () => {
            gsF.element(t).addAssign(gsF.element(t.add(uint(stride))));
          });
          workgroupBarrier();
        }
        const variance = gsF.element(uint(0)).div(float(GPT_C)).toConst();
        workgroupBarrier();

        If(active, () => {
          out
            .element(row.mul(uint(GPT_C4)).add(t))
            .assign(d.mul(inverseSqrt(variance.add(1e-5))).mul(gain.element(t)).add(bias.element(t)));
        });
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.GptMatmul: {
      const inp = s(0).v4RO;
      const wMat = s(1).v4RO;
      const bias = s(2).v4RO;
      const out = s(3).v4RW;
      const gsA = workgroupArray('float', 256);
      const gsB = workgroupArray('vec4', 256);
      const fn = Fn(() => {
        const k = p0;
        const n4 = p1.shiftRight(uint(2));
        const flags = p2;
        const k4 = k.shiftRight(uint(2));
        const tx = localId.x;
        const ty = localId.y;
        const id = ty.mul(uint(16)).add(tx);
        const row = workgroupId.y.mul(uint(16)).add(ty);
        const col4 = workgroupId.x.mul(uint(16)).add(tx);
        const acc = vec4(0.0).toVar();
        const k0 = uint(0).toVar();
        Loop(k0.lessThan(k), () => {
          If(id.lessThan(uint(64)), () => {
            const r = id.shiftRight(uint(2));
            const q = id.bitAnd(uint(3));
            const a = inp.element(workgroupId.y.mul(uint(16)).add(r).mul(k4).add(k0.shiftRight(uint(2))).add(q));
            const rBase = r.mul(uint(16)).add(q.mul(uint(4)));
            gsA.element(rBase).assign(a.x);
            gsA.element(rBase.add(uint(1))).assign(a.y);
            gsA.element(rBase.add(uint(2))).assign(a.z);
            gsA.element(rBase.add(uint(3))).assign(a.w);
          });
          gsB.element(ty.mul(uint(16)).add(tx)).assign(wMat.element(k0.add(ty).mul(n4).add(col4)));
          workgroupBarrier();
          Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i }) => {
            acc.addAssign(gsB.element(i.mul(uint(16)).add(tx)).mul(gsA.element(ty.mul(uint(16)).add(i))));
          });
          workgroupBarrier();
          k0.addAssign(uint(16));
        });
        const outIdx = row.mul(n4).add(col4);
        acc.addAssign(bias.element(col4));
        If(flags.bitAnd(uint(1)).notEqual(uint(0)), () => {
          acc.assign(gptGeluTsl(acc));
        });
        If(flags.bitAnd(uint(2)).notEqual(uint(0)), () => {
          acc.addAssign(out.element(outIdx));
        });
        out.element(outIdx).assign(acc);
      });
      return compute(fn(), [groupsX, groupsY, 1], [16, 16, 1]);
    }

    case KernelId.GptMatvec: {
      const inp = s(0).f32RO;
      const wMat = s(1).v4RO;
      const bias = s(2).v4RO;
      const out = s(3).v4RW;
      const gsF4 = workgroupArray('vec4', GROUP);
      const fn = Fn(() => {
        const k = p0;
        const n4 = p1.shiftRight(uint(2));
        const flags = p2;
        const row = p3;
        const t = localId.x;
        const q = t.bitAnd(uint(15));
        const slice = t.shiftRight(uint(4));
        const col4 = workgroupId.x.mul(uint(16)).add(q);
        const acc = vec4(0.0).toVar();
        const i = uint(slice).toVar();
        Loop(i.lessThan(k), () => {
          acc.addAssign(wMat.element(i.mul(n4).add(col4)).mul(inp.element(row.mul(k).add(i))));
          i.addAssign(uint(16));
        });
        gsF4.element(t).assign(acc);
        workgroupBarrier();
        If(slice.notEqual(uint(0)), () => {
          Return();
        });
        const sum = vec4(0.0).toVar();
        Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i: si }) => {
          sum.addAssign(gsF4.element(si.mul(uint(16)).add(q)));
        });
        const outIdx = row.mul(n4).add(col4);
        sum.addAssign(bias.element(col4));
        If(flags.bitAnd(uint(1)).notEqual(uint(0)), () => {
          sum.assign(gptGeluTsl(sum));
        });
        If(flags.bitAnd(uint(2)).notEqual(uint(0)), () => {
          sum.addAssign(out.element(outIdx));
        });
        out.element(outIdx).assign(sum);
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.GptAttention: {
      const qkv = s(0).v4RO;
      const out = s(1).v4RW;
      const gsQ = workgroupArray('vec4', 16);
      const gsF = workgroupArray('float', GROUP);
      const gsP = workgroupArray('float', GROUP);
      const gsF4 = workgroupArray('vec4', GROUP);
      const fn = Fn(() => {
        const query = p0.add(workgroupId.x);
        const head4 = workgroupId.y.mul(uint(16));
        const t = localId.x;
        If(t.lessThan(uint(16)), () => {
          gsQ.element(t).assign(qkv.element(query.mul(uint(GPT_QKV4)).add(head4).add(t)));
        });
        workgroupBarrier();
        const score = float(-1e30).toVar();
        If(t.lessThanEqual(query), () => {
          const sumS = float(0.0).toVar();
          Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i }) => {
            sumS.addAssign(dot(gsQ.element(i), qkv.element(t.mul(uint(GPT_QKV4)).add(uint(GPT_C4)).add(head4).add(i))));
          });
          score.assign(sumS.mul(0.125));
        });
        // gptMax
        gsF.element(t).assign(score);
        workgroupBarrier();
        for (let stride = 128; stride > 0; stride >>= 1) {
          If(t.lessThan(uint(stride)), () => {
            gsF.element(t).assign(max(gsF.element(t), gsF.element(t.add(uint(stride)))));
          });
          workgroupBarrier();
        }
        const top = gsF.element(uint(0)).toConst();
        workgroupBarrier();

        const e = t.lessThanEqual(query).select(exp(score.sub(top)), float(0.0)).toConst();
        // gptSum
        gsF.element(t).assign(e);
        workgroupBarrier();
        for (let stride = 128; stride > 0; stride >>= 1) {
          If(t.lessThan(uint(stride)), () => {
            gsF.element(t).addAssign(gsF.element(t.add(uint(stride))));
          });
          workgroupBarrier();
        }
        const total = gsF.element(uint(0)).toConst();
        workgroupBarrier();

        gsP.element(t).assign(e.div(total));
        workgroupBarrier();

        const d = t.bitAnd(uint(15));
        const slice = t.shiftRight(uint(4));
        const acc = vec4(0.0).toVar();
        const key = uint(slice).toVar();
        Loop(key.lessThanEqual(query), () => {
          acc.addAssign(
            qkv
              .element(key.mul(uint(GPT_QKV4)).add(uint(2 * GPT_C4)).add(head4).add(d))
              .mul(gsP.element(key)),
          );
          key.addAssign(uint(16));
        });
        gsF4.element(t).assign(acc);
        workgroupBarrier();
        If(slice.notEqual(uint(0)), () => {
          Return();
        });
        const sum = vec4(0.0).toVar();
        Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<' }, ({ i }) => {
          sum.addAssign(gsF4.element(i.mul(uint(16)).add(d)));
        });
        out.element(query.mul(uint(GPT_C4)).add(head4).add(d)).assign(sum);
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }

    case KernelId.GptLogits: {
      const hBuf = s(0).v4RO;
      const wte = s(1).v4RO;
      const logits = s(2).f32RW;
      const gsF = workgroupArray('float', GROUP);
      const fn = Fn(() => {
        const row = p0;
        const outRow = p1;
        const t = localId.x;
        const lane = t.bitAnd(uint(31));
        const token = workgroupId.x.mul(uint(8)).add(t.shiftRight(uint(5)));
        const acc = float(0.0).toVar();
        If(token.lessThan(uint(GPT_VOCAB)), () => {
          const j = uint(lane).toVar();
          Loop(j.lessThan(uint(GPT_C4)), () => {
            acc.addAssign(dot(hBuf.element(row.mul(uint(GPT_C4)).add(j)), wte.element(token.mul(uint(GPT_C4)).add(j))));
            j.addAssign(uint(32));
          });
        });
        gsF.element(t).assign(acc);
        workgroupBarrier();
        for (let stride = 16; stride > 0; stride >>= 1) {
          If(lane.lessThan(uint(stride)), () => {
            gsF.element(t).addAssign(gsF.element(t.add(uint(stride))));
          });
          workgroupBarrier();
        }
        If(lane.equal(uint(0)).and(token.lessThan(uint(GPT_VOCAB))), () => {
          logits.element(outRow.mul(uint(GPT_VOCAB)).add(token)).assign(gsF.element(t));
        });
      });
      return compute(fn(), [groupsX, groupsY, 1], [GROUP, 1, 1]);
    }
  }
}

export async function createThreeJsComputeTest(
  ctx: WebGPUContext,
  test: string,
  params: Params,
): Promise<Test> {
  const plan = await buildComputePlan(test, params);

  const canvas = document.createElement('canvas');
  canvas.width = 1;
  canvas.height = 1;
  const renderer = new THREE.WebGPURenderer({
    canvas,
    device: ctx.device,
    antialias: false,
    samples: 0,
    depth: false,
    stencil: false,
  });
  await renderer.init();

  const bufs = plan.buffers.map((b) => makeBufferViews(b.bytes, b.init));

  // Build one ComputeNode per dispatch step with its own uniform params so Three.js caches a
  // single GPUComputePipeline per kernel while executing the full plan in one GPUComputePassEncoder.
  const stepNodes: TslNode[] = plan.steps.map((step) => {
    const p0 = uniform(step.params[0], 'uint');
    const p1 = uniform(step.params[1], 'uint');
    const p2 = uniform(step.params[2], 'uint');
    const p3 = uniform(step.params[3], 'uint');
    return buildKernelComputeNode(
      step.kernel,
      step.slots,
      bufs,
      p0,
      p1,
      p2,
      p3,
      step.groupsX,
      step.groupsY,
    );
  });

  // Precompile every ComputeNode pipeline & bind group during setup (test_ns)
  await renderer.compileComputeAsync(stepNodes);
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

      const beginEnc = ctx.device.createCommandEncoder();
      slot.begin(beginEnc);
      ctx.queue.submit([beginEnc.finish()]);

      renderer.compute(stepNodes);

      const endEnc = ctx.device.createCommandEncoder();
      slot.end(endEnc);
      ctx.queue.submit([endEnc.finish()]);

      const cpu_ns = (performance.now() - t0) * 1e6;
      slot.submitted();
      return { cpu_ns, gpu };
    },

    async drain(): Promise<GpuSample[]> {
      const out: GpuSample[] = [];
      const ordered = [...slots].sort((a, b) => a.frame - b.frame);
      for (const s of ordered) {
        if (s.pending) {
          const f = s.frame;
          const ns = await s.collect();
          out.push({ frame: f, ns });
        }
      }
      return out;
    },

    async readback(): Promise<Image> {
      const ab = await renderer.getArrayBufferAsync(bufs[plan.result].attr);
      return wordsImage(new Uint8Array(ab, 0, plan.resultBytes));
    },

    destroy() {
      for (const s of slots) s.destroy();
      for (const n of stepNodes) n.dispose();
      renderer.dispose();
    },
  };
}
