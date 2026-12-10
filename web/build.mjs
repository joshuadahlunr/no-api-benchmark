#!/usr/bin/env node
// Builds the pure JS/TS browser backends (TypeGPU, raw WebGPU JS, Three.js WebGPURenderer)
// into build-js/bin/nab-<name>.js plus executable nab-<name>-chrome launchers for run_all.py.

import * as esbuild from 'esbuild';
import typegpu from 'unplugin-typegpu/esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const WEB_DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(WEB_DIR, '..');
const OUT_DIR = path.join(ROOT, 'build-js');
const BIN_DIR = path.join(OUT_DIR, 'bin');
const SHADER_OUT_DIR = path.join(OUT_DIR, 'shaders');

const DAWN_SHADERS_BUILD = path.join(ROOT, 'build', 'backends', 'webgpu-dawn', 'shaders');
const DAWN_SHADERS_SRC = path.join(ROOT, 'backends', 'webgpu-dawn', 'shaders');
const COMMON_SHADERS_SRC = path.join(ROOT, 'shaders', 'common');
const SLANGC = path.join(ROOT, 'build', '_deps', 'slang_prebuilt-src', 'bin', 'slangc');

const WGSL_SPECS = [
  ['drawcalls.slang', 'vsDynamic', 'vertex', 'drawcalls_vs_dynamic'],
  ['drawcalls.slang', 'vsInstance', 'vertex', 'drawcalls_vs_instance'],
  ['drawcalls.slang', 'fsMain', 'fragment', 'drawcalls_fs'],
  ['binding_changes.slang', 'vsMain', 'vertex', 'binding_changes_vs'],
  ['binding_changes.slang', 'fsMain', 'fragment', 'binding_changes_fs'],
  ['postprocess.slang', 'vsFullscreen', 'vertex', 'postprocess_vs'],
  ['postprocess.slang', 'fsPattern', 'fragment', 'postprocess_fs_pattern'],
  ['postprocess.slang', 'fsStep', 'fragment', 'postprocess_fs_step'],
  ['pipeline_create.slang', 'csSalted', 'compute', 'pipeline_create_cs'],
  ['pipeline_create.slang', 'vsFullscreen', 'vertex', 'pipeline_create_vs'],
  ['pipeline_create.slang', 'fsSalted', 'fragment', 'pipeline_create_fs'],
  ['sponza.slang', 'vsMain', 'vertex', 'sponza_vs'],
  ['sponza.slang', 'vsShadow', 'vertex', 'sponza_vs_shadow'],
  ['sponza.slang', 'fsShadow', 'fragment', 'sponza_fs_shadow'],
  ['sponza.slang', 'fsOpaque', 'fragment', 'sponza_fs_opaque'],
  ['sponza.slang', 'fsMasked', 'fragment', 'sponza_fs_masked'],
  ['sponza.slang', 'vsFullscreen', 'vertex', 'sponza_vs_fullscreen'],
  ['sponza.slang', 'fsSky', 'fragment', 'sponza_fs_sky'],
  ['scene_post.slang', 'vsFullscreen', 'vertex', 'post_vs'],
  ['scene_post.slang', 'fsComposite', 'fragment', 'post_fs_composite'],
  ['scene_post.slang', 'fsGtao', 'fragment', 'post_fs_gtao'],
  ['scene_post.slang', 'fsBloomDown', 'fragment', 'post_fs_bloom_down'],
  ['scene_post.slang', 'fsBloomUp', 'fragment', 'post_fs_bloom_up'],
  ['bistro.slang', 'vsMain', 'vertex', 'bistro_vs'],
  ['bistro.slang', 'fsOpaque', 'fragment', 'bistro_fs_opaque'],
  ['bistro.slang', 'fsMasked', 'fragment', 'bistro_fs_masked'],
  ['bistro_cull.slang', 'csCull', 'compute', 'bistro_cs_cull'],
  ['mipgen.slang', 'vsFullscreen', 'vertex', 'mipgen_vs'],
  ['mipgen.slang', 'fsDownsample', 'fragment', 'mipgen_fs'],
  ...[
    'chainDependent', 'chainIndependent', 'reducePartial', 'reduceFinal',
    'scanBlock', 'scanBlockInPlace', 'scanSums', 'scanAdd',
    'sortHistogram', 'sortScatter', 'sgemm', 'pathTrace',
    'gptEmbed', 'gptLayerNorm', 'gptMatmul', 'gptMatvec', 'gptAttention', 'gptLogits',
  ].map(k => ['kernels.slang', k, 'compute', `kernel_${k}`]),
];

function generateWgslModule() {
  fs.mkdirSync(SHADER_OUT_DIR, { recursive: true });
  const lines = ['// Auto-generated from Slang sources (profile glsl_450, -O3). Do not edit.\n'];
  for (const [srcFile, entry, stage, symbol] of WGSL_SPECS) {
    const prebuilt = path.join(DAWN_SHADERS_BUILD, `${symbol}.wgsl`);
    let wgsl;
    if (fs.existsSync(prebuilt)) {
      wgsl = fs.readFileSync(prebuilt, 'utf8');
    } else {
      const outWgsl = path.join(SHADER_OUT_DIR, `${symbol}.wgsl`);
      execFileSync(SLANGC, [
        path.join(DAWN_SHADERS_SRC, srcFile),
        '-target', 'wgsl', '-profile', 'glsl_450', '-O3',
        '-entry', entry, '-stage', stage,
        '-I', COMMON_SHADERS_SRC,
        '-warnings-disable', '39001',
        '-o', outWgsl,
      ], { stdio: 'inherit' });
      wgsl = fs.readFileSync(outWgsl, 'utf8');
    }
    lines.push(`export const ${symbol} = ${JSON.stringify(wgsl)};`);
  }
  fs.writeFileSync(path.join(SHADER_OUT_DIR, 'wgsl.ts'), lines.join('\n') + '\n');
}

async function buildBackend(name, entryRel, plugins = []) {
  const entry = path.join(WEB_DIR, entryRel);
  if (!fs.existsSync(entry)) return;
  const outfile = path.join(BIN_DIR, `nab-${name}.js`);
  const result = await esbuild.build({
    entryPoints: [entry],
    bundle: true,
    minify: true,
    format: 'esm',
    target: 'es2022',
    platform: 'browser',
    outfile,
    metafile: true,
    plugins,
    logLevel: 'warning',
  });
  fs.writeFileSync(path.join(OUT_DIR, `meta-${name}.json`), JSON.stringify(result.metafile, null, 2));
  const launcher = path.join(BIN_DIR, `nab-${name}-chrome`);
  const script = `#!/bin/sh\nexec python3 '${path.join(WEB_DIR, 'run.py')}' --module '${outfile}' "$@"\n`;
  fs.writeFileSync(launcher, script, { mode: 0o755 });
  const bytes = fs.statSync(outfile).size;
  console.log(`built nab-${name}-chrome (${(bytes / 1024).toFixed(1)} KiB minified)`);
}

fs.mkdirSync(BIN_DIR, { recursive: true });
generateWgslModule();

await buildBackend('webgpu-js', 'src/entries/webgpu-js.ts');
await buildBackend('typegpu', 'src/entries/typegpu.ts', [typegpu()]);
await buildBackend('threejs', 'src/entries/threejs.ts');
