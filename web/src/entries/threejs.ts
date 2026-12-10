// Entry point for nab-threejs-chrome (Three.js r187 WebGPURenderer + TSL across all 15 tests).

import * as THREE from 'three/webgpu';
import { runBrowserBackend } from '../harness/driver.ts';
import { ALL_TESTS, type Backend, type BackendOptions, type Params, type Test } from '../harness/types.ts';
import { createWebGPUContext } from '../harness/wgpu.ts';
import { createThreeJsSceneTest } from '../backends/threejs/sponza.ts';
import { createThreeJsComputeTest } from '../backends/threejs/compute.ts';
import {
  createThreeJsBindingChangesTest,
  createThreeJsCreateDestroyTest,
  createThreeJsDrawcallsTest,
  createThreeJsPipelineCreateTest,
  createThreeJsPostprocessTest,
  createThreeJsTransferTest,
} from '../backends/threejs/microbenchmarks.ts';

async function createBackend(options: BackendOptions): Promise<Backend> {
  const ctx = await createWebGPUContext(options, `three.js r${THREE.REVISION} webgpu`);
  return {
    name: () => 'threejs',
    tier3: true,
    deviceInfo: () => ctx.info,
    tests: () => [...ALL_TESTS],
    async createTest(test: string, params: Params): Promise<Test> {
      switch (test) {
        case 'drawcalls': return createThreeJsDrawcallsTest(ctx, params);
        case 'binding_changes': return createThreeJsBindingChangesTest(ctx, params);
        case 'postprocess': return createThreeJsPostprocessTest(ctx, params);
        case 'create_destroy': return createThreeJsCreateDestroyTest(ctx, params);
        case 'transfer': return createThreeJsTransferTest(ctx, params);
        case 'pipeline_create': return createThreeJsPipelineCreateTest(ctx, params);
        case 'sponza':
        case 'bistro':
          return createThreeJsSceneTest(ctx, test, params);
        case 'dispatch_chain':
        case 'reduce':
        case 'scan':
        case 'sort':
        case 'sgemm':
        case 'cornell':
        case 'gpt2':
          return createThreeJsComputeTest(ctx, test, params);
        default:
          throw new Error(`unknown test '${test}'`);
      }
    },
    destroy: () => ctx.destroy(),
  };
}

runBrowserBackend(createBackend, 'esbuild (TypeScript + Three.js WebGPURenderer)');
