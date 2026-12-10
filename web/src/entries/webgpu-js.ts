// Entry point for nab-webgpu-js-chrome (raw WebGPU in Chrome via hand-written JS/TS).
// Implements all 15 tests against the shared Slang-compiled WGSL shaders to isolate
// Emscripten/wasm64 binding overhead (webgpu-dawn-chrome) from direct V8 navigator.gpu calls.

import { runBrowserBackend } from '../harness/driver.ts';
import { ALL_TESTS, type Backend, type BackendOptions, type Params, type Test } from '../harness/types.ts';
import { createWebGPUContext } from '../harness/wgpu.ts';
import { createBindingChangesTest, createDrawcallsTest, createRasterSceneTest } from '../backends/webgpu-js/tests.ts';
import {
  createComputeTest,
  createCreateDestroyTest,
  createPipelineCreateTest,
  createPostprocessTest,
  createTransferTest,
} from '../backends/webgpu-js/extra.ts';

async function createBackend(options: BackendOptions): Promise<Backend> {
  const ctx = await createWebGPUContext(options, 'browser-js');
  return {
    name: () => 'webgpu-js',
    deviceInfo: () => ctx.info,
    tests: () => [...ALL_TESTS],
    async createTest(test: string, params: Params): Promise<Test> {
      switch (test) {
        case 'drawcalls': return createDrawcallsTest(ctx, params);
        case 'binding_changes': return createBindingChangesTest(ctx, params);
        case 'postprocess': return createPostprocessTest(ctx, params);
        case 'create_destroy': return createCreateDestroyTest(ctx, params);
        case 'transfer': return createTransferTest(ctx, params);
        case 'pipeline_create': return createPipelineCreateTest(ctx, params);
        case 'sponza': return createRasterSceneTest(ctx, 'sponza', params);
        case 'bistro': return createRasterSceneTest(ctx, 'bistro', params);
        case 'dispatch_chain':
        case 'reduce':
        case 'scan':
        case 'sort':
        case 'sgemm':
        case 'cornell':
        case 'gpt2':
          return createComputeTest(ctx, test, params);
        default:
          throw new Error(`unknown test '${test}'`);
      }
    },
    destroy: () => ctx.destroy(),
  };
}

runBrowserBackend(createBackend, 'esbuild (TypeScript -> JS)');
