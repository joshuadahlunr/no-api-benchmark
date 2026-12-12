// Entry point for nab-webgpu-js-chrome (raw WebGPU in Chrome via hand-written TS).
// Runs all 15 tests against shared Slang WGSL shaders directly.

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
	const context = await createWebGPUContext(options, 'browser-js');
	return {
		name: () => 'webgpu-js',
		deviceInfo: () => context.info,
		tests: () => [...ALL_TESTS],
		async createTest(test: string, params: Params): Promise<Test> {
			switch (test) {
				case 'drawcalls':
					return createDrawcallsTest(context, params);
				case 'binding_changes':
					return createBindingChangesTest(context, params);
				case 'postprocess':
					return createPostprocessTest(context, params);
				case 'create_destroy':
					return createCreateDestroyTest(context, params);
				case 'transfer':
					return createTransferTest(context, params);
				case 'pipeline_create':
					return createPipelineCreateTest(context, params);
				case 'sponza':
					return createRasterSceneTest(context, 'sponza', params);
				case 'bistro':
					return createRasterSceneTest(context, 'bistro', params);
				case 'dispatch_chain':
				case 'reduce':
				case 'scan':
				case 'sort':
				case 'sgemm':
				case 'cornell':
				case 'gpt2':
					return createComputeTest(context, test, params);
				default:
					throw new Error(`unknown test '${test}'`);
			}
		},
		destroy: () => context.destroy(),
	};
}

runBrowserBackend(createBackend, 'esbuild (TypeScript -> JS)');
