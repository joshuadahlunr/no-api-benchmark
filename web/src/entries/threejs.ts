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
	const context = await createWebGPUContext(options, `three.js r${THREE.REVISION} webgpu`);
	return {
		name: () => 'threejs',
		tier3: true,
		deviceInfo: () => context.info,
		tests: () => [...ALL_TESTS],
		async createTest(test: string, params: Params): Promise<Test> {
			switch (test) {
				case 'drawcalls':
					return createThreeJsDrawcallsTest(context, params);
				case 'binding_changes':
					return createThreeJsBindingChangesTest(context, params);
				case 'postprocess':
					return createThreeJsPostprocessTest(context, params);
				case 'create_destroy':
					return createThreeJsCreateDestroyTest(context, params);
				case 'transfer':
					return createThreeJsTransferTest(context, params);
				case 'pipeline_create':
					return createThreeJsPipelineCreateTest(context, params);
				case 'sponza':
				case 'bistro':
					return createThreeJsSceneTest(context, test, params);
				case 'dispatch_chain':
				case 'reduce':
				case 'scan':
				case 'sort':
				case 'sgemm':
				case 'cornell':
				case 'gpt2':
					return createThreeJsComputeTest(context, test, params);
				default:
					throw new Error(`unknown test '${test}'`);
			}
		},
		destroy: () => context.destroy(),
	};
}

runBrowserBackend(createBackend, 'esbuild (TypeScript + Three.js WebGPURenderer)');
