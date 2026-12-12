// Entry point for nab-typegpu-chrome (idiomatic TypeGPU 0.12.12 in Chrome across all 15 tests).

import { tgpu } from 'typegpu';
import { isComputeTest } from '../harness/data.ts';
import { runBrowserBackend } from '../harness/driver.ts';
import { ALL_TESTS, type Backend, type BackendOptions, type Params, type Test, Unsupported } from '../harness/types.ts';
import { createWebGPUContext } from '../harness/wgpu.ts';
import { createTypeGpuCompute } from '../backends/typegpu/compute.ts';
import {
	createTypeGpuBindingChanges,
	createTypeGpuCreateDestroy,
	createTypeGpuDrawcalls,
	createTypeGpuPipelineCreate,
	createTypeGpuPostprocess,
	createTypeGpuTransfer,
} from '../backends/typegpu/microbenchmarks.ts';
import { createTypeGpuRasterScene } from '../backends/typegpu/sponza.ts';

async function createBackend(options: BackendOptions): Promise<Backend> {
	const context = await createWebGPUContext(options, 'typegpu 0.12.12');
	const root = tgpu.initFromDevice({ device: context.device });

	return {
		name: () => 'typegpu',
		deviceInfo: () => context.info,
		tests: () => [...ALL_TESTS],
		async createTest(test: string, params: Params): Promise<Test> {
			if (test === 'drawcalls') {
				return createTypeGpuDrawcalls(root, context, params);
			}
			if (test === 'binding_changes') {
				return createTypeGpuBindingChanges(root, context, params);
			}
			if (test === 'postprocess') {
				return createTypeGpuPostprocess(root, context, params);
			}
			if (test === 'create_destroy') {
				return createTypeGpuCreateDestroy(root, context, params);
			}
			if (test === 'transfer') {
				return createTypeGpuTransfer(root, context, params);
			}
			if (test === 'pipeline_create') {
				return createTypeGpuPipelineCreate(root, context, params);
			}
			if (isComputeTest(test)) {
				return createTypeGpuCompute(root, context, test, params);
			}
			if (test === 'sponza') {
				return createTypeGpuRasterScene(root, context, 'sponza', params);
			}
			if (test === 'bistro') {
				return createTypeGpuRasterScene(root, context, 'bistro', params);
			}
			throw new Unsupported(`typegpu backend does not implement '${test}'`);
		},
		destroy() {
			root.destroy();
			context.destroy();
		},
	};
}

runBrowserBackend(createBackend, 'esbuild + unplugin-typegpu (TypeScript -> WGSL/JS)');
