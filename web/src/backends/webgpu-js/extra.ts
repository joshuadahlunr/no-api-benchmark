// WebGPU JS tests for postprocess, create_destroy, transfer, pipeline_create, and compute.
// Mirrors backends/webgpu-dawn using shared Slang WGSL shaders and explicit layouts.

import {
	buildComputePlan,
	type ComputePlan,
	COMPUTE_SLOTS,
	type CreateDestroyConfig,
	KernelId,
	makeCreateDestroyPattern,
	makeTransferPattern,
	parseCreateDestroy,
	parsePipelineCreate,
	parsePostprocess,
	parseTransfer,
	PIPELINE_COMPUTE_WORDS,
	PIPELINE_GRAPHICS_EDGE,
	type PipelineCreateConfig,
	pipelineSalt,
	type PostprocessConfig,
	postprocessFinalTarget,
} from '../../harness/data.ts';
import type { FrameResult, GpuSample, Image, Params, Test } from '../../harness/types.ts';
import {
	alignUp,
	Frames,
	readBufferBytes,
	readTextureRgba8,
	type WebGPUContext,
	wordsImage,
} from '../../harness/wgpu.ts';
import * as wgsl from '../../../../build-js/shaders/wgsl.ts';

function uploadBuffer(context: WebGPUContext, bytes: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
	const size = alignUp(Math.max(4, bytes.byteLength), 4);
	const buffer = context.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
	context.queue.writeBuffer(buffer, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength);
	return buffer;
}

// ---------------------------------------------------------------------------
// postprocess
// ---------------------------------------------------------------------------

interface PostprocessResources {
	targets: [GPUTexture, GPUTexture];
	views: [GPUTextureView, GPUTextureView];
	groups: [GPUBindGroup, GPUBindGroup];
	patternPipeline: GPURenderPipeline;
	stepPipeline: GPURenderPipeline;
}

function createPostprocessResources(
	context: WebGPUContext,
	config: PostprocessConfig,
): PostprocessResources {
	const usage =
		GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
	const targets: [GPUTexture, GPUTexture] = [
		context.device.createTexture({ size: { width: config.width, height: config.height }, format: 'rgba8unorm', usage }),
		context.device.createTexture({ size: { width: config.width, height: config.height }, format: 'rgba8unorm', usage }),
	];
	const views: [GPUTextureView, GPUTextureView] = [targets[0].createView(), targets[1].createView()];
	const sampler = context.device.createSampler({
		magFilter: 'nearest',
		minFilter: 'nearest',
		mipmapFilter: 'nearest',
		addressModeU: 'clamp-to-edge',
		addressModeV: 'clamp-to-edge',
		addressModeW: 'clamp-to-edge',
	});
	const textureLayout = context.device.createBindGroupLayout({
		entries: [
			{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
		],
	});
	const emptyLayout = context.device.createPipelineLayout({ bindGroupLayouts: [] });
	const stepLayout = context.device.createPipelineLayout({ bindGroupLayouts: [textureLayout] });
	const groups: [GPUBindGroup, GPUBindGroup] = [
		context.device.createBindGroup({
			layout: textureLayout,
			entries: [
				{ binding: 0, resource: views[0] },
				{ binding: 1, resource: sampler },
			],
		}),
		context.device.createBindGroup({
			layout: textureLayout,
			entries: [
				{ binding: 0, resource: views[1] },
				{ binding: 1, resource: sampler },
			],
		}),
	];

	const vertexModule = context.device.createShaderModule({ code: wgsl.postprocess_vs });
	const patternModule = context.device.createShaderModule({ code: wgsl.postprocess_fs_pattern });
	const stepModule = context.device.createShaderModule({ code: wgsl.postprocess_fs_step });
	const patternPipeline = context.device.createRenderPipeline({
		layout: emptyLayout,
		vertex: { module: vertexModule },
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		fragment: { module: patternModule, targets: [{ format: 'rgba8unorm' }] },
	});
	const stepPipeline = context.device.createRenderPipeline({
		layout: stepLayout,
		vertex: { module: vertexModule },
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		fragment: { module: stepModule, targets: [{ format: 'rgba8unorm' }] },
	});
	return { targets, views, groups, patternPipeline, stepPipeline };
}

export function createPostprocessTest(context: WebGPUContext, params: Params): Test {
	const config = parsePostprocess(params);
	const resources = createPostprocessResources(context, config);
	const frames = new Frames(context);
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			await frames.acquire(index, gpu);

			const startTime = performance.now();
			const encoder = frames.begin();
			for (let passIndex = 0; passIndex < config.passes; passIndex++) {
				const destination = passIndex % 2;
				const source = 1 - destination;
				const pass = encoder.beginRenderPass({
					colorAttachments: [
						{ view: resources.views[destination], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
					],
					timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
				});
				if (passIndex === 0) {
					pass.setPipeline(resources.patternPipeline);
				} else {
					pass.setPipeline(resources.stepPipeline);
					pass.setBindGroup(0, resources.groups[source]);
				}
				pass.draw(3, 1, 0, 0);
				pass.end();
			}
			frames.submit();
			const cpu_ns = (performance.now() - startTime) * 1e6;
			frames.submitted();
			return { cpu_ns, gpu };
		},
		drain: () => frames.drain(),
		readback: () => readTextureRgba8(context, resources.targets[postprocessFinalTarget(config)], config.width, config.height),
		destroy() {
			frames.destroy();
			resources.targets[0].destroy();
			resources.targets[1].destroy();
		},
	};
}

// ---------------------------------------------------------------------------
// create_destroy
// ---------------------------------------------------------------------------

function runCreateDestroyBatch(
	context: WebGPUContext,
	config: CreateDestroyConfig,
	bufferUsage: GPUBufferUsageFlags,
	textureUsage: GPUTextureUsageFlags,
): void {
	if (config.texture) {
		const textures: GPUTexture[] = new Array(config.count);
		for (let i = 0; i < config.count; i++) {
			const texture = context.device.createTexture({
				size: { width: config.edge, height: config.edge },
				format: 'rgba8unorm',
				usage: textureUsage,
			});
			texture.createView();
			textures[i] = texture;
		}
		for (let i = 0; i < config.count; i++) {
			textures[i].destroy();
		}
		return;
	}
	const buffers: GPUBuffer[] = new Array(config.count);
	for (let i = 0; i < config.count; i++) {
		buffers[i] = context.device.createBuffer({ size: config.bytes, usage: bufferUsage });
	}
	for (let i = 0; i < config.count; i++) {
		buffers[i].destroy();
	}
}

async function readbackCreateDestroy(
	context: WebGPUContext,
	config: CreateDestroyConfig,
	bufferUsage: GPUBufferUsageFlags,
	textureUsage: GPUTextureUsageFlags,
): Promise<Image> {
	const data = makeCreateDestroyPattern(config);
	if (config.texture) {
		const texture = context.device.createTexture({
			size: { width: config.edge, height: config.edge },
			format: 'rgba8unorm',
			usage: textureUsage,
		});
		context.queue.writeTexture(
			{ texture },
			data.buffer,
			{ offset: data.byteOffset, bytesPerRow: config.edge * 4, rowsPerImage: config.edge },
			{ width: config.edge, height: config.edge },
		);
		const image = await readTextureRgba8(context, texture, config.edge, config.edge);
		texture.destroy();
		return wordsImage(image.rgba);
	}
	const buffer = uploadBuffer(context, data, bufferUsage);
	const out = await readBufferBytes(context, buffer, config.bytes);
	buffer.destroy();
	return wordsImage(out);
}

export function createCreateDestroyTest(context: WebGPUContext, params: Params): Test {
	const config = parseCreateDestroy(params);
	const bufferUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
	const textureUsage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
	const slots: (Promise<void> | null)[] = [null, null];

	return {
		async frame(index: number): Promise<FrameResult> {
			const slot = index % 2;
			if (slots[slot]) {
				await slots[slot];
				slots[slot] = null;
			}
			const startTime = performance.now();
			runCreateDestroyBatch(context, config, bufferUsage, textureUsage);
			context.queue.submit([]);
			const cpu_ns = (performance.now() - startTime) * 1e6;
			slots[slot] = context.queue.onSubmittedWorkDone();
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
		readback: () => readbackCreateDestroy(context, config, bufferUsage, textureUsage),
		destroy() {},
	};
}

// ---------------------------------------------------------------------------
// transfer
// ---------------------------------------------------------------------------

export async function createTransferTest(context: WebGPUContext, params: Params): Promise<Test> {
	const config = parseTransfer(params);
	const host = makeTransferPattern(config);
	const bufferUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
	let deviceBuffer: GPUBuffer;
	let staging: GPUBuffer;

	if (config.upload) {
		deviceBuffer = context.device.createBuffer({ size: config.bytes, usage: bufferUsage });
		staging = context.device.createBuffer({
			size: config.bytes,
			usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
		});
	} else {
		deviceBuffer = uploadBuffer(context, host, bufferUsage);
		host.fill(0);
		staging = context.device.createBuffer({
			size: config.bytes,
			usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
		});
	}
	context.queue.submit([]);
	await context.queue.onSubmittedWorkDone();
	context.checkErrors();

	return {
		async frame(): Promise<FrameResult> {
			const startTime = performance.now();
			if (config.upload) {
				await staging.mapAsync(GPUMapMode.WRITE, 0, config.bytes);
				new Uint8Array(staging.getMappedRange(0, config.bytes)).set(host);
				staging.unmap();
				const encoder = context.device.createCommandEncoder();
				encoder.copyBufferToBuffer(staging, 0, deviceBuffer, 0, config.bytes);
				context.queue.submit([encoder.finish()]);
				await context.queue.onSubmittedWorkDone();
			} else {
				const encoder = context.device.createCommandEncoder();
				encoder.copyBufferToBuffer(deviceBuffer, 0, staging, 0, config.bytes);
				context.queue.submit([encoder.finish()]);
				await staging.mapAsync(GPUMapMode.READ, 0, config.bytes);
				host.set(new Uint8Array(staging.getMappedRange(0, config.bytes)));
				staging.unmap();
			}
			return { cpu_ns: (performance.now() - startTime) * 1e6, gpu: [] };
		},
		async drain(): Promise<GpuSample[]> {
			await context.queue.onSubmittedWorkDone();
			return [];
		},
		async readback(): Promise<Image> {
			context.checkErrors();
			if (!config.upload) {
				return wordsImage(host);
			}
			const out = await readBufferBytes(context, deviceBuffer, config.bytes);
			return wordsImage(out);
		},
		destroy() {
			deviceBuffer.destroy();
			staging.destroy();
		},
	};
}

// ---------------------------------------------------------------------------
// pipeline_create
// ---------------------------------------------------------------------------

function createSaltedComputePipeline(
	context: WebGPUContext,
	pipelineLayout: GPUPipelineLayout,
	salt: number,
): GPUComputePipeline {
	const module = context.device.createShaderModule({ code: wgsl.pipeline_create_cs });
	return context.device.createComputePipeline({
		layout: pipelineLayout,
		compute: { module, constants: { '0': salt } },
	});
}

function createSaltedGraphicsPipeline(
	context: WebGPUContext,
	pipelineLayout: GPUPipelineLayout,
	salt: number,
): GPURenderPipeline {
	const vertexModule = context.device.createShaderModule({ code: wgsl.pipeline_create_vs });
	const fragmentModule = context.device.createShaderModule({ code: wgsl.pipeline_create_fs });
	return context.device.createRenderPipeline({
		layout: pipelineLayout,
		vertex: { module: vertexModule },
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		fragment: {
			module: fragmentModule,
			constants: { '0': salt },
			targets: [{ format: 'rgba8unorm' }],
		},
	});
}

async function readbackPipelineCreate(
	context: WebGPUContext,
	config: PipelineCreateConfig,
	groupLayout: GPUBindGroupLayout,
	pipelineLayout: GPUPipelineLayout,
): Promise<Image> {
	const encoder = context.device.createCommandEncoder();
	if (config.graphics) {
		const pipeline = createSaltedGraphicsPipeline(context, pipelineLayout, 0);
		const target = context.device.createTexture({
			size: { width: PIPELINE_GRAPHICS_EDGE, height: PIPELINE_GRAPHICS_EDGE },
			format: 'rgba8unorm',
			usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
		});
		const pass = encoder.beginRenderPass({
			colorAttachments: [
				{ view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
			],
		});
		pass.setPipeline(pipeline);
		pass.draw(3, 1, 0, 0);
		pass.end();
		context.queue.submit([encoder.finish()]);
		const image = await readTextureRgba8(context, target, PIPELINE_GRAPHICS_EDGE, PIPELINE_GRAPHICS_EDGE);
		target.destroy();
		return image;
	}
	const pipeline = createSaltedComputePipeline(context, pipelineLayout, 0);
	const buffer = context.device.createBuffer({
		size: PIPELINE_COMPUTE_WORDS * 4,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
	});
	const group = context.device.createBindGroup({
		layout: groupLayout,
		entries: [{ binding: 0, resource: { buffer } }],
	});
	const pass = encoder.beginComputePass();
	pass.setPipeline(pipeline);
	pass.setBindGroup(0, group);
	pass.dispatchWorkgroups(1, 1, 1);
	pass.end();
	context.queue.submit([encoder.finish()]);
	const bytes = await readBufferBytes(context, buffer, PIPELINE_COMPUTE_WORDS * 4);
	buffer.destroy();
	return wordsImage(bytes);
}

export function createPipelineCreateTest(context: WebGPUContext, params: Params): Test {
	const config = parsePipelineCreate(params);
	const groupLayout = context.device.createBindGroupLayout({
		entries: config.graphics
			? []
			: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }],
	});
	const pipelineLayout = context.device.createPipelineLayout({ bindGroupLayouts: [groupLayout] });
	let sink: GPUComputePipeline | GPURenderPipeline | null = null;

	return {
		async frame(index: number): Promise<FrameResult> {
			const salt = pipelineSalt(config, index);
			const startTime = performance.now();
			sink = config.graphics
				? createSaltedGraphicsPipeline(context, pipelineLayout, salt)
				: createSaltedComputePipeline(context, pipelineLayout, salt);
			const cpu_ns = (performance.now() - startTime) * 1e6;
			return { cpu_ns, gpu: [] };
		},
		async drain(): Promise<GpuSample[]> {
			void sink;
			sink = null;
			await context.queue.onSubmittedWorkDone();
			return [];
		},
		readback: () => readbackPipelineCreate(context, config, groupLayout, pipelineLayout),
		destroy() {
			sink = null;
		},
	};
}

// ---------------------------------------------------------------------------
// Generic compute executor (dispatch_chain, reduce, scan, sort, sgemm, cornell, gpt2)
// ---------------------------------------------------------------------------

type SlotAccess = 0 | 1 | 2; // 0 = None, 1 = ReadOnlyStorage, 2 = Storage
type SlotSignature = readonly [SlotAccess, SlotAccess, SlotAccess, SlotAccess];

const KERNEL_SLOTS: Record<KernelId, SlotSignature> = {
	[KernelId.ChainDependent]: [2, 0, 0, 0],
	[KernelId.ChainIndependent]: [2, 0, 0, 0],
	[KernelId.ReducePartial]: [1, 2, 0, 0],
	[KernelId.ReduceFinal]: [0, 1, 2, 0],
	[KernelId.ScanBlock]: [1, 2, 2, 0],
	[KernelId.ScanBlockInPlace]: [0, 2, 2, 0],
	[KernelId.ScanSums]: [0, 0, 2, 0],
	[KernelId.ScanAdd]: [0, 2, 1, 0],
	[KernelId.SortHistogram]: [1, 2, 0, 0],
	[KernelId.SortScatter]: [1, 1, 0, 2],
	[KernelId.Sgemm]: [1, 1, 2, 0],
	[KernelId.PathTrace]: [1, 1, 2, 0],
	[KernelId.GptEmbed]: [1, 1, 1, 2],
	[KernelId.GptLayerNorm]: [1, 1, 1, 2],
	[KernelId.GptMatmul]: [1, 1, 1, 2],
	[KernelId.GptMatvec]: [1, 1, 1, 2],
	[KernelId.GptAttention]: [1, 2, 0, 0],
	[KernelId.GptLogits]: [1, 1, 2, 0],
};

const KERNEL_WGSL: Record<KernelId, string> = {
	[KernelId.ChainDependent]: wgsl.kernel_chainDependent,
	[KernelId.ChainIndependent]: wgsl.kernel_chainIndependent,
	[KernelId.ReducePartial]: wgsl.kernel_reducePartial,
	[KernelId.ReduceFinal]: wgsl.kernel_reduceFinal,
	[KernelId.ScanBlock]: wgsl.kernel_scanBlock,
	[KernelId.ScanBlockInPlace]: wgsl.kernel_scanBlockInPlace,
	[KernelId.ScanSums]: wgsl.kernel_scanSums,
	[KernelId.ScanAdd]: wgsl.kernel_scanAdd,
	[KernelId.SortHistogram]: wgsl.kernel_sortHistogram,
	[KernelId.SortScatter]: wgsl.kernel_sortScatter,
	[KernelId.Sgemm]: wgsl.kernel_sgemm,
	[KernelId.PathTrace]: wgsl.kernel_pathTrace,
	[KernelId.GptEmbed]: wgsl.kernel_gptEmbed,
	[KernelId.GptLayerNorm]: wgsl.kernel_gptLayerNorm,
	[KernelId.GptMatmul]: wgsl.kernel_gptMatmul,
	[KernelId.GptMatvec]: wgsl.kernel_gptMatvec,
	[KernelId.GptAttention]: wgsl.kernel_gptAttention,
	[KernelId.GptLogits]: wgsl.kernel_gptLogits,
};

interface LayoutPair {
	bindGroupLayout: GPUBindGroupLayout;
	pipelineLayout: GPUPipelineLayout;
}

function uploadPlanBuffers(context: WebGPUContext, plan: ComputePlan): GPUBuffer[] {
	const storageUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
	return plan.buffers.map(planBuffer => {
		const size = alignUp(Math.max(16, planBuffer.bytes), 4);
		const buffer = context.device.createBuffer({ size, usage: storageUsage });
		if (planBuffer.init && planBuffer.init.byteLength > 0) {
			context.queue.writeBuffer(
				buffer,
				0,
				planBuffer.init.buffer,
				planBuffer.init.byteOffset,
				planBuffer.init.byteLength,
			);
		}
		return buffer;
	});
}

function createComputeLayoutLookup(
	context: WebGPUContext,
	paramsLayout: GPUBindGroupLayout,
): (slots: SlotSignature) => LayoutPair {
	const layoutCache = new Map<string, LayoutPair>();
	return (slots: SlotSignature): LayoutPair => {
		const key = slots.join(',');
		let pair = layoutCache.get(key);
		if (!pair) {
			const entries: GPUBindGroupLayoutEntry[] = [];
			for (let i = 0; i < COMPUTE_SLOTS; i++) {
				if (slots[i] === 0) {
					continue;
				}
				entries.push({
					binding: i,
					visibility: GPUShaderStage.COMPUTE,
					buffer: { type: slots[i] === 1 ? 'read-only-storage' : 'storage' },
				});
			}
			const bindGroupLayout = context.device.createBindGroupLayout({ entries });
			const pipelineLayout = context.device.createPipelineLayout({
				bindGroupLayouts: [bindGroupLayout, paramsLayout],
			});
			pair = { bindGroupLayout, pipelineLayout };
			layoutCache.set(key, pair);
		}
		return pair;
	};
}

function createComputeStepBindings(
	context: WebGPUContext,
	plan: ComputePlan,
	buffers: GPUBuffer[],
	layoutFor: (slots: SlotSignature) => LayoutPair,
): { stepPipelines: GPUComputePipeline[]; stepGroups: GPUBindGroup[] } {
	const pipelines = new Map<KernelId, GPUComputePipeline>();
	for (const kernel of plan.kernels) {
		const { pipelineLayout } = layoutFor(KERNEL_SLOTS[kernel]);
		const module = context.device.createShaderModule({ code: KERNEL_WGSL[kernel] });
		pipelines.set(
			kernel,
			context.device.createComputePipeline({
				layout: pipelineLayout,
				compute: { module },
			}),
		);
	}

	const groupCache = new Map<string, GPUBindGroup>();
	const stepPipelines: GPUComputePipeline[] = new Array(plan.steps.length);
	const stepGroups: GPUBindGroup[] = new Array(plan.steps.length);
	for (let i = 0; i < plan.steps.length; i++) {
		const step = plan.steps[i];
		const access = KERNEL_SLOTS[step.kernel];
		const key = `${access.join(',')}|${step.slots.join(',')}`;
		let group = groupCache.get(key);
		if (!group) {
			const { bindGroupLayout } = layoutFor(access);
			const entries: GPUBindGroupEntry[] = [];
			for (let slot = 0; slot < COMPUTE_SLOTS; slot++) {
				if (access[slot] === 0) {
					continue;
				}
				entries.push({ binding: slot, resource: { buffer: buffers[step.slots[slot]] } });
			}
			group = context.device.createBindGroup({ layout: bindGroupLayout, entries });
			groupCache.set(key, group);
		}
		stepPipelines[i] = pipelines.get(step.kernel)!;
		stepGroups[i] = group;
	}
	return { stepPipelines, stepGroups };
}

function createComputeParamsResources(
	context: WebGPUContext,
	plan: ComputePlan,
	paramsLayout: GPUBindGroupLayout,
): { stride: number; paramsBuffer: GPUBuffer; paramsGroup: GPUBindGroup } {
	const stride = alignUp(16, context.device.limits.minUniformBufferOffsetAlignment);
	const paramsBytes = new Uint8Array(Math.max(stride, stride * plan.steps.length));
	const dataView = new DataView(paramsBytes.buffer);
	for (let i = 0; i < plan.steps.length; i++) {
		const base = i * stride;
		const stepParams = plan.steps[i].params;
		for (let k = 0; k < 4; k++) {
			dataView.setUint32(base + k * 4, stepParams[k], true);
		}
	}
	const paramsBuffer = uploadBuffer(context, paramsBytes, GPUBufferUsage.UNIFORM);
	const paramsGroup = context.device.createBindGroup({
		layout: paramsLayout,
		entries: [{ binding: 0, resource: { buffer: paramsBuffer, size: 16 } }],
	});
	return { stride, paramsBuffer, paramsGroup };
}

export async function createComputeTest(
	context: WebGPUContext,
	test: string,
	params: Params,
): Promise<Test> {
	const plan = await buildComputePlan(test, params);
	const buffers = uploadPlanBuffers(context, plan);
	const paramsLayout = context.device.createBindGroupLayout({
		entries: [
			{
				binding: 0,
				visibility: GPUShaderStage.COMPUTE,
				buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 },
			},
		],
	});
	const layoutFor = createComputeLayoutLookup(context, paramsLayout);
	const { stepPipelines, stepGroups } = createComputeStepBindings(context, plan, buffers, layoutFor);
	const { stride, paramsBuffer, paramsGroup } = createComputeParamsResources(context, plan, paramsLayout);
	const frames = new Frames(context);
	const dynamicOffset = new Uint32Array(1);
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			await frames.acquire(index, gpu);

			const startTime = performance.now();
			const encoder = frames.begin();
			const pass = encoder.beginComputePass({
				timestampWrites: frames.passTimestamps() as GPUComputePassTimestampWrites | undefined,
			});
			let boundPipeline: GPUComputePipeline | null = null;
			let boundGroup: GPUBindGroup | null = null;
			const steps = plan.steps;
			for (let i = 0; i < steps.length; i++) {
				const pipeline = stepPipelines[i];
				if (pipeline !== boundPipeline) {
					pass.setPipeline(pipeline);
					boundPipeline = pipeline;
				}
				const group = stepGroups[i];
				if (group !== boundGroup) {
					pass.setBindGroup(0, group);
					boundGroup = group;
				}
				dynamicOffset[0] = i * stride;
				pass.setBindGroup(1, paramsGroup, dynamicOffset, 0, 1);
				pass.dispatchWorkgroups(steps[i].groupsX, steps[i].groupsY, 1);
			}
			pass.end();
			frames.submit();
			const cpu_ns = (performance.now() - startTime) * 1e6;
			frames.submitted();
			return { cpu_ns, gpu };
		},
		drain: () => frames.drain(),
		async readback(): Promise<Image> {
			const bytes = await readBufferBytes(context, buffers[plan.result], plan.resultBytes);
			return wordsImage(bytes);
		},
		destroy() {
			frames.destroy();
			paramsBuffer.destroy();
			for (const buffer of buffers) {
				buffer.destroy();
			}
		},
	};
}
