// Hand-written TypeScript WebGPU backend for drawcalls, binding_changes, sponza, and bistro.
// Runs shared Slang-compiled WGSL shaders directly through navigator.gpu.

import {
	bistroCullCpu,
	type BindingChangesConfig,
	BINDING_TEXTURE_SIZE,
	bindingPipelineOf,
	bindingTextureOf,
	type DrawcallsConfig,
	INDIRECT_CMD_BYTES,
	INDICES_PER_DRAW,
	type LoadedRasterScene,
	loadPreparedScene,
	makeBindingTexture,
	makeDrawcallsIndirect,
	makeDrawcallsIndices,
	makeDrawcallsObjects,
	makeDrawcallsSpacedObjects,
	makeDrawcallsVertices,
	mipCount,
	OBJECT_BYTES,
	parseBindingChanges,
	parseDrawcalls,
	VERTICES_PER_DRAW,
	vkFormatToWebGPU,
} from '../../harness/data.ts';
import { type FrameResult, type GpuSample, type Params, type Test, Unsupported } from '../../harness/types.ts';
import { alignUp, Frames, readTextureRgba8, type WebGPUContext } from '../../harness/wgpu.ts';
import * as wgsl from '../../../../build-js/shaders/wgsl.ts';

function uploadBuffer(context: WebGPUContext, bytes: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
	const size = alignUp(Math.max(4, bytes.byteLength), 4);
	const buffer = context.device.createBuffer({
		size,
		usage: usage | GPUBufferUsage.COPY_DST,
	});
	context.queue.writeBuffer(buffer, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength);
	return buffer;
}

// ---------------------------------------------------------------------------
// drawcalls
// ---------------------------------------------------------------------------

interface DrawcallsResources {
	vertices: GPUBuffer;
	indices: GPUBuffer;
	objects: GPUBuffer;
	indirect: GPUBuffer | null;
	objectStride: number;
	bindGroup: GPUBindGroup;
	pipeline: GPURenderPipeline;
	target: GPUTexture;
	targetView: GPUTextureView;
}

function createDrawcallsPipeline(
	context: WebGPUContext,
	pipelineLayout: GPUPipelineLayout,
	mode: 'dynamic' | 'instance',
): GPURenderPipeline {
	const vertexModule = context.device.createShaderModule({
		code: mode === 'dynamic' ? wgsl.drawcalls_vs_dynamic : wgsl.drawcalls_vs_instance,
	});
	const fragmentModule = context.device.createShaderModule({ code: wgsl.drawcalls_fs });
	return context.device.createRenderPipeline({
		layout: pipelineLayout,
		vertex: {
			module: vertexModule,
			buffers: [
				{
					arrayStride: 8,
					stepMode: 'vertex',
					attributes: [{ format: 'float32x2', offset: 0, shaderLocation: 0 }],
				},
			],
		},
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		fragment: { module: fragmentModule, targets: [{ format: 'rgba8unorm' }] },
	});
}

function createDrawcallsResources(context: WebGPUContext, config: DrawcallsConfig): DrawcallsResources {
	const isDynamic = config.variant === 'native';
	const isIndirect = config.variant === 'indirect';
	const vertices = uploadBuffer(context, makeDrawcallsVertices(config), GPUBufferUsage.VERTEX);
	const indices = uploadBuffer(context, makeDrawcallsIndices(), GPUBufferUsage.INDEX);
	const objectStride = isDynamic
		? alignUp(OBJECT_BYTES, context.device.limits.minUniformBufferOffsetAlignment)
		: OBJECT_BYTES;
	const objects = isDynamic
		? uploadBuffer(context, makeDrawcallsSpacedObjects(config, objectStride), GPUBufferUsage.UNIFORM)
		: uploadBuffer(context, makeDrawcallsObjects(config), GPUBufferUsage.STORAGE);
	const indirect = isIndirect
		? uploadBuffer(context, makeDrawcallsIndirect(config), GPUBufferUsage.INDIRECT)
		: null;

	const bindGroupLayout = context.device.createBindGroupLayout({
		entries: [
			isDynamic
				? {
					binding: 1,
					visibility: GPUShaderStage.VERTEX,
					buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: OBJECT_BYTES },
				}
				: {
					binding: 0,
					visibility: GPUShaderStage.VERTEX,
					buffer: { type: 'read-only-storage' },
				},
		],
	});
	const bindGroup = context.device.createBindGroup({
		layout: bindGroupLayout,
		entries: [
			{
				binding: isDynamic ? 1 : 0,
				resource: isDynamic ? { buffer: objects, size: OBJECT_BYTES } : { buffer: objects },
			},
		],
	});
	const pipelineLayout = context.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
	const pipeline = createDrawcallsPipeline(context, pipelineLayout, isDynamic ? 'dynamic' : 'instance');
	const target = context.device.createTexture({
		size: { width: config.width, height: config.height },
		format: 'rgba8unorm',
		usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
	});
	return {
		vertices,
		indices,
		objects,
		indirect,
		objectStride,
		bindGroup,
		pipeline,
		target,
		targetView: target.createView(),
	};
}

function recordDrawcallsPass(
	pass: GPURenderPassEncoder,
	resources: DrawcallsResources,
	config: DrawcallsConfig,
	dynamicOffset: Uint32Array,
): void {
	pass.setPipeline(resources.pipeline);
	pass.setVertexBuffer(0, resources.vertices);
	pass.setIndexBuffer(resources.indices, 'uint32');

	const count = config.draws;
	if (config.variant === 'native') {
		for (let i = 0; i < count; i++) {
			dynamicOffset[0] = i * resources.objectStride;
			pass.setBindGroup(0, resources.bindGroup, dynamicOffset, 0, 1);
			pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, 0);
		}
		return;
	}
	if (config.variant === 'indirect' && resources.indirect) {
		pass.setBindGroup(0, resources.bindGroup);
		for (let i = 0; i < count; i++) {
			pass.drawIndexedIndirect(resources.indirect, i * INDIRECT_CMD_BYTES);
		}
		return;
	}
	pass.setBindGroup(0, resources.bindGroup);
	for (let i = 0; i < count; i++) {
		pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, i);
	}
}

export function createDrawcallsTest(context: WebGPUContext, params: Params): Test {
	const config = parseDrawcalls(params);
	if (config.variant === 'push') {
		throw new Unsupported('core WebGPU has no push constants; its per-draw data is a dynamic offset (variant native)');
	}
	if (config.variant === 'indirect' && !context.device.features.has('indirect-first-instance')) {
		throw new Unsupported('device lacks indirect-first-instance');
	}

	const resources = createDrawcallsResources(context, config);
	const frames = new Frames(context);
	// Preallocated typed array avoids per-draw JS Array allocations in setBindGroup.
	const dynamicOffset = new Uint32Array(1);
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			await frames.acquire(index, gpu);

			const startTime = performance.now();
			const encoder = frames.begin();
			const pass = encoder.beginRenderPass({
				colorAttachments: [
					{ view: resources.targetView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
				],
				timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
			});
			recordDrawcallsPass(pass, resources, config, dynamicOffset);
			pass.end();
			frames.submit();
			const cpu_ns = (performance.now() - startTime) * 1e6;
			frames.submitted();
			return { cpu_ns, gpu };
		},
		drain: () => frames.drain(),
		readback: () => readTextureRgba8(context, resources.target, config.width, config.height),
		destroy() {
			frames.destroy();
			resources.target.destroy();
			resources.vertices.destroy();
			resources.indices.destroy();
			resources.objects.destroy();
			resources.indirect?.destroy();
		},
	};
}

// ---------------------------------------------------------------------------
// binding_changes
// ---------------------------------------------------------------------------

interface BindingChangesResources {
	vertices: GPUBuffer;
	indices: GPUBuffer;
	objects: GPUBuffer;
	target: GPUTexture;
	targetView: GPUTextureView;
	objectGroup: GPUBindGroup;
	textures: GPUTexture[];
	textureGroups: GPUBindGroup[];
	pipelines: GPURenderPipeline[];
}

function createBindingTexturesAndGroups(
	context: WebGPUContext,
	config: BindingChangesConfig,
	textureLayout: GPUBindGroupLayout,
	sampler: GPUSampler,
): { textures: GPUTexture[]; textureGroups: GPUBindGroup[] } {
	const textures: GPUTexture[] = [];
	const textureGroups: GPUBindGroup[] = [];
	for (let i = 0; i < config.distinct; i++) {
		const texture = context.device.createTexture({
			size: { width: BINDING_TEXTURE_SIZE, height: BINDING_TEXTURE_SIZE },
			format: 'rgba8unorm',
			usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
		});
		const pixels = makeBindingTexture(i);
		context.queue.writeTexture(
			{ texture },
			pixels.buffer,
			{ offset: pixels.byteOffset, bytesPerRow: BINDING_TEXTURE_SIZE * 4, rowsPerImage: BINDING_TEXTURE_SIZE },
			{ width: BINDING_TEXTURE_SIZE, height: BINDING_TEXTURE_SIZE },
		);
		textures.push(texture);
		textureGroups.push(
			context.device.createBindGroup({
				layout: textureLayout,
				entries: [
					{ binding: 0, resource: texture.createView() },
					{ binding: 1, resource: sampler },
				],
			}),
		);
	}
	return { textures, textureGroups };
}

function createBindingPipelines(
	context: WebGPUContext,
	config: BindingChangesConfig,
	pipelineLayout: GPUPipelineLayout,
): GPURenderPipeline[] {
	const vertexModule = context.device.createShaderModule({ code: wgsl.binding_changes_vs });
	const fragmentModule = context.device.createShaderModule({ code: wgsl.binding_changes_fs });
	const pipelines: GPURenderPipeline[] = [];
	for (let i = 0; i < config.distinct; i++) {
		pipelines.push(
			context.device.createRenderPipeline({
				layout: pipelineLayout,
				vertex: {
					module: vertexModule,
					buffers: [
						{
							arrayStride: 8,
							stepMode: 'vertex',
							attributes: [{ format: 'float32x2', offset: 0, shaderLocation: 0 }],
						},
					],
				},
				primitive: { topology: 'triangle-list', cullMode: 'none' },
				fragment: {
					module: fragmentModule,
					constants: { '0': i },
					targets: [{ format: 'rgba8unorm' }],
				},
			}),
		);
	}
	return pipelines;
}

function createBindingChangesResources(
	context: WebGPUContext,
	config: BindingChangesConfig,
): BindingChangesResources {
	const grid = config.grid;
	const vertices = uploadBuffer(context, makeDrawcallsVertices(grid), GPUBufferUsage.VERTEX);
	const indices = uploadBuffer(context, makeDrawcallsIndices(), GPUBufferUsage.INDEX);
	const objects = uploadBuffer(context, makeDrawcallsObjects(grid), GPUBufferUsage.STORAGE);
	const sampler = context.device.createSampler({
		magFilter: 'nearest',
		minFilter: 'nearest',
		mipmapFilter: 'nearest',
		addressModeU: 'clamp-to-edge',
		addressModeV: 'clamp-to-edge',
		addressModeW: 'clamp-to-edge',
	});
	const target = context.device.createTexture({
		size: { width: grid.width, height: grid.height },
		format: 'rgba8unorm',
		usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
	});
	const objectLayout = context.device.createBindGroupLayout({
		entries: [
			{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
		],
	});
	const textureLayout = context.device.createBindGroupLayout({
		entries: [
			{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
		],
	});
	const pipelineLayout = context.device.createPipelineLayout({ bindGroupLayouts: [objectLayout, textureLayout] });
	const objectGroup = context.device.createBindGroup({
		layout: objectLayout,
		entries: [{ binding: 0, resource: { buffer: objects } }],
	});
	const { textures, textureGroups } = createBindingTexturesAndGroups(context, config, textureLayout, sampler);
	const pipelines = createBindingPipelines(context, config, pipelineLayout);
	return {
		vertices,
		indices,
		objects,
		target,
		targetView: target.createView(),
		objectGroup,
		textures,
		textureGroups,
		pipelines,
	};
}

export function createBindingChangesTest(context: WebGPUContext, params: Params): Test {
	const config = parseBindingChanges(params);
	const grid = config.grid;
	const resources = createBindingChangesResources(context, config);
	const frames = new Frames(context);
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			await frames.acquire(index, gpu);

			const startTime = performance.now();
			const encoder = frames.begin();
			const pass = encoder.beginRenderPass({
				colorAttachments: [
					{ view: resources.targetView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
				],
				timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
			});
			pass.setBindGroup(0, resources.objectGroup);
			pass.setVertexBuffer(0, resources.vertices);
			pass.setIndexBuffer(resources.indices, 'uint32');

			let boundPipeline = -1;
			let boundTexture = -1;
			const count = grid.draws;
			for (let i = 0; i < count; i++) {
				const pipelineIndex = bindingPipelineOf(config, i);
				const textureIndex = bindingTextureOf(config, i);
				if (pipelineIndex !== boundPipeline) {
					pass.setPipeline(resources.pipelines[pipelineIndex]);
					boundPipeline = pipelineIndex;
				}
				if (textureIndex !== boundTexture) {
					pass.setBindGroup(1, resources.textureGroups[textureIndex]);
					boundTexture = textureIndex;
				}
				pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, i);
			}
			pass.end();
			frames.submit();
			const cpu_ns = (performance.now() - startTime) * 1e6;
			frames.submitted();
			return { cpu_ns, gpu };
		},
		drain: () => frames.drain(),
		readback: () => readTextureRgba8(context, resources.target, grid.width, grid.height),
		destroy() {
			frames.destroy();
			for (const texture of resources.textures) {
				texture.destroy();
			}
			resources.target.destroy();
			resources.vertices.destroy();
			resources.indices.destroy();
			resources.objects.destroy();
		},
	};
}

// ---------------------------------------------------------------------------
// Sponza (& Bistro) forward PBR + shadow + sky + GTAO + 6-level Bloom + composite
// ---------------------------------------------------------------------------

const BLOOM_LEVELS = 6;
const MAX_ANISOTROPY = 4;
const GPU_DRIVEN_TEXTURE_BUCKETS = 12;

interface TargetTexture {
	texture: GPUTexture;
	view: GPUTextureView;
}

interface ResourceTracker {
	textures: GPUTexture[];
	buffers: GPUBuffer[];
}

interface MipgenContext {
	layout: GPUBindGroupLayout;
	pipeline: GPURenderPipeline;
	sampler: GPUSampler;
}

interface SceneRenderTargets {
	shadowColor: TargetTexture;
	shadowDepth: TargetTexture;
	color: TargetTexture;
	depth: TargetTexture;
	hdrMsaa: TargetTexture | null;
	ambientMsaa: TargetTexture | null;
	hdr: TargetTexture;
	ambient: TargetTexture;
	ao: TargetTexture;
	bloomSize: [number, number][];
	bloomDown: TargetTexture[];
	bloomUp: TargetTexture[];
}

interface ScenePipelineOptions {
	layout: GPUPipelineLayout;
	vertexCode: string;
	fragmentCode: string;
	vertexMode: 'full' | 'position' | 'none';
	colorFormat: GPUTextureFormat;
	depthMode: 'write' | 'sky' | 'none';
	samples?: number;
	colorTargets?: number;
}

interface SceneBindings {
	shadowSampler: GPUSampler;
	materialSampler: GPUSampler;
	mainLayout: GPUPipelineLayout;
	shadowLayout: GPUPipelineLayout;
	skyLayout: GPUPipelineLayout;
	frameGroup: GPUBindGroup;
	shadowGroup: GPUBindGroup;
	materialGroups: GPUBindGroup[];
}

interface PlannedPost {
	pipeline: GPURenderPipeline;
	inputs: (GPUTextureView | null)[];
	target: GPUTextureView;
	params: [number, number, number, number];
}

interface PostPass {
	pipeline: GPURenderPipeline;
	target: GPUTextureView;
	group: GPUBindGroup;
}

interface GpuDrivenResources {
	cullPipeline: GPUComputePipeline;
	cullGroup: GPUBindGroup;
	cullGroups: number;
	opaquePipeline: GPURenderPipeline;
	maskedPipeline: GPURenderPipeline;
	bindGroup: GPUBindGroup;
	shadowArgs: GPUBuffer;
	opaqueArgs: GPUBuffer;
	maskedArgs: GPUBuffer;
}

interface ScenePipelines {
	shadow: GPURenderPipeline;
	opaque: GPURenderPipeline;
	masked: GPURenderPipeline;
	sky: GPURenderPipeline;
}

interface RasterSceneState {
	scene: LoadedRasterScene;
	vertices: GPUBuffer;
	indices: GPUBuffer;
	targets: SceneRenderTargets;
	bindings: SceneBindings;
	pipelines: ScenePipelines;
	postPasses: PostPass[];
	gpuDriven: GpuDrivenResources | null;
}

function trackTexture(tracker: ResourceTracker, texture: GPUTexture): GPUTexture {
	tracker.textures.push(texture);
	return texture;
}

function trackBuffer(tracker: ResourceTracker, buffer: GPUBuffer): GPUBuffer {
	tracker.buffers.push(buffer);
	return buffer;
}

function createRenderTarget(
	context: WebGPUContext,
	tracker: ResourceTracker,
	width: number,
	height: number,
	format: GPUTextureFormat,
	usage: GPUTextureUsageFlags,
	mips = 1,
	samples = 1,
): TargetTexture {
	const texture = trackTexture(
		tracker,
		context.device.createTexture({
			size: { width, height },
			format,
			usage,
			mipLevelCount: mips,
			sampleCount: samples,
		}),
	);
	return { texture, view: texture.createView() };
}

function createMipgenContext(context: WebGPUContext): MipgenContext {
	// Mipmap generator pipeline for uncompressed RGBA8 textures.
	const layout = context.device.createBindGroupLayout({
		entries: [
			{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
		],
	});
	const pipeline = context.device.createRenderPipeline({
		layout: context.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
		vertex: { module: context.device.createShaderModule({ code: wgsl.mipgen_vs }) },
		primitive: { topology: 'triangle-list' },
		fragment: {
			module: context.device.createShaderModule({ code: wgsl.mipgen_fs }),
			targets: [{ format: 'rgba8unorm' }],
		},
	});
	const sampler = context.device.createSampler({
		magFilter: 'linear',
		minFilter: 'linear',
		addressModeU: 'clamp-to-edge',
		addressModeV: 'clamp-to-edge',
		addressModeW: 'clamp-to-edge',
	});
	return { layout, pipeline, sampler };
}

function uploadCompressedSceneTexture(
	context: WebGPUContext,
	tracker: ResourceTracker,
	width: number,
	height: number,
	vkFormat: number,
	blockWidth: number,
	blockHeight: number,
	blockBytes: number,
	levels: Uint8Array[],
	extraUsage: GPUTextureUsageFlags,
): TargetTexture {
	const { format, feature } = vkFormatToWebGPU(vkFormat);
	if (feature && !context.device.features.has(feature)) {
		throw new Unsupported(`device cannot sample VkFormat ${vkFormat} (${feature})`);
	}
	const mips = levels.length;
	const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | extraUsage;
	const target = createRenderTarget(context, tracker, width, height, format, usage, mips);
	const resolvedBlockWidth = blockWidth || 1;
	const resolvedBlockHeight = blockHeight || 1;
	const resolvedBlockBytes = blockBytes || 8;
	for (let mip = 0; mip < mips; mip++) {
		const blocksX = Math.floor((Math.max(width >>> mip, 1) + resolvedBlockWidth - 1) / resolvedBlockWidth);
		const blocksY = Math.floor((Math.max(height >>> mip, 1) + resolvedBlockHeight - 1) / resolvedBlockHeight);
		const level = levels[mip];
		context.queue.writeTexture(
			{ texture: target.texture, mipLevel: mip },
			level.buffer,
			{ offset: level.byteOffset, bytesPerRow: blocksX * resolvedBlockBytes, rowsPerImage: blocksY },
			{ width: blocksX * resolvedBlockWidth, height: blocksY * resolvedBlockHeight, depthOrArrayLayers: 1 },
		);
	}
	return target;
}

function uploadRgba8SceneTexture(
	context: WebGPUContext,
	tracker: ResourceTracker,
	mipgen: MipgenContext,
	width: number,
	height: number,
	level0: Uint8Array,
	extraUsage: GPUTextureUsageFlags,
): TargetTexture {
	const mips = mipCount(width, height);
	const usage =
		GPUTextureUsage.TEXTURE_BINDING |
		GPUTextureUsage.COPY_DST |
		GPUTextureUsage.RENDER_ATTACHMENT |
		extraUsage;
	const target = createRenderTarget(context, tracker, width, height, 'rgba8unorm', usage, mips);
	context.queue.writeTexture(
		{ texture: target.texture, mipLevel: 0 },
		level0.buffer,
		{ offset: level0.byteOffset, bytesPerRow: width * 4, rowsPerImage: height },
		{ width, height, depthOrArrayLayers: 1 },
	);
	if (mips > 1) {
		const encoder = context.device.createCommandEncoder();
		const views: GPUTextureView[] = [];
		for (let mip = 0; mip < mips; mip++) {
			views.push(target.texture.createView({ baseMipLevel: mip, mipLevelCount: 1 }));
		}
		for (let mip = 1; mip < mips; mip++) {
			const group = context.device.createBindGroup({
				layout: mipgen.layout,
				entries: [
					{ binding: 0, resource: views[mip - 1] },
					{ binding: 1, resource: mipgen.sampler },
				],
			});
			const pass = encoder.beginRenderPass({
				colorAttachments: [{ view: views[mip], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
			});
			pass.setPipeline(mipgen.pipeline);
			pass.setBindGroup(0, group);
			pass.draw(3, 1, 0, 0);
			pass.end();
		}
		context.queue.submit([encoder.finish()]);
	}
	return target;
}

function uploadSceneTexture(
	context: WebGPUContext,
	tracker: ResourceTracker,
	mipgen: MipgenContext,
	width: number,
	height: number,
	vkFormat: number,
	blockWidth: number,
	blockHeight: number,
	blockBytes: number,
	levels: Uint8Array[],
	extraUsage: GPUTextureUsageFlags,
): TargetTexture {
	if (vkFormat !== 0) {
		return uploadCompressedSceneTexture(
			context,
			tracker,
			width,
			height,
			vkFormat,
			blockWidth,
			blockHeight,
			blockBytes,
			levels,
			extraUsage,
		);
	}
	return uploadRgba8SceneTexture(context, tracker, mipgen, width, height, levels[0], extraUsage);
}

function createSceneRenderTargets(
	context: WebGPUContext,
	tracker: ResourceTracker,
	scene: LoadedRasterScene,
): SceneRenderTargets {
	const attachmentAndSampled = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
	const shadowColor = createRenderTarget(context, tracker, scene.shadowSize, scene.shadowSize, 'rgba8unorm', attachmentAndSampled);
	const shadowDepth = createRenderTarget(context, tracker, scene.shadowSize, scene.shadowSize, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT);
	const color = createRenderTarget(context, tracker, scene.width, scene.height, 'rgba8unorm', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
	const depth = createRenderTarget(context, tracker, scene.width, scene.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT, 1, scene.samples);
	const hdrMsaa = scene.samples > 1
		? createRenderTarget(context, tracker, scene.width, scene.height, 'rgba16float', GPUTextureUsage.RENDER_ATTACHMENT, 1, scene.samples)
		: null;
	const ambientMsaa = scene.samples > 1
		? createRenderTarget(context, tracker, scene.width, scene.height, 'rgba16float', GPUTextureUsage.RENDER_ATTACHMENT, 1, scene.samples)
		: null;

	const hdr = createRenderTarget(context, tracker, scene.width, scene.height, 'rgba16float', attachmentAndSampled);
	const ambient = createRenderTarget(context, tracker, scene.width, scene.height, 'rgba16float', attachmentAndSampled);
	const ao = createRenderTarget(context, tracker, scene.width, scene.height, 'rgba8unorm', attachmentAndSampled);
	const bloomSize: [number, number][] = [];
	const bloomDown: TargetTexture[] = [];
	const bloomUp: TargetTexture[] = [];
	for (let i = 0; i < BLOOM_LEVELS; i++) {
		const mipWidth = Math.max(scene.width >>> (i + 1), 1);
		const mipHeight = Math.max(scene.height >>> (i + 1), 1);
		bloomSize.push([mipWidth, mipHeight]);
		bloomDown.push(createRenderTarget(context, tracker, mipWidth, mipHeight, 'rgba16float', attachmentAndSampled));
		if (i + 1 < BLOOM_LEVELS) {
			bloomUp.push(createRenderTarget(context, tracker, mipWidth, mipHeight, 'rgba16float', attachmentAndSampled));
		}
	}
	return { shadowColor, shadowDepth, color, depth, hdrMsaa, ambientMsaa, hdr, ambient, ao, bloomSize, bloomDown, bloomUp };
}

function createScenePipeline(context: WebGPUContext, options: ScenePipelineOptions): GPURenderPipeline {
	const attributes: GPUVertexAttribute[] = [
		{ format: 'float32x3', offset: 0, shaderLocation: 0 },
		{ format: 'float32x3', offset: 12, shaderLocation: 1 },
		{ format: 'float32x4', offset: 24, shaderLocation: 2 },
		{ format: 'float32x2', offset: 40, shaderLocation: 3 },
	];
	const vertexBuffers: GPUVertexBufferLayout[] = options.vertexMode === 'none'
		? []
		: [
			{
				arrayStride: 48,
				stepMode: 'vertex',
				attributes: options.vertexMode === 'full' ? attributes : [attributes[0]],
			},
		];
	const depthStencil: GPUDepthStencilState | undefined = options.depthMode === 'none'
		? undefined
		: {
			format: 'depth32float',
			depthWriteEnabled: options.depthMode === 'write',
			depthCompare: options.depthMode === 'sky' ? 'less-equal' : 'less',
		};
	const sampleCount = options.samples ?? 1;
	const targetCount = options.colorTargets ?? 1;
	return context.device.createRenderPipeline({
		layout: options.layout,
		vertex: {
			module: context.device.createShaderModule({ code: options.vertexCode }),
			buffers: vertexBuffers,
		},
		primitive: { topology: 'triangle-list', cullMode: 'none' },
		depthStencil,
		multisample: { count: sampleCount },
		fragment: {
			module: context.device.createShaderModule({ code: options.fragmentCode }),
			targets: Array.from({ length: targetCount }, () => ({ format: options.colorFormat })),
		},
	});
}

function createMaterialGroups(
	context: WebGPUContext,
	tracker: ResourceTracker,
	scene: LoadedRasterScene,
	materialLayout: GPUBindGroupLayout,
	gpuTextures: TargetTexture[],
): GPUBindGroup[] {
	const materialStride = alignUp(64, context.device.limits.minUniformBufferOffsetAlignment);
	const spacedMaterials = new Uint8Array(materialStride * scene.materialsCount);
	for (let i = 0; i < scene.materialsCount; i++) {
		spacedMaterials.set(scene.materialsBytes.subarray(i * 64, (i + 1) * 64), i * materialStride);
	}
	const materials = trackBuffer(tracker, uploadBuffer(context, spacedMaterials, GPUBufferUsage.UNIFORM));
	const dataView = new DataView(
		scene.materialsBytes.buffer,
		scene.materialsBytes.byteOffset,
		scene.materialsBytes.byteLength,
	);
	const materialGroups: GPUBindGroup[] = [];
	for (let i = 0; i < scene.materialsCount; i++) {
		const offset = i * 64;
		const baseTexture = dataView.getUint32(offset + 16, true);
		const normalTexture = dataView.getUint32(offset + 20, true);
		const metallicRoughnessTexture = dataView.getUint32(offset + 24, true);
		const emissiveTexture = dataView.getUint32(offset + 44, true);
		materialGroups.push(
			context.device.createBindGroup({
				layout: materialLayout,
				entries: [
					{ binding: 0, resource: { buffer: materials, offset: i * materialStride, size: 64 } },
					{ binding: 1, resource: gpuTextures[baseTexture].view },
					{ binding: 2, resource: gpuTextures[normalTexture].view },
					{ binding: 3, resource: gpuTextures[metallicRoughnessTexture].view },
					{ binding: 4, resource: gpuTextures[emissiveTexture].view },
				],
			}),
		);
	}
	return materialGroups;
}

function createSceneBindings(
	context: WebGPUContext,
	tracker: ResourceTracker,
	scene: LoadedRasterScene,
	gpuTextures: TargetTexture[],
	sky: TargetTexture,
	shadowColor: TargetTexture,
	constants: GPUBuffer,
): SceneBindings {
	const shadowSampler = context.device.createSampler({
		magFilter: 'nearest',
		minFilter: 'nearest',
		mipmapFilter: 'nearest',
		addressModeU: 'clamp-to-edge',
		addressModeV: 'clamp-to-edge',
		addressModeW: 'clamp-to-edge',
	});
	const materialSampler = context.device.createSampler({
		magFilter: 'linear',
		minFilter: 'linear',
		mipmapFilter: 'linear',
		addressModeU: 'repeat',
		addressModeV: 'repeat',
		addressModeW: 'repeat',
		lodMaxClamp: 32.0,
		maxAnisotropy: MAX_ANISOTROPY,
	});
	const bothStages = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
	const frameLayout = context.device.createBindGroupLayout({
		entries: [
			{ binding: 0, visibility: bothStages, buffer: { type: 'uniform', minBindingSize: 512 } },
			{ binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
			{ binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
			{ binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
		],
	});
	const materialLayout = context.device.createBindGroupLayout({
		entries: [
			{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
			{ binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
		],
	});
	const shadowBindLayout = context.device.createBindGroupLayout({
		entries: [{ binding: 0, visibility: bothStages, buffer: { type: 'uniform', minBindingSize: 512 } }],
	});
	const mainLayout = context.device.createPipelineLayout({ bindGroupLayouts: [frameLayout, materialLayout] });
	const shadowLayout = context.device.createPipelineLayout({ bindGroupLayouts: [shadowBindLayout] });
	const skyLayout = context.device.createPipelineLayout({ bindGroupLayouts: [frameLayout] });
	const frameGroup = context.device.createBindGroup({
		layout: frameLayout,
		entries: [
			{ binding: 0, resource: { buffer: constants, size: 512 } },
			{ binding: 1, resource: shadowColor.view },
			{ binding: 2, resource: shadowSampler },
			{ binding: 3, resource: materialSampler },
			{ binding: 4, resource: sky.view },
		],
	});
	const shadowGroup = context.device.createBindGroup({
		layout: shadowBindLayout,
		entries: [{ binding: 0, resource: { buffer: constants, size: 512 } }],
	});
	const materialGroups = createMaterialGroups(context, tracker, scene, materialLayout, gpuTextures);
	return { shadowSampler, materialSampler, mainLayout, shadowLayout, skyLayout, frameGroup, shadowGroup, materialGroups };
}

function buildPostprocessPlan(
	scene: LoadedRasterScene,
	targets: SceneRenderTargets,
	gtaoPipeline: GPURenderPipeline,
	downPipeline: GPURenderPipeline,
	upPipeline: GPURenderPipeline,
	compositePipeline: GPURenderPipeline,
): PlannedPost[] {
	const planned: PlannedPost[] = [];
	planned.push({ pipeline: gtaoPipeline, inputs: [targets.ambient.view], target: targets.ao.view, params: [0, 0, scene.width, scene.height] });
	for (let i = 0; i < BLOOM_LEVELS; i++) {
		const sourceWidth = i > 0 ? targets.bloomSize[i - 1][0] : scene.width;
		const sourceHeight = i > 0 ? targets.bloomSize[i - 1][1] : scene.height;
		planned.push({
			pipeline: downPipeline,
			inputs: [i > 0 ? targets.bloomDown[i - 1].view : targets.hdr.view],
			target: targets.bloomDown[i].view,
			params: [1.0 / sourceWidth, 1.0 / sourceHeight, targets.bloomSize[i][0], targets.bloomSize[i][1]],
		});
	}
	for (let i = BLOOM_LEVELS - 2; i >= 0; i--) {
		const below = i + 2 < BLOOM_LEVELS ? targets.bloomUp[i + 1] : targets.bloomDown[i + 1];
		planned.push({
			pipeline: upPipeline,
			inputs: [targets.bloomDown[i].view, below.view],
			target: targets.bloomUp[i].view,
			params: [1.0 / targets.bloomSize[i + 1][0], 1.0 / targets.bloomSize[i + 1][1], targets.bloomSize[i][0], targets.bloomSize[i][1]],
		});
	}
	planned.push({
		pipeline: compositePipeline,
		inputs: [targets.hdr.view, targets.ambient.view, targets.ao.view, targets.bloomUp[0].view],
		target: targets.color.view,
		params: [0, 0, scene.width, scene.height],
	});
	return planned;
}

function createPostprocessPasses(
	context: WebGPUContext,
	tracker: ResourceTracker,
	scene: LoadedRasterScene,
	targets: SceneRenderTargets,
	constants: GPUBuffer,
	skyView: GPUTextureView,
): PostPass[] {
	// Post-process chain runs GTAO, six bloom downsamples, five bloom upsamples, and composite.
	const postBindLayout = context.device.createBindGroupLayout({
		entries: [
			{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 512 } },
			{ binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
			{ binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
			{ binding: 6, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 16 } },
		],
	});
	const postLayout = context.device.createPipelineLayout({ bindGroupLayouts: [postBindLayout] });
	const postSampler = context.device.createSampler({
		magFilter: 'linear',
		minFilter: 'linear',
		addressModeU: 'clamp-to-edge',
		addressModeV: 'clamp-to-edge',
		addressModeW: 'clamp-to-edge',
	});
	const gtaoPipeline = createScenePipeline(context, { layout: postLayout, vertexCode: wgsl.post_vs, fragmentCode: wgsl.post_fs_gtao, vertexMode: 'none', colorFormat: 'rgba8unorm', depthMode: 'none' });
	const downPipeline = createScenePipeline(context, { layout: postLayout, vertexCode: wgsl.post_vs, fragmentCode: wgsl.post_fs_bloom_down, vertexMode: 'none', colorFormat: 'rgba16float', depthMode: 'none' });
	const upPipeline = createScenePipeline(context, { layout: postLayout, vertexCode: wgsl.post_vs, fragmentCode: wgsl.post_fs_bloom_up, vertexMode: 'none', colorFormat: 'rgba16float', depthMode: 'none' });
	const compositePipeline = createScenePipeline(context, { layout: postLayout, vertexCode: wgsl.post_vs, fragmentCode: wgsl.post_fs_composite, vertexMode: 'none', colorFormat: 'rgba8unorm', depthMode: 'none' });

	const planned = buildPostprocessPlan(scene, targets, gtaoPipeline, downPipeline, upPipeline, compositePipeline);
	const stride = alignUp(16, context.device.limits.minUniformBufferOffsetAlignment);
	const paramsBytes = new Uint8Array(stride * planned.length);
	const dataView = new DataView(paramsBytes.buffer);
	for (let i = 0; i < planned.length; i++) {
		const base = i * stride;
		for (let k = 0; k < 4; k++) {
			dataView.setFloat32(base + k * 4, planned[i].params[k], true);
		}
	}
	const paramsBuffer = trackBuffer(tracker, uploadBuffer(context, paramsBytes, GPUBufferUsage.UNIFORM));
	return planned.map((step, i) => ({
		pipeline: step.pipeline,
		target: step.target,
		group: context.device.createBindGroup({
			layout: postBindLayout,
			entries: [
				{ binding: 0, resource: { buffer: constants, size: 512 } },
				{ binding: 1, resource: step.inputs[0] || skyView },
				{ binding: 2, resource: step.inputs[1] || skyView },
				{ binding: 3, resource: step.inputs[2] || skyView },
				{ binding: 4, resource: step.inputs[3] || skyView },
				{ binding: 5, resource: postSampler },
				{ binding: 6, resource: { buffer: paramsBuffer, offset: i * stride, size: 16 } },
			],
		}),
	}));
}

interface TextureArrayBuckets {
	slots: Uint32Array;
	bucketViews: GPUTextureView[];
}

function buildTextureArrayBuckets(
	context: WebGPUContext,
	tracker: ResourceTracker,
	gpuTextures: TargetTexture[],
): TextureArrayBuckets {
	interface TextureShape {
		width: number;
		height: number;
		mips: number;
		format: GPUTextureFormat;
		members: number[];
	}
	const shapeMap = new Map<string, TextureShape>();
	for (let i = 0; i < gpuTextures.length; i++) {
		const texture = gpuTextures[i].texture;
		const key = `${texture.width}:${texture.height}:${texture.mipLevelCount}:${texture.format}`;
		let entry = shapeMap.get(key);
		if (!entry) {
			entry = { width: texture.width, height: texture.height, mips: texture.mipLevelCount, format: texture.format, members: [] };
			shapeMap.set(key, entry);
		}
		entry.members.push(i);
	}
	if (shapeMap.size > GPU_DRIVEN_TEXTURE_BUCKETS) {
		throw new Unsupported(`scene needs ${shapeMap.size} texture arrays; shader supports ${GPU_DRIVEN_TEXTURE_BUCKETS}`);
	}

	const slots = new Uint32Array(gpuTextures.length);
	const bucketViews: GPUTextureView[] = [];
	const copyEncoder = context.device.createCommandEncoder();
	let bucketIndex = 0;
	for (const shape of shapeMap.values()) {
		const arrayTexture = trackTexture(
			tracker,
			context.device.createTexture({
				size: { width: shape.width, height: shape.height, depthOrArrayLayers: shape.members.length },
				format: shape.format,
				mipLevelCount: shape.mips,
				usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
			}),
		);
		bucketViews.push(arrayTexture.createView({ dimension: '2d-array' }));
		const block = shape.format.startsWith('bc') ? 4 : 1;
		for (let layer = 0; layer < shape.members.length; layer++) {
			const sourceIndex = shape.members[layer];
			slots[sourceIndex] = ((bucketIndex << 16) | layer) >>> 0;
			const sourceTexture = gpuTextures[sourceIndex].texture;
			for (let mip = 0; mip < shape.mips; mip++) {
				const copyWidth = Math.floor((Math.max(shape.width >>> mip, 1) + block - 1) / block) * block;
				const copyHeight = Math.floor((Math.max(shape.height >>> mip, 1) + block - 1) / block) * block;
				copyEncoder.copyTextureToTexture(
					{ texture: sourceTexture, mipLevel: mip },
					{ texture: arrayTexture, mipLevel: mip, origin: { x: 0, y: 0, z: layer } },
					{ width: copyWidth, height: copyHeight, depthOrArrayLayers: 1 },
				);
			}
		}
		bucketIndex++;
	}
	context.queue.submit([copyEncoder.finish()]);
	while (bucketViews.length < GPU_DRIVEN_TEXTURE_BUCKETS) {
		const filler = createRenderTarget(context, tracker, 1, 1, 'rgba8unorm', GPUTextureUsage.TEXTURE_BINDING);
		bucketViews.push(filler.texture.createView({ dimension: '2d-array' }));
	}
	return { slots, bucketViews };
}

function createGpuDrivenBindGroup(
	context: WebGPUContext,
	constants: GPUBuffer,
	shadowColorView: GPUTextureView,
	shadowSampler: GPUSampler,
	materialSampler: GPUSampler,
	skyView: GPUTextureView,
	materialsBuffer: GPUBuffer,
	drawMaterialsBuffer: GPUBuffer,
	textureSlotsBuffer: GPUBuffer,
	bucketViews: GPUTextureView[],
): { layout: GPUPipelineLayout; group: GPUBindGroup } {
	const bothStages = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
	const entries: GPUBindGroupLayoutEntry[] = [
		{ binding: 0, visibility: bothStages, buffer: { type: 'uniform', minBindingSize: 512 } },
		{ binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
		{ binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
		{ binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
		{ binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
		{ binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
		{ binding: 6, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
	];
	for (let k = 0; k < GPU_DRIVEN_TEXTURE_BUCKETS; k++) {
		entries.push({
			binding: 7 + k,
			visibility: GPUShaderStage.FRAGMENT,
			texture: { sampleType: 'float', viewDimension: '2d-array' },
		});
	}
	entries.push({
		binding: 7 + GPU_DRIVEN_TEXTURE_BUCKETS,
		visibility: GPUShaderStage.FRAGMENT,
		texture: { sampleType: 'float', viewDimension: '2d' },
	});
	const bindGroupLayout = context.device.createBindGroupLayout({ entries });
	const layout = context.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
	const group = context.device.createBindGroup({
		layout: bindGroupLayout,
		entries: [
			{ binding: 0, resource: { buffer: constants, size: 512 } },
			{ binding: 1, resource: shadowColorView },
			{ binding: 2, resource: shadowSampler },
			{ binding: 3, resource: materialSampler },
			{ binding: 4, resource: { buffer: materialsBuffer } },
			{ binding: 5, resource: { buffer: drawMaterialsBuffer } },
			{ binding: 6, resource: { buffer: textureSlotsBuffer } },
			...bucketViews.map((view, k) => ({ binding: 7 + k, resource: view })),
			{ binding: 7 + GPU_DRIVEN_TEXTURE_BUCKETS, resource: skyView },
		],
	});
	return { layout, group };
}

function createGpuDrivenResources(
	context: WebGPUContext,
	tracker: ResourceTracker,
	scene: LoadedRasterScene,
	constants: GPUBuffer,
	gpuTextures: TargetTexture[],
	shadowColorView: GPUTextureView,
	shadowSampler: GPUSampler,
	materialSampler: GPUSampler,
	skyView: GPUTextureView,
): GpuDrivenResources {
	// Optional GPU-driven Bistro path with compute culling and texture array buckets.
	const { slots, bucketViews } = buildTextureArrayBuckets(context, tracker, gpuTextures);
	const drawCount = scene.draws.length;
	const drawMaterials = new Uint32Array(drawCount);
	for (let i = 0; i < drawCount; i++) {
		drawMaterials[i] = scene.draws[i].material;
	}
	const cullParamsArray = new Uint32Array([drawCount, 0, 0, 0]);
	const materialsBuffer = trackBuffer(tracker, uploadBuffer(context, scene.materialsBytes, GPUBufferUsage.STORAGE));
	const drawMaterialsBuffer = trackBuffer(tracker, uploadBuffer(context, drawMaterials, GPUBufferUsage.STORAGE));
	const textureSlotsBuffer = trackBuffer(tracker, uploadBuffer(context, slots, GPUBufferUsage.STORAGE));
	const cullParamsBuffer = trackBuffer(tracker, uploadBuffer(context, cullParamsArray, GPUBufferUsage.UNIFORM));
	const cullDrawsBuffer = trackBuffer(tracker, uploadBuffer(context, scene.cullDrawsBytes, GPUBufferUsage.STORAGE));

	const indirectUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT;
	const shadowArgs = trackBuffer(tracker, context.device.createBuffer({ size: Math.max(1, drawCount) * INDIRECT_CMD_BYTES, usage: indirectUsage }));
	const opaqueArgs = trackBuffer(tracker, context.device.createBuffer({ size: Math.max(1, scene.opaqueDraws) * INDIRECT_CMD_BYTES, usage: indirectUsage }));
	const maskedArgs = trackBuffer(tracker, context.device.createBuffer({ size: Math.max(1, drawCount - scene.opaqueDraws) * INDIRECT_CMD_BYTES, usage: indirectUsage }));
	const { layout, group } = createGpuDrivenBindGroup(
		context,
		constants,
		shadowColorView,
		shadowSampler,
		materialSampler,
		skyView,
		materialsBuffer,
		drawMaterialsBuffer,
		textureSlotsBuffer,
		bucketViews,
	);
	const cullLayout = context.device.createBindGroupLayout({
		entries: [
			{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
			{ binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
			{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
			{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
			{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
			{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
		],
	});
	const cullPipeline = context.device.createComputePipeline({
		layout: context.device.createPipelineLayout({ bindGroupLayouts: [cullLayout] }),
		compute: { module: context.device.createShaderModule({ code: wgsl.bistro_cs_cull }) },
	});
	const cullGroup = context.device.createBindGroup({
		layout: cullLayout,
		entries: [
			{ binding: 0, resource: { buffer: constants, size: 512 } },
			{ binding: 1, resource: { buffer: cullParamsBuffer } },
			{ binding: 2, resource: { buffer: cullDrawsBuffer } },
			{ binding: 3, resource: { buffer: shadowArgs } },
			{ binding: 4, resource: { buffer: opaqueArgs } },
			{ binding: 5, resource: { buffer: maskedArgs } },
		],
	});
	const opaquePipeline = createScenePipeline(context, { layout, vertexCode: wgsl.bistro_vs, fragmentCode: wgsl.bistro_fs_opaque, vertexMode: 'full', colorFormat: 'rgba16float', depthMode: 'write', samples: scene.samples, colorTargets: 2 });
	const maskedPipeline = createScenePipeline(context, { layout, vertexCode: wgsl.bistro_vs, fragmentCode: wgsl.bistro_fs_masked, vertexMode: 'full', colorFormat: 'rgba16float', depthMode: 'write', samples: scene.samples, colorTargets: 2 });
	return {
		cullPipeline,
		cullGroup,
		cullGroups: Math.ceil(drawCount / 64),
		opaquePipeline,
		maskedPipeline,
		bindGroup: group,
		shadowArgs,
		opaqueArgs,
		maskedArgs,
	};
}

function recordShadowPass(
	encoder: GPUCommandEncoder,
	frames: Frames,
	state: RasterSceneState,
	shadowList: number[],
): void {
	// Shadow pass.
	const pass = encoder.beginRenderPass({
		colorAttachments: [
			{ view: state.targets.shadowColor.view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 1, g: 1, b: 1, a: 1 } },
		],
		depthStencilAttachment: {
			view: state.targets.shadowDepth.view,
			depthLoadOp: 'clear',
			depthStoreOp: 'discard',
			depthClearValue: 1.0,
		},
		timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
	});
	pass.setPipeline(state.pipelines.shadow);
	pass.setBindGroup(0, state.bindings.shadowGroup);
	pass.setVertexBuffer(0, state.vertices);
	pass.setIndexBuffer(state.indices, 'uint32');
	if (state.gpuDriven) {
		const total = state.scene.draws.length;
		for (let i = 0; i < total; i++) {
			pass.drawIndexedIndirect(state.gpuDriven.shadowArgs, i * INDIRECT_CMD_BYTES);
		}
	} else {
		for (let k = 0; k < shadowList.length; k++) {
			const draw = state.scene.draws[shadowList[k]];
			pass.drawIndexed(draw.indexCount, 1, draw.firstIndex, draw.vertexOffset, 0);
		}
	}
	pass.end();
}

function buildMainColorAttachments(
	scene: LoadedRasterScene,
	targets: SceneRenderTargets,
): GPURenderPassColorAttachment[] {
	if (scene.samples > 1 && targets.hdrMsaa && targets.ambientMsaa) {
		return [
			{ view: targets.hdrMsaa.view, resolveTarget: targets.hdr.view, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
			{ view: targets.ambientMsaa.view, resolveTarget: targets.ambient.view, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
		];
	}
	return [
		{ view: targets.hdr.view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
		{ view: targets.ambient.view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
	];
}

function recordMainScenePass(
	encoder: GPUCommandEncoder,
	frames: Frames,
	state: RasterSceneState,
	mainList: number[],
): void {
	// Main PBR and sky pass.
	const pass = encoder.beginRenderPass({
		colorAttachments: buildMainColorAttachments(state.scene, state.targets),
		depthStencilAttachment: {
			view: state.targets.depth.view,
			depthLoadOp: 'clear',
			depthStoreOp: 'discard',
			depthClearValue: 1.0,
		},
		timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
	});
	const initialPipeline = state.gpuDriven ? state.gpuDriven.opaquePipeline : state.pipelines.opaque;
	const initialGroup = state.gpuDriven ? state.gpuDriven.bindGroup : state.bindings.frameGroup;
	pass.setPipeline(initialPipeline);
	pass.setBindGroup(0, initialGroup);
	pass.setVertexBuffer(0, state.vertices);
	pass.setIndexBuffer(state.indices, 'uint32');

	if (state.gpuDriven) {
		for (let i = 0; i < state.scene.opaqueDraws; i++) {
			pass.drawIndexedIndirect(state.gpuDriven.opaqueArgs, i * INDIRECT_CMD_BYTES);
		}
		pass.setPipeline(state.gpuDriven.maskedPipeline);
		const maskedCount = state.scene.draws.length - state.scene.opaqueDraws;
		for (let i = 0; i < maskedCount; i++) {
			pass.drawIndexedIndirect(state.gpuDriven.maskedArgs, i * INDIRECT_CMD_BYTES);
		}
	} else {
		let boundMaterial = -1;
		let isMasked = false;
		for (let k = 0; k < mainList.length; k++) {
			const drawIndex = mainList[k];
			const draw = state.scene.draws[drawIndex];
			if (!isMasked && drawIndex >= state.scene.opaqueDraws) {
				pass.setPipeline(state.pipelines.masked);
				isMasked = true;
			}
			if (draw.material !== boundMaterial) {
				pass.setBindGroup(1, state.bindings.materialGroups[draw.material]);
				boundMaterial = draw.material;
			}
			pass.drawIndexed(draw.indexCount, 1, draw.firstIndex, draw.vertexOffset, 0);
		}
	}
	pass.setPipeline(state.pipelines.sky);
	pass.setBindGroup(0, state.bindings.frameGroup);
	pass.draw(3, 1, 0, 0);
	pass.end();
}

function recordPostprocessPasses(
	encoder: GPUCommandEncoder,
	frames: Frames,
	postPasses: PostPass[],
): void {
	// GTAO, bloom down/up chain, and final composite.
	for (let i = 0; i < postPasses.length; i++) {
		const postPass = postPasses[i];
		const renderPass = encoder.beginRenderPass({
			colorAttachments: [
				{ view: postPass.target, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
			],
			timestampWrites: frames.passTimestamps() as GPURenderPassTimestampWrites | undefined,
		});
		renderPass.setPipeline(postPass.pipeline);
		renderPass.setBindGroup(0, postPass.group);
		renderPass.draw(3, 1, 0, 0);
		renderPass.end();
	}
}

type SceneCullMode = 'none' | 'cpu' | 'gpu';

function recordCullPass(
	encoder: GPUCommandEncoder,
	frames: Frames,
	gpuDriven: GpuDrivenResources,
): void {
	const cull = encoder.beginComputePass({
		timestampWrites: frames.passTimestamps() as GPUComputePassTimestampWrites | undefined,
	});
	cull.setPipeline(gpuDriven.cullPipeline);
	cull.setBindGroup(0, gpuDriven.cullGroup);
	cull.dispatchWorkgroups(gpuDriven.cullGroups, 1, 1);
	cull.end();
}

function createRasterSceneState(
	context: WebGPUContext,
	tracker: ResourceTracker,
	scene: LoadedRasterScene,
	cullMode: SceneCullMode,
): RasterSceneState {
	const gpuDriven = cullMode === 'gpu';
	const vertices = trackBuffer(tracker, uploadBuffer(context, scene.verticesBytes, GPUBufferUsage.VERTEX));
	const indices = trackBuffer(tracker, uploadBuffer(context, scene.indicesBytes, GPUBufferUsage.INDEX));
	const constants = trackBuffer(tracker, uploadBuffer(context, scene.constantsBytes, GPUBufferUsage.UNIFORM));
	const mipgen = createMipgenContext(context);
	const arraySourceUsage = gpuDriven ? GPUTextureUsage.COPY_SRC : 0;
	const gpuTextures = scene.textures.map(texture =>
		uploadSceneTexture(context, tracker, mipgen, texture.width, texture.height, texture.vkFormat, texture.blockWidth, texture.blockHeight, texture.blockBytes, texture.levels, arraySourceUsage),
	);
	const sky = uploadSceneTexture(context, tracker, mipgen, scene.skyWidth, scene.skyHeight, scene.skyVkFormat, 1, 1, 8, scene.skyLevels, arraySourceUsage);
	const targets = createSceneRenderTargets(context, tracker, scene);
	const bindings = createSceneBindings(context, tracker, scene, gpuTextures, sky, targets.shadowColor, constants);
	const pipelines: ScenePipelines = {
		shadow: createScenePipeline(context, { layout: bindings.shadowLayout, vertexCode: wgsl.sponza_vs_shadow, fragmentCode: wgsl.sponza_fs_shadow, vertexMode: 'position', colorFormat: 'rgba8unorm', depthMode: 'write' }),
		opaque: createScenePipeline(context, { layout: bindings.mainLayout, vertexCode: wgsl.sponza_vs, fragmentCode: wgsl.sponza_fs_opaque, vertexMode: 'full', colorFormat: 'rgba16float', depthMode: 'write', samples: scene.samples, colorTargets: 2 }),
		masked: createScenePipeline(context, { layout: bindings.mainLayout, vertexCode: wgsl.sponza_vs, fragmentCode: wgsl.sponza_fs_masked, vertexMode: 'full', colorFormat: 'rgba16float', depthMode: 'write', samples: scene.samples, colorTargets: 2 }),
		sky: createScenePipeline(context, { layout: bindings.skyLayout, vertexCode: wgsl.sponza_vs_fullscreen, fragmentCode: wgsl.sponza_fs_sky, vertexMode: 'none', colorFormat: 'rgba16float', depthMode: 'sky', samples: scene.samples, colorTargets: 2 }),
	};
	const postPasses = createPostprocessPasses(context, tracker, scene, targets, constants, sky.view);
	const gpuDrivenResources = gpuDriven
		? createGpuDrivenResources(context, tracker, scene, constants, gpuTextures, targets.shadowColor.view, bindings.shadowSampler, bindings.materialSampler, sky.view)
		: null;
	return { scene, vertices, indices, targets, bindings, pipelines, postPasses, gpuDriven: gpuDrivenResources };
}

export async function createRasterSceneTest(
	context: WebGPUContext,
	which: 'sponza' | 'bistro',
	params: Params,
): Promise<Test> {
	const { scene, bistroVariant } = await loadPreparedScene(which, params);
	const cullMode: SceneCullMode = which === 'bistro' ? bistroVariant : 'none';
	if (cullMode === 'gpu' && !context.device.features.has('indirect-first-instance')) {
		throw new Unsupported('device lacks indirect-first-instance');
	}
	return buildWebGPURasterScene(context, scene, cullMode);
}

function buildWebGPURasterScene(
	context: WebGPUContext,
	scene: LoadedRasterScene,
	cullMode: SceneCullMode,
): Test {
	const tracker: ResourceTracker = { textures: [], buffers: [] };
	const state = createRasterSceneState(context, tracker, scene, cullMode);
	const shadowList: number[] = [];
	const mainList: number[] = [];
	for (let i = 0; i < scene.draws.length; i++) {
		shadowList.push(i);
		mainList.push(i);
	}
	const frames = new Frames(context);
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			await frames.acquire(index, gpu);

			const startTime = performance.now();
			if (cullMode === 'cpu') {
				bistroCullCpu(scene.constantsF32, scene.draws, shadowList, mainList);
			}
			const encoder = frames.begin();
			if (state.gpuDriven) {
				recordCullPass(encoder, frames, state.gpuDriven);
			}
			recordShadowPass(encoder, frames, state, shadowList);
			recordMainScenePass(encoder, frames, state, mainList);
			recordPostprocessPasses(encoder, frames, state.postPasses);
			frames.submit();
			const cpu_ns = (performance.now() - startTime) * 1e6;
			frames.submitted();
			return { cpu_ns, gpu };
		},
		drain: () => frames.drain(),
		readback: () => readTextureRgba8(context, state.targets.color.texture, scene.width, scene.height),
		destroy() {
			frames.destroy();
			for (const texture of tracker.textures) {
				texture.destroy();
			}
			for (const buffer of tracker.buffers) {
				buffer.destroy();
			}
		},
	};
}
