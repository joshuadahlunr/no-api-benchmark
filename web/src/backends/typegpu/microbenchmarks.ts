/// Idiomatic TypeGPU 0.12.12 microbenchmark implementations for drawcalls, binding_changes, postprocess, create_destroy, transfer, and pipeline_create.
/// Uses typed schemas, vertex layouts, bind group layouts, slots, 'use gpu' shaders, and TgpuCommandEncoder state tracking.

import {
	d,
	std,
	tgpu,
	type TgpuBindGroup,
	type TgpuRenderPass,
	type TgpuRenderPipeline,
	type TgpuRoot,
	type TgpuTexture,
} from 'typegpu';
import {
	BINDING_TEXTURE_SIZE,
	type BindingChangesConfig,
	bindingPipelineOf,
	bindingTextureOf,
	type DrawcallsConfig,
	INDIRECT_CMD_BYTES,
	INDICES_PER_DRAW,
	makeBindingTexture,
	makeCreateDestroyPattern,
	makeDrawcallsIndirect,
	makeDrawcallsIndices,
	makeDrawcallsObjects,
	makeDrawcallsVertices,
	makeTransferPattern,
	OBJECT_BYTES,
	parseBindingChanges,
	parseCreateDestroy,
	parseDrawcalls,
	parsePipelineCreate,
	parsePostprocess,
	parseTransfer,
	PIPELINE_COMPUTE_WORDS,
	PIPELINE_GRAPHICS_EDGE,
	pipelineSalt,
	type PostprocessConfig,
	postprocessFinalTarget,
	VERTICES_PER_DRAW,
} from '../../harness/data.ts';
import { type FrameResult, type GpuSample, type Image, type Params, type Test, Unsupported } from '../../harness/types.ts';
import { Frames, readBufferBytes, readTextureRgba8, type WebGPUContext, wordsImage } from '../../harness/wgpu.ts';

// --- Shared GPU helpers ---

export const nabHashGpu = tgpu.fn([d.u32], d.u32)((x) => {
	'use gpu';
	let v = x + d.u32(0x9e3779b9);
	v = (v ^ (v >>> d.u32(16))) * d.u32(0x7feb352d);
	v = (v ^ (v >>> d.u32(15))) * d.u32(0x846ca68b);
	return v ^ (v >>> d.u32(16));
});

export const nabUnpackColorGpu = tgpu.fn([d.u32], d.vec4f)((c) => {
	'use gpu';
	return (
		d.vec4f(
			d.f32(c & d.u32(0xff)),
			d.f32((c >>> d.u32(8)) & d.u32(0xff)),
			d.f32((c >>> d.u32(16)) & d.u32(0xff)),
			d.f32(c >>> d.u32(24)),
		) / d.f32(255)
	);
});

export const nabPackColorGpu = tgpu.fn([d.vec4f], d.u32)((c) => {
	'use gpu';
	const b = d.vec4u(std.round(std.saturate(c) * d.f32(255)));
	return b.x | (b.y << d.u32(8)) | (b.z << d.u32(16)) | (b.w << d.u32(24));
});

// --- Shared drawcalls and binding_changes schemas ---

const DrawcallsObject = d.struct({
	rect: d.vec4f,
	color: d.vec4u,
});

const QuadCornerLayout = tgpu.vertexLayout(d.arrayOf(d.vec2f));

// Per-object 32-byte layout bound with instance step mode.
const ObjectInstanceLayout = tgpu.vertexLayout(
	d.disarrayOf(
		d.unstruct({
			rect: d.float32x4,
			color: d.uint32x4,
		}),
	),
	'instance',
);

const ObjectStorageLayout = tgpu.bindGroupLayout({
	objects: { storage: d.arrayOf(DrawcallsObject), access: 'readonly', visibility: ['vertex'] },
});

const vsObjectAttrib = tgpu.vertexFn({
	in: {
		corner: d.vec2f,
		rect: d.vec4f,
		color: d.vec4u,
	},
	out: {
		pos: d.builtin.position,
		color: d.interpolate('flat', d.u32),
	},
})((inp) => {
	'use gpu';
	return {
		pos: d.vec4f(inp.rect.xy + inp.corner * inp.rect.zw, d.f32(0), d.f32(1)),
		color: inp.color.x,
	};
});

const vsObjectStorage = tgpu.vertexFn({
	in: {
		corner: d.vec2f,
		iid: d.builtin.instanceIndex,
	},
	out: {
		pos: d.builtin.position,
		color: d.interpolate('flat', d.u32),
	},
})((inp) => {
	'use gpu';
	const obj = ObjectStorageLayout.$.objects[inp.iid];
	return {
		pos: d.vec4f(obj.rect.xy + inp.corner * obj.rect.zw, d.f32(0), d.f32(1)),
		color: obj.color.x,
	};
});

const fsDrawcalls = tgpu.fragmentFn({
	in: {
		color: d.interpolate('flat', d.u32),
	},
	out: d.vec4f,
})((inp) => {
	'use gpu';
	return nabUnpackColorGpu(inp.color);
});

// --- Drawcalls ---

function createObjectInstanceBuffer(root: TgpuRoot, draws: number, objectData: Uint8Array) {
	const buffer = root.createBuffer(ObjectInstanceLayout.schemaForCount(draws)).$usage('vertex');
	buffer.write(objectData.buffer as ArrayBuffer);
	return buffer;
}

function createObjectStorageBuffer(root: TgpuRoot, draws: number, objectData: Uint8Array) {
	const buffer = root.createBuffer(d.arrayOf(DrawcallsObject, draws)).$usage('storage');
	buffer.write(objectData.buffer as ArrayBuffer);
	return buffer;
}

function createIndirectBuffer(root: TgpuRoot, config: DrawcallsConfig) {
	const rawBytes = makeDrawcallsIndirect(config);
	const buffer = root.createBuffer(d.arrayOf(d.u32, config.draws * 5)).$usage('indirect');
	buffer.write(rawBytes.buffer as ArrayBuffer);
	return buffer;
}

function buildDrawcallsPipeline(root: TgpuRoot, config: DrawcallsConfig) {
	if (config.variant === 'native') {
		const pipeline = root.createRenderPipeline({
			attribs: { corner: QuadCornerLayout.attrib, ...ObjectInstanceLayout.attrib },
			vertex: vsObjectAttrib,
			fragment: fsDrawcalls,
			targets: { format: 'rgba8unorm' },
			primitive: { topology: 'triangle-list', cullMode: 'none' },
		});
		pipeline.initSync();
		return { pipeline, drawIndexImmediate: null };
	}

	const drawIndexImmediate = config.variant === 'push' ? tgpu['~unstable'].immediateVar(d.u32, 0) : null;
	const vsPush = drawIndexImmediate
		? tgpu.vertexFn({
				in: { corner: d.vec2f },
				out: { pos: d.builtin.position, color: d.interpolate('flat', d.u32) },
			})((inp) => {
				'use gpu';
				const obj = ObjectStorageLayout.$.objects[drawIndexImmediate.$];
				return {
					pos: d.vec4f(obj.rect.xy + inp.corner * obj.rect.zw, d.f32(0), d.f32(1)),
					color: obj.color.x,
				};
			})
		: null;

	const pipeline = root.createRenderPipeline({
		attribs: { corner: QuadCornerLayout.attrib },
		vertex: vsPush || vsObjectStorage,
		fragment: fsDrawcalls,
		targets: { format: 'rgba8unorm' },
		primitive: { topology: 'triangle-list', cullMode: 'none' },
	});
	pipeline.initSync();
	return { pipeline, drawIndexImmediate };
}

function createDrawcallsResources(root: TgpuRoot, config: DrawcallsConfig) {
	const vertexData = makeDrawcallsVertices(config);
	const indexData = makeDrawcallsIndices();
	const objectData = makeDrawcallsObjects(config);

	const vertexBuffer = root.createBuffer(d.arrayOf(d.vec2f, config.draws * VERTICES_PER_DRAW)).$usage('vertex');
	vertexBuffer.write(vertexData.buffer as ArrayBuffer);

	const indexBuffer = root.createBuffer(d.arrayOf(d.u32, INDICES_PER_DRAW)).$usage('index');
	indexBuffer.write(indexData.buffer as ArrayBuffer);

	const target = root
		.createTexture({ size: [config.width, config.height], format: 'rgba8unorm' })
		.$usage('render');
	const rawTarget = root.unwrap(target);

	const isNative = config.variant === 'native';
	const isIndirect = config.variant === 'indirect';
	const objectInstanceBuffer = isNative ? createObjectInstanceBuffer(root, config.draws, objectData) : null;
	const objectStorageBuffer = !isNative ? createObjectStorageBuffer(root, config.draws, objectData) : null;
	const storageGroup = objectStorageBuffer
		? root.createBindGroup(ObjectStorageLayout, { objects: objectStorageBuffer })
		: null;
	const indirectBuffer = isIndirect ? createIndirectBuffer(root, config) : null;
	const { pipeline, drawIndexImmediate } = buildDrawcallsPipeline(root, config);

	return {
		vertexBuffer,
		indexBuffer,
		target,
		rawTarget,
		objectInstanceBuffer,
		objectStorageBuffer,
		storageGroup,
		indirectBuffer,
		drawIndexImmediate,
		pipeline,
	};
}

type DrawcallsResources = ReturnType<typeof createDrawcallsResources>;

function recordDrawcallsPass(
	pass: TgpuRenderPass,
	config: DrawcallsConfig,
	resources: DrawcallsResources,
	pushWord: Uint32Array,
): void {
	pass.setPipeline(resources.pipeline);
	pass.setVertexBuffer(QuadCornerLayout, resources.vertexBuffer);
	pass.setIndexBuffer(resources.indexBuffer, 'uint32');

	const drawCount = config.draws;
	if (config.variant === 'native' && resources.objectInstanceBuffer) {
		for (let i = 0; i < drawCount; i++) {
			pass.setVertexBuffer(ObjectInstanceLayout, resources.objectInstanceBuffer, i * OBJECT_BYTES, OBJECT_BYTES);
			pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, 0);
		}
	} else if (config.variant === 'push' && resources.drawIndexImmediate && resources.storageGroup) {
		pass.setBindGroup(resources.storageGroup);
		for (let i = 0; i < drawCount; i++) {
			pushWord[0] = i;
			pass.setImmediates(resources.drawIndexImmediate, pushWord);
			pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, 0);
		}
	} else if (config.variant === 'indirect' && resources.indirectBuffer && resources.storageGroup) {
		pass.setBindGroup(resources.storageGroup);
		for (let i = 0; i < drawCount; i++) {
			pass.drawIndexedIndirect(resources.indirectBuffer, i * INDIRECT_CMD_BYTES);
		}
	} else if (resources.storageGroup) {
		pass.setBindGroup(resources.storageGroup);
		for (let i = 0; i < drawCount; i++) {
			pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, i);
		}
	}
}

export function createTypeGpuDrawcalls(root: TgpuRoot, context: WebGPUContext, params: Params): Test {
	const config = parseDrawcalls(params);

	const hasImmediates = root.enabledWgslLanguageFeatures.has('immediate_address_space');
	if (config.variant === 'push' && !hasImmediates) {
		throw new Unsupported('core WebGPU / TypeGPU lacks immediate_address_space on this browser/adapter');
	}
	if (config.variant === 'indirect' && !context.device.features.has('indirect-first-instance')) {
		throw new Unsupported('device lacks indirect-first-instance');
	}

	const resources = createDrawcallsResources(root, config);
	const frames = new Frames(context);
	const pushWord = new Uint32Array(1);
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			await frames.acquire(index, gpu);

			const startMs = performance.now();
			const rawEncoder = frames.begin();
			const encoder = root.createCommandEncoder(rawEncoder);
			const pass = encoder.beginRenderPass({
				colorAttachments: {
					view: resources.target,
					loadOp: 'clear',
					storeOp: 'store',
					clearValue: [0, 0, 0, 0],
				},
				timestampWrites: frames.passTimestamps(),
			});
			recordDrawcallsPass(pass, config, resources, pushWord);
			pass.end();
			frames.submit();
			const cpu_ns = (performance.now() - startMs) * 1e6;
			frames.submitted();
			return { cpu_ns, gpu };
		},
		drain: () => frames.drain(),
		readback: () => readTextureRgba8(context, resources.rawTarget, config.width, config.height),
		destroy() {
			frames.destroy();
			resources.target.destroy();
			resources.vertexBuffer.destroy();
			resources.indexBuffer.destroy();
			resources.objectInstanceBuffer?.destroy();
			resources.objectStorageBuffer?.destroy();
			resources.indirectBuffer?.destroy();
		},
	};
}

// --- Binding changes ---

const BindingTexLayout = tgpu.bindGroupLayout({
	tex: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	samp: { sampler: 'filtering', visibility: ['fragment'] },
});

const pipelineIndexSlot = tgpu.slot<number>(0);

const fsBindingChanges = tgpu.fragmentFn({
	in: {
		color: d.interpolate('flat', d.u32),
	},
	out: d.vec4f,
})((inp) => {
	'use gpu';
	const texel =
		nabPackColorGpu(std.textureSample(BindingTexLayout.$.tex, BindingTexLayout.$.samp, d.vec2f(0.5, 0.5))) &
		d.u32(0x00ffffff);
	const pipe = nabHashGpu(d.u32(0x91000000) + d.u32(pipelineIndexSlot.$)) & d.u32(0x00ffffff);
	return nabUnpackColorGpu(inp.color ^ texel ^ pipe);
});

function createBindingResources(root: TgpuRoot, config: BindingChangesConfig) {
	const grid = config.grid;
	const vertexBuffer = root.createBuffer(d.arrayOf(d.vec2f, grid.draws * VERTICES_PER_DRAW)).$usage('vertex');
	vertexBuffer.write(makeDrawcallsVertices(grid).buffer as ArrayBuffer);

	const indexBuffer = root.createBuffer(d.arrayOf(d.u32, INDICES_PER_DRAW)).$usage('index');
	indexBuffer.write(makeDrawcallsIndices().buffer as ArrayBuffer);

	const objectBuffer = root.createBuffer(d.arrayOf(DrawcallsObject, grid.draws)).$usage('storage');
	objectBuffer.write(makeDrawcallsObjects(grid).buffer as ArrayBuffer);
	const objectGroup = root.createBindGroup(ObjectStorageLayout, { objects: objectBuffer });

	const sampler = root.createSampler({
		magFilter: 'nearest',
		minFilter: 'nearest',
		mipmapFilter: 'nearest',
		addressModeU: 'clamp-to-edge',
		addressModeV: 'clamp-to-edge',
		addressModeW: 'clamp-to-edge',
	});

	const target = root.createTexture({ size: [grid.width, grid.height], format: 'rgba8unorm' }).$usage('render');
	const rawTarget = root.unwrap(target);

	const textures: TgpuTexture[] = [];
	const textureGroups: TgpuBindGroup[] = [];
	for (let i = 0; i < config.distinct; i++) {
		const bindingTexture = root
			.createTexture({ size: [BINDING_TEXTURE_SIZE, BINDING_TEXTURE_SIZE], format: 'rgba8unorm' })
			.$usage('sampled');
		bindingTexture.write(makeBindingTexture(i));
		textures.push(bindingTexture);
		textureGroups.push(root.createBindGroup(BindingTexLayout, { tex: bindingTexture, samp: sampler }));
	}

	const pipelines: TgpuRenderPipeline[] = [];
	for (let i = 0; i < config.distinct; i++) {
		const pipeline = root.with(pipelineIndexSlot, i).createRenderPipeline({
			attribs: { corner: QuadCornerLayout.attrib },
			vertex: vsObjectStorage,
			fragment: fsBindingChanges,
			targets: { format: 'rgba8unorm' },
			primitive: { topology: 'triangle-list', cullMode: 'none' },
		});
		pipeline.initSync();
		pipelines.push(pipeline);
	}

	return { vertexBuffer, indexBuffer, objectBuffer, objectGroup, target, rawTarget, textures, textureGroups, pipelines };
}

type BindingResources = ReturnType<typeof createBindingResources>;

function recordBindingDraws(
	pass: TgpuRenderPass,
	config: BindingChangesConfig,
	resources: BindingResources,
): void {
	pass.setBindGroup(resources.objectGroup);
	pass.setVertexBuffer(QuadCornerLayout, resources.vertexBuffer);
	pass.setIndexBuffer(resources.indexBuffer, 'uint32');

	let boundPipeline = -1;
	let boundTexture = -1;
	const drawCount = config.grid.draws;
	for (let i = 0; i < drawCount; i++) {
		const pipelineIndex = bindingPipelineOf(config, i);
		const textureIndex = bindingTextureOf(config, i);
		if (pipelineIndex !== boundPipeline) {
			pass.setPipeline(resources.pipelines[pipelineIndex]);
			boundPipeline = pipelineIndex;
		}
		if (textureIndex !== boundTexture) {
			pass.setBindGroup(resources.textureGroups[textureIndex]);
			boundTexture = textureIndex;
		}
		pass.drawIndexed(INDICES_PER_DRAW, 1, 0, i * VERTICES_PER_DRAW, i);
	}
}

export function createTypeGpuBindingChanges(root: TgpuRoot, context: WebGPUContext, params: Params): Test {
	const config = parseBindingChanges(params);
	const grid = config.grid;
	const resources = createBindingResources(root, config);
	const frames = new Frames(context);
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			await frames.acquire(index, gpu);

			const startMs = performance.now();
			const rawEncoder = frames.begin();
			const encoder = root.createCommandEncoder(rawEncoder);
			const pass = encoder.beginRenderPass({
				colorAttachments: { view: resources.target, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] },
				timestampWrites: frames.passTimestamps(),
			});
			recordBindingDraws(pass, config, resources);
			pass.end();
			frames.submit();
			const cpu_ns = (performance.now() - startMs) * 1e6;
			frames.submitted();
			return { cpu_ns, gpu };
		},
		drain: () => frames.drain(),
		readback: () => readTextureRgba8(context, resources.rawTarget, grid.width, grid.height),
		destroy() {
			frames.destroy();
			for (const bindingTexture of resources.textures) {
				bindingTexture.destroy();
			}
			resources.target.destroy();
			resources.vertexBuffer.destroy();
			resources.indexBuffer.destroy();
			resources.objectBuffer.destroy();
		},
	};
}

// --- Postprocess ---

const PostSourceLayout = tgpu.bindGroupLayout({
	source: { texture: d.texture2d(d.f32), visibility: ['fragment'] },
	samp: { sampler: 'filtering', visibility: ['fragment'] },
});

const vsPostFullscreen = tgpu.vertexFn({
	in: { vid: d.builtin.vertexIndex },
	out: { pos: d.builtin.position },
})((inp) => {
	'use gpu';
	const uv = d.vec2f(d.f32((inp.vid << d.u32(1)) & d.u32(2)), d.f32(inp.vid & d.u32(2)));
	return { pos: d.vec4f(uv * d.f32(2) - d.f32(1), d.f32(0), d.f32(1)) };
});

const fsPostPattern = tgpu.fragmentFn({
	in: { pos: d.builtin.position },
	out: d.vec4f,
})((inp) => {
	'use gpu';
	const x = d.u32(inp.pos.x);
	const y = d.u32(inp.pos.y);
	const r = (x * d.u32(7) + y * d.u32(13)) & d.u32(0xff);
	const g = (x ^ y) & d.u32(0xff);
	const b = (x + y * d.u32(3)) & d.u32(0xff);
	return nabUnpackColorGpu(r | (g << d.u32(8)) | (b << d.u32(16)) | d.u32(0xff000000));
});

const fsPostStep = tgpu.fragmentFn({
	in: { pos: d.builtin.position },
	out: d.vec4f,
})((inp) => {
	'use gpu';
	const dims = d.vec2f(std.textureDimensions(PostSourceLayout.$.source));
	const uv = inp.pos.xy / dims;
	const prev = std.textureSample(PostSourceLayout.$.source, PostSourceLayout.$.samp, uv);
	const c = nabPackColorGpu(prev);
	const r = ((c & d.u32(0xff)) + d.u32(1)) & d.u32(0xff);
	const g = (((c >>> d.u32(8)) & d.u32(0xff)) + d.u32(1)) & d.u32(0xff);
	const b = (((c >>> d.u32(16)) & d.u32(0xff)) + d.u32(1)) & d.u32(0xff);
	return nabUnpackColorGpu(r | (g << d.u32(8)) | (b << d.u32(16)) | (c & d.u32(0xff000000)));
});

function createPostprocessResources(root: TgpuRoot, config: PostprocessConfig) {
	const targets = [
		root.createTexture({ size: [config.width, config.height], format: 'rgba8unorm' }).$usage('render', 'sampled'),
		root.createTexture({ size: [config.width, config.height], format: 'rgba8unorm' }).$usage('render', 'sampled'),
	];
	const sampler = root.createSampler({
		magFilter: 'nearest',
		minFilter: 'nearest',
		mipmapFilter: 'nearest',
		addressModeU: 'clamp-to-edge',
		addressModeV: 'clamp-to-edge',
		addressModeW: 'clamp-to-edge',
	});
	const groups = [
		root.createBindGroup(PostSourceLayout, { source: targets[0], samp: sampler }),
		root.createBindGroup(PostSourceLayout, { source: targets[1], samp: sampler }),
	];

	const patternPipeline = root.createRenderPipeline({
		vertex: vsPostFullscreen,
		fragment: fsPostPattern,
		targets: { format: 'rgba8unorm' },
	});
	const stepPipeline = root.createRenderPipeline({
		vertex: vsPostFullscreen,
		fragment: fsPostStep,
		targets: { format: 'rgba8unorm' },
	});
	patternPipeline.initSync();
	stepPipeline.initSync();

	return { targets, groups, patternPipeline, stepPipeline };
}

export function createTypeGpuPostprocess(root: TgpuRoot, context: WebGPUContext, params: Params): Test {
	const config = parsePostprocess(params);
	const resources = createPostprocessResources(root, config);
	const frames = new Frames(context);
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			await frames.acquire(index, gpu);

			const startMs = performance.now();
			const rawEncoder = frames.begin();
			const encoder = root.createCommandEncoder(rawEncoder);
			for (let i = 0; i < config.passes; i++) {
				const destination = i % 2;
				const source = 1 - destination;
				const pass = encoder.beginRenderPass({
					colorAttachments: {
						view: resources.targets[destination],
						loadOp: 'clear',
						storeOp: 'store',
						clearValue: [0, 0, 0, 0],
					},
					timestampWrites: frames.passTimestamps(),
				});
				if (i === 0) {
					pass.setPipeline(resources.patternPipeline);
				} else {
					pass.setPipeline(resources.stepPipeline);
					pass.setBindGroup(resources.groups[source]);
				}
				pass.draw(3, 1, 0, 0);
				pass.end();
			}
			frames.submit();
			const cpu_ns = (performance.now() - startMs) * 1e6;
			frames.submitted();
			return { cpu_ns, gpu };
		},
		drain: () => frames.drain(),
		readback: () =>
			readTextureRgba8(context, root.unwrap(resources.targets[postprocessFinalTarget(config)]), config.width, config.height),
		destroy() {
			frames.destroy();
			resources.targets[0].destroy();
			resources.targets[1].destroy();
		},
	};
}

// --- Create and destroy ---

export function createTypeGpuCreateDestroy(root: TgpuRoot, context: WebGPUContext, params: Params): Test {
	const config = parseCreateDestroy(params);
	const words = Math.floor(config.bytes / 4);
	const bufferSchema = d.arrayOf(d.u32, Math.max(1, words));
	const buffers = new Array(config.count);
	const textures = new Array(config.count);

	return {
		frame(): FrameResult {
			const startMs = performance.now();
			if (config.texture) {
				for (let i = 0; i < config.count; i++) {
					const createdTexture = root
						.createTexture({ size: [config.edge, config.edge], format: 'rgba8unorm' })
						.$usage('sampled');
					root.unwrap(createdTexture);
					root.unwrap(createdTexture.createView());
					textures[i] = createdTexture;
				}
				for (let i = 0; i < config.count; i++) {
					textures[i].destroy();
					textures[i] = null;
				}
			} else {
				for (let i = 0; i < config.count; i++) {
					const createdBuffer = root.createBuffer(bufferSchema).$usage('storage');
					root.unwrap(createdBuffer);
					buffers[i] = createdBuffer;
				}
				for (let i = 0; i < config.count; i++) {
					buffers[i].destroy();
					buffers[i] = null;
				}
			}
			const cpu_ns = (performance.now() - startMs) * 1e6;
			return { cpu_ns, gpu: [] };
		},
		async drain() {
			return [];
		},
		async readback(): Promise<Image> {
			const pattern = makeCreateDestroyPattern(config);
			if (config.texture) {
				const createdTexture = root
					.createTexture({ size: [config.edge, config.edge], format: 'rgba8unorm' })
					.$usage('sampled');
				createdTexture.write(pattern);
				const image = await readTextureRgba8(context, root.unwrap(createdTexture), config.edge, config.edge);
				createdTexture.destroy();
				return wordsImage(image.rgba);
			}
			const createdBuffer = root.createBuffer(bufferSchema).$usage('storage');
			createdBuffer.write(pattern.buffer as ArrayBuffer);
			const outBytes = await readBufferBytes(context, root.unwrap(createdBuffer), config.bytes);
			createdBuffer.destroy();
			return wordsImage(outBytes);
		},
	};
}

// --- Transfer ---

export function createTypeGpuTransfer(root: TgpuRoot, context: WebGPUContext, params: Params): Test {
	const config = parseTransfer(params);
	const host = makeTransferPattern(config);
	const hostBuffer = host.buffer as ArrayBuffer;
	const schema = d.arrayOf(d.u32, Math.floor(config.bytes / 4));
	const deviceBuffer = root.createBuffer(schema).$usage('storage');
	const stagingBuffer = !config.upload ? root.createBuffer(schema).$addFlags(GPUBufferUsage.MAP_READ) : null;

	if (!config.upload) {
		deviceBuffer.write(hostBuffer);
		host.fill(0);
	}
	root.unwrap(deviceBuffer);
	if (stagingBuffer) {
		root.unwrap(stagingBuffer);
	}

	return {
		async frame(): Promise<FrameResult> {
			const startMs = performance.now();
			if (config.upload) {
				deviceBuffer.write(hostBuffer);
				await context.queue.onSubmittedWorkDone();
			} else if (stagingBuffer) {
				const encoder = root.createCommandEncoder();
				stagingBuffer.copyFrom(deviceBuffer, encoder);
				encoder.submit();
				const rawStaging = root.unwrap(stagingBuffer);
				await rawStaging.mapAsync(GPUMapMode.READ, 0, config.bytes);
				host.set(new Uint8Array(rawStaging.getMappedRange(0, config.bytes)));
				rawStaging.unmap();
			}
			const cpu_ns = (performance.now() - startMs) * 1e6;
			return { cpu_ns, gpu: [] };
		},
		async drain() {
			return [];
		},
		async readback(): Promise<Image> {
			context.checkErrors();
			if (!config.upload) {
				return wordsImage(host.slice());
			}
			const outBytes = await readBufferBytes(context, root.unwrap(deviceBuffer), config.bytes);
			return wordsImage(outBytes);
		},
		destroy() {
			deviceBuffer.destroy();
			stagingBuffer?.destroy();
		},
	};
}

// --- Pipeline create ---

const PipelineCreateLayout = tgpu.bindGroupLayout({
	output: { storage: d.arrayOf(d.u32), access: 'mutable', visibility: ['compute'] },
});

const saltSlot = tgpu.slot<number>(0);

const csSalted = tgpu.computeFn({
	workgroupSize: [64],
	in: { lid: d.builtin.localInvocationId },
})((inp) => {
	'use gpu';
	const t = inp.lid.x;
	const v = t * d.u32(2) + d.u32(1);
	if (v === d.u32(saltSlot.$)) {
		PipelineCreateLayout.$.output[t] = d.u32(0);
	} else {
		PipelineCreateLayout.$.output[t] = v;
	}
});

const fsSalted = tgpu.fragmentFn({
	in: { pos: d.builtin.position },
	out: d.vec4f,
})((inp) => {
	'use gpu';
	if (inp.pos.x === d.f32(saltSlot.$) + 100000.5) {
		return d.vec4f(d.f32(0));
	}
	return nabUnpackColorGpu(d.u32(0xff3366cc));
});

function buildSaltedComputePipeline(root: TgpuRoot, salt: number) {
	const magic = (Math.imul(salt, 0x9e3779b1) + 0x7fffffff) >>> 0;
	const pipeline = root.with(saltSlot, magic).createComputePipeline({ compute: csSalted });
	pipeline.initSync();
	return pipeline;
}

function buildSaltedGraphicsPipeline(root: TgpuRoot, salt: number) {
	const pipeline = root.with(saltSlot, salt).createRenderPipeline({
		vertex: vsPostFullscreen,
		fragment: fsSalted,
		targets: { format: 'rgba8unorm' },
	});
	pipeline.initSync();
	return pipeline;
}

export function createTypeGpuPipelineCreate(root: TgpuRoot, context: WebGPUContext, params: Params): Test {
	const config = parsePipelineCreate(params);

	return {
		frame(index: number): FrameResult {
			const salt = pipelineSalt(config, index);
			const startMs = performance.now();
			if (config.graphics) {
				buildSaltedGraphicsPipeline(root, salt);
			} else {
				buildSaltedComputePipeline(root, salt);
			}
			const cpu_ns = (performance.now() - startMs) * 1e6;
			return { cpu_ns, gpu: [] };
		},
		async drain() {
			return [];
		},
		async readback(): Promise<Image> {
			if (config.graphics) {
				const pipeline = buildSaltedGraphicsPipeline(root, 0);
				const target = root
					.createTexture({ size: [PIPELINE_GRAPHICS_EDGE, PIPELINE_GRAPHICS_EDGE], format: 'rgba8unorm' })
					.$usage('render');
				const encoder = root.createCommandEncoder();
				const pass = encoder.beginRenderPass({ colorAttachments: { view: target } });
				pass.setPipeline(pipeline);
				pass.draw(3, 1, 0, 0);
				pass.end();
				encoder.submit();
				const image = await readTextureRgba8(context, root.unwrap(target), PIPELINE_GRAPHICS_EDGE, PIPELINE_GRAPHICS_EDGE);
				target.destroy();
				return image;
			}
			const pipeline = buildSaltedComputePipeline(root, 0);
			const outputBuffer = root.createBuffer(d.arrayOf(d.u32, PIPELINE_COMPUTE_WORDS)).$usage('storage');
			const bindGroup = root.createBindGroup(PipelineCreateLayout, { output: outputBuffer });
			const encoder = root.createCommandEncoder();
			const pass = encoder.beginComputePass();
			pass.setPipeline(pipeline);
			pass.setBindGroup(bindGroup);
			pass.dispatchWorkgroups(1, 1, 1);
			pass.end();
			encoder.submit();
			const bytes = await readBufferBytes(context, root.unwrap(outputBuffer), PIPELINE_COMPUTE_WORDS * 4);
			outputBuffer.destroy();
			return wordsImage(bytes);
		},
	};
}
