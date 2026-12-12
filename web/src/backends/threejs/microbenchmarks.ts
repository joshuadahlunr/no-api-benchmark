// Three.js WebGPURenderer and TSL microbenchmarks for graphics, resource, and pipeline workloads.

import * as THREE from 'three/webgpu';
import {
	attribute,
	compute,
	float,
	Fn,
	If,
	instanceIndex,
	localId,
	modelWorldMatrix,
	round,
	saturate,
	screenCoordinate,
	storage,
	texture,
	uint,
	uv,
	vec2,
	vec4,
} from 'three/tsl';
import {
	BINDING_TEXTURE_SIZE,
	type BindingChangesConfig,
	bindingPipelineOf,
	bindingTextureOf,
	type CreateDestroyConfig,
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
	parseBindingChanges,
	parseCreateDestroy,
	parseDrawcalls,
	parsePipelineCreate,
	parsePostprocess,
	parseTransfer,
	PIPELINE_COMPUTE_WORDS,
	PIPELINE_GRAPHICS_EDGE,
	pipelineSalt,
	postprocessFinalTarget,
	VERTICES_PER_DRAW,
} from '../../harness/data.ts';
import {
	type FrameResult,
	type GpuSample,
	type Image,
	type Params,
	type Test,
	Unsupported,
} from '../../harness/types.ts';
import { FrameSlot, readTextureRgba8, type WebGPUContext, wordsImage } from '../../harness/wgpu.ts';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type TslNode = any;

interface ThreeCreateDestroyBackend {
	createStorageAttribute(attributeBuffer: THREE.BufferAttribute): void;
	destroyAttribute(attributeBuffer: THREE.BufferAttribute): void;
	createTexture(targetTexture: THREE.Texture, options: Record<string, unknown>): void;
	destroyTexture(targetTexture: THREE.Texture): void;
	get(resource: unknown): { texture?: GPUTexture };
}

const nabHashTsl = Fn(([inputWord]: [TslNode]) => {
	const hash = uint(inputWord).add(uint(0x9e3779b9)).toVar();
	hash.assign(hash.bitXor(hash.shiftRight(uint(16))).mul(uint(0x7feb352d)));
	hash.assign(hash.bitXor(hash.shiftRight(uint(15))).mul(uint(0x846ca68b)));
	return hash.bitXor(hash.shiftRight(uint(16)));
});

const nabUnpackColorTsl = Fn(([packed]: [TslNode]) => {
	const r = float(packed.bitAnd(uint(0xff)));
	const g = float(packed.shiftRight(uint(8)).bitAnd(uint(0xff)));
	const b = float(packed.shiftRight(uint(16)).bitAnd(uint(0xff)));
	const a = float(packed.shiftRight(uint(24)));
	return vec4(r, g, b, a).div(255.0);
});

const nabPackColorTsl = Fn(([color]: [TslNode]) => {
	const quantized = round(saturate(color).mul(255.0));
	const r = uint(quantized.x);
	const g = uint(quantized.y);
	const b = uint(quantized.z);
	const a = uint(quantized.w);
	return r
		.bitOr(g.shiftLeft(uint(8)))
		.bitOr(b.shiftLeft(uint(16)))
		.bitOr(a.shiftLeft(uint(24)));
});

async function makeRenderer(context: WebGPUContext, width = 1, height = 1): Promise<THREE.WebGPURenderer> {
	const canvas = document.createElement('canvas');
	canvas.width = width;
	canvas.height = height;
	const renderer = new THREE.WebGPURenderer({
		canvas,
		device: context.device,
		antialias: false,
		samples: 0,
		alpha: true,
		depth: false,
		stencil: false,
	});
	renderer.setPixelRatio(1);
	renderer.setSize(width, height, false);
	renderer.toneMapping = THREE.NoToneMapping;
	renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
	renderer.sortObjects = false;
	await renderer.init();
	return renderer;
}

function makeRgba8Target(width: number, height: number): THREE.RenderTarget {
	return new THREE.RenderTarget(width, height, {
		format: THREE.RGBAFormat,
		type: THREE.UnsignedByteType,
		colorSpace: THREE.NoColorSpace,
		depthBuffer: false,
		stencilBuffer: false,
		minFilter: THREE.NearestFilter,
		magFilter: THREE.NearestFilter,
		generateMipmaps: false,
	});
}

function getGpuTexture(renderer: THREE.WebGPURenderer, targetTexture: THREE.Texture): GPUTexture {
	const backend = renderer.backend as unknown as { get(resource: THREE.Texture): { texture: GPUTexture } };
	return backend.get(targetTexture).texture;
}

function makeNodeFrameUpdater(renderer: THREE.WebGPURenderer): () => void {
	const nodeFrame = (renderer as unknown as { _nodes: { nodeFrame: { update(): void } } })._nodes.nodeFrame;
	return () => nodeFrame.update();
}

function makeUnitQuadGeometry(): THREE.BufferGeometry {
	const geometry = new THREE.BufferGeometry();
	geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), 2));
	geometry.setIndex(new THREE.BufferAttribute(new Uint32Array([0, 1, 2, 2, 1, 3]), 1));
	return geometry;
}

async function runTimedThreeFrame(
	context: WebGPUContext,
	slots: readonly [FrameSlot, FrameSlot],
	index: number,
	advanceFrame: () => void,
	renderWork: () => void,
): Promise<FrameResult> {
	const gpu: GpuSample[] = [];
	const slot = slots[index % 2];
	if (slot.pending) {
		const previousFrame = slot.frame;
		const ns = await slot.collect();
		gpu.push({ frame: previousFrame, ns });
	}
	slot.frame = index;

	const startMs = performance.now();
	advanceFrame();

	const beginEncoder = context.device.createCommandEncoder();
	slot.begin(beginEncoder);
	context.queue.submit([beginEncoder.finish()]);

	renderWork();

	const endEncoder = context.device.createCommandEncoder();
	slot.end(endEncoder);
	context.queue.submit([endEncoder.finish()]);

	const cpu_ns = (performance.now() - startMs) * 1e6;
	slot.submitted();
	return { cpu_ns, gpu };
}

async function drainFrameSlots(slots: readonly [FrameSlot, FrameSlot]): Promise<GpuSample[]> {
	const samples: GpuSample[] = [];
	const ordered = [...slots].sort((a, b) => a.frame - b.frame);
	for (const slot of ordered) {
		if (slot.pending) {
			samples.push({ frame: slot.frame, ns: await slot.collect() });
		}
	}
	return samples;
}

// --- Drawcalls ---

function makeInstanceObjectMaterial(objectsV4: TslNode, objectsU32: TslNode): THREE.NodeMaterial {
	const material = new THREE.NodeMaterial();
	material.side = THREE.DoubleSide;
	material.depthTest = false;
	material.depthWrite = false;
	const rect = objectsV4.element(instanceIndex.mul(uint(2)));
	const corner = attribute('position', 'vec2');
	material.vertexNode = vec4(rect.xy.add(corner.mul(rect.zw)), 0.0, 1.0);
	const colorWord = objectsU32.element(instanceIndex.mul(uint(8)).add(uint(4)));
	material.colorNode = nabUnpackColorTsl(colorWord).toVertexStage();
	return material;
}

function populateDrawcallsIndirect(
	scene: THREE.Scene,
	config: DrawcallsConfig,
	objectsV4: TslNode,
	objectsU32: TslNode,
	ownedGeometries: THREE.BufferGeometry[],
	ownedMaterials: THREE.Material[],
): void {
	const vertices = makeDrawcallsVertices(config);
	const indices = makeDrawcallsIndices();
	const indirectBytes = makeDrawcallsIndirect(config);
	const indirectWords = new Uint32Array(
		indirectBytes.buffer,
		indirectBytes.byteOffset,
		indirectBytes.byteLength >>> 2,
	);
	const indirectAttribute = new THREE.IndirectStorageBufferAttribute(indirectWords, 5);
	const offsets: number[] = new Array(config.draws);
	for (let i = 0; i < config.draws; i++) {
		offsets[i] = i * INDIRECT_CMD_BYTES;
	}

	const geometry = new THREE.BufferGeometry();
	geometry.setAttribute('position', new THREE.BufferAttribute(vertices, 2));
	geometry.setIndex(new THREE.BufferAttribute(indices, 1));
	geometry.setIndirect(indirectAttribute, offsets);
	ownedGeometries.push(geometry);

	const material = makeInstanceObjectMaterial(objectsV4, objectsU32);
	ownedMaterials.push(material);

	const mesh = new THREE.Mesh(geometry, material);
	mesh.frustumCulled = false;
	mesh.matrixAutoUpdate = false;
	scene.add(mesh);
}

function populateDrawcallsBatched(
	scene: THREE.Scene,
	config: DrawcallsConfig,
	objectsV4: TslNode,
	objectsU32: TslNode,
	ownedGeometries: THREE.BufferGeometry[],
	ownedMaterials: THREE.Material[],
): void {
	const material = makeInstanceObjectMaterial(objectsV4, objectsU32);
	ownedMaterials.push(material);

	const batched = new THREE.BatchedMesh(
		config.draws,
		config.draws * VERTICES_PER_DRAW,
		config.draws * INDICES_PER_DRAW,
		material,
	);
	batched.frustumCulled = false;
	batched.perObjectFrustumCulled = false;
	batched.sortObjects = false;
	batched.matrixAutoUpdate = false;

	const quadGeometry = makeUnitQuadGeometry();
	ownedGeometries.push(quadGeometry);

	const identity = new THREE.Matrix4();
	for (let i = 0; i < config.draws; i++) {
		const geometryId = batched.addGeometry(quadGeometry);
		const instanceId = batched.addInstance(geometryId);
		batched.setMatrixAt(instanceId, identity);
	}
	scene.add(batched);
}

function populateDrawcallsNative(
	scene: THREE.Scene,
	config: DrawcallsConfig,
	objectFloats: Float32Array,
	objectsU32: TslNode,
	ownedGeometries: THREE.BufferGeometry[],
	ownedMaterials: THREE.Material[],
): void {
	// Each mesh encodes its rect and object index in its Object3D modelWorldMatrix.
	const geometry = makeUnitQuadGeometry();
	ownedGeometries.push(geometry);

	const material = new THREE.NodeMaterial();
	material.side = THREE.DoubleSide;
	material.depthTest = false;
	material.depthWrite = false;
	const corner = attribute('position', 'vec2');
	const originX = modelWorldMatrix[3].x;
	const originY = modelWorldMatrix[3].y;
	const scaleX = modelWorldMatrix[0].x;
	const scaleY = modelWorldMatrix[1].y;
	const objectIndex = uint(modelWorldMatrix[3].z.add(0.5));
	material.vertexNode = vec4(originX.add(corner.x.mul(scaleX)), originY.add(corner.y.mul(scaleY)), 0.0, 1.0);
	const colorWord = objectsU32.element(objectIndex.mul(uint(8)).add(uint(4)));
	material.colorNode = nabUnpackColorTsl(colorWord).toVertexStage();
	ownedMaterials.push(material);

	for (let i = 0; i < config.draws; i++) {
		const mesh = new THREE.Mesh(geometry, material);
		const base = i * 8;
		mesh.position.set(objectFloats[base + 0], objectFloats[base + 1], i);
		mesh.scale.set(objectFloats[base + 2], objectFloats[base + 3], 1);
		mesh.matrixAutoUpdate = false;
		mesh.updateMatrix();
		mesh.matrixWorld.copy(mesh.matrix);
		mesh.frustumCulled = false;
		scene.add(mesh);
	}
}

export async function createThreeJsDrawcallsTest(context: WebGPUContext, params: Params): Promise<Test> {
	const config = parseDrawcalls(params);
	if (config.variant === 'push') {
		throw new Unsupported('Three.js WebGPURenderer has no push-constants / immediates API');
	}
	if (config.variant === 'indirect' && !context.device.features.has('indirect-first-instance')) {
		throw new Unsupported('device lacks indirect-first-instance');
	}

	const renderer = await makeRenderer(context, 1, 1);
	const advanceFrame = makeNodeFrameUpdater(renderer);
	const target = makeRgba8Target(config.width, config.height);
	const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -1, 1);
	const scene = new THREE.Scene();

	const objectBytes = makeDrawcallsObjects(config);
	const objectFloats = new Float32Array(objectBytes.buffer, objectBytes.byteOffset, objectBytes.byteLength >>> 2);
	const objectWords = new Uint32Array(objectBytes.buffer, objectBytes.byteOffset, objectBytes.byteLength >>> 2);
	const objectAttribute = new THREE.StorageBufferAttribute(objectWords, 1);
	const objectsV4 = storage(objectAttribute, 'vec4', config.draws * 2).toReadOnly();
	const objectsU32 = storage(objectAttribute, 'uint', config.draws * 8).toReadOnly();

	const ownedGeometries: THREE.BufferGeometry[] = [];
	const ownedMaterials: THREE.Material[] = [];
	if (config.variant === 'indirect') {
		populateDrawcallsIndirect(scene, config, objectsV4, objectsU32, ownedGeometries, ownedMaterials);
	} else if (config.variant === 'baseinstance') {
		populateDrawcallsBatched(scene, config, objectsV4, objectsU32, ownedGeometries, ownedMaterials);
	} else {
		populateDrawcallsNative(scene, config, objectFloats, objectsU32, ownedGeometries, ownedMaterials);
	}

	renderer.setRenderTarget(target);
	renderer.setClearColor(0x000000, 0);
	await renderer.compileAsync(scene, camera);
	advanceFrame();
	renderer.render(scene, camera);
	await context.queue.onSubmittedWorkDone();

	const slots: [FrameSlot, FrameSlot] = [new FrameSlot(context.device), new FrameSlot(context.device)];
	context.checkErrors();

	return {
		frame: (index: number) =>
			runTimedThreeFrame(context, slots, index, advanceFrame, () => {
				renderer.setRenderTarget(target);
				renderer.setClearColor(0x000000, 0);
				renderer.render(scene, camera);
			}),
		drain: () => drainFrameSlots(slots),
		readback: () => readTextureRgba8(context, getGpuTexture(renderer, target.texture), config.width, config.height),
		destroy() {
			for (const slot of slots) {
				slot.destroy();
			}
			for (const geometry of ownedGeometries) {
				geometry.dispose();
			}
			for (const material of ownedMaterials) {
				material.dispose();
			}
			target.dispose();
			renderer.dispose();
		},
	};
}

// --- Binding changes ---

function makeBindingTextures(distinct: number): THREE.DataTexture[] {
	const textures: THREE.DataTexture[] = [];
	for (let i = 0; i < distinct; i++) {
		const dataTexture = new THREE.DataTexture(
			makeBindingTexture(i),
			BINDING_TEXTURE_SIZE,
			BINDING_TEXTURE_SIZE,
			THREE.RGBAFormat,
			THREE.UnsignedByteType,
		);
		dataTexture.colorSpace = THREE.NoColorSpace;
		dataTexture.minFilter = THREE.NearestFilter;
		dataTexture.magFilter = THREE.NearestFilter;
		dataTexture.wrapS = THREE.ClampToEdgeWrapping;
		dataTexture.wrapT = THREE.ClampToEdgeWrapping;
		dataTexture.flipY = false;
		dataTexture.generateMipmaps = false;
		dataTexture.needsUpdate = true;
		textures.push(dataTexture);
	}
	return textures;
}

/// Builds one NodeMaterial per (pipelineIndex, textureIndex) pair so texture-only switches share one pipeline while pipeline switches bake distinct constants.
function makeBindingMaterial(
	objectsU32: TslNode,
	bindingTexture: THREE.DataTexture,
	pipelineIndex: number,
): THREE.NodeMaterial {
	const material = new THREE.NodeMaterial();
	material.side = THREE.DoubleSide;
	material.depthTest = false;
	material.depthWrite = false;
	const corner = attribute('position', 'vec2');
	const originX = modelWorldMatrix[3].x;
	const originY = modelWorldMatrix[3].y;
	const scaleX = modelWorldMatrix[0].x;
	const scaleY = modelWorldMatrix[1].y;
	const objectIndex = uint(modelWorldMatrix[3].z.add(0.5));
	material.vertexNode = vec4(originX.add(corner.x.mul(scaleX)), originY.add(corner.y.mul(scaleY)), 0.0, 1.0);
	const baseColor = nabUnpackColorTsl(objectsU32.element(objectIndex.mul(uint(8)).add(uint(4)))).toVertexStage();
	const sampled = texture(bindingTexture, vec2(0.5, 0.5));
	const basePacked = nabPackColorTsl(baseColor);
	const texturePacked = nabPackColorTsl(sampled).bitAnd(uint(0x00ffffff));
	const pipelineMask = nabHashTsl(uint((0x91000000 + pipelineIndex) >>> 0)).bitAnd(uint(0x00ffffff));
	material.colorNode = nabUnpackColorTsl(basePacked.bitXor(texturePacked).bitXor(pipelineMask));
	return material;
}

function populateBindingScene(
	scene: THREE.Scene,
	config: BindingChangesConfig,
	geometry: THREE.BufferGeometry,
	objectFloats: Float32Array,
	objectsU32: TslNode,
	textures: THREE.DataTexture[],
): Map<string, THREE.NodeMaterial> {
	const materials = new Map<string, THREE.NodeMaterial>();
	for (let i = 0; i < config.grid.draws; i++) {
		const pipelineIndex = bindingPipelineOf(config, i);
		const textureIndex = bindingTextureOf(config, i);
		const key = `${pipelineIndex}:${textureIndex}`;
		let material = materials.get(key);
		if (!material) {
			material = makeBindingMaterial(objectsU32, textures[textureIndex], pipelineIndex);
			materials.set(key, material);
		}
		const mesh = new THREE.Mesh(geometry, material);
		const base = i * 8;
		mesh.position.set(objectFloats[base + 0], objectFloats[base + 1], i);
		mesh.scale.set(objectFloats[base + 2], objectFloats[base + 3], 1);
		mesh.matrixAutoUpdate = false;
		mesh.updateMatrix();
		mesh.matrixWorld.copy(mesh.matrix);
		mesh.frustumCulled = false;
		scene.add(mesh);
	}
	return materials;
}

export async function createThreeJsBindingChangesTest(context: WebGPUContext, params: Params): Promise<Test> {
	const config = parseBindingChanges(params);
	const grid = config.grid;

	const renderer = await makeRenderer(context, 1, 1);
	const advanceFrame = makeNodeFrameUpdater(renderer);
	const target = makeRgba8Target(grid.width, grid.height);
	const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -1, 1);
	const scene = new THREE.Scene();

	const objectBytes = makeDrawcallsObjects(grid);
	const objectFloats = new Float32Array(objectBytes.buffer, objectBytes.byteOffset, objectBytes.byteLength >>> 2);
	const objectWords = new Uint32Array(objectBytes.buffer, objectBytes.byteOffset, objectBytes.byteLength >>> 2);
	const objectAttribute = new THREE.StorageBufferAttribute(objectWords, 1);
	const objectsU32 = storage(objectAttribute, 'uint', grid.draws * 8).toReadOnly();

	const textures = makeBindingTextures(config.distinct);
	const geometry = makeUnitQuadGeometry();
	const materials = populateBindingScene(scene, config, geometry, objectFloats, objectsU32, textures);

	renderer.setRenderTarget(target);
	renderer.setClearColor(0x000000, 0);
	await renderer.compileAsync(scene, camera);
	advanceFrame();
	renderer.render(scene, camera);
	await context.queue.onSubmittedWorkDone();

	const slots: [FrameSlot, FrameSlot] = [new FrameSlot(context.device), new FrameSlot(context.device)];
	context.checkErrors();

	return {
		frame: (index: number) =>
			runTimedThreeFrame(context, slots, index, advanceFrame, () => {
				renderer.setRenderTarget(target);
				renderer.setClearColor(0x000000, 0);
				renderer.render(scene, camera);
			}),
		drain: () => drainFrameSlots(slots),
		readback: () => readTextureRgba8(context, getGpuTexture(renderer, target.texture), grid.width, grid.height),
		destroy() {
			for (const slot of slots) {
				slot.destroy();
			}
			for (const material of materials.values()) {
				material.dispose();
			}
			for (const dataTexture of textures) {
				dataTexture.dispose();
			}
			geometry.dispose();
			target.dispose();
			renderer.dispose();
		},
	};
}

// --- Postprocess ---

function makePostprocessPatternMaterial(): THREE.NodeMaterial {
	const material = new THREE.NodeMaterial();
	material.depthTest = false;
	material.depthWrite = false;
	material.fragmentNode = Fn(() => {
		const x = uint(screenCoordinate.x);
		const y = uint(screenCoordinate.y);
		const r = x.mul(uint(7)).add(y.mul(uint(13))).bitAnd(uint(0xff));
		const g = x.bitXor(y).bitAnd(uint(0xff));
		const b = x.add(y.mul(uint(3))).bitAnd(uint(0xff));
		return nabUnpackColorTsl(
			r
				.bitOr(g.shiftLeft(uint(8)))
				.bitOr(b.shiftLeft(uint(16)))
				.bitOr(uint(0xff000000)),
		);
	})();
	return material;
}

function makePostprocessStepMaterial(sourceTexture: THREE.Texture): THREE.NodeMaterial {
	const material = new THREE.NodeMaterial();
	material.depthTest = false;
	material.depthWrite = false;
	material.fragmentNode = Fn(() => {
		const previous = texture(sourceTexture, uv());
		const packed = nabPackColorTsl(previous);
		const r = packed.bitAnd(uint(0xff)).add(uint(1)).bitAnd(uint(0xff));
		const g = packed.shiftRight(uint(8)).bitAnd(uint(0xff)).add(uint(1)).bitAnd(uint(0xff));
		const b = packed.shiftRight(uint(16)).bitAnd(uint(0xff)).add(uint(1)).bitAnd(uint(0xff));
		return nabUnpackColorTsl(
			r
				.bitOr(g.shiftLeft(uint(8)))
				.bitOr(b.shiftLeft(uint(16)))
				.bitOr(packed.bitAnd(uint(0xff000000))),
		);
	})();
	return material;
}

export async function createThreeJsPostprocessTest(context: WebGPUContext, params: Params): Promise<Test> {
	const config = parsePostprocess(params);
	const renderer = await makeRenderer(context, 1, 1);
	const advanceFrame = makeNodeFrameUpdater(renderer);
	const targets = [makeRgba8Target(config.width, config.height), makeRgba8Target(config.width, config.height)];

	const patternMaterial = makePostprocessPatternMaterial();
	const stepMaterials = [
		makePostprocessStepMaterial(targets[0].texture),
		makePostprocessStepMaterial(targets[1].texture),
	];
	const quad = new THREE.QuadMesh(patternMaterial);

	const runPasses = () => {
		for (let i = 0; i < config.passes; i++) {
			const destination = i % 2;
			const source = 1 - destination;
			renderer.setRenderTarget(targets[destination]);
			quad.material = i === 0 ? patternMaterial : stepMaterials[source];
			quad.render(renderer);
		}
	};

	advanceFrame();
	runPasses();
	await context.queue.onSubmittedWorkDone();

	const slots: [FrameSlot, FrameSlot] = [new FrameSlot(context.device), new FrameSlot(context.device)];
	context.checkErrors();

	return {
		frame: (index: number) => runTimedThreeFrame(context, slots, index, advanceFrame, runPasses),
		drain: () => drainFrameSlots(slots),
		readback() {
			const finalTarget = targets[postprocessFinalTarget(config)];
			return readTextureRgba8(context, getGpuTexture(renderer, finalTarget.texture), config.width, config.height);
		},
		destroy() {
			for (const slot of slots) {
				slot.destroy();
			}
			patternMaterial.dispose();
			stepMaterials[0].dispose();
			stepMaterials[1].dispose();
			targets[0].dispose();
			targets[1].dispose();
			renderer.dispose();
		},
	};
}

// --- Create and destroy ---

function cycleCreateDestroyTextures(backend: ThreeCreateDestroyBackend, config: CreateDestroyConfig): void {
	const textures: THREE.DataTexture[] = new Array(config.count);
	for (let i = 0; i < config.count; i++) {
		const dataTexture = new THREE.DataTexture(null, config.edge, config.edge, THREE.RGBAFormat, THREE.UnsignedByteType);
		dataTexture.generateMipmaps = false;
		backend.createTexture(dataTexture, {
			width: config.edge,
			height: config.edge,
			needsMipmaps: false,
			levels: 1,
			depth: 1,
		});
		textures[i] = dataTexture;
	}
	for (let i = 0; i < config.count; i++) {
		backend.destroyTexture(textures[i]);
		textures[i].dispose();
	}
}

function cycleCreateDestroyBuffers(backend: ThreeCreateDestroyBackend, config: CreateDestroyConfig, words: number): void {
	const buffers: THREE.StorageBufferAttribute[] = new Array(config.count);
	for (let i = 0; i < config.count; i++) {
		const attributeBuffer = new THREE.StorageBufferAttribute(words, 1, Uint32Array);
		backend.createStorageAttribute(attributeBuffer);
		buffers[i] = attributeBuffer;
	}
	for (let i = 0; i < config.count; i++) {
		backend.destroyAttribute(buffers[i]);
	}
}

async function readbackCreateDestroyTexture(
	context: WebGPUContext,
	renderer: THREE.WebGPURenderer,
	config: CreateDestroyConfig,
	data: Uint8Array,
): Promise<Image> {
	const dataTexture = new THREE.DataTexture(data, config.edge, config.edge, THREE.RGBAFormat, THREE.UnsignedByteType);
	dataTexture.colorSpace = THREE.NoColorSpace;
	dataTexture.flipY = false;
	dataTexture.generateMipmaps = false;
	dataTexture.needsUpdate = true;
	// Copy through a one-pass render target to materialize and upload via Three.js.
	const renderTarget = makeRgba8Target(config.edge, config.edge);
	const material = new THREE.NodeMaterial();
	material.fragmentNode = texture(dataTexture, uv());
	const quad = new THREE.QuadMesh(material);
	renderer.setRenderTarget(renderTarget);
	quad.render(renderer);
	await context.queue.onSubmittedWorkDone();
	const image = await readTextureRgba8(context, getGpuTexture(renderer, renderTarget.texture), config.edge, config.edge);
	material.dispose();
	renderTarget.dispose();
	dataTexture.dispose();
	return wordsImage(image.rgba);
}

export async function createThreeJsCreateDestroyTest(context: WebGPUContext, params: Params): Promise<Test> {
	const config = parseCreateDestroy(params);
	const renderer = await makeRenderer(context, 1, 1);
	const backend = renderer.backend as unknown as ThreeCreateDestroyBackend;
	const words = config.bytes >>> 2;
	const slots: (Promise<void> | null)[] = [null, null];

	return {
		async frame(index: number): Promise<FrameResult> {
			const slot = index % 2;
			if (slots[slot]) {
				await slots[slot];
				slots[slot] = null;
			}
			const startMs = performance.now();
			if (config.texture) {
				cycleCreateDestroyTextures(backend, config);
			} else {
				cycleCreateDestroyBuffers(backend, config, words);
			}
			context.queue.submit([]);
			const cpu_ns = (performance.now() - startMs) * 1e6;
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
		async readback(): Promise<Image> {
			const data = makeCreateDestroyPattern(config);
			if (config.texture) {
				return readbackCreateDestroyTexture(context, renderer, config, data);
			}
			const dataWords = new Uint32Array(data.buffer, data.byteOffset, data.byteLength >>> 2);
			const attributeBuffer = new THREE.StorageBufferAttribute(dataWords, 1);
			backend.createStorageAttribute(attributeBuffer);
			const arrayBuffer = await renderer.getArrayBufferAsync(attributeBuffer);
			backend.destroyAttribute(attributeBuffer);
			return wordsImage(new Uint8Array(arrayBuffer, 0, config.bytes));
		},
		destroy() {
			renderer.dispose();
		},
	};
}

// --- Transfer ---

export async function createThreeJsTransferTest(context: WebGPUContext, params: Params): Promise<Test> {
	const config = parseTransfer(params);
	const renderer = await makeRenderer(context, 1, 1);
	const backend = renderer.backend as unknown as {
		createStorageAttribute(attributeBuffer: THREE.BufferAttribute): void;
		updateAttribute(attributeBuffer: THREE.BufferAttribute): void;
		destroyAttribute(attributeBuffer: THREE.BufferAttribute): void;
	};

	const patternBytes = makeTransferPattern(config);
	const words = config.bytes >>> 2;
	const hostBytes = new Uint8Array(config.bytes);
	let storageAttribute: THREE.StorageBufferAttribute;

	if (config.upload) {
		hostBytes.set(patternBytes);
		storageAttribute = new THREE.StorageBufferAttribute(new Uint32Array(hostBytes.buffer), 1);
		backend.createStorageAttribute(storageAttribute);
	} else {
		const initialCopy = new Uint32Array(words);
		new Uint8Array(initialCopy.buffer).set(patternBytes);
		storageAttribute = new THREE.StorageBufferAttribute(initialCopy, 1);
		backend.createStorageAttribute(storageAttribute);
	}
	await context.queue.onSubmittedWorkDone();
	context.checkErrors();

	return {
		async frame(): Promise<FrameResult> {
			const startMs = performance.now();
			if (config.upload) {
				storageAttribute.needsUpdate = true;
				backend.updateAttribute(storageAttribute);
				await context.queue.onSubmittedWorkDone();
			} else {
				const arrayBuffer = await renderer.getArrayBufferAsync(storageAttribute);
				hostBytes.set(new Uint8Array(arrayBuffer, 0, config.bytes));
			}
			return { cpu_ns: (performance.now() - startMs) * 1e6, gpu: [] };
		},
		async drain(): Promise<GpuSample[]> {
			await context.queue.onSubmittedWorkDone();
			return [];
		},
		async readback(): Promise<Image> {
			context.checkErrors();
			if (!config.upload) {
				return wordsImage(hostBytes);
			}
			const arrayBuffer = await renderer.getArrayBufferAsync(storageAttribute);
			return wordsImage(new Uint8Array(arrayBuffer, 0, config.bytes));
		},
		destroy() {
			backend.destroyAttribute(storageAttribute);
			renderer.dispose();
		},
	};
}

// --- Pipeline create ---

function buildSaltedComputeNode(outStorage: TslNode, salt: number): TslNode {
	const magic = (Math.imul(salt, 0x9e3779b1) + 0x7fffffff) >>> 0;
	const kernel = Fn(() => {
		const threadIndex = localId.x;
		const value = threadIndex.mul(uint(2)).add(uint(1));
		outStorage.element(threadIndex).assign(value.equal(uint(magic)).select(uint(0), value));
	});
	return compute(kernel(), [1, 1, 1], [64, 1, 1]);
}

function buildSaltedGraphicsMaterial(salt: number): THREE.NodeMaterial {
	const material = new THREE.NodeMaterial();
	material.depthTest = false;
	material.depthWrite = false;
	material.fragmentNode = Fn(() => {
		const outColor = nabUnpackColorTsl(uint(0xff3366cc)).toVar();
		If(screenCoordinate.x.equal(float(salt + 100000.5)), () => {
			outColor.assign(vec4(0.0));
		});
		return outColor;
	})();
	return material;
}

export async function createThreeJsPipelineCreateTest(context: WebGPUContext, params: Params): Promise<Test> {
	const config = parsePipelineCreate(params);
	const renderer = await makeRenderer(context, 1, 1);
	const advanceFrame = makeNodeFrameUpdater(renderer);

	const outAttribute = new THREE.StorageBufferAttribute(new Uint32Array(PIPELINE_COMPUTE_WORDS), 1);
	const outStorage = storage(outAttribute, 'uint', PIPELINE_COMPUTE_WORDS);
	const graphicsTarget = config.graphics ? makeRgba8Target(PIPELINE_GRAPHICS_EDGE, PIPELINE_GRAPHICS_EDGE) : null;
	const quad = config.graphics ? new THREE.QuadMesh() : null;

	return {
		async frame(index: number): Promise<FrameResult> {
			const salt = pipelineSalt(config, index);
			const startMs = performance.now();
			if (config.graphics && graphicsTarget && quad) {
				advanceFrame();
				const material = buildSaltedGraphicsMaterial(salt);
				quad.material = material;
				renderer.setRenderTarget(graphicsTarget);
				quad.render(renderer);
				material.dispose();
			} else {
				const computeNode = buildSaltedComputeNode(outStorage, salt);
				renderer.compute(computeNode);
				computeNode.dispose();
			}
			return { cpu_ns: (performance.now() - startMs) * 1e6, gpu: [] };
		},
		async drain(): Promise<GpuSample[]> {
			await context.queue.onSubmittedWorkDone();
			return [];
		},
		async readback(): Promise<Image> {
			if (config.graphics && graphicsTarget && quad) {
				advanceFrame();
				const material = buildSaltedGraphicsMaterial(0);
				quad.material = material;
				renderer.setRenderTarget(graphicsTarget);
				quad.render(renderer);
				await context.queue.onSubmittedWorkDone();
				const image = await readTextureRgba8(
					context,
					getGpuTexture(renderer, graphicsTarget.texture),
					PIPELINE_GRAPHICS_EDGE,
					PIPELINE_GRAPHICS_EDGE,
				);
				material.dispose();
				return image;
			}
			const computeNode = buildSaltedComputeNode(outStorage, 0);
			renderer.compute(computeNode);
			await context.queue.onSubmittedWorkDone();
			const arrayBuffer = await renderer.getArrayBufferAsync(outAttribute);
			computeNode.dispose();
			return wordsImage(new Uint8Array(arrayBuffer, 0, PIPELINE_COMPUTE_WORDS * 4));
		},
		destroy() {
			graphicsTarget?.dispose();
			renderer.dispose();
		},
	};
}
