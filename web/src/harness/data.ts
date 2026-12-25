// Test configuration parsers, procedural generators, and binary scene/plan loaders.
// Bit-for-bit identical to harness/tests/*.cpp.

import { Params, paramChoice, paramRange } from './types.ts';

export function hash32(x: number): number {
	let hash = (x + 0x9e3779b9) >>> 0;
	hash = Math.imul(hash ^ (hash >>> 16), 0x7feb352d) >>> 0;
	hash = Math.imul(hash ^ (hash >>> 15), 0x846ca68b) >>> 0;
	return (hash ^ (hash >>> 16)) >>> 0;
}

export function ceilDiv(a: number, b: number): number {
	return Math.floor((a + b - 1) / b);
}

// ---------------------------------------------------------------------------
// drawcalls
// ---------------------------------------------------------------------------

export const VERTICES_PER_DRAW = 4;
export const INDICES_PER_DRAW = 6;
export const OBJECT_BYTES = 32;
export const INDIRECT_CMD_BYTES = 20;

export interface DrawcallsConfig {
	draws: number;
	variant: 'push' | 'baseinstance' | 'indirect' | 'native';
	grid: number;
	cellPx: number;
	width: number;
	height: number;
}

export function parseDrawcalls(params: Params): DrawcallsConfig {
	const draws = paramRange(params, 'draws', 10000, 1, 1 << 24);
	const variant = paramChoice(params, 'variant', 'push', ['push', 'baseinstance', 'indirect', 'native'] as const);
	const target = paramRange(params, 'target', 1024, 1, 8192);
	let grid = Math.ceil(Math.sqrt(draws));
	while (grid * grid < draws) {
		grid++;
	}
	const cellPx = Math.max(1, Math.floor(target / grid));
	const width = grid * cellPx;
	return { draws, variant, grid, cellPx, width, height: width };
}

export function drawcallsColorOf(object: number): number {
	return ((hash32(object) & 0x00ffffff) | 0xff000000) >>> 0;
}

export function makeDrawcallsObjects(config: DrawcallsConfig): Uint8Array {
	const buffer = new ArrayBuffer(config.draws * OBJECT_BYTES);
	const floats = new Float32Array(buffer);
	const words = new Uint32Array(buffer);
	const scaleX = (2.0 * config.cellPx) / config.width;
	const scaleY = (2.0 * config.cellPx) / config.height;
	for (let i = 0; i < config.draws; i++) {
		const col = i % config.grid;
		const row = Math.floor(i / config.grid);
		const base = i * 8;
		floats[base + 0] = -1.0 + scaleX * col;
		floats[base + 1] = 1.0 - scaleY * (row + 1);
		floats[base + 2] = scaleX;
		floats[base + 3] = scaleY;
		words[base + 4] = drawcallsColorOf(i);
		words[base + 5] = 0;
		words[base + 6] = 0;
		words[base + 7] = 0;
	}
	return new Uint8Array(buffer);
}

export function makeDrawcallsSpacedObjects(config: DrawcallsConfig, stride: number): Uint8Array {
	const raw = makeDrawcallsObjects(config);
	const spaced = new Uint8Array(stride * config.draws);
	for (let i = 0; i < config.draws; i++) {
		spaced.set(raw.subarray(i * OBJECT_BYTES, (i + 1) * OBJECT_BYTES), i * stride);
	}
	return spaced;
}

export function makeDrawcallsVertices(config: DrawcallsConfig): Float32Array {
	const quad = [0, 0, 1, 0, 0, 1, 1, 1];
	const out = new Float32Array(config.draws * VERTICES_PER_DRAW * 2);
	for (let i = 0; i < config.draws; i++) {
		out.set(quad, i * 8);
	}
	return out;
}

export function makeDrawcallsIndices(): Uint32Array {
	return new Uint32Array([0, 1, 2, 2, 1, 3]);
}

export function makeDrawcallsIndirect(config: DrawcallsConfig): Uint8Array {
	const buffer = new ArrayBuffer(config.draws * INDIRECT_CMD_BYTES);
	const dataView = new DataView(buffer);
	for (let i = 0; i < config.draws; i++) {
		const offset = i * INDIRECT_CMD_BYTES;
		dataView.setUint32(offset + 0, INDICES_PER_DRAW, true);
		dataView.setUint32(offset + 4, 1, true);
		dataView.setUint32(offset + 8, 0, true);
		dataView.setInt32(offset + 12, i * VERTICES_PER_DRAW, true);
		dataView.setUint32(offset + 16, i, true);
	}
	return new Uint8Array(buffer);
}

// ---------------------------------------------------------------------------
// binding_changes
// ---------------------------------------------------------------------------

export const BINDING_TEXTURE_SIZE = 4;

export interface BindingChangesConfig {
	grid: DrawcallsConfig;
	variant: 'pipeline' | 'texture' | 'both';
	distinct: number;
	switchPipeline: boolean;
	switchTexture: boolean;
}

export function parseBindingChanges(params: Params): BindingChangesConfig {
	const gridParams = params.clone();
	gridParams.values['variant'] = 'native';
	const grid = parseDrawcalls(gridParams);
	params.get('draws', '');
	params.get('target', '');
	const variant = paramChoice(params, 'variant', 'both', ['pipeline', 'texture', 'both'] as const);
	const distinct = paramRange(params, 'distinct', 16, 1, 256);
	return {
		grid,
		variant,
		distinct,
		switchPipeline: variant !== 'texture',
		switchTexture: variant !== 'pipeline',
	};
}

export function bindingTextureColor(texture: number): number {
	return (hash32((0x7e000000 + texture) >>> 0) & 0x00ffffff) >>> 0;
}

export function bindingPipelineOf(config: BindingChangesConfig, draw: number): number {
	return config.switchPipeline ? draw % config.distinct : 0;
}

export function bindingTextureOf(config: BindingChangesConfig, draw: number): number {
	return config.switchTexture ? draw % config.distinct : 0;
}

export function makeBindingTexture(texture: number): Uint8Array {
	const words = new Uint32Array(BINDING_TEXTURE_SIZE * BINDING_TEXTURE_SIZE);
	words.fill((bindingTextureColor(texture) | 0xff000000) >>> 0);
	return new Uint8Array(words.buffer);
}

// ---------------------------------------------------------------------------
// create_destroy, transfer, postprocess, pipeline_create
// ---------------------------------------------------------------------------

export interface CreateDestroyConfig {
	texture: boolean;
	count: number;
	bytes: number;
	edge: number;
}

export function parseCreateDestroy(params: Params): CreateDestroyConfig {
	const texture = paramChoice(params, 'kind', 'buffer', ['buffer', 'texture'] as const) === 'texture';
	const count = paramRange(params, 'count', 100, 1, 100000);
	const bytes = paramRange(params, 'bytes', 65536, 256, 1024 * 1024 * 1024);
	if (bytes % 256 !== 0) {
		throw new Error('bytes must be a multiple of 256');
	}
	const edge = paramRange(params, 'edge', 256, 1, 8192);
	if (texture) {
		params.get('bytes', '');
	} else {
		params.get('edge', '');
	}
	return { texture, count, bytes, edge };
}

export function makeCreateDestroyPattern(config: CreateDestroyConfig): Uint8Array {
	const words = config.texture ? config.edge * config.edge : Math.floor(config.bytes / 4);
	const out = new Uint32Array(words);
	for (let i = 0; i < words; i++) {
		out[i] = hash32((i ^ 0x5a5a0000) >>> 0);
	}
	return new Uint8Array(out.buffer);
}

export interface TransferConfig {
	upload: boolean;
	bytes: number;
}

export function parseTransfer(params: Params): TransferConfig {
	const upload = paramChoice(params, 'direction', 'upload', ['upload', 'readback'] as const) === 'upload';
	const bytes = paramRange(params, 'bytes', 1 << 20, 256, 1024 * 1024 * 1024);
	if (bytes % 256 !== 0) {
		throw new Error('bytes must be a multiple of 256');
	}
	return { upload, bytes };
}

export function makeTransferPattern(config: TransferConfig): Uint8Array {
	const words = Math.floor(config.bytes / 4);
	const out = new Uint32Array(words);
	for (let i = 0; i < words; i++) {
		out[i] = hash32(i);
	}
	return new Uint8Array(out.buffer);
}

export interface PostprocessConfig {
	passes: number;
	width: number;
	height: number;
}

export function parsePostprocess(params: Params): PostprocessConfig {
	const passes = paramRange(params, 'passes', 8, 1, 4096);
	const target = paramRange(params, 'target', 1024, 1, 8192);
	return { passes, width: target, height: target };
}

export function postprocessFinalTarget(config: PostprocessConfig): number {
	return (config.passes - 1) % 2;
}

export const PIPELINE_COMPUTE_WORDS = 64;
export const PIPELINE_GRAPHICS_EDGE = 16;

export interface PipelineCreateConfig {
	graphics: boolean;
	cold: boolean;
}

export function parsePipelineCreate(params: Params): PipelineCreateConfig {
	const graphics = paramChoice(params, 'kind', 'compute', ['compute', 'graphics'] as const) === 'graphics';
	const cold = paramChoice(params, 'cache', 'cold', ['cold', 'warm'] as const) === 'cold';
	return { graphics, cold };
}

export function pipelineSalt(config: PipelineCreateConfig, index: number): number {
	return config.cold ? (index + 1) >>> 0 : 0;
}

// ---------------------------------------------------------------------------
// compute_plan (procedural kernels + server-prepared Cornell / GPT-2)
// ---------------------------------------------------------------------------

export const enum KernelId {
	ChainDependent = 0,
	ChainIndependent = 1,
	ReducePartial = 2,
	ReduceFinal = 3,
	ScanBlock = 4,
	ScanBlockInPlace = 5,
	ScanSums = 6,
	ScanAdd = 7,
	SortHistogram = 8,
	SortScatter = 9,
	Sgemm = 10,
	PathTrace = 11,
	GptEmbed = 12,
	GptLayerNorm = 13,
	GptMatmul = 14,
	GptMatvec = 15,
	GptAttention = 16,
	GptLogits = 17,
}

export const COMPUTE_SLOTS = 4;

export interface PlanBuffer {
	bytes: number;
	init: Uint8Array | null;
}

export interface PlanStep {
	kernel: KernelId;
	slots: [number, number, number, number];
	params: [number, number, number, number];
	groupsX: number;
	groupsY: number;
}

export interface ComputePlan {
	buffers: PlanBuffer[];
	steps: PlanStep[];
	kernels: KernelId[];
	result: number;
	resultBytes: number;
}

export function isComputeTest(test: string): boolean {
	return (
		test === 'dispatch_chain' ||
		test === 'reduce' ||
		test === 'scan' ||
		test === 'sort' ||
		test === 'sgemm' ||
		test === 'cornell' ||
		test === 'gpt2'
	);
}

const REDUCE_TILE = 4096;
const SCAN_BLOCK = 1024;
const SORT_TILE = 256;
const SORT_BITS = 4;
const SORT_PASSES = 8;
const SORT_DIGITS = 16;
const SGEMM_TILE = 16;

interface BinaryReader {
	readU32(): number;
	readI32(): number;
	readF32(): number;
	readSliceAligned(byteLength: number): Uint8Array;
	readBlob(): Uint8Array;
	offset(): number;
}

function createBinaryReader(buffer: ArrayBuffer): BinaryReader {
	const dataView = new DataView(buffer);
	let position = 0;
	const readU32 = () => {
		const value = dataView.getUint32(position, true);
		position += 4;
		return value;
	};
	const readI32 = () => {
		const value = dataView.getInt32(position, true);
		position += 4;
		return value;
	};
	const readF32 = () => {
		const value = dataView.getFloat32(position, true);
		position += 4;
		return value;
	};
	const readSliceAligned = (byteLength: number) => {
		const view = new Uint8Array(buffer, position, byteLength);
		position += byteLength + ((4 - (byteLength & 3)) & 3);
		return view;
	};
	const readBlob = () => readSliceAligned(readU32());
	return { readU32, readI32, readF32, readSliceAligned, readBlob, offset: () => position };
}

function makeKernelInput(count: number, mode: 'sort' | 'masked'): Uint8Array {
	const out = new Uint32Array(count);
	for (let i = 0; i < count; i++) {
		const hash = hash32((i ^ 0x13570000) >>> 0);
		out[i] = mode === 'sort' ? hash : hash & 0xff;
	}
	return new Uint8Array(out.buffer);
}

function makeSgemmMatrix(edge: number, which: number): Uint8Array {
	const count = edge * edge;
	const out = new Float32Array(count);
	for (let i = 0; i < count; i++) {
		const hash = hash32((i * 2 + which) >>> 0);
		out[i] = (hash % 5) - 2;
	}
	return new Uint8Array(out.buffer);
}

function parseBinaryPlan(buffer: ArrayBuffer): ComputePlan {
	const reader = createBinaryReader(buffer);
	const magic = reader.readU32();
	if (magic !== 0x5042414e) {
		throw new Error(`bad NABP magic: 0x${magic.toString(16)}`);
	}
	const result = reader.readI32();
	const resultBytes = reader.readU32();
	const kernelsCount = reader.readU32();
	const buffersCount = reader.readU32();
	const stepsCount = reader.readU32();

	const kernels: KernelId[] = [];
	for (let i = 0; i < kernelsCount; i++) {
		kernels.push(reader.readU32() as KernelId);
	}

	const buffers: PlanBuffer[] = [];
	for (let i = 0; i < buffersCount; i++) {
		const bytes = reader.readU32();
		const initWords = reader.readU32();
		const initBytes = initWords * 4;
		const init = initWords > 0 ? reader.readSliceAligned(initBytes) : null;
		buffers.push({ bytes, init });
	}

	const steps: PlanStep[] = [];
	for (let i = 0; i < stepsCount; i++) {
		const kernel = reader.readU32() as KernelId;
		const slots: [number, number, number, number] = [
			reader.readI32(),
			reader.readI32(),
			reader.readI32(),
			reader.readI32(),
		];
		const stepParams: [number, number, number, number] = [
			reader.readU32(),
			reader.readU32(),
			reader.readU32(),
			reader.readU32(),
		];
		const groupsX = reader.readU32();
		const groupsY = reader.readU32();
		reader.readU32(); // barrier_before: unused because WebGPU synchronizes dispatches itself
		steps.push({ kernel, slots, params: stepParams, groupsX, groupsY });
	}
	return { buffers, steps, kernels, result, resultBytes };
}

function finalizeComputePlan(
	buffers: PlanBuffer[],
	steps: PlanStep[],
	result: number,
	resultBytes: number,
): ComputePlan {
	const kernels: KernelId[] = [];
	for (const step of steps) {
		if (!kernels.includes(step.kernel)) {
			kernels.push(step.kernel);
		}
	}
	return { buffers, steps, kernels, result, resultBytes };
}

async function fetchPreparedPlan(query: Record<string, string>, label: string): Promise<ComputePlan> {
	const queryString = new URLSearchParams(query);
	const response = await fetch(`/prep/plan?${queryString.toString()}`);
	if (!response.ok) {
		throw new Error(`prep/plan ${label} failed: ${await response.text()}`);
	}
	return parseBinaryPlan(await response.arrayBuffer());
}

function buildDispatchChainPlan(params: Params): ComputePlan {
	const dispatches = paramRange(params, 'dispatches', 100, 1, 1 << 16);
	const dependent = paramChoice(params, 'variant', 'dependent', ['dependent', 'independent'] as const) === 'dependent';
	const words = dependent ? 256 : dispatches * 256;
	const buffers: PlanBuffer[] = [{ bytes: words * 4, init: null }];
	const steps: PlanStep[] = [];
	const kernel = dependent ? KernelId.ChainDependent : KernelId.ChainIndependent;
	for (let i = 0; i < dispatches; i++) {
		steps.push({
			kernel,
			slots: [0, -1, -1, -1],
			params: [i, 0, 0, 0],
			groupsX: 1,
			groupsY: 1,
		});
	}
	return finalizeComputePlan(buffers, steps, 0, words * 4);
}

function buildReducePlan(params: Params): ComputePlan {
	const count = paramRange(params, 'n', 1 << 20, 1, REDUCE_TILE * 65535);
	const partials = ceilDiv(count, REDUCE_TILE);
	if (partials > 256 * 64) {
		throw new Error('reduce: n / kReduceTile partials must fit the final pass');
	}
	const buffers: PlanBuffer[] = [
		{ bytes: count * 4, init: makeKernelInput(count, 'masked') },
		{ bytes: partials * 4, init: null },
		{ bytes: 256, init: null },
	];
	const steps: PlanStep[] = [
		{ kernel: KernelId.ReducePartial, slots: [0, 1, -1, -1], params: [count, 0, 0, 0], groupsX: partials, groupsY: 1 },
		{ kernel: KernelId.ReduceFinal, slots: [-1, 1, 2, -1], params: [partials, 0, 0, 0], groupsX: 1, groupsY: 1 },
	];
	return finalizeComputePlan(buffers, steps, 2, 4);
}

function buildScanPlan(params: Params): ComputePlan {
	const count = paramRange(params, 'n', 1 << 20, 1, SCAN_BLOCK * SCAN_BLOCK);
	const blocks = ceilDiv(count, SCAN_BLOCK);
	const buffers: PlanBuffer[] = [
		{ bytes: count * 4, init: makeKernelInput(count, 'masked') },
		{ bytes: count * 4, init: null },
		{ bytes: Math.max(blocks, 64) * 4, init: null },
	];
	const steps: PlanStep[] = [
		{ kernel: KernelId.ScanBlock, slots: [0, 1, 2, -1], params: [count, 0, 0, 0], groupsX: blocks, groupsY: 1 },
		{ kernel: KernelId.ScanSums, slots: [-1, -1, 2, -1], params: [blocks, 0, 0, 0], groupsX: 1, groupsY: 1 },
		{ kernel: KernelId.ScanAdd, slots: [-1, 1, 2, -1], params: [count, 0, 0, 0], groupsX: blocks, groupsY: 1 },
	];
	return finalizeComputePlan(buffers, steps, 1, count * 4);
}

function buildSortPlan(params: Params): ComputePlan {
	const count = paramRange(params, 'n', 1 << 18, SORT_TILE, 1 << 24);
	if (count % SORT_TILE !== 0) {
		throw new Error('sort: n must be a multiple of 256');
	}
	const tiles = Math.floor(count / SORT_TILE);
	const histogram = tiles * SORT_DIGITS;
	const blocks = ceilDiv(histogram, SCAN_BLOCK);
	if (blocks > SCAN_BLOCK) {
		throw new Error('sort: too many keys for a two-level histogram scan');
	}
	const buffers: PlanBuffer[] = [
		{ bytes: count * 4, init: makeKernelInput(count, 'sort') },
		{ bytes: count * 4, init: null },
		{ bytes: count * 4, init: null },
		{ bytes: histogram * 4, init: null },
		{ bytes: Math.max(blocks, 64) * 4, init: null },
	];
	const steps: PlanStep[] = [];
	for (let pass = 0; pass < SORT_PASSES; pass++) {
		const inputSlot = pass === 0 ? 0 : 1 + ((pass - 1) % 2);
		const outputSlot = 1 + (pass % 2);
		const shift = pass * SORT_BITS;
		steps.push({ kernel: KernelId.SortHistogram, slots: [inputSlot, 3, -1, -1], params: [count, shift, tiles, 0], groupsX: tiles, groupsY: 1 });
		steps.push({ kernel: KernelId.ScanBlockInPlace, slots: [-1, 3, 4, -1], params: [histogram, 0, 0, 0], groupsX: blocks, groupsY: 1 });
		steps.push({ kernel: KernelId.ScanSums, slots: [-1, -1, 4, -1], params: [blocks, 0, 0, 0], groupsX: 1, groupsY: 1 });
		steps.push({ kernel: KernelId.ScanAdd, slots: [-1, 3, 4, -1], params: [histogram, 0, 0, 0], groupsX: blocks, groupsY: 1 });
		steps.push({ kernel: KernelId.SortScatter, slots: [inputSlot, 3, -1, outputSlot], params: [count, shift, tiles, 0], groupsX: tiles, groupsY: 1 });
	}
	return finalizeComputePlan(buffers, steps, 1 + ((SORT_PASSES - 1) % 2), count * 4);
}

function buildSgemmPlan(params: Params): ComputePlan {
	const edge = paramRange(params, 'n', 512, SGEMM_TILE, 4096);
	if (edge % SGEMM_TILE !== 0) {
		throw new Error('sgemm: n must be a multiple of 16');
	}
	const tiles = Math.floor(edge / SGEMM_TILE);
	const matrixBytes = edge * edge * 4;
	const buffers: PlanBuffer[] = [
		{ bytes: matrixBytes, init: makeSgemmMatrix(edge, 0) },
		{ bytes: matrixBytes, init: makeSgemmMatrix(edge, 1) },
		{ bytes: matrixBytes, init: null },
	];
	const steps: PlanStep[] = [
		{ kernel: KernelId.Sgemm, slots: [0, 1, 2, -1], params: [edge, 0, 0, 0], groupsX: tiles, groupsY: tiles },
	];
	return finalizeComputePlan(buffers, steps, 2, matrixBytes);
}

export async function buildComputePlan(test: string, params: Params): Promise<ComputePlan> {
	if (test === 'cornell') {
		const detail = paramRange(params, 'detail', 4, 0, 7);
		const size = paramRange(params, 'size', 512, 16, 4096);
		if (size % 16 !== 0) {
			throw new Error('cornell: size must be a multiple of 16');
		}
		const spp = paramRange(params, 'spp', 4, 1, 1024);
		const bounces = paramRange(params, 'bounces', 4, 1, 16);
		return fetchPreparedPlan(
			{ test: 'cornell', detail: String(detail), size: String(size), spp: String(spp), bounces: String(bounces) },
			'cornell',
		);
	}
	if (test === 'gpt2') {
		const tokens = paramRange(params, 'tokens', 64, 32, 224);
		if (tokens % 32 !== 0) {
			throw new Error('gpt2: tokens must be a multiple of 32');
		}
		return fetchPreparedPlan({ test: 'gpt2', tokens: String(tokens) }, 'gpt2');
	}
	if (test === 'dispatch_chain') {
		return buildDispatchChainPlan(params);
	}
	if (test === 'reduce') {
		return buildReducePlan(params);
	}
	if (test === 'scan') {
		return buildScanPlan(params);
	}
	if (test === 'sort') {
		return buildSortPlan(params);
	}
	if (test === 'sgemm') {
		return buildSgemmPlan(params);
	}
	throw new Error(`unknown compute test: ${test}`);
}

// ---------------------------------------------------------------------------
// Sponza / Bistro scene binary loader & CPU frustum culler
// ---------------------------------------------------------------------------

export interface SceneDraw {
	firstIndex: number;
	indexCount: number;
	vertexOffset: number;
	material: number;
	bmin: [number, number, number];
	bmax: [number, number, number];
}

export interface SceneTexture {
	width: number;
	height: number;
	vkFormat: number;
	blockWidth: number;
	blockHeight: number;
	blockBytes: number;
	levels: Uint8Array[];
}

export interface LoadedRasterScene {
	width: number;
	height: number;
	shadowSize: number;
	samples: number;
	opaqueDraws: number;
	constantsBytes: Uint8Array;
	constantsF32: Float32Array;
	verticesBytes: Uint8Array;
	indicesBytes: Uint8Array;
	materialsBytes: Uint8Array;
	materialsCount: number;
	draws: SceneDraw[];
	cullDrawsBytes: Uint8Array;
	textures: SceneTexture[];
	skyWidth: number;
	skyHeight: number;
	skyVkFormat: number;
	skyLevels: Uint8Array[];
}

/// The part of a loaded scene that frames read.
/// Tests keep only this, because the other fields are views that pin the whole downloaded scene file.
export type SceneFrameData = Pick<LoadedRasterScene, 'draws' | 'opaqueDraws' | 'samples' | 'width' | 'height' | 'constantsF32'>;

export function sceneFrameData(scene: LoadedRasterScene): SceneFrameData {
	const { draws, opaqueDraws, samples, width, height, constantsF32 } = scene;
	return { draws, opaqueDraws, samples, width, height, constantsF32: constantsF32.slice() };
}

function readSceneDraws(reader: BinaryReader, drawsCount: number): SceneDraw[] {
	const draws: SceneDraw[] = new Array(drawsCount);
	for (let i = 0; i < drawsCount; i++) {
		const firstIndex = reader.readU32();
		const indexCount = reader.readU32();
		const vertexOffset = reader.readI32();
		const material = reader.readU32();
		const bmin: [number, number, number] = [reader.readF32(), reader.readF32(), reader.readF32()];
		const bmax: [number, number, number] = [reader.readF32(), reader.readF32(), reader.readF32()];
		draws[i] = { firstIndex, indexCount, vertexOffset, material, bmin, bmax };
	}
	return draws;
}

function readSceneTextures(reader: BinaryReader, texturesCount: number): SceneTexture[] {
	const textures: SceneTexture[] = new Array(texturesCount);
	for (let i = 0; i < texturesCount; i++) {
		const width = reader.readU32();
		const height = reader.readU32();
		reader.readU32(); // srgb: unused by the browser backends
		const vkFormat = reader.readU32();
		const blockWidth = reader.readU32();
		const blockHeight = reader.readU32();
		const blockBytes = reader.readU32();
		const levelsCount = reader.readU32();
		const levels: Uint8Array[] = new Array(levelsCount);
		for (let mip = 0; mip < levelsCount; mip++) {
			levels[mip] = reader.readBlob();
		}
		textures[i] = { width, height, vkFormat, blockWidth, blockHeight, blockBytes, levels };
	}
	return textures;
}

function parsePreparedScene(buffer: ArrayBuffer): LoadedRasterScene {
	const reader = createBinaryReader(buffer);
	const magic = reader.readU32();
	if (magic !== 0x5342414e) {
		throw new Error(`bad NABS magic: 0x${magic.toString(16)}`);
	}
	const width = reader.readU32();
	const height = reader.readU32();
	const shadowSize = reader.readU32();
	const samples = reader.readU32();
	const opaqueDraws = reader.readU32();
	const verticesCount = reader.readU32();
	const indicesCount = reader.readU32();
	const materialsCount = reader.readU32();
	const drawsCount = reader.readU32();
	const texturesCount = reader.readU32();
	const skyWidth = reader.readU32();
	const skyHeight = reader.readU32();
	const skyVkFormat = reader.readU32();
	const skyLevelsCount = reader.readU32();
	reader.readU32(); // reserved

	const constantsOffset = reader.offset();
	const constantsBytes = reader.readSliceAligned(512);
	const constantsF32 = new Float32Array(buffer, constantsOffset, 128);
	const verticesBytes = reader.readSliceAligned(verticesCount * 48);
	const indicesBytes = reader.readSliceAligned(indicesCount * 4);
	const materialsBytes = reader.readSliceAligned(materialsCount * 64);
	const draws = readSceneDraws(reader, drawsCount);
	const cullDrawsBytes = reader.readSliceAligned(drawsCount * 48);
	const textures = readSceneTextures(reader, texturesCount);
	const skyLevels: Uint8Array[] = new Array(skyLevelsCount);
	for (let mip = 0; mip < skyLevelsCount; mip++) {
		skyLevels[mip] = reader.readBlob();
	}

	return {
		width,
		height,
		shadowSize,
		samples,
		opaqueDraws,
		constantsBytes,
		constantsF32,
		verticesBytes,
		indicesBytes,
		materialsBytes,
		materialsCount,
		draws,
		cullDrawsBytes,
		textures,
		skyWidth,
		skyHeight,
		skyVkFormat,
		skyLevels,
	};
}

export async function loadPreparedScene(
	which: 'sponza' | 'bistro',
	params: Params,
): Promise<{ scene: LoadedRasterScene; bistroVariant: 'cpu' | 'gpu' }> {
	const height = paramRange(params, 'height', 1080, 64, 4320);
	const samples = Number(paramChoice(params, 'samples', '4', ['1', '4'] as const));
	let bistroVariant: 'cpu' | 'gpu' = 'cpu';
	if (which === 'bistro') {
		bistroVariant = paramChoice(params, 'variant', 'gpu', ['gpu', 'cpu'] as const);
	}
	const queryString = new URLSearchParams({
		which,
		height: String(height),
		samples: String(samples),
	});
	const response = await fetch(`/prep/scene?${queryString.toString()}`);
	if (!response.ok) {
		throw new Error(`prep/scene ${which} failed: ${await response.text()}`);
	}
	const scene = parsePreparedScene(await response.arrayBuffer());
	return { bistroVariant, scene };
}

function frustumInside(
	rowsF32: Float32Array,
	matrixOffset: number,
	bmin: [number, number, number],
	bmax: [number, number, number],
): boolean {
	// Rows match FrameConstants float[4][4] layout.
	const r0 = matrixOffset;
	const r1 = matrixOffset + 4;
	const r2 = matrixOffset + 8;
	const r3 = matrixOffset + 12;
	for (let plane = 0; plane < 6; plane++) {
		let p0 = 0;
		let p1 = 0;
		let p2 = 0;
		let p3 = 0;
		switch (plane) {
			case 0:
				p0 = rowsF32[r3] + rowsF32[r0];
				p1 = rowsF32[r3 + 1] + rowsF32[r0 + 1];
				p2 = rowsF32[r3 + 2] + rowsF32[r0 + 2];
				p3 = rowsF32[r3 + 3] + rowsF32[r0 + 3];
				break;
			case 1:
				p0 = rowsF32[r3] - rowsF32[r0];
				p1 = rowsF32[r3 + 1] - rowsF32[r0 + 1];
				p2 = rowsF32[r3 + 2] - rowsF32[r0 + 2];
				p3 = rowsF32[r3 + 3] - rowsF32[r0 + 3];
				break;
			case 2:
				p0 = rowsF32[r3] + rowsF32[r1];
				p1 = rowsF32[r3 + 1] + rowsF32[r1 + 1];
				p2 = rowsF32[r3 + 2] + rowsF32[r1 + 2];
				p3 = rowsF32[r3 + 3] + rowsF32[r1 + 3];
				break;
			case 3:
				p0 = rowsF32[r3] - rowsF32[r1];
				p1 = rowsF32[r3 + 1] - rowsF32[r1 + 1];
				p2 = rowsF32[r3 + 2] - rowsF32[r1 + 2];
				p3 = rowsF32[r3 + 3] - rowsF32[r1 + 3];
				break;
			case 4:
				p0 = rowsF32[r2];
				p1 = rowsF32[r2 + 1];
				p2 = rowsF32[r2 + 2];
				p3 = rowsF32[r2 + 3];
				break;
			default:
				p0 = rowsF32[r3] - rowsF32[r2];
				p1 = rowsF32[r3 + 1] - rowsF32[r2 + 1];
				p2 = rowsF32[r3 + 2] - rowsF32[r2 + 2];
				p3 = rowsF32[r3 + 3] - rowsF32[r2 + 3];
				break;
		}
		const distance =
			p3 +
			p0 * (p0 >= 0 ? bmax[0] : bmin[0]) +
			p1 * (p1 >= 0 ? bmax[1] : bmin[1]) +
			p2 * (p2 >= 0 ? bmax[2] : bmin[2]);
		if (distance < 0) {
			return false;
		}
	}
	return true;
}

export function bistroCullCpu(
	constantsF32: Float32Array,
	draws: SceneDraw[],
	shadowIndices: number[],
	mainIndices: number[],
): void {
	shadowIndices.length = 0;
	mainIndices.length = 0;
	// FrameConstants stores view_proj at float offset 0 and light_view_proj at float offset 16.
	for (let i = 0; i < draws.length; i++) {
		const draw = draws[i];
		if (frustumInside(constantsF32, 16, draw.bmin, draw.bmax)) {
			shadowIndices.push(i);
		}
		if (frustumInside(constantsF32, 0, draw.bmin, draw.bmax)) {
			mainIndices.push(i);
		}
	}
}

const BC_WEBGPU_FORMATS: readonly GPUTextureFormat[] = [
	'bc1-rgba-unorm', 'bc1-rgba-unorm-srgb',
	'bc2-rgba-unorm', 'bc2-rgba-unorm-srgb',
	'bc3-rgba-unorm', 'bc3-rgba-unorm-srgb',
	'bc4-r-unorm', 'bc4-r-snorm',
	'bc5-rg-unorm', 'bc5-rg-snorm',
	'bc6h-rgb-ufloat', 'bc6h-rgb-float',
	'bc7-rgba-unorm', 'bc7-rgba-unorm-srgb',
];

export function vkFormatToWebGPU(vkFormat: number): { format: GPUTextureFormat; feature?: GPUFeatureName } {
	if (vkFormat >= 133 && vkFormat <= 146) {
		return { format: BC_WEBGPU_FORMATS[vkFormat - 133], feature: 'texture-compression-bc' };
	}
	if (vkFormat === 97) {
		return { format: 'rgba16float' };
	}
	throw new Error(`no WebGPU format mapped for VkFormat ${vkFormat}`);
}

export function mipCount(width: number, height: number): number {
	let levels = 1;
	while ((Math.max(width, height) >>> levels) > 0) {
		levels++;
	}
	return levels;
}
