/// Three.js r187 WebGPURenderer and TSL RenderPipeline raster scenes for Sponza and Bistro.
/// Matches the native post-processing stack with PCF shadows, HDR PBR MSAA, full-resolution GTAO, bilateral AO denoise, 5-mip HDR bloom, and Neutral tone mapping.

import * as THREE from 'three/webgpu';
import { normalMap, pass, texture, vec2, vec4 } from 'three/tsl';
import { ao } from 'three/examples/jsm/tsl/display/GTAONode.js';
import { denoise } from 'three/examples/jsm/tsl/display/DenoiseNode.js';
import { bloom } from 'three/examples/jsm/tsl/display/BloomNode.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';
import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js';
import {
	type FrameResult,
	type GpuSample,
	type Image,
	type Params,
	paramChoice,
	paramRange,
	type Test,
	Unsupported,
} from '../../harness/types.ts';
import { FrameSlot, readTextureRgba8, type WebGPUContext } from '../../harness/wgpu.ts';

const MAX_ANISOTROPY = 4;
const MATERIAL_TEXTURE_PROPS = ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap'] as const;

type SceneKind = 'sponza' | 'bistro';

interface SceneSpec {
	gltfUrl: string;
	eye: [number, number, number];
	target: [number, number, number];
	fovY: number;
	near: number;
	far: number;
	sunTowards: [number, number, number];
	sunColor: [number, number, number];
	shadowSize: number;
	shadowDistance: number;
	fogDensity: number;
	aoRadius: number;
	aoStrength: number;
	bloomStrength: number;
	emissiveStrength: number;
	normalGreenDown: boolean;
}

interface SceneRenderStack {
	renderPipeline: THREE.RenderPipeline;
	scenePass: ReturnType<typeof pass>;
	aoPass: ReturnType<typeof ao>;
	bloomPass: ReturnType<typeof bloom>;
}

const SPONZA_SPEC: SceneSpec = {
	gltfUrl: '/assets/sponza/Sponza.gltf',
	eye: [-6.5, 1.7, -0.45],
	target: [6.0, 3.6, 0.35],
	fovY: 1.0,
	near: 0.1,
	far: 60.0,
	sunTowards: [0.12, 1.0, 0.22],
	sunColor: [9.0, 8.4, 7.4],
	shadowSize: 2048,
	shadowDistance: 0,
	fogDensity: 0.0,
	aoRadius: 0.5,
	aoStrength: 1.0,
	bloomStrength: 0.04,
	emissiveStrength: 1.0,
	normalGreenDown: false,
};

const BISTRO_SPEC: SceneSpec = {
	gltfUrl: '/assets/bistro/BistroExterior.gltf',
	eye: [-20.0, 3.0, -5.0],
	target: [10.0, 4.0, 0.0],
	fovY: 1.0,
	near: 0.1,
	far: 250.0,
	sunTowards: [-0.45, 0.75, -0.35],
	sunColor: [9.0, 8.4, 7.4],
	shadowSize: 4096,
	shadowDistance: 45.0,
	fogDensity: 0.004,
	aoRadius: 1.0,
	aoStrength: 1.0,
	bloomStrength: 0.04,
	emissiveStrength: 6.0,
	normalGreenDown: true,
};

async function makeSceneRenderer(
	context: WebGPUContext,
	width: number,
	height: number,
	samples: number,
): Promise<{ renderer: THREE.WebGPURenderer; canvas: HTMLCanvasElement }> {
	const canvas = document.createElement('canvas');
	canvas.width = width;
	canvas.height = height;

	const renderer = new THREE.WebGPURenderer({
		canvas,
		device: context.device,
		antialias: samples > 1,
		samples: samples > 1 ? samples : 0,
		alpha: false,
		depth: true,
		stencil: false,
	});
	renderer.setPixelRatio(1);
	renderer.setSize(width, height, false);
	renderer.shadowMap.enabled = true;
	renderer.shadowMap.type = THREE.PCFShadowMap;
	renderer.toneMapping = THREE.NeutralToneMapping;
	renderer.toneMappingExposure = 1.0;
	renderer.outputColorSpace = THREE.SRGBColorSpace;
	await renderer.init();
	return { renderer, canvas };
}

function makeSceneCamera(spec: SceneSpec, width: number, height: number): THREE.PerspectiveCamera {
	const fovDegrees = (spec.fovY * 180.0) / Math.PI;
	const camera = new THREE.PerspectiveCamera(fovDegrees, width / height, spec.near, spec.far);
	camera.position.set(spec.eye[0], spec.eye[1], spec.eye[2]);
	camera.up.set(0, 1, 0);
	camera.lookAt(spec.target[0], spec.target[1], spec.target[2]);
	camera.updateMatrixWorld(true);
	return camera;
}

function convertSceneMaterial(
	renderer: THREE.WebGPURenderer,
	rawMaterial: THREE.Material,
	spec: SceneSpec,
	which: SceneKind,
): THREE.Material {
	const physicalMaterial = rawMaterial as THREE.MeshPhysicalMaterial;
	if (which === 'bistro') {
		// Match scene.cpp by mapping Bistro specular maps to metallic-roughness and disabling transmission.
		if (!physicalMaterial.roughnessMap && !physicalMaterial.metalnessMap && physicalMaterial.specularIntensityMap) {
			const metalRoughTexture = physicalMaterial.specularIntensityMap;
			physicalMaterial.roughnessMap = metalRoughTexture;
			physicalMaterial.metalnessMap = metalRoughTexture;
			physicalMaterial.specularIntensityMap = null;
			physicalMaterial.metalness = 1.0;
			physicalMaterial.roughness = 1.0;
		}
		if (physicalMaterial.transmission) {
			physicalMaterial.transmission = 0;
		}
	}
	if (spec.emissiveStrength !== 1.0 && physicalMaterial.emissiveIntensity !== undefined) {
		physicalMaterial.emissiveIntensity *= spec.emissiveStrength;
	}
	const record = rawMaterial as unknown as Record<string, THREE.Texture | null | undefined>;
	for (const propertyName of MATERIAL_TEXTURE_PROPS) {
		const boundTexture = record[propertyName];
		if (boundTexture && boundTexture.isTexture) {
			boundTexture.anisotropy = MAX_ANISOTROPY;
		}
	}
	// Reconstruct Z for two-channel DirectX RG normal maps inside BC7.
	if (spec.normalGreenDown && physicalMaterial.normalMap) {
		const nodeMaterial = renderer.library.fromMaterial(physicalMaterial) as THREE.MeshPhysicalNodeMaterial;
		const normalNode = normalMap(texture(physicalMaterial.normalMap), vec2(1, -1));
		(normalNode as unknown as { unpackNormalMode: number }).unpackNormalMode = THREE.NormalRGPacking;
		nodeMaterial.normalNode = normalNode;
		return nodeMaterial;
	}
	physicalMaterial.needsUpdate = true;
	return rawMaterial;
}

function prepareSceneMaterials(
	renderer: THREE.WebGPURenderer,
	rootObject: THREE.Object3D,
	spec: SceneSpec,
	which: SceneKind,
): void {
	const convertedMaterials = new Map<THREE.Material, THREE.Material>();
	rootObject.traverse((object: THREE.Object3D) => {
		const mesh = object as THREE.Mesh;
		if (!mesh.isMesh) {
			return;
		}
		mesh.castShadow = true;
		mesh.receiveShadow = true;
		const isArray = Array.isArray(mesh.material);
		const sourceMaterials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
		const outputMaterials: THREE.Material[] = [];
		for (const rawMaterial of sourceMaterials) {
			if (!rawMaterial) {
				continue;
			}
			let converted = convertedMaterials.get(rawMaterial);
			if (!converted) {
				converted = convertSceneMaterial(renderer, rawMaterial, spec, which);
				convertedMaterials.set(rawMaterial, converted);
			}
			outputMaterials.push(converted);
		}
		mesh.material = isArray ? outputMaterials : outputMaterials[0];
	});
}

function addSunLight(
	scene: THREE.Scene,
	camera: THREE.PerspectiveCamera,
	rootObject: THREE.Object3D,
	spec: SceneSpec,
): void {
	const sunDirection = new THREE.Vector3(spec.sunTowards[0], spec.sunTowards[1], spec.sunTowards[2]).normalize();
	const maxSun = Math.max(spec.sunColor[0], spec.sunColor[1], spec.sunColor[2]);
	const sunColor = new THREE.Color().setRGB(
		spec.sunColor[0] / maxSun,
		spec.sunColor[1] / maxSun,
		spec.sunColor[2] / maxSun,
		THREE.LinearSRGBColorSpace,
	);
	const sun = new THREE.DirectionalLight(sunColor, maxSun);
	const bounds = new THREE.Box3().setFromObject(rootObject);
	const sceneCenter = bounds.getCenter(new THREE.Vector3());
	const sceneRadius = bounds.getBoundingSphere(new THREE.Sphere()).radius;

	let shadowCenter = sceneCenter;
	let shadowExtent = sceneRadius;
	if (spec.shadowDistance > 0) {
		const viewForward = new THREE.Vector3(
			spec.target[0] - spec.eye[0],
			spec.target[1] - spec.eye[1],
			spec.target[2] - spec.eye[2],
		).normalize();
		shadowCenter = camera.position.clone().addScaledVector(viewForward, spec.shadowDistance * 0.5);
		shadowExtent = spec.shadowDistance * 0.65;
	}

	sun.position.copy(shadowCenter).addScaledVector(sunDirection, sceneRadius * 1.5);
	sun.target.position.copy(shadowCenter);
	sun.castShadow = true;
	sun.shadow.mapSize.set(spec.shadowSize, spec.shadowSize);
	sun.shadow.camera.left = -shadowExtent;
	sun.shadow.camera.right = shadowExtent;
	sun.shadow.camera.top = shadowExtent;
	sun.shadow.camera.bottom = -shadowExtent;
	sun.shadow.camera.near = 0.5;
	sun.shadow.camera.far = sceneRadius * 3.0;
	sun.shadow.bias = -0.0005;
	sun.shadow.normalBias = 0.02;
	scene.add(sun);
	scene.add(sun.target);
}

function buildSceneRenderPipeline(
	renderer: THREE.WebGPURenderer,
	scene: THREE.Scene,
	camera: THREE.PerspectiveCamera,
	spec: SceneSpec,
	samples: number,
): SceneRenderStack {
	const renderPipeline = new THREE.RenderPipeline(renderer);
	const scenePass = pass(scene, camera, {
		samples: samples > 1 ? samples : 0,
		minFilter: THREE.LinearFilter,
		magFilter: THREE.LinearFilter,
	});
	const scenePassColor = scenePass.getTextureNode('output');
	const scenePassDepth = scenePass.getTextureNode('depth');

	const aoPass = ao(scenePassDepth, null, camera);
	aoPass.samples.value = 18;
	aoPass.radius.value = spec.aoRadius;
	aoPass.scale.value = spec.aoStrength;
	aoPass.resolutionScale = 1;

	const denoisePass = denoise(aoPass.getTextureNode(), scenePassDepth, null, camera);

	// Clamp HDR bloom input to 64.0 to match post_common.slang.
	const bloomInput = vec4(scenePassColor.rgb.min(64.0), 1.0);
	const bloomPass = bloom(bloomInput, spec.bloomStrength, 0.4, 1.0);

	renderPipeline.outputNode = vec4(
		scenePassColor.rgb.mul(denoisePass.r).add(bloomPass.rgb),
		1.0,
	);
	return { renderPipeline, scenePass, aoPass, bloomPass };
}

function createSceneTestRunner(
	context: WebGPUContext,
	renderer: THREE.WebGPURenderer,
	canvas: HTMLCanvasElement,
	nodeFrame: { update(): void },
	stack: SceneRenderStack,
	ktx2Loader: KTX2Loader | null,
	skyTexture: THREE.Texture,
	width: number,
	height: number,
): Test {
	const slots: [FrameSlot, FrameSlot] = [new FrameSlot(context.device), new FrameSlot(context.device)];
	context.checkErrors();

	return {
		async frame(index: number): Promise<FrameResult> {
			const gpu: GpuSample[] = [];
			const slot = slots[index % 2];
			if (slot.pending) {
				const previousFrame = slot.frame;
				const ns = await slot.collect();
				gpu.push({ frame: previousFrame, ns });
			}
			slot.frame = index;

			const startMs = performance.now();
			nodeFrame.update();

			const beginEncoder = context.device.createCommandEncoder();
			slot.begin(beginEncoder);
			context.queue.submit([beginEncoder.finish()]);

			stack.renderPipeline.render();

			const endEncoder = context.device.createCommandEncoder();
			slot.end(endEncoder);
			context.queue.submit([endEncoder.finish()]);

			const cpu_ns = (performance.now() - startMs) * 1e6;
			slot.submitted();
			return { cpu_ns, gpu };
		},
		async drain(): Promise<GpuSample[]> {
			const samples: GpuSample[] = [];
			const ordered = [...slots].sort((a, b) => a.frame - b.frame);
			for (const slot of ordered) {
				if (slot.pending) {
					const frameIndex = slot.frame;
					const ns = await slot.collect();
					samples.push({ frame: frameIndex, ns });
				}
			}
			return samples;
		},
		async readback(): Promise<Image> {
			nodeFrame.update();
			stack.renderPipeline.render();
			const canvasContext = canvas.getContext('webgpu');
			if (!canvasContext) {
				throw new Error('Three.js canvas WebGPU context missing');
			}
			const currentTexture = canvasContext.getCurrentTexture();
			return readTextureRgba8(context, currentTexture, width, height);
		},
		destroy() {
			for (const slot of slots) {
				slot.destroy();
			}
			stack.aoPass.dispose();
			stack.bloomPass.dispose();
			stack.scenePass.dispose();
			stack.renderPipeline.dispose();
			ktx2Loader?.dispose();
			skyTexture.dispose();
			renderer.dispose();
		},
	};
}

export async function createThreeJsSceneTest(
	context: WebGPUContext,
	which: SceneKind,
	params: Params,
): Promise<Test> {
	const height = paramRange(params, 'height', 1080, 64, 4320);
	const width = Math.floor((height * 16 + 8) / 9);
	const samples = Number(paramChoice(params, 'samples', '4', ['1', '4'] as const));
	if (which === 'bistro') {
		const variant = paramChoice(params, 'variant', 'gpu', ['cpu', 'gpu'] as const);
		if (variant === 'gpu') {
			throw new Unsupported(
				'Three.js WebGPURenderer has no native GPU-driven multi-material bindless indirect culling pipeline; use variant=cpu',
			);
		}
	}
	const spec = which === 'bistro' ? BISTRO_SPEC : SPONZA_SPEC;
	const { renderer, canvas } = await makeSceneRenderer(context, width, height, samples);

	const scene = new THREE.Scene();
	if (spec.fogDensity > 0) {
		// Match the horizon sky fog tint in sponza.cpp.
		scene.fog = new THREE.FogExp2(new THREE.Color(0.55, 0.68, 0.85), spec.fogDensity);
	}
	const camera = makeSceneCamera(spec, width, height);

	const gltfLoader = new GLTFLoader();
	let ktx2Loader: KTX2Loader | null = null;
	if (which === 'bistro') {
		ktx2Loader = new KTX2Loader();
		ktx2Loader.detectSupport(renderer as unknown as THREE.WebGLRenderer);
		gltfLoader.setKTX2Loader(ktx2Loader);
	}
	const hdrLoader = new HDRLoader();
	const [gltf, skyTexture] = await Promise.all([
		gltfLoader.loadAsync(spec.gltfUrl),
		hdrLoader.loadAsync('/assets/sky/kloofendal_48d_partly_cloudy_puresky_2k.hdr'),
	]);

	skyTexture.mapping = THREE.EquirectangularReflectionMapping;
	scene.environment = skyTexture;
	scene.background = skyTexture;
	scene.environmentIntensity = 2.4;
	scene.backgroundIntensity = 2.4;

	prepareSceneMaterials(renderer, gltf.scene, spec, which);
	scene.add(gltf.scene);
	scene.updateMatrixWorld(true);
	addSunLight(scene, camera, gltf.scene, spec);

	const stack = buildSceneRenderPipeline(renderer, scene, camera, spec, samples);
	// Advance NodeFrame manually so frame-scoped passes execute on every benchmark frame.
	const nodeFrame = (renderer as unknown as { _nodes: { nodeFrame: { update(): void } } })._nodes.nodeFrame;

	await stack.scenePass.compileAsync(renderer);
	nodeFrame.update();
	stack.renderPipeline.render();
	await context.queue.onSubmittedWorkDone();

	return createSceneTestRunner(context, renderer, canvas, nodeFrame, stack, ktx2Loader, skyTexture, width, height);
}

export function createThreeJsSponzaTest(context: WebGPUContext, params: Params): Promise<Test> {
	return createThreeJsSceneTest(context, 'sponza', params);
}
