// Idiomatic Three.js r187 (WebGPURenderer + TSL RenderPipeline) raster scenes: Sponza and Bistro.
//
// Runs the full post-processing stack matching the native/WebGPU Sponza & Bistro pipeline:
//   1. Shadow pass: 2048^2 (Sponza) or 4096^2 (Bistro) PCFShadowMap directional sun
//   2. Main HDR PBR pass: pass(scene, camera) into HalfFloatType HDR target with MSAA (1x or 4x)
//   3. Full-resolution GTAO: GTAONode (samples=18 -> 3 directions x 6 steps, radius=0.5/1.0)
//   4. Depth-aware AO denoise: DenoiseNode (16-tap Poisson bilateral blur)
//   5. Multi-level HDR Bloom: BloomNode (5-mip HalfFloatType bloom, strength=0.04, threshold=0.0)
//   6. Composite + Khronos PBR Neutral tone mapping + sRGB output via THREE.RenderPipeline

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

export async function createThreeJsSceneTest(
  ctx: WebGPUContext,
  which: 'sponza' | 'bistro',
  params: Params,
): Promise<Test> {
  const isBistro = which === 'bistro';
  const height = paramRange(params, 'height', 1080, 64, 4320);
  const width = Math.floor((height * 16 + 8) / 9);
  const samples = Number(paramChoice(params, 'samples', '4', ['1', '4'] as const));
  if (isBistro) {
    const variant = paramChoice(params, 'variant', 'gpu', ['cpu', 'gpu'] as const);
    if (variant === 'gpu') {
      throw new Unsupported(
        'Three.js WebGPURenderer has no native GPU-driven multi-material bindless indirect culling pipeline; use variant=cpu',
      );
    }
  }
  const spec = isBistro ? BISTRO_SPEC : SPONZA_SPEC;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;

  const renderer = new THREE.WebGPURenderer({
    canvas,
    device: ctx.device,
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

  const scene = new THREE.Scene();
  if (spec.fogDensity > 0) {
    // Match the horizon sky fog tint in harness/tests/sponza.cpp
    scene.fog = new THREE.FogExp2(new THREE.Color(0.55, 0.68, 0.85), spec.fogDensity);
  }

  const fovDeg = (spec.fovY * 180.0) / Math.PI;
  const camera = new THREE.PerspectiveCamera(fovDeg, width / height, spec.near, spec.far);
  camera.position.set(spec.eye[0], spec.eye[1], spec.eye[2]);
  camera.up.set(0, 1, 0);
  camera.lookAt(spec.target[0], spec.target[1], spec.target[2]);
  camera.updateMatrixWorld(true);

  const gltfLoader = new GLTFLoader();
  let ktx2Loader: KTX2Loader | null = null;
  if (isBistro) {
    ktx2Loader = new KTX2Loader();
    ktx2Loader.detectSupport(renderer as unknown as THREE.WebGLRenderer);
    gltfLoader.setKTX2Loader(ktx2Loader);
  }
  const hdrLoader = new HDRLoader();
  const [gltf, skyTex] = await Promise.all([
    gltfLoader.loadAsync(spec.gltfUrl),
    hdrLoader.loadAsync('/assets/sky/kloofendal_48d_partly_cloudy_puresky_2k.hdr'),
  ]);

  skyTex.mapping = THREE.EquirectangularReflectionMapping;
  scene.environment = skyTex;
  scene.background = skyTex;
  scene.environmentIntensity = 2.4;
  scene.backgroundIntensity = 2.4;

  const texProps = ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap'] as const;
  const convertedMats = new Map<THREE.Material, THREE.Material>();
  gltf.scene.traverse((obj: THREE.Object3D) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    const isArr = Array.isArray(mesh.material);
    const mats = isArr ? mesh.material : [mesh.material];
    const outMats: THREE.Material[] = [];
    for (const rawMat of mats) {
      if (!rawMat) continue;
      let mat = convertedMats.get(rawMat);
      if (!mat) {
        const stdMat = rawMat as THREE.MeshPhysicalMaterial;
        if (isBistro) {
          // Match harness/tests/scene.cpp: Bistro packs metallic/roughness into KHR_materials_specular's
          // specularTexture and omits metallicRoughnessTexture; Falcor/scene.cpp treat glass as standard PBR.
          if (!stdMat.roughnessMap && !stdMat.metalnessMap && stdMat.specularIntensityMap) {
            const mrTex = stdMat.specularIntensityMap;
            stdMat.roughnessMap = mrTex;
            stdMat.metalnessMap = mrTex;
            stdMat.specularIntensityMap = null;
            stdMat.metalness = 1.0;
            stdMat.roughness = 1.0;
          }
          if (stdMat.transmission) {
            stdMat.transmission = 0;
          }
        }
        if (spec.emissiveStrength !== 1.0 && stdMat.emissiveIntensity !== undefined) {
          stdMat.emissiveIntensity *= spec.emissiveStrength;
        }
        const rec = rawMat as unknown as Record<string, THREE.Texture | null | undefined>;
        for (const prop of texProps) {
          const t = rec[prop];
          if (t && t.isTexture) {
            t.anisotropy = MAX_ANISOTROPY;
          }
        }
        // Bistro stores 2-channel DirectX RG normals inside BC7 (B=0); reconstruct Z via NormalRGPacking
        // matching shaders/common/scene_common.slang.
        if (spec.normalGreenDown && stdMat.normalMap) {
          const nodeMat = renderer.library.fromMaterial(stdMat) as THREE.MeshPhysicalNodeMaterial;
          const nNode = normalMap(texture(stdMat.normalMap), vec2(1, -1));
          (nNode as unknown as { unpackNormalMode: number }).unpackNormalMode = THREE.NormalRGPacking;
          nodeMat.normalNode = nNode;
          mat = nodeMat;
        } else {
          stdMat.needsUpdate = true;
          mat = rawMat;
        }
        convertedMats.set(rawMat, mat);
      }
      outMats.push(mat);
    }
    mesh.material = isArr ? outMats : outMats[0];
  });
  scene.add(gltf.scene);
  scene.updateMatrixWorld(true);

  // Sun DirectionalLight matching sun_towards, sun_color, shadow_size, shadow_distance
  const sunDir = new THREE.Vector3(spec.sunTowards[0], spec.sunTowards[1], spec.sunTowards[2]).normalize();
  const maxSun = Math.max(spec.sunColor[0], spec.sunColor[1], spec.sunColor[2]);
  const sunColor = new THREE.Color().setRGB(
    spec.sunColor[0] / maxSun,
    spec.sunColor[1] / maxSun,
    spec.sunColor[2] / maxSun,
    THREE.LinearSRGBColorSpace,
  );
  const sun = new THREE.DirectionalLight(sunColor, maxSun);
  const box = new THREE.Box3().setFromObject(gltf.scene);
  const sceneCenter = box.getCenter(new THREE.Vector3());
  const sceneRadius = box.getBoundingSphere(new THREE.Sphere()).radius;

  let shadowCenter = sceneCenter;
  let shadowExtent = sceneRadius;
  if (spec.shadowDistance > 0) {
    const viewFwd = new THREE.Vector3(
      spec.target[0] - spec.eye[0],
      spec.target[1] - spec.eye[1],
      spec.target[2] - spec.eye[2],
    ).normalize();
    shadowCenter = camera.position.clone().addScaledVector(viewFwd, spec.shadowDistance * 0.5);
    shadowExtent = spec.shadowDistance * 0.65;
  }

  sun.position.copy(shadowCenter).addScaledVector(sunDir, sceneRadius * 1.5);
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

  // Full Three.js RenderPipeline: HDR scene pass (with MSAA) + GTAO + Denoise + 5-mip Bloom + Neutral tonemap
  const renderPipeline = new THREE.RenderPipeline(renderer);
  const scenePass = pass(scene, camera, {
    samples: samples > 1 ? samples : 0,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
  });
  const scenePassColor = scenePass.getTextureNode('output');
  const scenePassDepth = scenePass.getTextureNode('depth');

  // GTAO (Jimenez et al. 2016): samples=18 -> 3 directions x 6 steps at full resolution, normals from depth
  const aoPass = ao(scenePassDepth, null, camera);
  aoPass.samples.value = 18;
  aoPass.radius.value = spec.aoRadius;
  aoPass.scale.value = spec.aoStrength;
  aoPass.resolutionScale = 1;

  // 16-tap depth-aware bilateral AO denoiser
  const denoisePass = denoise(aoPass.getTextureNode(), scenePassDepth, null, camera);

  // 5-mip HalfFloatType HDR bloom (clamped to 64.0 matching post_common.slang to prevent HDR fireflies)
  const bloomInput = vec4(scenePassColor.rgb.min(64.0), 1.0);
  const bloomPass = bloom(bloomInput, spec.bloomStrength, 0.4, 1.0);

  renderPipeline.outputNode = vec4(
    scenePassColor.rgb.mul(denoisePass.r).add(bloomPass.rgb),
    1.0,
  );

  // Advance Three.js's NodeFrame before every manual renderPipeline.render() so FRAME-scoped
  // passes (ShadowNode, PassNode, GTAONode, DenoiseNode, BloomNode) execute on every benchmark
  // frame rather than waiting for requestAnimationFrame (~60 Hz).
  const nodeFrame = (renderer as unknown as { _nodes: { nodeFrame: { update(): void } } })._nodes.nodeFrame;

  // Precompile scene + post-processing pipelines during setup (test_ns)
  await scenePass.compileAsync(renderer);
  nodeFrame.update();
  renderPipeline.render();
  await ctx.queue.onSubmittedWorkDone();

  const slots: [FrameSlot, FrameSlot] = [new FrameSlot(ctx.device), new FrameSlot(ctx.device)];
  ctx.checkErrors();

  return {
    async frame(index: number): Promise<FrameResult> {
      const gpu: GpuSample[] = [];
      const slot = slots[index % 2];
      if (slot.pending) {
        const prevFrame = slot.frame;
        const ns = await slot.collect();
        gpu.push({ frame: prevFrame, ns });
      }
      slot.frame = index;

      const t0 = performance.now();
      nodeFrame.update();

      const beginEnc = ctx.device.createCommandEncoder();
      slot.begin(beginEnc);
      ctx.queue.submit([beginEnc.finish()]);

      renderPipeline.render();

      const endEnc = ctx.device.createCommandEncoder();
      slot.end(endEnc);
      ctx.queue.submit([endEnc.finish()]);

      const cpu_ns = (performance.now() - t0) * 1e6;
      slot.submitted();
      return { cpu_ns, gpu };
    },

    async drain(): Promise<GpuSample[]> {
      const out: GpuSample[] = [];
      const ordered = [...slots].sort((a, b) => a.frame - b.frame);
      for (const s of ordered) {
        if (s.pending) {
          const f = s.frame;
          const ns = await s.collect();
          out.push({ frame: f, ns });
        }
      }
      return out;
    },

    async readback(): Promise<Image> {
      nodeFrame.update();
      renderPipeline.render();
      const webgpuCtx = canvas.getContext('webgpu');
      if (!webgpuCtx) throw new Error('Three.js canvas WebGPU context missing');
      const currentTex = webgpuCtx.getCurrentTexture();
      return readTextureRgba8(ctx, currentTex, width, height);
    },

    destroy() {
      for (const s of slots) s.destroy();
      aoPass.dispose();
      bloomPass.dispose();
      scenePass.dispose();
      renderPipeline.dispose();
      ktx2Loader?.dispose();
      skyTex.dispose();
      renderer.dispose();
    },
  };
}

export function createThreeJsSponzaTest(ctx: WebGPUContext, params: Params): Promise<Test> {
  return createThreeJsSceneTest(ctx, 'sponza', params);
}
