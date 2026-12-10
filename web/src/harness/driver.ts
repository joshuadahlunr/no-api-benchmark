// Benchmark driver shared by all pure JS/TS browser backends.
// Mirrors harness/src/main.cpp: CLI parsing, warmup + measured frames, verification, JSON output.

import { computeStats } from './stats.ts';
import { type Backend, type BackendOptions, type GpuSample, Params, Unsupported } from './types.ts';

interface RunnerModule {
  arguments?: string[];
  markLoaded?: () => void;
  print?: (line: string) => void;
  printErr?: (line: string) => void;
  onExit?: (code: number) => void;
}

declare global {
  interface Window {
    Module?: RunnerModule;
  }
}

interface CliOptions {
  test: string;
  params: Params;
  backend: BackendOptions;
  warmup: number;
  frames: number;
  dumpImage: string;
  reference: string;
  samples: boolean;
  verify: boolean;
  list: boolean;
  help: boolean;
}

function parseCli(argv: string[]): CliOptions {
  const o: CliOptions = {
    test: '',
    params: new Params(),
    backend: { validation: false, device: '' },
    warmup: 100,
    frames: 1000,
    dumpImage: '',
    reference: '',
    samples: false,
    verify: true,
    list: false,
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`${a} needs a value`);
      return argv[++i];
    };
    if (a === '--help' || a === '-h') o.help = true;
    else if (a === '--list') o.list = true;
    else if (a === '--test') o.test = next();
    else if (a === '--param') {
      const kv = next();
      const eq = kv.indexOf('=');
      if (eq <= 0) throw new Error('--param wants KEY=VALUE');
      o.params.values[kv.slice(0, eq)] = kv.slice(eq + 1);
    } else if (a === '--warmup') o.warmup = Number(next());
    else if (a === '--frames') o.frames = Number(next());
    else if (a === '--device') o.backend.device = next();
    else if (a === '--validation') o.backend.validation = true;
    else if (a === '--samples') o.samples = true;
    else if (a === '--dump-image') o.dumpImage = next();
    else if (a === '--reference') o.reference = next();
    else if (a === '--no-verify') o.verify = false;
    else throw new Error(`unknown option ${a}`);
  }
  if (!o.help && !o.list && !o.test) throw new Error('--test NAME is required');
  if (!o.help && !o.list && (!Number.isInteger(o.frames) || o.frames < 1)) {
    throw new Error('--frames must be at least 1');
  }
  return o;
}

function exitCode(status: string): number {
  if (status === 'ok') return 0;
  if (status === 'verify_failed') return 2;
  if (status === 'unsupported') return 3;
  return 1;
}

function utcNow(): string {
  return new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
}

function browserHostInfo(): Record<string, string> {
  return {
    arch: 'js',
    browser: navigator.userAgent,
    cross_origin_isolated: String(Boolean(globalThis.crossOriginIsolated)),
    hardware_concurrency: String(navigator.hardwareConcurrency || 0),
  };
}

export function runBrowserBackend(
  createBackend: (options: BackendOptions) => Promise<Backend>,
  compilerLabel = 'esbuild (TypeScript)',
): void {
  const mod: RunnerModule = window.Module || {};
  mod.markLoaded?.();
  const print = (line: string) => (mod.print ? mod.print(line) : console.log(line));
  const printErr = (line: string) => (mod.printErr ? mod.printErr(line) : console.error(line));
  const finish = (code: number) => mod.onExit?.(code);

  (async () => {
    const processStart = performance.now();
    let opts: CliOptions;
    try {
      opts = parseCli(mod.arguments || []);
    } catch (e) {
      printErr(e instanceof Error ? e.message : String(e));
      finish(1);
      return;
    }

    if (opts.help) {
      print('usage: nab-<backend>-chrome --test NAME [--param KEY=VALUE ...] [--warmup N] [--frames N]');
      finish(0);
      return;
    }

    let backend: Backend;
    const startup = { backend_ns: 0, test_ns: 0, first_frame_ns: 0, to_first_frame_ns: 0 };
    try {
      backend = await createBackend(opts.backend);
      startup.backend_ns = (performance.now() - processStart) * 1e6;
    } catch (e) {
      printErr(`failed to create backend: ${e instanceof Error ? e.message : String(e)}`);
      finish(1);
      return;
    }

    if (opts.list) {
      for (const t of backend.tests()) print(t);
      backend.destroy?.();
      finish(0);
      return;
    }

    let status = 'error';
    let detail = '';
    let verified = false;
    const cpuSamples: number[] = [];
    const frameSamples: number[] = [];
    const gpuSamples: number[] = [];

    try {
      const testStart = performance.now();
      const test = await backend.createTest(opts.test, opts.params);
      startup.test_ns = (performance.now() - testStart) * 1e6;

      const unused = opts.params.unused();
      if (unused.length > 0) {
        await test.destroy?.();
        throw new Error(`unknown parameter(s) for ${opts.test}: ${unused.join(', ')}`);
      }

      const takeGpu = (samples: GpuSample[]) => {
        for (const s of samples) {
          if (s.frame >= opts.warmup) gpuSamples.push(s.ns);
        }
      };

      const total = opts.warmup + opts.frames;
      for (let i = 0; i < total; i++) {
        const t0 = performance.now();
        const f = await test.frame(i);
        const t1 = performance.now();
        if (i === 0) {
          startup.first_frame_ns = (t1 - t0) * 1e6;
          startup.to_first_frame_ns = (t1 - processStart) * 1e6;
        }
        if (i >= opts.warmup) {
          cpuSamples.push(f.cpu_ns);
          frameSamples.push((t1 - t0) * 1e6);
        }
        takeGpu(f.gpu);
      }
      takeGpu(await test.drain());

      status = 'ok';
      if (opts.verify || opts.dumpImage) {
        const image = await test.readback();
        const qs = new URLSearchParams({
          width: String(image.width),
          height: String(image.height),
          tier3: backend.tier3 ? '1' : '0',
        });
        const body = new Uint8Array(image.rgba.byteLength);
        body.set(image.rgba);
        const resp = await fetch(`/verify?${qs.toString()}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/octet-stream' },
          body,
        });
        const vr = (await resp.json()) as { ok?: boolean; detail?: string; error?: string };
        if (!resp.ok) {
          throw new Error(vr.error || `verification endpoint failed (${resp.status})`);
        }
        if (opts.verify) {
          verified = Boolean(vr.ok);
          detail = vr.detail || '';
          if (!verified) status = 'verify_failed';
        }
      }
      await test.destroy?.();
    } catch (e) {
      if (e instanceof Unsupported) {
        status = 'unsupported';
        detail = e.message;
      } else {
        status = 'error';
        detail = e instanceof Error ? e.message : String(e);
      }
    }

    const dev = backend.deviceInfo();
    const deviceObj: Record<string, unknown> = {
      api: dev.api,
      api_version: dev.api_version,
      name: dev.device_name,
      driver_name: dev.driver_name,
      driver_info: dev.driver_info,
      driver_version: dev.driver_version,
      vendor_id: dev.vendor_id,
      device_id: dev.device_id,
      ...dev.extra,
    };

    const resultObj: Record<string, unknown> = {
      schema: 1,
      timestamp: utcNow(),
      backend: `${backend.name()}-chrome`,
      test: opts.test,
      params: opts.params.values,
      status,
      detail,
      verified,
      device: deviceObj,
      host: browserHostInfo(),
      config: {
        warmup: opts.warmup,
        frames: opts.frames,
        validation: opts.backend.validation,
        build_type: 'Release',
        compiler: compilerLabel,
      },
    };

    if (status === 'ok' || status === 'verify_failed') {
      resultObj.metrics = {
        cpu_ns: computeStats(cpuSamples),
        gpu_ns: computeStats(gpuSamples),
        frame_ns: computeStats(frameSamples),
      };
      resultObj.startup = startup;
      if (opts.samples) {
        resultObj.samples = {
          cpu_ns: cpuSamples,
          gpu_ns: gpuSamples,
          frame_ns: frameSamples,
        };
      }
    }

    backend.destroy?.();
    print(JSON.stringify(resultObj));
    if (status !== 'ok') {
      printErr(`${status}: ${detail}`);
    }
    finish(exitCode(status));
  })().catch(e => {
    printErr(`fatal driver error: ${e instanceof Error ? e.stack || e.message : String(e)}`);
    finish(1);
  });
}
