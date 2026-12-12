// Benchmark driver shared by all pure JS/TS browser backends.
// Mirrors harness/src/main.cpp: CLI parsing, warmup + measured frames, verification, JSON output.

import { computeStats } from './stats.ts';
import {
	type Backend,
	type BackendOptions,
	type GpuSample,
	type Image,
	Params,
	type Test,
	Unsupported,
} from './types.ts';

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

interface StartupMetrics {
	backend_ns: number;
	test_ns: number;
	first_frame_ns: number;
	to_first_frame_ns: number;
}

interface RunOutcome {
	status: string;
	detail: string;
	verified: boolean;
	cpuSamples: number[];
	frameSamples: number[];
	gpuSamples: number[];
}

function parseCli(argv: string[]): CliOptions {
	const options: CliOptions = {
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
		const argument = argv[i];
		const next = () => {
			if (i + 1 >= argv.length) {
				throw new Error(`${argument} needs a value`);
			}
			return argv[++i];
		};
		if (argument === '--help' || argument === '-h') {
			options.help = true;
		} else if (argument === '--list') {
			options.list = true;
		} else if (argument === '--test') {
			options.test = next();
		} else if (argument === '--param') {
			const keyValue = next();
			const equalsIndex = keyValue.indexOf('=');
			if (equalsIndex <= 0) {
				throw new Error('--param wants KEY=VALUE');
			}
			options.params.values[keyValue.slice(0, equalsIndex)] = keyValue.slice(equalsIndex + 1);
		} else if (argument === '--warmup') {
			options.warmup = Number(next());
		} else if (argument === '--frames') {
			options.frames = Number(next());
		} else if (argument === '--device') {
			options.backend.device = next();
		} else if (argument === '--validation') {
			options.backend.validation = true;
		} else if (argument === '--samples') {
			options.samples = true;
		} else if (argument === '--dump-image') {
			options.dumpImage = next();
		} else if (argument === '--reference') {
			options.reference = next();
		} else if (argument === '--no-verify') {
			options.verify = false;
		} else {
			throw new Error(`unknown option ${argument}`);
		}
	}
	if (!options.help && !options.list && !options.test) {
		throw new Error('--test NAME is required');
	}
	if (!options.help && !options.list && (!Number.isInteger(options.frames) || options.frames < 1)) {
		throw new Error('--frames must be at least 1');
	}
	return options;
}

function exitCode(status: string): number {
	if (status === 'ok') {
		return 0;
	}
	if (status === 'verify_failed') {
		return 2;
	}
	if (status === 'unsupported') {
		return 3;
	}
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

function errorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

async function verifyReadback(
	image: Image,
	tier: 'standard' | 'tier3',
): Promise<{ ok?: boolean; detail?: string; error?: string }> {
	const queryString = new URLSearchParams({
		width: String(image.width),
		height: String(image.height),
		tier3: tier === 'tier3' ? '1' : '0',
	});
	const body = new Uint8Array(image.rgba.byteLength);
	body.set(image.rgba);
	const response = await fetch(`/verify?${queryString.toString()}`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/octet-stream' },
		body,
	});
	const verifyResult = (await response.json()) as { ok?: boolean; detail?: string; error?: string };
	if (!response.ok) {
		throw new Error(verifyResult.error || `verification endpoint failed (${response.status})`);
	}
	return verifyResult;
}

async function runFrameLoop(
	test: Test,
	options: CliOptions,
	processStart: number,
	startup: StartupMetrics,
	outcome: RunOutcome,
): Promise<void> {
	const takeGpu = (samples: GpuSample[]) => {
		for (const sample of samples) {
			if (sample.frame >= options.warmup) {
				outcome.gpuSamples.push(sample.ns);
			}
		}
	};

	const total = options.warmup + options.frames;
	for (let i = 0; i < total; i++) {
		const startTime = performance.now();
		const frameResult = await test.frame(i);
		const endTime = performance.now();
		if (i === 0) {
			startup.first_frame_ns = (endTime - startTime) * 1e6;
			startup.to_first_frame_ns = (endTime - processStart) * 1e6;
		}
		if (i >= options.warmup) {
			outcome.cpuSamples.push(frameResult.cpu_ns);
			outcome.frameSamples.push((endTime - startTime) * 1e6);
		}
		takeGpu(frameResult.gpu);
	}
	takeGpu(await test.drain());
}

async function executeTestRun(
	backend: Backend,
	options: CliOptions,
	processStart: number,
	startup: StartupMetrics,
): Promise<RunOutcome> {
	const outcome: RunOutcome = {
		status: 'error',
		detail: '',
		verified: false,
		cpuSamples: [],
		frameSamples: [],
		gpuSamples: [],
	};
	try {
		const testStart = performance.now();
		const test = await backend.createTest(options.test, options.params);
		startup.test_ns = (performance.now() - testStart) * 1e6;

		const unused = options.params.unused();
		if (unused.length > 0) {
			await test.destroy?.();
			throw new Error(`unknown parameter(s) for ${options.test}: ${unused.join(', ')}`);
		}

		await runFrameLoop(test, options, processStart, startup, outcome);
		outcome.status = 'ok';

		if (options.verify || options.dumpImage) {
			const image = await test.readback();
			const tier = backend.tier3 ? 'tier3' : 'standard';
			const verifyResult = await verifyReadback(image, tier);
			if (options.verify) {
				outcome.verified = Boolean(verifyResult.ok);
				outcome.detail = verifyResult.detail || '';
				if (!outcome.verified) {
					outcome.status = 'verify_failed';
				}
			}
		}
		await test.destroy?.();
	} catch (error) {
		if (error instanceof Unsupported) {
			outcome.status = 'unsupported';
			outcome.detail = error.message;
		} else {
			outcome.status = 'error';
			outcome.detail = errorMessage(error);
		}
	}
	return outcome;
}

function buildResultPayload(
	backend: Backend,
	options: CliOptions,
	compilerLabel: string,
	outcome: RunOutcome,
	startup: StartupMetrics,
): Record<string, unknown> {
	const deviceInfo = backend.deviceInfo();
	const devicePayload: Record<string, unknown> = {
		api: deviceInfo.api,
		api_version: deviceInfo.api_version,
		name: deviceInfo.device_name,
		driver_name: deviceInfo.driver_name,
		driver_info: deviceInfo.driver_info,
		driver_version: deviceInfo.driver_version,
		vendor_id: deviceInfo.vendor_id,
		device_id: deviceInfo.device_id,
		...deviceInfo.extra,
	};
	const resultPayload: Record<string, unknown> = {
		schema: 1,
		timestamp: utcNow(),
		backend: `${backend.name()}-chrome`,
		test: options.test,
		params: options.params.values,
		status: outcome.status,
		detail: outcome.detail,
		verified: outcome.verified,
		device: devicePayload,
		host: browserHostInfo(),
		config: {
			warmup: options.warmup,
			frames: options.frames,
			validation: options.backend.validation,
			build_type: 'Release',
			compiler: compilerLabel,
		},
	};
	if (outcome.status === 'ok' || outcome.status === 'verify_failed') {
		resultPayload.metrics = {
			cpu_ns: computeStats(outcome.cpuSamples),
			gpu_ns: computeStats(outcome.gpuSamples),
			frame_ns: computeStats(outcome.frameSamples),
		};
		resultPayload.startup = startup;
		if (options.samples) {
			resultPayload.samples = {
				cpu_ns: outcome.cpuSamples,
				gpu_ns: outcome.gpuSamples,
				frame_ns: outcome.frameSamples,
			};
		}
	}
	return resultPayload;
}

async function runBrowserDriver(
	runner: RunnerModule,
	createBackend: (options: BackendOptions) => Promise<Backend>,
	compilerLabel: string,
): Promise<void> {
	const print = (line: string) => (runner.print ? runner.print(line) : console.log(line));
	const printErr = (line: string) => (runner.printErr ? runner.printErr(line) : console.error(line));
	const finish = (code: number) => runner.onExit?.(code);

	const processStart = performance.now();
	let options: CliOptions;
	try {
		options = parseCli(runner.arguments || []);
	} catch (error) {
		printErr(errorMessage(error));
		finish(1);
		return;
	}

	if (options.help) {
		print('usage: nab-<backend>-chrome --test NAME [--param KEY=VALUE ...] [--warmup N] [--frames N]');
		finish(0);
		return;
	}

	let backend: Backend;
	const startup: StartupMetrics = { backend_ns: 0, test_ns: 0, first_frame_ns: 0, to_first_frame_ns: 0 };
	try {
		backend = await createBackend(options.backend);
		startup.backend_ns = (performance.now() - processStart) * 1e6;
	} catch (error) {
		printErr(`failed to create backend: ${errorMessage(error)}`);
		finish(1);
		return;
	}

	if (options.list) {
		for (const testName of backend.tests()) {
			print(testName);
		}
		backend.destroy?.();
		finish(0);
		return;
	}

	const outcome = await executeTestRun(backend, options, processStart, startup);
	const resultPayload = buildResultPayload(backend, options, compilerLabel, outcome, startup);
	backend.destroy?.();
	print(JSON.stringify(resultPayload));
	if (outcome.status !== 'ok') {
		printErr(`${outcome.status}: ${outcome.detail}`);
	}
	finish(exitCode(outcome.status));
}

export function runBrowserBackend(
	createBackend: (options: BackendOptions) => Promise<Backend>,
	compilerLabel = 'esbuild (TypeScript)',
): void {
	const runner: RunnerModule = window.Module || {};
	runner.markLoaded?.();
	const printErr = (line: string) => (runner.printErr ? runner.printErr(line) : console.error(line));

	runBrowserDriver(runner, createBackend, compilerLabel).catch(error => {
		const detail = error instanceof Error ? (error.stack || error.message) : String(error);
		printErr(`fatal driver error: ${detail}`);
		runner.onExit?.(1);
	});
}
