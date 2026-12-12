// Shared harness types matching harness/include/nab/harness.h.

const INTEGER_PATTERN = new RegExp('^[+-]?(?:0x[0-9a-fA-F]+|\\d+)$');

export class Unsupported extends Error {
	constructor(message: string) {
		super(message);
		this.name = 'Unsupported';
	}
}

export class Params {
	readonly values: Record<string, string>;
	readonly readKeys = new Set<string>();

	constructor(values: Record<string, string> = {}) {
		this.values = { ...values };
	}

	clone(): Params {
		return new Params(this.values);
	}

	get(key: string, fallback: string): string {
		this.readKeys.add(key);
		if (Object.prototype.hasOwnProperty.call(this.values, key)) {
			return this.values[key];
		}
		return fallback;
	}

	getInt(key: string, fallback: number): number {
		this.readKeys.add(key);
		if (!Object.prototype.hasOwnProperty.call(this.values, key)) {
			return fallback;
		}
		const raw = this.values[key];
		if (!INTEGER_PATTERN.test(raw)) {
			throw new Error(`parameter ${key}=${raw} is not an integer`);
		}
		const value = Number(raw);
		if (!Number.isSafeInteger(value)) {
			throw new Error(`parameter ${key}=${raw} is out of safe integer range`);
		}
		return value;
	}

	unused(): string[] {
		return Object.keys(this.values).filter(key => !this.readKeys.has(key));
	}
}

export function paramChoice<T extends string>(
	params: Params,
	key: string,
	fallback: T,
	choices: readonly T[],
): T {
	const value = params.get(key, fallback) as T;
	if (choices.includes(value)) {
		return value;
	}
	throw new Error(`${key} must be one of ${choices.join('|')}, not '${value}'`);
}

export function paramRange(
	params: Params,
	key: string,
	fallback: number,
	lo: number,
	hi: number,
): number {
	const value = params.getInt(key, fallback);
	if (value < lo || value > hi) {
		throw new Error(`${key} must be in [${lo}, ${hi}]`);
	}
	return value;
}

export interface DeviceInfo {
	api: string;
	api_version: string;
	device_name: string;
	driver_name: string;
	driver_info: string;
	driver_version: string;
	vendor_id: number;
	device_id: number;
	extra: Record<string, string>;
}

export interface GpuSample {
	frame: number;
	ns: number;
}

export interface FrameResult {
	cpu_ns: number;
	gpu: GpuSample[];
}

export interface Image {
	width: number;
	height: number;
	rgba: Uint8Array;
}

export interface Test {
	frame(index: number): Promise<FrameResult> | FrameResult;
	drain(): Promise<GpuSample[]>;
	readback(): Promise<Image>;
	destroy?(): Promise<void> | void;
}

export interface BackendOptions {
	validation: boolean;
	device: string;
}

export interface Backend {
	name(): string;
	readonly tier3?: boolean;
	deviceInfo(): DeviceInfo;
	tests(): string[];
	createTest(test: string, params: Params): Promise<Test>;
	destroy?(): void;
}

export const ALL_TESTS = [
	'drawcalls',
	'dispatch_chain',
	'binding_changes',
	'create_destroy',
	'transfer',
	'postprocess',
	'pipeline_create',
	'reduce',
	'scan',
	'sort',
	'sgemm',
	'cornell',
	'sponza',
	'bistro',
	'gpt2',
] as const;
