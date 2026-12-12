#!/usr/bin/env python3
"""Runs the benchmark matrix and collects every result into one JSON file.

Each (backend, parameter set) runs in its own process for the requested number of repeats.
Repeats iterate round-robin over the whole matrix rather than back to back so thermal and background drift spread across configurations instead of landing on one.
Output is written to results/<device>/<UTC timestamp>.json alongside machine and repository metadata.

Usage: python3 scripts/run_all.py [--build DIR...] [--backends NAME...] [--tests NAME...] [--repeats N] [--device SUBSTR] [--quick] [--out PATH] [--cpus LIST] [--timeout SECONDS] [--allow-noisy]
"""
from __future__ import annotations

import argparse
import datetime
import itertools
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATUS_EXIT = {0: "ok", 2: "verify_failed", 3: "unsupported"}


def git(*arguments: str, cwd: pathlib.Path = ROOT) -> str:
	"""Runs a git command in cwd and returns stripped stdout, or an empty string on error."""
	try:
		return subprocess.run(["git", *arguments], cwd=cwd, capture_output=True, text=True, check=True).stdout.rstrip()
	except (OSError, subprocess.CalledProcessError):
		return ""


def patched_submodules() -> dict[str, list[str]]:
	"""Returns submodules whose working-tree diff matches their committed patches exactly.

	Such a tree matches the pinned commit plus disclosed patches and is not marked dirty.
	"""
	output = {}
	for path in (ROOT / "third_party").iterdir():
		patches = sorted((ROOT / "patches").glob(f"{path.name}-*.patch"))
		if not patches or not git("status", "--porcelain", "--untracked-files=no", cwd=path):
			continue
		# Compare diff hunks without blob index lines that depend on commit hashes.
		def hunks(text: str) -> list[str]:
			return [line for line in text.splitlines() if not line.startswith("index ")]
		actual = subprocess.run(["git", "diff"], cwd=path, capture_output=True, text=True).stdout
		if hunks(actual) == hunks("".join(patch.read_text() for patch in patches)):
			output[f"third_party/{path.name}"] = [patch.stem.removeprefix(path.name + "-") for patch in patches]
	return output


def repo_state() -> dict:
	"""Captures commit SHA, dirty state, disclosed submodule patches, and recursive submodule status."""
	patched = patched_submodules()
	changes = [
		line
		for line in git("status", "--porcelain", "--untracked-files=no").splitlines()
		if line[3:] not in patched
	]
	return {
		"commit": git("rev-parse", "HEAD"),
		"dirty": bool(changes),
		"patched": patched,
		"submodules": {
			line.split()[1]: line.split()[0].lstrip("+-U")
			for line in git("submodule", "status", "--recursive").splitlines()
			if len(line.split()) >= 2
		},
	}


def read(path: str) -> str | None:
	"""Reads and strips a text file, returning None when unreadable."""
	try:
		return pathlib.Path(path).read_text().strip()
	except OSError:
		return None


def gpu_clock_state() -> dict:
	"""Collects platform GPU clock and performance settings so unlocked runs can be identified later."""
	state: dict = {}
	if shutil.which("nvidia-smi"):
		try:
			output = subprocess.run(
				[
					"nvidia-smi",
					"--query-gpu=name,clocks.gr,clocks.max.gr,clocks.mem,persistence_mode,power.limit",
					"--format=csv,noheader",
				],
				capture_output=True,
				text=True,
				timeout=10,
			).stdout.strip()
			state["nvidia_smi"] = output
		except (OSError, subprocess.TimeoutExpired):
			pass
	for card in sorted(pathlib.Path("/sys/class/drm").glob("card[0-9]")):
		device_dir = card / "device"
		entry = {}
		for name in ("gt_min_freq_mhz", "gt_max_freq_mhz", "gt_boost_freq_mhz"):  # i915
			if (value := read(str(card / name))) is not None:
				entry[name] = value
		tile0_dir = device_dir / "tile0"
		for gt_dir in sorted(tile0_dir.glob("gt*/freq0")) if tile0_dir.exists() else []:  # xe
			for name in ("min_freq", "max_freq"):
				if (value := read(str(gt_dir / name))) is not None:
					entry[f"{gt_dir.parent.name}_{name}"] = value
		if (value := read(str(device_dir / "power_dpm_force_performance_level"))) is not None:  # amdgpu
			entry["power_dpm_force_performance_level"] = value
		if entry:
			state[card.name] = entry
	return state


def turbo_state() -> str | None:
	"""Returns CPU turbo boost state ('on', 'off', or None where unsupported)."""
	if (value := read("/sys/devices/system/cpu/intel_pstate/no_turbo")) is not None:  # intel_pstate
		return "off" if value == "1" else "on"
	if (value := read("/sys/devices/system/cpu/cpufreq/boost")) is not None:  # acpi-cpufreq, amd-pstate
		return "on" if value == "1" else "off"
	return None


def busy_processes(seconds: float = 1.0, threshold: float = 0.25) -> list[tuple[str, float]]:
	"""Lists Linux processes using more than threshold of a core over the sampling interval."""
	def sample() -> dict[int, tuple[str, int]]:
		output = {}
		for stat_path in pathlib.Path("/proc").glob("[0-9]*/stat"):
			text = read(str(stat_path))
			if not text:
				continue
			# Process names sit in parentheses and may themselves contain spaces or parentheses.
			name = text[text.index("(") + 1:text.rindex(")")]
			fields = text[text.rindex(")") + 2:].split()
			output[int(stat_path.parent.name)] = (name, int(fields[11]) + int(fields[12]))  # utime + stime
		return output

	if not pathlib.Path("/proc/self/stat").exists():
		return []
	ticks = os.sysconf("SC_CLK_TCK")
	before = sample()
	time.sleep(seconds)
	after = sample()
	current_pid = os.getpid()
	# Aggregate by executable name so multi-process programs report a single total.
	by_name: dict[str, float] = {}
	for pid, (name, total_ticks) in after.items():
		if pid != current_pid and pid in before:
			by_name[name] = by_name.get(name, 0.0) + (total_ticks - before[pid][1]) / ticks / seconds
	return sorted(((name, round(share, 2)) for name, share in by_name.items() if share > threshold), key=lambda item: -item[1])


def machine_warnings(metadata: dict, pinned_cpus: set[int] | None) -> list[str]:
	"""Returns machine configuration warnings and remediation commands that affect timing stability.

	Most of these settings reset on reboot, so they are checked on every run.
	"""
	warnings = []
	if pinned_cpus:
		cpus = sorted(pinned_cpus)
	else:
		cpus = [int(path.name.removeprefix("cpu")) for path in pathlib.Path("/sys/devices/system/cpu").glob("cpu[0-9]*")]
	governors = {
		governor
		for cpu in cpus
		if (governor := read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")) is not None
	}
	if governors - {"performance"}:
		warnings.append(
			f"CPU governor is {'/'.join(sorted(governors))}, not performance; "
			"fix: sudo cpupower frequency-set -g performance"
		)
	if metadata["cpu_turbo"] == "on":
		if pathlib.Path("/sys/devices/system/cpu/intel_pstate/no_turbo").exists():
			fix = "echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo"
		else:
			fix = "echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost"
		warnings.append(f"CPU turbo is on, so clocks follow temperature; fix: {fix}")
	for card, entry in metadata["gpu_clocks_before"].items():
		if not isinstance(entry, dict):
			continue
		lo, hi = entry.get("gt_min_freq_mhz"), entry.get("gt_max_freq_mhz")  # i915
		if lo and hi and lo != hi:
			warnings.append(
				f"{card} GPU clock is unlocked ({lo}-{hi} MHz); "
				f"fix: echo {hi} | sudo tee /sys/class/drm/{card}/gt_min_freq_mhz"
			)
		for key, value in entry.items():  # xe
			if key.endswith("_min_freq") and value != entry.get(key.replace("_min_", "_max_")):
				gt = key.removesuffix("_min_freq")
				warnings.append(
					f"{card} {gt} GPU clock is unlocked ({value}-{entry.get(gt + '_max_freq')} MHz); "
					f"fix: write the max into /sys/class/drm/{card}/device/tile0/{gt}/freq0/min_freq"
				)
		level = entry.get("power_dpm_force_performance_level")  # amdgpu
		if level and level not in ("high", "manual", "profile_peak", "profile_standard"):
			warnings.append(
				f"{card} GPU clock follows load (power_dpm_force_performance_level={level}); "
				f"fix: echo profile_standard | sudo tee /sys/class/drm/{card}/device/power_dpm_force_performance_level"
			)
	for name, share in metadata["busy_processes"]:
		fix = " (balooctl6 disable)" if name.startswith("baloo") else ""
		warnings.append(f"'{name}' is using {share:.0%} of a core{fix}")
	return warnings


def parse_cpus(text: str) -> set[int]:
	"""Parses a comma-separated list of CPU ids and ranges into a set of integers."""
	cpus: set[int] = set()
	for part in text.split(","):
		lo, _, hi = part.partition("-")
		cpus.update(range(int(lo), int(hi or lo) + 1))
	return cpus


def hybrid_core_types() -> dict:
	"""Lists Intel hybrid CPU core-type maps from /sys/devices/cpu_* when exposed."""
	return {
		directory.name.removeprefix("cpu_"): value
		for directory in pathlib.Path("/sys/devices").glob("cpu_*")
		if (value := read(str(directory / "cpus"))) is not None
	}


def frames_for(spec: dict, params: dict, quick: bool) -> int:
	"""Computes the frame count for one test specification and parameter set."""
	frames = spec.get("frames", 1000)
	if isinstance(frames, dict):
		lo, hi = frames.get("min", 50), frames.get("max", 1000)
		count = hi
		if "budget_param" in frames:
			count = int(frames["budget"] // max(1, int(params[frames["budget_param"]])))
		frames = max(lo, min(hi, count))
	return min(frames, 10) if quick else frames


def expand(spec: dict) -> list[dict]:
	"""Expands a test specification parameter matrix into concrete parameter dictionaries."""
	matrix = spec.get("matrix", {})
	keys = list(matrix)
	return [dict(zip(keys, combination)) for combination in itertools.product(*(matrix[key] for key in keys))]


def slug(text: str) -> str:
	"""Converts a device name into a lowercase filesystem-safe slug."""
	return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "unknown"


def discover_backends(build_directories: list[str], selected: list[str] | None) -> dict[str, pathlib.Path]:
	"""Discovers executable nab-* backends across build directories and filters by user selection."""
	bin_directories = [pathlib.Path(build_dir) / "bin" for build_dir in build_directories]
	backends: dict[str, pathlib.Path] = {}
	for bin_dir in bin_directories:
		for path in sorted(bin_dir.glob("nab-*")):
			# Skip .wasm and .js artifacts because browser builds execute via nab-<backend>-chrome.
			if not (path.is_file() and os.access(path, os.X_OK)) or path.suffix in (".wasm", ".js"):
				continue
			name = path.name.removeprefix("nab-")
			if name in backends:
				sys.exit(f"backend {name} is built in both {backends[name].parent} and {bin_dir}")
			backends[name] = path
	bin_dir_summary = ", ".join(str(directory) for directory in bin_directories)
	if selected:
		missing = [name for name in selected if name not in backends]
		if missing:
			sys.exit(f"no executable for backend(s) {missing} in {bin_dir_summary}")
		backends = {name: backends[name] for name in selected}
	if not backends:
		sys.exit(f"no backends built in {bin_dir_summary}")
	return backends


def build_job_command(
	executable: pathlib.Path,
	backend: str,
	test_name: str,
	spec: dict,
	params: dict,
	quick: bool,
	device: str | None,
	out_json: pathlib.Path,
	temporary_dir: pathlib.Path,
) -> list[str]:
	"""Constructs the command line for one benchmark process launch."""
	command = [
		str(executable),
		"--test",
		test_name,
		"--warmup",
		str(10 if quick else spec.get("warmup", 100)),
		"--frames",
		str(frames_for(spec, params, quick)),
		"--out",
		str(out_json),
	]
	for key, value in params.items():
		command += ["--param", f"{key}={value}"]
	reference_backend = spec.get("reference_backend")
	if reference_backend:
		reference_png = temporary_dir / ("ref-" + test_name + "-" + "-".join(f"{key}={value}" for key, value in params.items()) + ".png")
		if backend == reference_backend:
			reference_png.unlink(missing_ok=True)
			command += ["--dump-image", str(reference_png)]
		elif reference_png.exists():
			command += ["--reference", str(reference_png)]
	if device:
		command += ["--device", device]
	return command


def run_single_job(
	command: list[str],
	backend: str,
	test_name: str,
	params: dict,
	repeat: int,
	label: str,
	out_json: pathlib.Path,
	timeout: float,
	pinned_cpus: set[int] | None,
) -> tuple[dict, bool, bool]:
	"""Executes one benchmark process and returns (result_dict, failed, timed_out)."""
	out_json.unlink(missing_ok=True)
	try:
		process = subprocess.run(
			command,
			capture_output=True,
			text=True,
			timeout=timeout,
			preexec_fn=(lambda: os.sched_setaffinity(0, pinned_cpus)) if pinned_cpus else None,
		)
	except subprocess.TimeoutExpired:
		# Record timeouts instead of dropping them so slow configurations remain visible.
		warmup_count = command[command.index("--warmup") + 1]
		frame_count = command[command.index("--frames") + 1]
		detail = f"did not finish {warmup_count} warmup + {frame_count} frames within {timeout:g} s"
		result = {
			"backend": backend,
			"test": test_name,
			"params": {param_key: str(param_value) for param_key, param_value in params.items()},
			"status": "timeout",
			"repeat": repeat,
			"exit_code": None,
			"detail": detail,
		}
		print(f"{label}: timeout: {detail}")
		return result, True, True
	if out_json.exists():
		result = json.loads(out_json.read_text())
	else:
		result = {
			"backend": backend,
			"test": test_name,
			"params": {param_key: str(param_value) for param_key, param_value in params.items()},
			"status": "crashed",
			"detail": process.stderr.strip()[-2000:],
		}
	result["repeat"] = repeat
	result["exit_code"] = process.returncode
	status = result.get("status")
	if status == "ok":
		metrics = result["metrics"]
		print(f"{label}: cpu {metrics['cpu_ns']['median'] / 1e6:.3f} ms, gpu {metrics['gpu_ns']['median'] / 1e6:.3f} ms")
		return result, False, False
	print(f"{label}: {status}: {result.get('detail', '')}")
	return result, status not in ("unsupported",), False


def execute_matrix(
	backends: dict[str, pathlib.Path],
	specs: dict[str, dict],
	jobs: list[tuple[str, str, dict]],
	repeats: int,
	arguments: argparse.Namespace,
	pinned_cpus: set[int] | None,
) -> tuple[list[dict], int]:
	"""Runs every benchmark job across repeats and returns collected run dictionaries and failure count."""
	total = len(jobs) * repeats
	runs: list[dict] = []
	failures = 0
	completed = 0
	timed_out: set[tuple] = set()  # configurations skipped after timing out once
	with tempfile.TemporaryDirectory(prefix="nab-") as temporary_root:
		temporary_dir = pathlib.Path(temporary_root)
		out_json = temporary_dir / "run.json"
		for repeat in range(repeats):
			for backend, test_name, params in jobs:
				command = build_job_command(
					backends[backend],
					backend,
					test_name,
					specs[test_name],
					params,
					arguments.quick,
					arguments.device,
					out_json,
					temporary_dir,
				)
				completed += 1
				label = f"[{completed}/{total}] {backend} {test_name} " + " ".join(f"{key}={value}" for key, value in params.items())
				key = (backend, test_name, tuple(params.items()))
				if key in timed_out:
					print(f"{label}: skipped, timed out in an earlier repeat")
					continue
				result, failed, hit_timeout = run_single_job(
					command,
					backend,
					test_name,
					params,
					repeat,
					label,
					out_json,
					arguments.timeout,
					pinned_cpus,
				)
				if hit_timeout:
					timed_out.add(key)
				if failed:
					failures += 1
				runs.append(result)
	return runs, failures


def parse_arguments() -> argparse.Namespace:
	"""Parses command-line flags for the benchmark matrix runner."""
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument(
		"--build",
		nargs="+",
		default=[str(ROOT / "build")],
		help="CMake build directories whose bin/nab-* are run (default: build); a backend built in more than one is an error",
	)
	parser.add_argument("--backends", nargs="*", help="backend names (default: every bin/nab-*)")
	parser.add_argument("--tests", nargs="*", help="test names (default: every tests/*.json)")
	parser.add_argument("--repeats", type=int, default=3, help="process launches per configuration (default 3)")
	parser.add_argument("--device", help="substring of the GPU name to run on")
	parser.add_argument("--quick", action="store_true", help="10 frames, 1 repeat: check that everything runs")
	parser.add_argument("--out", help="output file (default results/<device>/<timestamp>.json)")
	parser.add_argument(
		"--cpus",
		help="pin every benchmark process to these CPUs, e.g. '2' or '2,3' (Linux). "
		"Needed on hybrid CPUs, where the scheduler otherwise moves the thread between "
		"performance and efficiency cores mid-run",
	)
	parser.add_argument(
		"--timeout",
		type=float,
		default=600,
		help="seconds one process may run before it is killed and recorded as status 'timeout'; "
		"later repeats of that configuration are skipped (default 600)",
	)
	parser.add_argument(
		"--allow-noisy",
		action="store_true",
		help="run even when the machine isn't set up for stable timings (turbo, unlocked clocks, busy processes); "
		"the warnings are recorded in the results",
	)
	return parser.parse_args()


def main() -> int:
	"""CLI entry point for running the benchmark matrix and writing results JSON."""
	arguments = parse_arguments()
	backends = discover_backends(arguments.build, arguments.backends)
	specs = {path.stem: json.loads(path.read_text()) for path in sorted((ROOT / "tests").glob("*.json"))}
	if arguments.tests:
		specs = {test_name: specs[test_name] for test_name in arguments.tests}

	repeats = 1 if arguments.quick else arguments.repeats
	# Run reference_backend first so peer backends can verify against its rendered image.
	def ordered(spec: dict) -> list[str]:
		reference = spec.get("reference_backend")
		return sorted(backends, key=lambda backend: backend != reference) if reference else list(backends)

	jobs = [(backend, name, params) for name, spec in specs.items() for params in expand(spec) for backend in ordered(spec)]
	total = len(jobs) * repeats
	print(f"{len(backends)} backend(s), {len(specs)} test(s), {len(jobs)} configurations x {repeats} repeats = {total} runs")

	started = datetime.datetime.now(datetime.timezone.utc)
	metadata = {
		"schema": 1,
		"started": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
		"quick": arguments.quick,
		"repeats": repeats,
		"timeout_s": arguments.timeout,
		"repo": repo_state(),
		"host": {"platform": platform.platform(), "python": platform.python_version()},
		"gpu_clocks_before": gpu_clock_state(),
		"cpu_affinity": arguments.cpus,
		"cpu_core_types": hybrid_core_types(),
		"cpu_governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
		"cpu_turbo": turbo_state(),
		"busy_processes": busy_processes(),
	}
	pinned_cpus = parse_cpus(arguments.cpus) if arguments.cpus else None
	if pinned_cpus is None and len(metadata["cpu_core_types"]) > 1:
		print(f"warning: hybrid CPU ({metadata['cpu_core_types']}) and no --cpus; CPU timings will be noisy", file=sys.stderr)
	metadata["machine_warnings"] = [] if arguments.quick else machine_warnings(metadata, pinned_cpus)
	for warning in metadata["machine_warnings"]:
		print(f"warning: {warning}", file=sys.stderr)
	if metadata["machine_warnings"] and not arguments.allow_noisy:
		sys.exit("the machine isn't set up for stable timings (see above); fix it, or pass --allow-noisy to run anyway")
	if metadata["repo"]["dirty"]:
		print("warning: the repository has uncommitted changes; results will be marked dirty", file=sys.stderr)

	runs, failures = execute_matrix(backends, specs, jobs, repeats, arguments, pinned_cpus)
	metadata["finished"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
	metadata["gpu_clocks_after"] = gpu_clock_state()

	devices = sorted({run["device"]["name"] for run in runs if run.get("device", {}).get("name")})
	if arguments.out:
		output_path = pathlib.Path(arguments.out)
	else:
		device_slug = slug(devices[0] if devices else "unknown")
		suffix = "-quick" if arguments.quick else ""
		output_path = ROOT / "results" / device_slug / (started.strftime("%Y%m%dT%H%M%SZ") + suffix + ".json")
	output_path.parent.mkdir(parents=True, exist_ok=True)
	output_path.write_text(json.dumps({"meta": metadata, "runs": runs}, indent=1) + "\n")
	print(f"wrote {output_path} ({len(runs)} runs, {failures} failed)")
	return 1 if failures else 0


if __name__ == "__main__":
	sys.exit(main())
