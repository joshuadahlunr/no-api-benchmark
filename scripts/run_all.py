#!/usr/bin/env python3
"""Run the benchmark matrix and collect every result into one JSON file.

    scripts/run_all.py                         # every backend in build/bin, every test in tests/
    scripts/run_all.py --backends vulkan --tests drawcalls --repeats 5
    scripts/run_all.py --quick                 # few frames, to check that everything runs
    scripts/run_all.py --build build build-ablations   # add the no-api ablation rows (NAB_NOAPI_ABLATIONS=ON)

Each (backend, parameter set) is run in its own process, --repeats times. Repeats go round-robin
over the whole matrix rather than back to back, so slow drift (thermals, background load) spreads
over every configuration instead of landing on one. Output goes to
results/<device>/<UTC timestamp>.json along with the state of the machine and the repository.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATUS_EXIT = {0: "ok", 2: "verify_failed", 3: "unsupported"}


def git(*args: str, cwd: Path = ROOT) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.rstrip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def patched_submodules() -> dict[str, list[str]]:
    """Submodules whose only changes are exactly their committed patches (patches/<name>-*.patch, applied by
    the build), by path. Such a tree is the pinned commit plus disclosed patches, so it is not dirty."""
    out = {}
    for path in (ROOT / "third_party").iterdir():
        patches = sorted((ROOT / "patches").glob(f"{path.name}-*.patch"))
        if not patches or not git("status", "--porcelain", "--untracked-files=no", cwd=path):
            continue
        # The working tree's diff has to be the patches' diff exactly; blob ids ("index" lines) are left out,
        # since they depend on the patch having been made against this very commit
        def hunks(text: str) -> list[str]:
            return [l for l in text.splitlines() if not l.startswith("index ")]
        actual = subprocess.run(["git", "diff"], cwd=path, capture_output=True, text=True).stdout
        if hunks(actual) == hunks("".join(p.read_text() for p in patches)):
            out[f"third_party/{path.name}"] = [p.stem.removeprefix(path.name + "-") for p in patches]
    return out


def repo_state() -> dict:
    patched = patched_submodules()
    changes = [line for line in git("status", "--porcelain", "--untracked-files=no").splitlines()
               if line[3:] not in patched]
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
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def gpu_clock_state() -> dict:
    """Whatever the platform exposes about GPU clocks, so unlocked runs can be spotted later."""
    state: dict = {}
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,clocks.gr,clocks.max.gr,clocks.mem,persistence_mode,power.limit",
                 "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
            state["nvidia_smi"] = out
        except (OSError, subprocess.TimeoutExpired):
            pass
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
        dev = card / "device"
        entry = {}
        for name in ("gt_min_freq_mhz", "gt_max_freq_mhz", "gt_boost_freq_mhz"):  # i915
            if (v := read(str(card / name))) is not None:
                entry[name] = v
        for gt in sorted((dev / "tile0").glob("gt*/freq0")) if (dev / "tile0").exists() else []:  # xe
            for name in ("min_freq", "max_freq"):
                if (v := read(str(gt / name))) is not None:
                    entry[f"{gt.parent.name}_{name}"] = v
        if (v := read(str(dev / "power_dpm_force_performance_level"))) is not None:  # amdgpu
            entry["power_dpm_force_performance_level"] = v
        if entry:
            state[card.name] = entry
    return state


def turbo_state() -> str | None:
    """'on', 'off', or None where the platform exposes no switch"""
    if (v := read("/sys/devices/system/cpu/intel_pstate/no_turbo")) is not None:  # intel_pstate
        return "off" if v == "1" else "on"
    if (v := read("/sys/devices/system/cpu/cpufreq/boost")) is not None:  # acpi-cpufreq, amd-pstate
        return "on" if v == "1" else "off"
    return None


def busy_processes(seconds: float = 1.0, threshold: float = 0.25) -> list[tuple[str, float]]:
    """Programs using more than `threshold` of a core over `seconds` (Linux): what would compete with the benchmark"""
    def sample() -> dict[int, tuple[str, int]]:
        out = {}
        for stat in Path("/proc").glob("[0-9]*/stat"):
            text = read(str(stat))
            if not text:
                continue
            # The name is in parentheses and may itself contain spaces or parentheses
            name = text[text.index("(") + 1:text.rindex(")")]
            fields = text[text.rindex(")") + 2:].split()
            out[int(stat.parent.name)] = (name, int(fields[11]) + int(fields[12]))  # utime + stime
        return out

    if not Path("/proc/self/stat").exists():
        return []
    ticks = os.sysconf("SC_CLK_TCK")
    before = sample()
    time.sleep(seconds)
    after = sample()
    me = os.getpid()
    # Summed per name, so a browser's dozen processes read as one program
    by_name: dict[str, float] = {}
    for pid, (name, t) in after.items():
        if pid != me and pid in before:
            by_name[name] = by_name.get(name, 0.0) + (t - before[pid][1]) / ticks / seconds
    return sorted(((n, round(share, 2)) for n, share in by_name.items() if share > threshold), key=lambda b: -b[1])


def machine_warnings(meta: dict, pin: set[int] | None) -> list[str]:
    """Everything about the machine that makes timings noisy, each with the command that fixes it.
    Most of these are reset by a reboot, so they are checked on every run."""
    warnings = []
    cpus = sorted(pin) if pin else [int(p.name.removeprefix("cpu")) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*")]
    governors = {g for c in cpus if (g := read(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor")) is not None}
    if governors - {"performance"}:
        warnings.append(f"CPU governor is {'/'.join(sorted(governors))}, not performance; "
                        "fix: sudo cpupower frequency-set -g performance")
    if meta["cpu_turbo"] == "on":
        fix = ("echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo"
               if Path("/sys/devices/system/cpu/intel_pstate/no_turbo").exists()
               else "echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost")
        warnings.append(f"CPU turbo is on, so clocks follow temperature; fix: {fix}")
    for card, entry in meta["gpu_clocks_before"].items():
        if not isinstance(entry, dict):
            continue
        lo, hi = entry.get("gt_min_freq_mhz"), entry.get("gt_max_freq_mhz")  # i915
        if lo and hi and lo != hi:
            warnings.append(f"{card} GPU clock is unlocked ({lo}-{hi} MHz); "
                            f"fix: echo {hi} | sudo tee /sys/class/drm/{card}/gt_min_freq_mhz")
        for key, value in entry.items():  # xe
            if key.endswith("_min_freq") and value != entry.get(key.replace("_min_", "_max_")):
                gt = key.removesuffix("_min_freq")
                warnings.append(f"{card} {gt} GPU clock is unlocked ({value}-{entry.get(gt + '_max_freq')} MHz); "
                                f"fix: write the max into /sys/class/drm/{card}/device/tile0/{gt}/freq0/min_freq")
        level = entry.get("power_dpm_force_performance_level")  # amdgpu
        if level and level not in ("high", "manual", "profile_peak", "profile_standard"):
            warnings.append(f"{card} GPU clock follows load (power_dpm_force_performance_level={level}); "
                            f"fix: echo profile_standard | sudo tee /sys/class/drm/{card}/device/power_dpm_force_performance_level")
    for name, share in meta["busy_processes"]:
        fix = " (balooctl6 disable)" if name.startswith("baloo") else ""
        warnings.append(f"'{name}' is using {share:.0%} of a core{fix}")
    return warnings


def parse_cpus(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def hybrid_core_types() -> dict:
    """Intel hybrid CPUs list their core types under /sys/devices/cpu_*; empty elsewhere"""
    return {d.name.removeprefix("cpu_"): v for d in Path("/sys/devices").glob("cpu_*")
            if (v := read(str(d / "cpus"))) is not None}


def frames_for(spec: dict, params: dict, quick: bool) -> int:
    frames = spec.get("frames", 1000)
    if isinstance(frames, dict):
        lo, hi = frames.get("min", 50), frames.get("max", 1000)
        n = hi
        if "budget_param" in frames:
            n = int(frames["budget"] // max(1, int(params[frames["budget_param"]])))
        frames = max(lo, min(hi, n))
    return min(frames, 10) if quick else frames


def expand(spec: dict) -> list[dict]:
    matrix = spec.get("matrix", {})
    keys = list(matrix)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(matrix[k] for k in keys))]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", nargs="+", default=[str(ROOT / "build")],
                    help="CMake build directories whose bin/nab-* are run (default: build); "
                         "a backend built in more than one is an error")
    ap.add_argument("--backends", nargs="*", help="backend names (default: every bin/nab-*)")
    ap.add_argument("--tests", nargs="*", help="test names (default: every tests/*.json)")
    ap.add_argument("--repeats", type=int, default=3, help="process launches per configuration (default 3)")
    ap.add_argument("--device", help="substring of the GPU name to run on")
    ap.add_argument("--quick", action="store_true", help="10 frames, 1 repeat: check that everything runs")
    ap.add_argument("--out", help="output file (default results/<device>/<timestamp>.json)")
    ap.add_argument("--cpus", help="pin every benchmark process to these CPUs, e.g. '2' or '2,3' (Linux). "
                                   "Needed on hybrid CPUs, where the scheduler otherwise moves the thread between "
                                   "performance and efficiency cores mid-run")
    ap.add_argument("--timeout", type=float, default=600,
                    help="seconds one process may run before it is killed and recorded as status 'timeout'; "
                         "later repeats of that configuration are skipped (default 600)")
    ap.add_argument("--allow-noisy", action="store_true",
                    help="run even when the machine isn't set up for stable timings (turbo, unlocked clocks, busy processes); "
                         "the warnings are recorded in the results")
    args = ap.parse_args()

    bin_dirs = [Path(b) / "bin" for b in args.build]
    backends = {}
    for bin_dir in bin_dirs:
        for p in sorted(bin_dir.glob("nab-*")):
            # A browser build's .wasm is executable too; its launcher is nab-<backend>-chrome
            if not (p.is_file() and os.access(p, os.X_OK)) or p.suffix in (".wasm", ".js"):
                continue
            name = p.name.removeprefix("nab-")
            if name in backends:
                sys.exit(f"backend {name} is built in both {backends[name].parent} and {bin_dir}")
            backends[name] = p
    bin_dir = ", ".join(str(b) for b in bin_dirs)
    if args.backends:
        missing = [b for b in args.backends if b not in backends]
        if missing:
            sys.exit(f"no executable for backend(s) {missing} in {bin_dir}")
        backends = {b: backends[b] for b in args.backends}
    if not backends:
        sys.exit(f"no backends built in {bin_dir}")

    specs = {p.stem: json.loads(p.read_text()) for p in sorted((ROOT / "tests").glob("*.json"))}
    if args.tests:
        specs = {t: specs[t] for t in args.tests}

    repeats = 1 if args.quick else args.repeats
    # Tests verified against another backend's image ("reference_backend") run that backend first in
    # each configuration, so the others can be handed the image it just rendered
    def ordered(spec):
        ref = spec.get("reference_backend")
        return sorted(backends, key=lambda b: b != ref) if ref else list(backends)
    jobs = [(backend, name, params) for name, spec in specs.items() for params in expand(spec) for backend in ordered(spec)]
    total = len(jobs) * repeats
    print(f"{len(backends)} backend(s), {len(specs)} test(s), {len(jobs)} configurations x {repeats} repeats = {total} runs")

    started = dt.datetime.now(dt.timezone.utc)
    meta = {
        "schema": 1,
        "started": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quick": args.quick,
        "repeats": repeats,
        "timeout_s": args.timeout,
        "repo": repo_state(),
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "gpu_clocks_before": gpu_clock_state(),
        "cpu_affinity": args.cpus,
        "cpu_core_types": hybrid_core_types(),
        "cpu_governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "cpu_turbo": turbo_state(),
        "busy_processes": busy_processes(),
    }
    pin = parse_cpus(args.cpus) if args.cpus else None
    if pin is None and len(meta["cpu_core_types"]) > 1:
        print(f"warning: hybrid CPU ({meta['cpu_core_types']}) and no --cpus; CPU timings will be noisy",
              file=sys.stderr)
    meta["machine_warnings"] = [] if args.quick else machine_warnings(meta, pin)
    for warning in meta["machine_warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    if meta["machine_warnings"] and not args.allow_noisy:
        sys.exit("the machine isn't set up for stable timings (see above); fix it, or pass --allow-noisy to run anyway")
    if meta["repo"]["dirty"]:
        print("warning: the repository has uncommitted changes; results will be marked dirty", file=sys.stderr)

    runs, failures, done = [], 0, 0
    timed_out: set[tuple] = set()  # configurations not run again after timing out once
    with tempfile.TemporaryDirectory(prefix="nab-") as tmp:
        out_json = Path(tmp) / "run.json"
        for repeat in range(repeats):
            for backend, name, params in jobs:
                spec = specs[name]
                cmd = [str(backends[backend]), "--test", name,
                       "--warmup", str(10 if args.quick else spec.get("warmup", 100)),
                       "--frames", str(frames_for(spec, params, args.quick)),
                       "--out", str(out_json)]
                for k, v in params.items():
                    cmd += ["--param", f"{k}={v}"]
                ref_backend = spec.get("reference_backend")
                if ref_backend:
                    ref_png = Path(tmp) / ("ref-" + name + "-" + "-".join(f"{k}={v}" for k, v in params.items()) + ".png")
                    if backend == ref_backend:
                        ref_png.unlink(missing_ok=True)
                        cmd += ["--dump-image", str(ref_png)]
                    elif ref_png.exists():
                        cmd += ["--reference", str(ref_png)]
                    # without it (reference backend not run, or failed), the test falls back on its committed reference
                if args.device:
                    cmd += ["--device", args.device]
                done += 1
                label = f"[{done}/{total}] {backend} {name} " + " ".join(f"{k}={v}" for k, v in params.items())
                key = (backend, name, tuple(params.items()))
                if key in timed_out:
                    print(f"{label}: skipped, timed out in an earlier repeat")
                    continue
                out_json.unlink(missing_ok=True)
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout,
                                          preexec_fn=(lambda: os.sched_setaffinity(0, pin)) if pin else None)
                except subprocess.TimeoutExpired:
                    # Recorded rather than dropped, so a configuration too slow to finish shows up in the results
                    timed_out.add(key)
                    runs.append({"backend": backend, "test": name, "params": {k: str(v) for k, v in params.items()},
                                 "status": "timeout", "repeat": repeat, "exit_code": None,
                                 "detail": f"did not finish {cmd[cmd.index('--warmup') + 1]} warmup + "
                                           f"{cmd[cmd.index('--frames') + 1]} frames within {args.timeout:g} s"})
                    print(f"{label}: timeout: {runs[-1]['detail']}")
                    failures += 1
                    continue
                if out_json.exists():
                    result = json.loads(out_json.read_text())
                else:
                    result = {"backend": backend, "test": name, "params": {k: str(v) for k, v in params.items()},
                              "status": "crashed", "detail": proc.stderr.strip()[-2000:]}
                result["repeat"] = repeat
                result["exit_code"] = proc.returncode
                runs.append(result)
                status = result.get("status")
                if status == "ok":
                    m = result["metrics"]
                    print(f"{label}: cpu {m['cpu_ns']['median'] / 1e6:.3f} ms, gpu {m['gpu_ns']['median'] / 1e6:.3f} ms")
                else:
                    print(f"{label}: {status}: {result.get('detail', '')}")
                    if status not in ("unsupported",):
                        failures += 1

    meta["finished"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta["gpu_clocks_after"] = gpu_clock_state()

    devices = sorted({r["device"]["name"] for r in runs if r.get("device", {}).get("name")})
    out = Path(args.out) if args.out else (
        ROOT / "results" / slug(devices[0] if devices else "unknown")
        / (started.strftime("%Y%m%dT%H%M%SZ") + ("-quick" if args.quick else "") + ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "runs": runs}, indent=1) + "\n")
    print(f"wrote {out} ({len(runs)} runs, {failures} failed)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
