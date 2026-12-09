#!/usr/bin/env python3
"""Downloads the pinned Chrome for Testing build that web/run.py uses.

    web/fetch_chrome.py                 # the version in web/chrome-version.txt
    web/fetch_chrome.py --latest-stable # pin the current Stable release, then fetch it

Chrome for Testing is Google's versioned, non-updating Chrome for automation, so every machine runs
the browser rows on the same build. It goes to ~/.cache/nab/chrome/<version>/, where run.py looks.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path

PIN = Path(__file__).resolve().parent / "chrome-version.txt"
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nab" / "chrome"
INDEX = "https://googlechromelabs.github.io/chrome-for-testing/"


def cft_platform() -> str:
    machine = platform.machine().lower()
    if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
        return "linux64"
    if sys.platform == "darwin":
        return "mac-arm64" if machine == "arm64" else "mac-x64"
    if sys.platform == "win32":
        return "win64"
    sys.exit(f"Chrome for Testing has no build for {sys.platform}/{machine}")


def fetch_json(name: str) -> dict:
    with urllib.request.urlopen(INDEX + name, timeout=60) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latest-stable", action="store_true", help="pin the current Stable release first")
    args = ap.parse_args()

    if args.latest_stable:
        version = fetch_json("last-known-good-versions.json")["channels"]["Stable"]["version"]
        PIN.write_text(version + "\n")
        print(f"pinned Chrome for Testing {version} in {PIN}")
    version = PIN.read_text().strip()
    plat = cft_platform()
    dest = CACHE / version
    binary = dest / f"chrome-{plat}" / ("chrome.exe" if plat == "win64" else "chrome")
    if plat.startswith("mac"):
        binary = dest / f"chrome-{plat}" / "Google Chrome for Testing.app" / "Contents" / "MacOS" / "Google Chrome for Testing"
    if binary.exists():
        print(binary)
        return 0

    versions = fetch_json("known-good-versions-with-downloads.json")["versions"]
    entry = next((v for v in versions if v["version"] == version), None)
    if entry is None:
        sys.exit(f"Chrome for Testing has no version {version}")
    url = next((d["url"] for d in entry["downloads"].get("chrome", []) if d["platform"] == plat), None)
    if url is None:
        sys.exit(f"Chrome for Testing {version} has no {plat} build")
    print(f"downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=600) as r:
        data = r.read()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            z.extract(info, dest)
            mode = info.external_attr >> 16
            if mode:
                os.chmod(dest / info.filename, mode)
    print(binary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
