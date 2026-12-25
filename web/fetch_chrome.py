#!/usr/bin/env python3
"""Downloads the pinned Chrome for Testing build that web/run.py uses.

Chrome for Testing is Google's versioned, non-updating Chrome build for automation so every machine runs browser rows on the same build.
Downloads are unpacked into ~/.cache/nab/chrome/<version>/ where web/run.py looks for them.

Usage: python3 web/fetch_chrome.py [--latest-stable]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import platform
import sys
import urllib.request
import zipfile

PIN = pathlib.Path(__file__).resolve().parent / "chrome-version.txt"
CACHE = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "nab" / "chrome"
INDEX = "https://googlechromelabs.github.io/chrome-for-testing/"


def cft_platform() -> str | None:
	"""Returns the Chrome for Testing platform identifier for the current host, or None when it has no build."""
	machine = platform.machine().lower()
	if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
		return "linux64"
	if sys.platform == "darwin":
		return "mac-arm64" if machine == "arm64" else "mac-x64"
	if sys.platform == "win32":
		return "win64"
	return None


def fetch_json(name: str) -> dict:
	"""Fetches and parses a JSON metadata document from the Chrome for Testing index."""
	with urllib.request.urlopen(INDEX + name, timeout=60) as response:
		return json.load(response)


def chrome_binary_path(destination: pathlib.Path, platform_name: str) -> pathlib.Path:
	"""Returns the Chrome executable path inside an unpacked destination directory."""
	if platform_name.startswith("mac"):
		return destination / f"chrome-{platform_name}" / "Google Chrome for Testing.app" / "Contents" / "MacOS" / "Google Chrome for Testing"
	executable_name = "chrome.exe" if platform_name == "win64" else "chrome"
	return destination / f"chrome-{platform_name}" / executable_name


def pinned_binary() -> pathlib.Path | None:
	"""Returns the downloaded pinned Chrome executable, or None when it is missing or has no build for this host."""
	platform_name = cft_platform()
	if platform_name is None:
		return None
	binary = chrome_binary_path(CACHE / PIN.read_text().strip(), platform_name)
	return binary if binary.exists() else None


def main() -> int:
	"""CLI entry point for pinning and downloading Chrome for Testing."""
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--latest-stable", action="store_true", help="pin the current Stable release first")
	arguments = parser.parse_args()

	if arguments.latest_stable:
		version = fetch_json("last-known-good-versions.json")["channels"]["Stable"]["version"]
		PIN.write_text(version + "\n")
		print(f"pinned Chrome for Testing {version} in {PIN}")
	if binary := pinned_binary():
		print(binary)
		return 0

	version = PIN.read_text().strip()
	platform_name = cft_platform()
	if platform_name is None:
		sys.exit(f"Chrome for Testing has no build for {sys.platform}/{platform.machine()}")
	destination = CACHE / version
	versions = fetch_json("known-good-versions-with-downloads.json")["versions"]
	entry = next((item for item in versions if item["version"] == version), None)
	if entry is None:
		sys.exit(f"Chrome for Testing has no version {version}")
	url = next((download["url"] for download in entry["downloads"].get("chrome", []) if download["platform"] == platform_name), None)
	if url is None:
		sys.exit(f"Chrome for Testing {version} has no {platform_name} build")
	print(f"downloading {url}", file=sys.stderr)
	with urllib.request.urlopen(url, timeout=600) as response:
		data = response.read()
	destination.mkdir(parents=True, exist_ok=True)
	with zipfile.ZipFile(io.BytesIO(data)) as archive:
		for info in archive.infolist():
			archive.extract(info, destination)
			mode = info.external_attr >> 16
			if mode:
				os.chmod(destination / info.filename, mode)
	print(chrome_binary_path(destination, platform_name))
	return 0


if __name__ == "__main__":
	sys.exit(main())
