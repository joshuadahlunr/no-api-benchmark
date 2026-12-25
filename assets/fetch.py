#!/usr/bin/env python3
"""Downloads large-workload assets into assets/data/ and verifies them against manifest.json.

Nothing here is committed because each asset comes from its own pinned upstream under its own licence listed in manifest.json.
Every downloaded file is checked against the SHA-256 recorded when it was pinned so a run only ever sees the exact bytes the results were produced with.
Files already present with the right hash are not downloaded again.

Usage: python3 assets/fetch.py [--list] [asset...]
"""
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"


def sha256(path: pathlib.Path) -> str:
	"""Computes the hexadecimal SHA-256 digest of a file."""
	hasher = hashlib.sha256()
	with path.open("rb") as handle:
		for block in iter(lambda: handle.read(1 << 20), b""):
			hasher.update(block)
	return hasher.hexdigest()


def fetch_file(name: str, asset: dict, relative_path: str, digest: str) -> bool:
	"""Downloads one asset file if missing or mismatched and verifies its SHA-256 digest."""
	destination = DATA / name / relative_path
	if destination.exists() and sha256(destination) == digest:
		return True
	# Git LFS files live on a separate host because the plain URL returns a pointer.
	base_url = asset["lfs_base_url"] if relative_path in asset.get("lfs", ()) else asset["base_url"]
	url = base_url.rstrip("/") + "/" + relative_path
	destination.parent.mkdir(parents=True, exist_ok=True)
	part_path = destination.with_suffix(destination.suffix + ".part")
	print(f"{name}: {relative_path}", flush=True)
	with urllib.request.urlopen(url) as response, part_path.open("wb") as handle:
		while block := response.read(1 << 20):
			handle.write(block)
	actual_digest = sha256(part_path)
	if actual_digest != digest:
		part_path.unlink()
		print(f"{name}: {relative_path}: SHA-256 {actual_digest}, expected {digest}", file=sys.stderr)
		return False
	part_path.replace(destination)
	return True


def fetch(assets: dict[str, dict]) -> bool:
	"""Downloads and verifies every file of the given assets through one shared worker pool."""
	jobs = [(name, asset, *item) for name, asset in assets.items() for item in sorted(asset["files"].items())]
	with concurrent.futures.ThreadPoolExecutor(8) as pool:
		return all(list(pool.map(lambda job: fetch_file(*job), jobs)))


def main() -> int:
	"""CLI entry point for listing or downloading and verifying benchmark assets."""
	manifest = json.loads((HERE / "manifest.json").read_text())
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("assets", nargs="*", help=f"which assets (default: all of {', '.join(manifest)})")
	parser.add_argument("--list", action="store_true", help="list the assets and their licences")
	arguments = parser.parse_args()
	if arguments.list:
		for name, asset in manifest.items():
			print(f"{name}: {len(asset['files'])} files, {asset['source']} ({asset['license']})")
		return 0
	unknown = [name for name in arguments.assets if name not in manifest]
	if unknown:
		sys.exit(f"unknown asset(s) {unknown}; known: {', '.join(manifest)}")
	all_verified = fetch({name: manifest[name] for name in (arguments.assets or manifest)})
	print("all assets present and verified" if all_verified else "some files failed verification", file=sys.stderr)
	return 0 if all_verified else 1


if __name__ == "__main__":
	sys.exit(main())
