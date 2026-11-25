#!/usr/bin/env python3
"""Download the large-workload assets into assets/data/ and check them against manifest.json.

    assets/fetch.py               # every asset
    assets/fetch.py sponza        # just these
    assets/fetch.py --list

Nothing here is committed: each asset comes from its own pinned upstream, under its own licence
(listed in manifest.json), and every file is checked against the SHA-256 recorded when it was pinned,
so a run can only ever see the exact bytes the results were produced with. Files already present with
the right hash are not downloaded again.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str, asset: dict) -> bool:
    ok = True
    for rel, digest in sorted(asset["files"].items()):
        dest = DATA / name / rel
        if dest.exists() and sha256(dest) == digest:
            continue
        url = asset["base_url"].rstrip("/") + "/" + rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        print(f"{name}: {rel}", flush=True)
        with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        got = sha256(tmp)
        if got != digest:
            tmp.unlink()
            print(f"{name}: {rel}: SHA-256 {got}, expected {digest}", file=sys.stderr)
            ok = False
            continue
        tmp.replace(dest)
    return ok


def main() -> int:
    manifest = json.loads((HERE / "manifest.json").read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("assets", nargs="*", help=f"which assets (default: all of {', '.join(manifest)})")
    ap.add_argument("--list", action="store_true", help="list the assets and their licences")
    args = ap.parse_args()
    if args.list:
        for name, a in manifest.items():
            print(f"{name}: {len(a['files'])} files, {a['source']} ({a['license']})")
        return 0
    unknown = [a for a in args.assets if a not in manifest]
    if unknown:
        sys.exit(f"unknown asset(s) {unknown}; known: {', '.join(manifest)}")
    ok = all([fetch(name, manifest[name]) for name in (args.assets or manifest)])
    print("all assets present and verified" if ok else "some files failed verification", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
