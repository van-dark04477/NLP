"""Reproduce the pinned local cache. Downloads only the requested candidates."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fetch(url, path, expected):
    if not path.exists():
        tmp = path.with_name(path.name + ".partial")
        subprocess.run(["curl.exe", "-fL", "--retry", "4", "-C", "-", "-o", str(tmp), url], check=True)
    else:
        tmp = path
    with tmp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {tmp}")
    if path != tmp:
        tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, choices=range(5), nargs="+")
    p.add_argument("--cache", type=Path, default=ROOT.parent / "tmp/lm-large")
    p.add_argument("--tokenizers-only", action="store_true")
    args = p.parse_args()
    meta = json.loads((ROOT / "configs/models.json").read_bytes())
    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    if not args.tokenizers_only:
        for item in meta["binaries"]:
            file = cache / item["url"].split("/")[-1]
            fetch(item["url"], file, item["sha256"])
            with zipfile.ZipFile(file) as z:
                z.extractall(cache / "cuda13")
    for index in args.indices:
        cfg = meta["models"][index]
        for f, h in cfg["files"].items():
            url = f"https://huggingface.co/{cfg['original']}/resolve/{cfg['revision']}/{f}"
            fetch(url, cache / f"{index}-{f}", h)
        if not args.tokenizers_only:
            url = f"https://huggingface.co/{cfg['weights_repo']}/resolve/{cfg['weights_rev']}/{cfg['file']}"
            fetch(url, cache / cfg["file"], cfg["sha256"])


if __name__ == "__main__":
    main()
