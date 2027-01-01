"""Verify local release ZIPs. Restore only named, hash-pinned files, never overwrite."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def index():
    raw = json.loads((DOC / "phase1-analysis.json").read_bytes())
    yield raw["archive"], raw["sha256"], raw["files"]
    locks = ROOT / "experiments_phase1/analysis/phase1_final_manifest.json"
    models = json.loads(locks.read_bytes())["models"]
    for line in (DOC / "checkpoints.sha256").read_text().splitlines():
        sha, name = line.split()
        family = name.removeprefix("phase1-").removesuffix(".zip")
        files = {f"experiments_phase1/artifacts/{family}-{m['seed']}-B/last.pt": m["sha256"]
                 for m in models if m["env"] == family}
        if len(files) != 3:
            raise ValueError(f"Unexpected model family {family}")
        yield name, sha, files


def restore(archive, dest=None):
    entries = {name: (sha, files) for name, sha, files in index()}
    if archive.name not in entries:
        raise ValueError(f"Unknown archive {archive.name}")
    expected, files = entries[archive.name]
    if digest(archive) != expected:
        raise ValueError(f"Archive checksum mismatch for {archive.name}")
    if dest is not None:
        dest = dest.resolve()
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(files):
            raise ValueError("Unexpected, missing or duplicate archive entries")
        for name, sha in files.items():
            if hashlib.sha256(z.read(name)).hexdigest() != sha:
                raise ValueError(f"Bad member {name}")
            if dest is None:
                continue
            path = dest / PurePosixPath(name)
            if not path.resolve().is_relative_to(dest):
                raise ValueError(f"Unsafe path {name}")
            if path.exists() and digest(path) != sha:
                raise FileExistsError(f"Will not overwrite {path}")
        if dest is not None:
            for name in files:
                path = dest / PurePosixPath(name)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as f, z.open(name) as source:
                        import shutil
                        shutil.copyfileobj(source, f)
                if digest(path) != files[name]:
                    raise OSError(f"Restore failed for {name}")
    print(f"{archive.name}: {len(files)} verified", "and restored" if dest else "", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--dest", type=Path, default=ROOT)
    args = parser.parse_args()
    for file in args.archives:
        restore(file, None if args.check_only else args.dest)
