"""Run 16 CPU queries per seed and compare with stored Wide, ID, J=8 predictions."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import os
import sys
from zipfile import ZipFile

import numpy as np


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=root, help="Checkout or prepared evaluation root")
    opt = parser.parse_args()
    archive = opt.analysis.resolve()
    expected = json.loads((root / "docs/phase1-analysis.json").read_bytes())
    if digest(archive) != expected["sha256"]:
        raise ValueError("Unrecognized analysis ZIP")
    locks = json.loads((root / "experiments_phase2/protocol.json").read_bytes())["weights"]
    phase = opt.root.resolve() / "experiments_phase1"
    sys.path.insert(0, str(phase / "src"))
    os.chdir(phase)
    import eval_sets
    import many
    import net
    many.compute("cpu", 2)
    h, y, _, _ = eval_sets.riskset("cont", 8)
    with ZipFile(archive) as z:
        for seed, sha in locks.items():
            ck = phase / f"artifacts/cont-{seed}-B/last.pt"
            if digest(ck) != sha:
                raise ValueError(f"Checkpoint mismatch: {ck}")
            model = net.loadnet(ck)
            pred = net.predict(model, h[:16], y[:16])
            with np.load(io.BytesIO(z.read(f"experiments_phase1/analysis/e2/cont-{seed}/cont_8.npz"))) as ref:
                target = ref["pred"][:16]
            np.testing.assert_allclose(pred, target, rtol=0, atol=2e-4)
            print(f"cont-{seed} max absolute difference: {np.max(abs(pred-target)):.8g}")


if __name__ == "__main__":
    main()
