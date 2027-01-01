"""Repeat report calculations in disposable directories. No inference or downloads."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from restore import ROOT, restore


def compare(x, y, path=""):
    if isinstance(x, dict) and isinstance(y, dict):
        if x.keys() != y.keys():
            raise ValueError(f"{path} keys differ: {x.keys() ^ y.keys()}")
        for name in x:
            if name != "elapsed_s":
                compare(x[name], y[name], f"{path}/{name}")
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i, (a, b) in enumerate(zip(x, y)):
            compare(a, b, f"{path}[{i}]")
    elif isinstance(x, (float, int)) and isinstance(y, (float, int)):
        if not math.isclose(x, y, rel_tol=1e-5, abs_tol=2e-6):
            raise ValueError(f"{path} differs: {x} vs {y}")
    elif x != y:
        raise ValueError(f"{path} differs: {str(x)[:100]} vs {str(y)[:100]}")


def verify(folder, ref, name):
    compare(json.loads((folder / name).read_bytes()), json.loads((ref / name).read_bytes()), name)
    print(f"Recomputed {name}", flush=True)


def run(folder, *args):
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(folder / "cache"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-B", *args], cwd=folder, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8")
    if result.returncode:
        print(result.stdout[-3000:], file=sys.stderr)
        result.check_returncode()


def chinese(tmp):
    src = ROOT / "experiments_nlp_bridge"
    work = tmp / src.name
    for d in ("src", "data", "configs", "results"):
        shutil.copytree(src / d, work / d, ignore=shutil.ignore_patterns("__pycache__", "cache"))
    for args, target in [
        (["-c", "import sys; sys.path.insert(0, 'src'); import behavior; behavior.generate()"],
         "results/behavior.json"),
        (["src/history_analysis.py"], "results/history/analysis.json"),
        (["src/history_alignment_analysis.py"], "results/history/alignment.json"),
    ]:
        (work / target).unlink()
        run(work, *args)
        verify(work, src, target)


def numeric(tmp, archive):
    src = ROOT / "experiments_phase1"
    work = tmp / src.name
    for d in ("src", "configs", "analysis"):
        shutil.copytree(src / d, work / d, ignore=shutil.ignore_patterns("*.npz", "__pycache__"))
    for d in ("figures", "reports", "logs"):
        (work / d).mkdir()
    restore(archive, tmp)
    for key in ("e2", "e3", "e4", "branchA"):
        target = f"analysis/{key}_summary.json"
        (work / target).unlink()
        args = ["eval_branchA.py", "--mode", "report"] if key == "branchA" else [f"report_{key}.py"]
        run(work, "src/start.py", *args)
        verify(work, src, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, help="Also check Phase I from phase1-analysis-v1.zip")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        chinese(Path(directory))
        if args.analysis:
            numeric(Path(directory), args.analysis.resolve())
