"""Check the frozen evidence locally. Never downloads a model or writes to a result folder."""
import argparse
import subprocess
import sys

from paper_figures import data as d
from restore import digest


def matching(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def verify_zh():
    root = d.ZH
    for name in ["freeze", "history_freeze", "history_alignment"]:
        for k, sha in d.load(root / f"configs/{name}.json")["sha256"].items():
            matching(root / k.replace("\\", "/"), sha)
    count = 0
    for name, key, data, code in [
        ("", "base", "eval", "run"), ("", "instruct", "eval", "run"),
        ("", "instruct_chat", "eval", "run"),
        ("history", "base", "history", "history_run"),
        ("history", "instruct", "history", "history_run"),
        ("history", "instruct_chat", "history", "history_run"),
        ("history", "base_aligned", "history_alignment", "history_run"),
        ("history", "instruct_aligned", "history_alignment", "history_run"),
        ("history", "instruct_aligned_chat", "history_alignment", "history_run"),
    ]:
        folder = root / "results" / name
        meta = d.load(folder / (key + "_run.json"))
        spec = d.load(root / ("configs/" + key.split("_")[0] + "_model.json"))
        assert (spec["repo"], spec["revision"]) == (meta["model"], meta["revision"])
        matching(root / f"data/{data}.jsonl", meta["dataset_sha256"])
        matching(root / f"src/{code}.py", meta["code_sha256"])
        matching(folder / (key + ".jsonl"), meta["output_sha256"])
        n = len((folder / (key + ".jsonl")).read_bytes().splitlines())
        assert n == meta["prompts"]
        count += n
    print(f"Verified nine Qwen score files ({count:,} rows including chat controls).", flush=True)


def verify_locks():
    phase = d.I / "analysis"
    main = d.load(phase / "freeze4.json")
    matching(d.I / "configs/analysis_protocol.json", main["protocol"])
    matching(d.I / "configs/roundB.json", main["optimizer"])
    assert main["protocol"] == d.load(phase / "branch.json")["protocol_sha"]
    frozen = {**main["models"], **d.load(phase / "branchA/freeze_alt.json")["models"]}
    manifest = d.load(phase / "phase1_final_manifest.json")["models"]
    assert len(frozen) == 15 and len(manifest) == 18
    for model in manifest:
        family, seed = model["env"], model["seed"]
        key = f"{family}-{seed}"
        if family != "two":
            assert frozen[key]["sha256"] == model["sha256"]
            assert frozen[key]["steps"] == model["step"] == 12000
        if family in ("cont", "fixed", "bank", "mt"):
            assert d.load(phase / "e2" / key / "evaluation.json")["fingerprint"] == model["sha256"]
        if family == "cont":
            assert d.load(d.II / "protocol.json")["weights"][str(seed)] == model["sha256"]
        path = d.I / "artifacts" / (key+"-B") / "last.pt"
        if path.exists():
            matching(path, model["sha256"])
    files = d.load(d.ROOT / "docs/phase1-analysis.json")["files"]
    for seed, entry in d.load(phase / "locations.json").items():
        assert entry["sha"] == frozen["cont-"+seed]["sha256"]
        folder = d.I / entry["folder"].replace("\\", "/")
        assert d.load(folder / "location.json") == entry["result"]
        for n, sha in entry["frozen_files"].items():
            file = folder / n
            assert files[file.relative_to(d.ROOT).as_posix()] == sha
            if file.exists():
                matching(file, sha)
    print("Verified checkpoint manifests, calibration choices and protocol hashes.", flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="Skip the Phase II bootstrap rerun")
    opt = p.parse_args()
    d.check()
    verify_locks()
    verify_zh()
    if not opt.quick:
        for name in ("analyze", "analyze_isolation", "direction"):
            subprocess.run([sys.executable, "-B", str(d.II / f"{name}.py"), "--check"],
                           cwd=d.ROOT, check=True)
        print("Verified 190 + 574 + 36 rows from Phase II group statistics.")


if __name__ == "__main__":
    run()
