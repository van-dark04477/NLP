"""Published estimands. All paths start at this checkout, independently of cwd."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[2]
I = ROOT / "experiments_phase1"
II = ROOT / "experiments_phase2"
ZH = ROOT / "experiments_nlp_bridge"
SEEDS = (137, 419, 827)


def load(path):
    return json.loads(path.read_bytes())


def rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as f:
        out = {}
        for row in csv.DictReader(f):
            key = tuple(row.pop(c) for c in columns.split())
            if key in out:
                raise ValueError(f"Duplicate key {key} in {path}")
            out[key] = {k: float(v) for k, v in row.items() if v}
    return out


risk, kv, decomp, layout = [load(I / f"analysis/{k}_summary.json") for k in ("e2", "e3", "e4", "branchA")]
main = rows(II / "results/summary.csv", "domain metric")
iso = rows(II / "results/isolation/summary.csv", "model window metric")
angle = rows(II / "results/direction/summary.csv", "window radius measure kind")
controls = load(II / "protocol.json")["confirmatory"]
zh = load(ZH / "results/history/analysis.json")
align = load(ZH / "results/history/alignment.json")["models"]
behavior = load(ZH / "results/behavior.json")
models = ("base", "instruct")


def condition(model, task, shots):
    return zh[task]["models"][model]["conditions"][f"clean_{shots}"]


def accuracy_rows():
    for t, j, label in (("single", 5, "Single, 5"), ("single", 10, "Single, 10"),
                        ("pair", 5, "Paired, 5"), ("pair", 10, "Paired, 10")):
        c = [condition(m, t, j) for m in models]
        yield label, c[0]["n"], [item["acc"][0] for item in c]
    for key, label, n in (("aligned", "Aligned, 5", 384), ("aligned_positive", "Same code", 192),
                           ("aligned_negative", "Opposite codes", 192)):
        yield label, n, [align[m][key][0] for m in models]


def recovery(domain, key):
    return kv["results"][domain]["rel_ci"][key]


def donor(key, side="a"):
    return kv["results"]["cont"]["ci"][f"{key}__mse_{side}"][0]


def error(domain, j, key):
    return decomp["summary"][domain][str(j)][key][0]


def iso_row(model, metric="private.delta_mse", window="turned"):
    return iso[model, window, metric]


def seeds(row):
    return [row[f"seed{s}"] for s in SEEDS] + [row["estimate"]]


def check():
    """Check the precise cells used in text as well as the denominators of the tables."""
    if not __debug__:
        raise RuntimeError("Run the analysis with Python assertions enabled")
    assert (len(main), len(iso), len(angle)) == (190, 574, 36)
    assert [tuple(round(x*n) for x in values) for _, n, values in accuracy_rows()] == [
        (268, 286), (310, 318), (203, 196), (189, 194), (261, 255), (155, 157), (106, 98)]
    assert [round(160*condition(m, "single", 10)["fixed_letters_both"][0]) for m in models] == [150, 158]
    assert [round(96*behavior[m]["explicit"]["same_text_both_correct"][0]) for m in models] == [0, 1]
    for m in models:
        a = align[m]
        assert abs(a["aligned"][0] - (a["aligned_positive"][0]+a["aligned_negative"][0])/2) < 1e-10
        assert abs(a["original"][0] - condition(m, "pair", 5)["acc"][0]) < 1e-10
    for j, goal in [(8, 0.926), (16, 0.958)]:
        probe = risk["probe_results"][f"K4_{j}"]["models"]["cont"]
        assert round(probe["conditional"]["rel_gap_reduction"][0], 3) == goal
    assert round(donor("no_history"), 3) == 1.017
    for d in ("cont", "ood"):
        for j in (0, 1, 4, 8, 16):
            parts = sum(error(d, j, k) for k in ["direction", "scale", "intercept", "nonlinear"])
            assert abs(parts - error(d, j, "bias")) < 1e-7
    assert round(100*error("ood", 8, "direction")/error("ood", 8, "bias"), 1) == 88.2
    assert [j for j in (1, 4, 8, 16) if error("ood", j, "bias") > error("ood", j, "info")] == [4, 8, 16]
    assert len(controls) == 6
    for name in controls:
        test = main["cont", name]
        assert test["family_low"] > 0 and min(seeds(test)) > 0
    for k, sign in (("cont", -1), ("alt", 1)):
        assert all(sign*x > 0 for x in seeds(iso_row(k)))
        assert iso_row(k, "private.delta_direction")["estimate"] < 0
        assert abs(iso_row(k)["estimate"] - sum(
            iso_row(k, "private.delta_"+part)["estimate"] for part in ("direction", "scale", "residual"))) < 1e-7
    assert round(iso_row("cont")["estimate"]-iso_row("alt")["estimate"], 4) == -0.0719
    assert max(seeds(angle["turned", "1.0", "degrees", "difference"])) < 0
    print("Paper estimates verified for the numerical, transfer, isolation and language experiments.")
