"""Rebuild all Base-only estimates and check the control manipulations. No model needed."""
from collections import defaultdict
import csv
import json
import numpy as np

from base_history_sweep import generate, serialize, clean_index, PATH
from history_analysis import ROOT, OUT, SEED, REPS, load, digest, rows

DEST = ROOT / "reports/history_figures"
LENGTHS = (1, 5, 10, 20)


def read_sweep(data):
    base = json.loads((OUT/"base_run.json").read_bytes())
    meta = json.loads((OUT/"base_sweep_run.json").read_bytes())
    for key in ("model", "revision", "token_ids", "dtype", "attention", "code_sha256"):
        assert meta[key] == base[key], key
    raw = PATH.read_bytes()
    assert meta["dataset_sha256"] == digest(raw) and raw == serialize(generate(data))
    path = OUT/"base_sweep.jsonl"
    assert digest(path.read_bytes()) == meta["output_sha256"]
    extra = rows(PATH)
    pred = {}
    for x, y in zip(extra, rows(path), strict=True):
        assert x["id"] == y["id"] and y["prompt_sha256"] == digest(x["prompt"].encode())
        assert np.isfinite(y["logit_a"] - y["logit_b"])
        assert 0 <= y["ab_mass"] <= 1.00001
        p = 1 if y["logit_a"] >= y["logit_b"] else -1
        if y["top"] in (32, 33):
            assert p == (1 if y["top"] == 32 else -1)
        pred[x["id"]] = p
    assert len(pred) == len(extra) == meta["prompts"] == 4800
    return extra, pred


def truth_lookup():
    polarity = {}
    for name in ("reviews", "history_extra"):
        for d, pool in json.loads((ROOT/f"data/{name}.json").read_bytes()).items():
            for key, pol in (("pos", 1), ("neg", -1)):
                for review in pool[key]:
                    assert review not in polarity
                    polarity[review] = (d, pol)
    return polarity


def check(x, y, arm, n, corpus):
    """Check the content of each prompt independently of the design generator."""
    a, b = [r["prompt"].splitlines() for r in (x,y)]
    k = x["shots"]
    assert len(a) == len(b) == k+1 and a[-1] == b[-1]
    assert x["gold"] == int(x["target"])*x["s"]
    assert corpus[a[-1][3:-4]] == (x["domain"], int(x["target"]))
    changes, history = [], []
    for i,(u,v) in enumerate(zip(a[:-1],b[:-1],strict=True)):
        t1, t2 = u[3:-5], v[3:-5]
        d1, p1 = corpus[t1]
        d2, p2 = corpus[t2]
        assert d1 == d2 and d1 != x["domain"]
        assert x["s"] * p1 == (1 if u[-1] == "A" else -1)
        if arm == "fixed_letters":
            assert u[-1] == v[-1]
            assert (t1 == t2) == (p1 == p2)
        else:
            assert u[:-1] == v[:-1]
        if x["s"] * p2 != (1 if v[-1] == "A" else -1):
            changes.append(i)
        history.append(t2)
    assert len(set(history)) == k and len(changes) == n
    if "positions" in y:
        assert changes == y["positions"]
    if y["condition"] in ("last_wrong", "labelslast"):
        assert changes == [k-1]
    elif n < k:
        assert k-1 not in changes
    if arm == "fixed_letters" and k >= 10:
        assert sorted(history) == sorted(v[3:-5] for v in a[:-1])


def compile_table():
    data, sc, _ = load(["base"])
    extra, pred = read_sweep(data)
    pred.update({name: v["pred"] for name,v in sc["base"].items()})
    history = [r for r in data if r["task"] == "single"]
    domains = {r["group"]: r["domain"] for r in history}
    rng = np.random.default_rng(SEED)
    draws = np.hstack([rng.choice([g for g in range(40) if domains[g] == d], size=(REPS,5))
                       for d in sorted(set(domains.values()))])
    assert draws.shape == (10000,40)
    frozen = json.loads((OUT/"analysis.json").read_bytes())["single"]["models"]["base"]["conditions"]
    corpus = truth_lookup()
    clean = clean_index(history)
    obs = defaultdict(lambda: [[] for _ in range(40)])
    orig = {"last_wrong":"last","mixed4":"40","mixed6":"60"}
    for (g,k,o,s,t), r in clean.items():
        correct = pred[r["id"]] == r["gold"]
        for arm in ("fixed_letters", "fixed_reviews"):
            # Compare with the SAME uncorrupted reference answer throughout.
            # Both mirror variants are already observed under the opposite gold.
            reverse = clean[g,k,1-o if arm == "fixed_letters" else o,-s,t]
            assert reverse["gold"] == -r["gold"]
            check(r, reverse, arm, k, corpus)
            obs[arm,"0",k][g].append(correct)
            obs[arm,"100",k][g].append(pred[reverse["id"]] == r["gold"])
            if k == 1 and arm == "fixed_reviews":
                obs[arm,"last",k][g].append(pred[reverse["id"]] == r["gold"])
        if s == 1:
            twin = clean[g,k,1-o,-s,t]
            other = pred[twin["id"]] == twin["gold"]
            for name, value in (("forward",correct), ("reverse",other), ("both",correct and other),
                                ("forward_only",correct and not other), ("reverse_only",other and not correct),
                                ("neither",not correct and not other)):
                obs["paired",name,k][g].append(value)
    for r in extra + [r for r in history if r["condition"] in orig]:
        g,k,c = r["group"],r["shots"],r["condition"]
        cr = clean[g,k,r["order"],r["s"],r["target"]]
        arm = "fixed_letters" if c.startswith("reviews") else "fixed_reviews"
        code = orig.get(c, c.removeprefix("reviews").removeprefix("labels"))
        n = 1 if code == "last" else int(code)*k//100
        check(cr, r, arm, n, corpus)
        assert cr["gold"] == r["gold"]
        obs[arm,code,k][g].append(pred[r["id"]] == cr["gold"])
    output = {}
    for (arm,code,k),blocks in sorted(obs.items()):
        paired = arm == "paired"
        m = np.asarray(blocks, dtype=int)
        assert m.shape == (40,4 if paired else 8)
        means = m.mean(axis=1)
        point = float(means.mean())
        lo,hi = np.quantile(means[draws].mean(axis=1), [.025,.975])
        expected = frozen[f"clean_{k}"]
        if code in ("0","both","forward","reverse"):
            col = {"0":"acc","forward":"code_positive","reverse":"code_negative","both":"fixed_letters_both"}[code]
            assert np.allclose((point,lo,hi),expected[col])
        if code == "100":
            assert np.isclose(point, 1-expected["acc"][0])
        if arm == "fixed_reviews" and k == 10 and code in orig.values():
            name = next(n for n,b in orig.items() if b == code)
            assert np.allclose((point,lo,hi),frozen[name+"_10"]["acc"])
        sample = "pairs" if paired and code not in ("forward","reverse") else "decisions"
        source = ("regraded opposite prompts" if code == "100" or (k == 1 and code == "last")
                  else "original" if paired or code == "0" or (arm == "fixed_reviews" and k == 10)
                  else "base_sweep")
        changes = "" if paired else (1 if code == "last" else k*int(code)//100)
        output[arm,code,k] = dict(model="Qwen2.5-1.5B Base",control=arm, series=code,history=k,
            changed_positions=changes, scoring="own mapping" if paired else "original mapping",
            estimate_pct=round(100*point,8), lower95_pct=round(100*lo,8), upper95_pct=round(100*hi,8),
            numerator=int(m.sum()), denominator=m.size, unit=sample, blocks=40, source=source)
    for k in LENGTHS:
        counts = {code:line["numerator"] for (arm,code,h),line in output.items() if arm=="paired" and h==k}
        assert sum(counts[q] for q in ("both","forward_only","reverse_only","neither")) == 160
        assert counts["forward"] == counts["both"] + counts["forward_only"]
        assert counts["reverse"] == counts["both"] + counts["reverse_only"]
        assert counts["forward"] + counts["reverse"] == output["fixed_letters","0",k]["numerator"]
    return output


def write_table(table):
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/"base_history.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(next(iter(table.values()))))
        writer.writeheader()
        writer.writerows(table.values())


if __name__ == "__main__":
    table = compile_table()
    write_table(table)
    for (arm,code,k),v in table.items():
        print(arm,code,k,v["numerator"],v["denominator"],v["estimate_pct"])
