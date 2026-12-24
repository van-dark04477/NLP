"""Independent offline verification and statistical analysis from saved per-question JSONL scores.

Rules strictly enforced:
  - Ties (logit_a == logit_b, i.e. g == 0) ALWAYS count as incorrect.
  - Gate 1: 128 pairs, both orientations strictly correct = 1 pt; pass iff total >= 116 and each combo (PP/NN/PN/NP) >= 26/32.
  - Gate 2: 128 pairs, Side A and Side B judged SEPARATELY; each side requires total >= 116 and each combo >= 26/32.
  - Stage 3: 64 independent groups, domain-stratified paired cluster bootstrap B=10,000,
    two-sided FWER 5% Bonferroni correction across 12 pre-registered tests (3 models x 4 primary tests).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("电影", "餐饮", "酒店", "物流", "课程", "游戏", "家电", "出行")
COMBOS = ("PP", "NN", "PN", "NP")
UNANIMOUS = ("+++++", "-----")
CONFLICT = tuple("".join(v) for v in itertools.product("+-", repeat=5) if v.count("+") in (2, 3))
BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 20261224
BONFERRONI_FAMILY = 12  # 3 candidate models x 4 primary tests


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def is_correct(g: float, gold: int) -> bool:
    """Strict scoring: exact tie (g == 0) ALWAYS counts as incorrect."""
    if gold == 1:
        return g > 0.0
    if gold == -1:
        return g < 0.0
    raise ValueError(f"Invalid gold={gold}")


def pred_str(g: float) -> str:
    if g > 0.0:
        return "A"
    if g < 0.0:
        return "B"
    return "TIE"


def load_verified(model_key: str, stage: str) -> tuple[list[dict], dict[str, dict], str]:
    freeze = json.loads((ROOT / "configs" / "freeze.json").read_text(encoding="utf-8"))
    data_rel = f"data/{stage}.jsonl"
    data_path = ROOT / data_rel
    assert sha256_file(data_path) == freeze["sha256"][data_rel], f"Frozen data mismatch: {data_rel}"
    gold_rows = [json.loads(line) for line in data_path.read_bytes().splitlines()]
    gold_by_id = {r["id"]: r for r in gold_rows}

    score_path = ROOT / "results" / model_key / f"{stage}.jsonl"
    score_rows = [json.loads(line) for line in score_path.read_bytes().splitlines()]
    assert len(score_rows) == len(gold_rows), f"Row count mismatch: {len(score_rows)} vs {len(gold_rows)}"
    assert {r["id"] for r in score_rows} == set(gold_by_id.keys()), "ID set mismatch"

    for s in score_rows:
        g_row = gold_by_id[s["id"]]
        assert math.isfinite(s["logit_a"]) and math.isfinite(s["logit_b"]) and math.isfinite(s["g"])
        assert abs((s["logit_a"] - s["logit_b"]) - s["g"]) < 1e-6
        assert s["prompt_sha256"] == sha256_bytes(g_row["prompt"].encode("utf-8"))
        for k in ("domain", "combo", "r", "gold"):
            assert s[k] == g_row[k], f"Field mismatch {k} on {s['id']}"
    return score_rows, gold_by_id, sha256_file(score_path)


def analyze_gate1(model_key: str) -> dict:
    rows, gold_by_id, score_sha = load_verified(model_key, "gate1")
    assert len(rows) == 256

    by_pair: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["orientation"]] = r
    assert len(by_pair) == 128 and all(set(v.keys()) == {1, -1} for v in by_pair.values())

    total_pair_pass = 0
    combo_pass = Counter({c: 0 for c in COMBOS})
    domain_pass = Counter({d: 0 for d in DOMAINS})
    combo_single = Counter({c: 0 for c in COMBOS})
    domain_single = Counter({d: 0 for d in DOMAINS})
    single_correct = 0
    ties = 0
    pred_a = 0
    pred_same = 0
    nlls = []
    abs_gs = []
    failures = []

    for pid in sorted(by_pair):
        r_pos = by_pair[pid][1]   # A=相同, B=相反
        r_neg = by_pair[pid][-1]  # A=相反, B=相同
        ok_pos = is_correct(r_pos["g"], r_pos["gold"])
        ok_neg = is_correct(r_neg["g"], r_neg["gold"])
        both = ok_pos and ok_neg
        c = r_pos["combo"]
        d = r_pos["domain"]

        if both:
            total_pair_pass += 1
            combo_pass[c] += 1
            domain_pass[d] += 1
        else:
            failures.append(
                {
                    "pair_id": pid,
                    "domain": d,
                    "combo": c,
                    "r": r_pos["r"],
                    "text1": gold_by_id[r_pos["id"]]["text1"],
                    "text2": gold_by_id[r_pos["id"]]["text2"],
                    "ori_pos_g": round(r_pos["g"], 4),
                    "ori_pos_pred": pred_str(r_pos["g"]),
                    "ori_pos_gold": "A" if r_pos["gold"] == 1 else "B",
                    "ori_pos_ok": ok_pos,
                    "ori_neg_g": round(r_neg["g"], 4),
                    "ori_neg_pred": pred_str(r_neg["g"]),
                    "ori_neg_gold": "A" if r_neg["gold"] == 1 else "B",
                    "ori_neg_ok": ok_neg,
                }
            )

        for x, ok in ((r_pos, ok_pos), (r_neg, ok_neg)):
            if ok:
                single_correct += 1
                combo_single[c] += 1
                domain_single[d] += 1
            if x["g"] == 0.0:
                ties += 1
            if x["g"] > 0.0:
                pred_a += 1
            # Predicted "same sentiment"?
            if (x["orientation"] == 1 and x["g"] > 0.0) or (x["orientation"] == -1 and x["g"] < 0.0):
                pred_same += 1
            nlls.append(float(np.logaddexp(0.0, -x["gold"] * x["g"])))
            abs_gs.append(abs(x["g"]))

    passed_total = total_pair_pass >= 116
    passed_combos = {c: combo_pass[c] >= 26 for c in COMBOS}
    passed = passed_total and all(passed_combos.values())

    out = {
        "model_key": model_key,
        "stage": "gate1",
        "score_sha256": score_sha,
        "pairs_total": 128,
        "questions_total": 256,
        "thresholds": {"total_pairs_min": 116, "per_combo_pairs_min": 26},
        "paired_pass": total_pair_pass,
        "paired_acc": total_pair_pass / 128,
        "by_combo_paired": {c: {"pass": combo_pass[c], "total": 32, "acc": combo_pass[c] / 32, "met": passed_combos[c]} for c in COMBOS},
        "by_domain_paired": {d: {"pass": domain_pass[d], "total": 16, "acc": domain_pass[d] / 16} for d in DOMAINS},
        "diagnostics": {
            "single_correct": single_correct,
            "single_acc": single_correct / 256,
            "by_combo_single": {c: {"correct": combo_single[c], "total": 64, "acc": combo_single[c] / 64} for c in COMBOS},
            "by_domain_single": {d: {"correct": domain_single[d], "total": 32, "acc": domain_single[d] / 32} for d in DOMAINS},
            "tie_count": ties,
            "pred_A_rate": pred_a / 256,
            "pred_same_rate": pred_same / 256,
            "mean_nll": float(np.mean(nlls)),
            "mean_abs_g": float(np.mean(abs_gs)),
        },
        "passed_total": passed_total,
        "passed_combos": passed_combos,
        "passed": passed,
        "failure_count": len(failures),
        "failures": failures,
    }
    write_json(ROOT / "results" / model_key / "gate1_analysis.json", out)
    return out


def analyze_gate2(model_key: str) -> dict:
    rows, gold_by_id, score_sha = load_verified(model_key, "gate2")
    assert len(rows) == 512

    by_pair_side: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)
    for r in rows:
        by_pair_side[(r["pair_id"], r["a"])][r["s"]] = r
    assert len(by_pair_side) == 256 and all(set(v.keys()) == {1, -1} for v in by_pair_side.values())

    sides = {}
    all_failures = []
    single_correct = 0
    keep_correct = 0
    keep_total = 0
    flip_correct = 0
    flip_total = 0
    ties = 0
    pred_a = 0
    nlls = []
    abs_gs = []

    for side_val, side_name in ((1, "A"), (-1, "B")):
        total_pass = 0
        combo_pass = Counter({c: 0 for c in COMBOS})
        domain_pass = Counter({d: 0 for d in DOMAINS})
        side_single_ok = 0
        side_failures = []
        pids = sorted({pid for pid, a in by_pair_side if a == side_val})
        assert len(pids) == 128

        for pid in pids:
            r_pos = by_pair_side[(pid, side_val)][1]
            r_neg = by_pair_side[(pid, side_val)][-1]
            ok_pos = is_correct(r_pos["g"], r_pos["gold"])
            ok_neg = is_correct(r_neg["g"], r_neg["gold"])
            both = ok_pos and ok_neg
            c = r_pos["combo"]
            d = r_pos["domain"]

            if both:
                total_pass += 1
                combo_pass[c] += 1
                domain_pass[d] += 1
            else:
                frec = {
                    "side": side_name,
                    "pair_id": pid,
                    "domain": d,
                    "combo": c,
                    "r": r_pos["r"],
                    "text1": gold_by_id[r_pos["id"]]["text1"],
                    "text2": gold_by_id[r_pos["id"]]["text2"],
                    "pos_rule_g": round(r_pos["g"], 4),
                    "pos_rule_pred": pred_str(r_pos["g"]),
                    "pos_rule_gold": "A" if r_pos["gold"] == 1 else "B",
                    "pos_rule_ok": ok_pos,
                    "neg_rule_g": round(r_neg["g"], 4),
                    "neg_rule_pred": pred_str(r_neg["g"]),
                    "neg_rule_gold": "A" if r_neg["gold"] == 1 else "B",
                    "neg_rule_ok": ok_neg,
                }
                side_failures.append(frec)
                all_failures.append(frec)

            for x, ok in ((r_pos, ok_pos), (r_neg, ok_neg)):
                if ok:
                    single_correct += 1
                    side_single_ok += 1
                if x["gold"] == x["a"]:
                    keep_total += 1
                    if ok:
                        keep_correct += 1
                else:
                    flip_total += 1
                    if ok:
                        flip_correct += 1
                if x["g"] == 0.0:
                    ties += 1
                if x["g"] > 0.0:
                    pred_a += 1
                nlls.append(float(np.logaddexp(0.0, -x["gold"] * x["g"])))
                abs_gs.append(abs(x["g"]))

        met_total = total_pass >= 116
        met_combos = {c: combo_pass[c] >= 26 for c in COMBOS}
        sides[side_name] = {
            "pairs_total": 128,
            "paired_pass": total_pass,
            "paired_acc": total_pass / 128,
            "single_correct": side_single_ok,
            "single_acc": side_single_ok / 256,
            "by_combo_paired": {c: {"pass": combo_pass[c], "total": 32, "acc": combo_pass[c] / 32, "met": met_combos[c]} for c in COMBOS},
            "by_domain_paired": {d: {"pass": domain_pass[d], "total": 16, "acc": domain_pass[d] / 16} for d in DOMAINS},
            "passed_total": met_total,
            "passed_combos": met_combos,
            "passed": met_total and all(met_combos.values()),
            "failure_count": len(side_failures),
        }

    passed = sides["A"]["passed"] and sides["B"]["passed"]
    out = {
        "model_key": model_key,
        "stage": "gate2",
        "score_sha256": score_sha,
        "pairs_total": 128,
        "questions_total": 512,
        "thresholds": {"per_side_pairs_min": 116, "per_side_per_combo_min": 26},
        "sides": sides,
        "diagnostics": {
            "single_correct": single_correct,
            "single_acc": single_correct / 512,
            "keep_correct": keep_correct,
            "keep_total": keep_total,
            "keep_acc": keep_correct / keep_total,
            "flip_correct": flip_correct,
            "flip_total": flip_total,
            "flip_acc": flip_correct / flip_total,
            "tie_count": ties,
            "pred_A_rate": pred_a / 512,
            "mean_nll": float(np.mean(nlls)),
            "mean_abs_g": float(np.mean(abs_gs)),
        },
        "passed": passed,
        "failure_count": len(all_failures),
        "failures": all_failures,
    }
    write_json(ROOT / "results" / model_key / "gate2_analysis.json", out)
    return out


def d_from_pair(row_a: dict, row_b: dict) -> float:
    assert row_a["a"] == 1 and row_b["a"] == -1 and row_a["r"] == row_b["r"]
    return row_a["r"] * (row_a["g"] - row_b["g"]) / 2.0


def rev_votes(v: str) -> str:
    return v.translate(str.maketrans("+-", "-+"))


def bootstrap_weights(strata: dict[str, list[int]], n: int) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    w = np.zeros((BOOTSTRAP_B, n), dtype=np.float64)
    for cols in strata.values():
        k = len(cols)
        w[:, cols] = rng.multinomial(k, np.full(k, 1.0 / k), size=BOOTSTRAP_B)
    assert np.all(w.sum(axis=1) == n)
    return w


def ci_from_weights(values: np.ndarray, w: np.ndarray, family: int = 1) -> list[float]:
    """values shape (n,), w shape (B, n)."""
    point = float(np.mean(values))
    draws = (w @ values) / len(values)
    alpha_half = 0.025 / family
    lo, hi = np.quantile(draws, [alpha_half, 1.0 - alpha_half])
    return [point, float(lo), float(hi)]


def analyze_stage3(model_key: str) -> dict:
    rows, gold_by_id, score_sha = load_verified(model_key, "stage3")
    assert len(rows) == 64 * 98 == 6272

    by_group: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    assert len(by_group) == 64 and all(len(v) == 98 for v in by_group.values())

    group_ids = sorted(by_group.keys())
    domains = {g: by_group[g][0]["domain"] for g in group_ids}
    combos = {g: by_group[g][0]["combo"] for g in group_ids}
    strata = {d: [i for i, g in enumerate(group_ids) if domains[g] == d] for d in DOMAINS}
    assert all(len(v) == 8 for v in strata.values())
    w = bootstrap_weights(strata, len(group_ids))

    group_metrics: list[dict[str, float]] = []
    # Also collect concrete failure cases for reporting
    unanimous_failures = []
    conflict_failures = []

    for g in group_ids:
        grows = by_group[g]
        by_cond: dict[str, list[dict]] = defaultdict(list)
        for x in grows:
            by_cond[x["condition"]].append(x)

        m: dict[str, float] = {}

        def pair_map(cond_rows: list[dict]) -> dict[tuple[str, int], tuple[dict, dict]]:
            tmp = {(x["votes"], x["mirror"], x["a"]): x for x in cond_rows}
            out_map = {}
            for (v, mir, a), x in tmp.items():
                if a == 1:
                    out_map[(v, mir)] = (x, tmp[(v, mir, -1)])
            return out_map

        for cond in ("unanimous", "conflict", "masked"):
            crows = by_cond[cond]
            pmap = pair_map(crows)
            m[f"{cond}.acc"] = float(np.mean([is_correct(x["g"], x["gold"]) for x in crows]))
            m[f"{cond}.nll"] = float(np.mean([np.logaddexp(0.0, -x["gold"] * x["g"]) for x in crows]))
            m[f"{cond}.tie_rate"] = float(np.mean([x["g"] == 0.0 for x in crows]))
            m[f"{cond}.p_A"] = float(np.mean([x["g"] > 0.0 for x in crows]))

            keep_rows = [x for x in crows if x["gold"] == x["a"]]
            flip_rows = [x for x in crows if x["gold"] == -x["a"]]
            m[f"{cond}.keep_acc"] = float(np.mean([is_correct(x["g"], x["gold"]) for x in keep_rows]))
            m[f"{cond}.flip_acc"] = float(np.mean([is_correct(x["g"], x["gold"]) for x in flip_rows]))

            d_pos_list, d_neg_list, strength_list = [], [], []
            acc_pos, acc_neg = [], []
            for (v, mir), (ra, rb) in pmap.items():
                d_val = d_from_pair(ra, rb)
                s = ra["s"]
                strength_list.append(s * d_val)
                if s == 1:
                    d_pos_list.append(d_val)
                    acc_pos.extend([is_correct(ra["g"], ra["gold"]), is_correct(rb["g"], rb["gold"])])
                else:
                    d_neg_list.append(d_val)
                    acc_neg.extend([is_correct(ra["g"], ra["gold"]), is_correct(rb["g"], rb["gold"])])
            m[f"{cond}.D_pos"] = float(np.mean(d_pos_list))
            m[f"{cond}.D_neg"] = float(np.mean(d_neg_list))
            m[f"{cond}.strength"] = float(np.mean(strength_list))
            m[f"{cond}.acc_pos"] = float(np.mean(acc_pos))
            m[f"{cond}.acc_neg"] = float(np.mean(acc_neg))

            # Same-letters twins: (v, mir) vs (rev(v), 1-mir)
            sl_both_ok = []
            sl_flip = []
            sl_d_diff = []
            for (v, mir), (ra, rb) in pmap.items():
                if ra["s"] != 1:
                    continue
                ta, tb = pmap[(rev_votes(v), 1 - mir)]
                sl_d_diff.append(d_from_pair(ra, rb) - d_from_pair(ta, tb))
                for x1, x2 in ((ra, ta), (rb, tb)):
                    ok1 = is_correct(x1["g"], x1["gold"])
                    ok2 = is_correct(x2["g"], x2["gold"])
                    sl_both_ok.append(ok1 and ok2)
                    sl_flip.append(pred_str(x1["g"]) != pred_str(x2["g"]) and x1["g"] != 0.0 and x2["g"] != 0.0)
            m[f"{cond}.same_letters_both_correct"] = float(np.mean(sl_both_ok))
            m[f"{cond}.same_letters_flip"] = float(np.mean(sl_flip))
            m[f"{cond}.same_letters_D_diff"] = float(np.mean(sl_d_diff))

            if cond == "unanimous":
                for x in crows:
                    if not is_correct(x["g"], x["gold"]) and len(unanimous_failures) < 30:
                        unanimous_failures.append(
                            {
                                "id": x["id"],
                                "group": g,
                                "domain": x["domain"],
                                "combo": x["combo"],
                                "votes": x["votes"],
                                "mirror": x["mirror"],
                                "a": "A" if x["a"] == 1 else "B",
                                "gold": "A" if x["gold"] == 1 else "B",
                                "pred": pred_str(x["g"]),
                                "g": round(x["g"], 4),
                            }
                        )
            elif cond == "conflict":
                for x in crows:
                    if not is_correct(x["g"], x["gold"]) and len(conflict_failures) < 30:
                        conflict_failures.append(
                            {
                                "id": x["id"],
                                "group": g,
                                "domain": x["domain"],
                                "combo": x["combo"],
                                "votes": x["votes"],
                                "mirror": x["mirror"],
                                "a": "A" if x["a"] == 1 else "B",
                                "gold": "A" if x["gold"] == 1 else "B",
                                "pred": pred_str(x["g"]),
                                "g": round(x["g"], 4),
                            }
                        )

        # Pivotal earlier-vote flip edges on conflict
        cmap = pair_map(by_cond["conflict"])
        edge_buckets: dict[str, list[tuple[float, bool, bool, bool]]] = defaultdict(list)
        for (v, mir), (ra, rb) in cmap.items():
            if ra["s"] != 1:
                continue
            d_pos = d_from_pair(ra, rb)
            for pos, ch in enumerate(v):
                if ch != "+":
                    continue
                v2 = v[:pos] + "-" + v[pos + 1 :]
                ta, tb = cmap[(v2, mir)]
                d_neg = d_from_pair(ta, tb)
                d_diff = d_pos - d_neg
                # Per question (a=+1 and a=-1)
                for x1, x2 in ((ra, ta), (rb, tb)):
                    ok1 = is_correct(x1["g"], x1["gold"])
                    ok2 = is_correct(x2["g"], x2["gold"])
                    flipped = (pred_str(x1["g"]) != pred_str(x2["g"])) and (x1["g"] != 0.0) and (x2["g"] != 0.0)
                    rec = (d_diff, ok1 and ok2, flipped, (not ok1) and (not ok2))
                    edge_buckets[f"slot_{pos+1}"].append(rec)
                    edge_buckets["all"].append(rec)
                    if pos < 4:
                        edge_buckets["fixed_last"].append(rec)

        assert len(edge_buckets["all"]) == 30 * 2 * 2  # 30 edges x 2 mirrors x 2 target labels
        assert len(edge_buckets["fixed_last"]) == 24 * 2 * 2
        for bname, recs in edge_buckets.items():
            m[f"pivotal.{bname}.D_diff"] = float(np.mean([x[0] for x in recs]))
            m[f"pivotal.{bname}.both_correct"] = float(np.mean([x[1] for x in recs]))
            m[f"pivotal.{bname}.flip"] = float(np.mean([x[2] for x in recs]))
            m[f"pivotal.{bname}.both_wrong"] = float(np.mean([x[3] for x in recs]))

        # No-history control
        nh = by_cond["nohist"]
        nh_a = [x for x in nh if x["a"] == 1][0]
        nh_b = [x for x in nh if x["a"] == -1][0]
        m["nohist.D"] = d_from_pair(nh_a, nh_b)
        m["nohist.p_A"] = float(np.mean([x["g"] > 0.0 for x in nh]))
        m["nohist.p_keep"] = float(np.mean([(x["g"] > 0.0) if x["a"] == 1 else (x["g"] < 0.0) for x in nh]))
        m["nohist.p_flip"] = float(np.mean([(x["g"] < 0.0) if x["a"] == 1 else (x["g"] > 0.0) for x in nh]))
        m["nohist.tie_rate"] = float(np.mean([x["g"] == 0.0 for x in nh]))

        # Pre-registered 4 primary test quantities per group
        m["primary.unanimous_pos_D"] = m["unanimous.D_pos"]
        m["primary.unanimous_neg_D"] = m["unanimous.D_neg"]
        m["primary.conflict_acc"] = m["conflict.acc"]
        m["primary.fixed_last_D_diff"] = m["pivotal.fixed_last.D_diff"]

        group_metrics.append(m)

    all_keys = sorted(group_metrics[0].keys())
    mat = {k: np.array([gm[k] for gm in group_metrics], dtype=np.float64) for k in all_keys}

    # Nominal 95% CIs for all metrics
    nominal = {k: ci_from_weights(mat[k], w, family=1) for k in all_keys}

    # Pre-registered 12-test two-sided FWER 5% Bonferroni CIs for the 4 primary tests
    primary_specs = {
        "unanimous_pos_D": ("primary.unanimous_pos_D", ">", 0.0),
        "unanimous_neg_D": ("primary.unanimous_neg_D", "<", 0.0),
        "conflict_acc_gt_60": ("primary.conflict_acc", ">", 0.60),
        "fixed_last_D_diff": ("primary.fixed_last_D_diff", ">", 0.0),
    }
    primary_tests = {}
    for tname, (k, op, thresh) in primary_specs.items():
        bonf_ci = ci_from_weights(mat[k], w, family=BONFERRONI_FAMILY)
        nom_ci = nominal[k]
        passed_t = (bonf_ci[1] > thresh) if op == ">" else (bonf_ci[2] < thresh)
        primary_tests[tname] = {
            "metric": k,
            "direction": f"{op} {thresh}",
            "point": bonf_ci[0],
            "nominal_95_ci": [nom_ci[1], nom_ci[2]],
            "bonferroni_12_ci": [bonf_ci[1], bonf_ci[2]],
            "passed": bool(passed_t),
        }
    all_primary_passed = all(v["passed"] for v in primary_tests.values())

    # Exact raw question counts
    raw_counts = {}
    for cond in ("unanimous", "conflict", "masked"):
        crows = [r for r in rows if r["condition"] == cond]
        n_ok = sum(is_correct(r["g"], r["gold"]) for r in crows)
        n_tie = sum(r["g"] == 0.0 for r in crows)
        raw_counts[cond] = {"correct": n_ok, "total": len(crows), "acc": n_ok / len(crows), "ties": n_tie}

    # By domain and by target combo summaries (point estimates + nominal 95% within-stratum where applicable)
    by_domain = {}
    for d in DOMAINS:
        cols = strata[d]
        by_domain[d] = {
            "groups": len(cols),
            "unanimous_acc": float(np.mean(mat["unanimous.acc"][cols])),
            "unanimous_D_pos": float(np.mean(mat["unanimous.D_pos"][cols])),
            "unanimous_D_neg": float(np.mean(mat["unanimous.D_neg"][cols])),
            "conflict_acc": float(np.mean(mat["conflict.acc"][cols])),
            "fixed_last_D_diff": float(np.mean(mat["pivotal.fixed_last.D_diff"][cols])),
            "same_letters_unanimous_both_ok": float(np.mean(mat["unanimous.same_letters_both_correct"][cols])),
            "same_letters_conflict_both_ok": float(np.mean(mat["conflict.same_letters_both_correct"][cols])),
        }

    by_combo = {}
    for c in COMBOS:
        cols = [i for i, g in enumerate(group_ids) if combos[g] == c]
        by_combo[c] = {
            "groups": len(cols),
            "unanimous_acc": float(np.mean(mat["unanimous.acc"][cols])),
            "unanimous_D_pos": float(np.mean(mat["unanimous.D_pos"][cols])),
            "unanimous_D_neg": float(np.mean(mat["unanimous.D_neg"][cols])),
            "conflict_acc": float(np.mean(mat["conflict.acc"][cols])),
            "fixed_last_D_diff": float(np.mean(mat["pivotal.fixed_last.D_diff"][cols])),
        }

    out = {
        "model_key": model_key,
        "stage": "stage3",
        "score_sha256": score_sha,
        "groups": 64,
        "main_questions": 5632,
        "total_questions_with_controls": 6272,
        "bootstrap": {
            "draws": BOOTSTRAP_B,
            "seed": BOOTSTRAP_SEED,
            "strata": "target_domain (8 domains x 8 groups)",
            "unit": "independent material group (all 98 variants retained)",
            "bonferroni_family": BONFERRONI_FAMILY,
            "fwer": 0.05,
            "bonferroni_quantiles": [0.025 / BONFERRONI_FAMILY, 1.0 - 0.025 / BONFERRONI_FAMILY],
        },
        "raw_counts": raw_counts,
        "primary_tests": primary_tests,
        "passed_stable_switching": all_primary_passed,
        "nominal_95_summary": nominal,
        "by_domain": by_domain,
        "by_combo": by_combo,
        "sample_failures": {
            "unanimous": unanimous_failures[:12],
            "conflict": conflict_failures[:12],
        },
    }
    write_json(ROOT / "results" / model_key / "stage3_analysis.json", out)
    return out


def analyze_dev(model_key: str) -> dict:
    rows, _, score_sha = load_verified(model_key, "dev")
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    summary = {}
    for t, trows in by_task.items():
        ok = sum(is_correct(x["g"], x["gold"]) for x in trows)
        ties = sum(x["g"] == 0.0 for x in trows)
        summary[t] = {
            "correct": ok,
            "total": len(trows),
            "acc": ok / len(trows),
            "ties": ties,
            "pred_A_rate": sum(x["g"] > 0.0 for x in trows) / len(trows),
            "mean_abs_g": float(np.mean([abs(x["g"]) for x in trows])),
        }
    out = {"model_key": model_key, "stage": "dev", "score_sha256": score_sha, "by_task": summary}
    write_json(ROOT / "results" / model_key / "dev_analysis.json", out)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["Qwen3-1.7B", "Qwen3.5-2B", "Qwen3-4B-Instruct-2507"])
    p.add_argument("--stage", required=True, choices=["dev", "gate1", "gate2", "stage3"])
    args = p.parse_args()
    fn = {"dev": analyze_dev, "gate1": analyze_gate1, "gate2": analyze_gate2, "stage3": analyze_stage3}[args.stage]
    res = fn(args.model)
    # Compact console printout
    if args.stage == "gate1":
        print(json.dumps({k: res[k] for k in ("model_key", "stage", "paired_pass", "by_combo_paired", "passed")}, ensure_ascii=False, indent=2))
    elif args.stage == "gate2":
        print(json.dumps({k: res[k] for k in ("model_key", "stage", "passed", "diagnostics")}, ensure_ascii=False, indent=2))
        for s in ("A", "B"):
            print(f"Side {s}: {res['sides'][s]['paired_pass']}/128 passed={res['sides'][s]['passed']}", {c: res['sides'][s]['by_combo_paired'][c]['pass'] for c in COMBOS})
    elif args.stage == "stage3":
        print(json.dumps({k: res[k] for k in ("model_key", "stage", "raw_counts", "primary_tests", "passed_stable_switching")}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
