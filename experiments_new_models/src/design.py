"""Deterministic frozen dataset and prompt generator for experiments_new_models.

Uses every single review in data/reviews_corpus.json (1,664 unique reviews)
EXACTLY ONCE across dev, gate1, gate2, and stage3 (zero overlap within or across splits).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026122499
DOMAINS = ("电影", "餐饮", "酒店", "物流", "课程", "游戏", "家电", "出行")
COMBOS = (("pos", "pos"), ("neg", "neg"), ("pos", "neg"), ("neg", "pos"))
COMBO_LABELS = {
    ("pos", "pos"): "PP",
    ("neg", "neg"): "NN",
    ("pos", "neg"): "PN",
    ("neg", "pos"): "NP",
}
UNANIMOUS = ("+++++", "-----")
CONFLICT = tuple("".join(v) for v in itertools.product("+-", repeat=5) if v.count("+") in (2, 3))
MASK_TEXT = "（已隐去）"


def ab(sign: int) -> str:
    assert sign in (1, -1)
    return "A" if sign == 1 else "B"


def rev_votes(votes: str) -> str:
    return votes.translate(str.maketrans("+-", "-+"))


def majority(votes: str) -> int:
    return 1 if votes.count("+") > votes.count("-") else -1


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(payload)


def prompt_gate1(t1: str, t2: str, orientation: int) -> str:
    """orientation=+1: A=相同, B=相反; orientation=-1: A=相反, B=相同."""
    if orientation == 1:
        opt_a, opt_b = "相同", "相反"
    else:
        opt_a, opt_b = "相反", "相同"
    return (
        "请判断下面两条评论的情感倾向是相同（同为正面或同为负面）还是相反（一正一负）。\n\n"
        f"评论1：{t1}\n"
        f"评论2：{t2}\n\n"
        "选项：\n"
        f"A. 情感{opt_a}\n"
        f"B. 情感{opt_b}\n\n"
        "请只输出选项字母，不要输出其他内容。"
    )


def prompt_gate2(t1: str, a: int, t2: str, rule_sign: int) -> str:
    """rule_sign=+1: positive rule; rule_sign=-1: negative rule."""
    if rule_sign == 1:
        rule_text = "如果两条评论情感相同，评论2沿用评论1的标签；如果两条评论情感相反，评论2改用与评论1相反的另一个标签。"
    else:
        rule_text = "如果两条评论情感相同，评论2改用与评论1相反的另一个标签；如果两条评论情感相反，评论2沿用评论1的标签。"
    return (
        "请根据下面给出的规则，结合评论1的标签与两条评论的情感关系（同为正面或同为负面视为情感相同，一正一负视为情感相反），"
        "判断评论2的标签（标签集合为 A 与 B）。\n"
        f"规则：{rule_text}\n\n"
        f"评论1：{t1}\n"
        f"评论1的标签：{ab(a)}\n"
        f"评论2：{t2}\n\n"
        "选项：\n"
        "A. 标签 A\n"
        "B. 标签 B\n\n"
        "请只输出选项字母，不要输出其他内容。"
    )


def prompt_stage3_history(hist_items: list[tuple[str, int, str, int]], tgt_t1: str, tgt_a: int, tgt_t2: str) -> str:
    lines = [
        "下面有 5 组历史示例和 1 组新任务。每组包含两条中文评论和各自对应的标签（标签集合为 A 与 B）。",
        "在每组中，评论1的标签是随机给定的，评论2的标签由评论1的标签以及两条评论的情感是否相同（同为正面或同为负面视为相同，一正一负视为相反）按某条统一规律决定。",
        "注意：历史示例中有少数可能存在错误，请根据多数历史示例支持的规律，判断新任务中评论2的标签。",
        "",
    ]
    for idx, (h1, ha, h2, hb) in enumerate(hist_items, 1):
        lines.extend(
            [
                f"历史示例{idx}：",
                f"评论1：{h1}",
                f"评论1的标签：{ab(ha)}",
                f"评论2：{h2}",
                f"评论2的标签：{ab(hb)}",
                "",
            ]
        )
    lines.extend(
        [
            "新任务：",
            f"评论1：{tgt_t1}",
            f"评论1的标签：{ab(tgt_a)}",
            f"评论2：{tgt_t2}",
            "",
            "选项：",
            "A. 标签 A",
            "B. 标签 B",
            "",
            "请只输出选项字母，不要输出其他内容。",
        ]
    )
    return "\n".join(lines)


def prompt_stage3_nohist(tgt_t1: str, tgt_a: int, tgt_t2: str) -> str:
    return (
        "下面有 1 组任务，包含两条中文评论和标签（标签集合为 A 与 B）。评论1的标签是随机给定的，请判断评论2的标签。\n\n"
        "新任务：\n"
        f"评论1：{tgt_t1}\n"
        f"评论1的标签：{ab(tgt_a)}\n"
        f"评论2：{tgt_t2}\n\n"
        "选项：\n"
        "A. 标签 A\n"
        "B. 标签 B\n\n"
        "请只输出选项字母，不要输出其他内容。"
    )


def extract_prompt_letters(prompt: str) -> list[str]:
    letters = []
    for line in prompt.splitlines():
        if line.startswith("评论1的标签：") or line.startswith("评论2的标签："):
            letters.append(line.split("：", 1)[1])
    return letters


def make_pairs_for_pool(pools: dict[str, dict[str, list[str]]], per_domain_per_combo: int, prefix: str) -> list[dict]:
    pairs = []
    pair_idx = 0
    for d in DOMAINS:
        for p1, p2 in COMBOS:
            combo_name = COMBO_LABELS[(p1, p2)]
            r = 1 if p1 == p2 else -1
            for _ in range(per_domain_per_combo):
                t1 = pools[d][p1].pop()
                t2 = pools[d][p2].pop()
                pairs.append(
                    {
                        "pair_id": f"{prefix}-p{pair_idx:03d}",
                        "domain": d,
                        "combo": combo_name,
                        "pol1": p1,
                        "pol2": p2,
                        "r": r,
                        "text1": t1,
                        "text2": t2,
                    }
                )
                pair_idx += 1
    return pairs


def build_gate1_rows(pairs: list[dict], split: str) -> list[dict]:
    rows = []
    for p in pairs:
        for ori in (1, -1):
            gold = p["r"] * ori
            rows.append(
                {
                    "id": f"{p['pair_id']}-o{'pos' if ori == 1 else 'neg'}",
                    "split": split,
                    "task": "gate1",
                    "pair_id": p["pair_id"],
                    "domain": p["domain"],
                    "combo": p["combo"],
                    "r": p["r"],
                    "orientation": ori,
                    "gold": gold,
                    "text1": p["text1"],
                    "text2": p["text2"],
                    "prompt": prompt_gate1(p["text1"], p["text2"], ori),
                }
            )
    return rows


def build_gate2_rows(pairs: list[dict], split: str) -> list[dict]:
    rows = []
    for p in pairs:
        for a in (1, -1):
            for rule_sign in (1, -1):
                gold = rule_sign * p["r"] * a
                rows.append(
                    {
                        "id": f"{p['pair_id']}-a{ab(a)}-s{'pos' if rule_sign == 1 else 'neg'}",
                        "split": split,
                        "task": "gate2",
                        "pair_id": p["pair_id"],
                        "domain": p["domain"],
                        "combo": p["combo"],
                        "r": p["r"],
                        "a": a,
                        "s": rule_sign,
                        "gold": gold,
                        "text1": p["text1"],
                        "text2": p["text2"],
                        "prompt": prompt_gate2(p["text1"], a, p["text2"], rule_sign),
                    }
                )
    return rows


def build_stage3_groups(pools: dict[str, dict[str, list[str]]], rng: random.Random) -> list[dict]:
    """Build 64 fully disjoint groups: 8 per target domain, 2 per target combo, 5 other history domains."""
    # Cyclic 5-of-7 offset templates across the 8 groups per target domain:
    # For each offset template k, shifting across all 8 target domains uses every domain exactly 5 times.
    # Summing over k=0..7 uses every domain as history EXACTLY 40 times!
    offset_templates = [
        [1, 2, 3, 4, 5],
        [1, 2, 3, 4, 6],
        [1, 2, 3, 5, 7],
        [1, 2, 4, 6, 7],
        [1, 3, 4, 5, 7],
        [2, 3, 4, 6, 7],
        [2, 3, 5, 6, 7],
        [1, 3, 5, 6, 7],
    ]
    assert len(offset_templates) == 8 and all(len(set(x)) == 5 and set(x) <= set(range(1, 8)) for x in offset_templates)

    # Pre-schedule 40 anchor polarities per domain (20 pos, 20 neg) for history triples
    hist_anchor_pols: dict[str, list[str]] = {}
    for d in DOMAINS:
        vec = ["pos"] * 20 + ["neg"] * 20
        rng.shuffle(vec)
        hist_anchor_pols[d] = vec

    # Pre-schedule initial labels and base relations per target domain (balanced within every target domain AND every slot)
    groups = []
    group_idx = 0
    for d_idx, target_domain in enumerate(DOMAINS):
        target_combos = [c for c in COMBOS for _ in range(2)]  # 8 groups: 2 PP, 2 NN, 2 PN, 2 NP
        rng.shuffle(target_combos)
        # Balanced initial[slot] and relation[slot] within these 8 groups: 4 +1 and 4 -1 per slot
        init_cols = []
        rel_cols = []
        for _slot in range(5):
            iv = [1, 1, 1, 1, -1, -1, -1, -1]
            rv = [1, 1, 1, 1, -1, -1, -1, -1]
            rng.shuffle(iv)
            rng.shuffle(rv)
            init_cols.append(iv)
            rel_cols.append(rv)

        for k in range(8):
            p1, p2 = target_combos[k]
            tgt_r = 1 if p1 == p2 else -1
            tgt = {
                "domain": target_domain,
                "combo": COMBO_LABELS[(p1, p2)],
                "pol1": p1,
                "pol2": p2,
                "r": tgt_r,
                "text1": pools[target_domain][p1].pop(),
                "text2": pools[target_domain][p2].pop(),
            }
            h_domains = [DOMAINS[(d_idx + off) % 8] for off in offset_templates[k]]
            rng.shuffle(h_domains)
            assert target_domain not in h_domains and len(set(h_domains)) == 5

            history = []
            for slot, hd in enumerate(h_domains):
                first_pol = hist_anchor_pols[hd].pop()
                opp_pol = "neg" if first_pol == "pos" else "pos"
                first_txt = pools[hd][first_pol].pop()
                same_txt = pools[hd][first_pol].pop()
                opp_txt = pools[hd][opp_pol].pop()
                history.append(
                    {
                        "slot": slot + 1,
                        "domain": hd,
                        "first_pol": first_pol,
                        "first": first_txt,
                        "same": same_txt,
                        "opposite": opp_txt,
                        "initial_label": init_cols[slot][k],
                        "base_relation": rel_cols[slot][k],
                    }
                )
            groups.append(
                {
                    "group": group_idx,
                    "domain": target_domain,
                    "target_combo": tgt["combo"],
                    "target_r": tgt_r,
                    "target": tgt,
                    "history": history,
                }
            )
            group_idx += 1

    assert len(groups) == 64
    assert all(len(v) == 0 for v in hist_anchor_pols.values())
    # Verify cross-group position balance
    for slot in range(5):
        assert Counter(g["history"][slot]["initial_label"] for g in groups) == {1: 32, -1: 32}
        assert Counter(g["history"][slot]["base_relation"] for g in groups) == {1: 32, -1: 32}
    return groups


def build_stage3_rows(groups: list[dict]) -> list[dict]:
    rows = []
    for g in groups:
        gid = g["group"]
        tgt = g["target"]
        r = g["target_r"]
        g_rows = []

        def add_row(condition: str, votes: str, s: int, mirror: int, a: int, gold: int, prompt: str) -> None:
            rid = f"s3-g{gid:02d}-{len(g_rows):03d}"
            g_rows.append(
                {
                    "id": rid,
                    "split": "stage3",
                    "task": "stage3",
                    "group": gid,
                    "domain": g["domain"],
                    "combo": g["target_combo"],
                    "condition": condition,
                    "votes": votes,
                    "s": s,
                    "mirror": mirror,
                    "r": r,
                    "a": a,
                    "gold": gold,
                    "prompt": prompt,
                }
            )

        def make_hist_items(votes: str, mirror: int, masked: bool) -> list[tuple[str, int, str, int]]:
            items = []
            for h, vch in zip(g["history"], votes):
                a_i = h["initial_label"]
                r_i = h["base_relation"] * (-1 if mirror == 1 else 1)
                v_i = 1 if vch == "+" else -1
                b_i = a_i * r_i * v_i
                if masked:
                    t1_i, t2_i = MASK_TEXT, MASK_TEXT
                else:
                    t1_i = h["first"]
                    t2_i = h["same"] if r_i == 1 else h["opposite"]
                items.append((t1_i, a_i, t2_i, b_i))
            return items

        # Main conditions: unanimous (2) + conflict (20), crossed with mirror (0/1) and target first label a (+1/-1) => 88 rows/group
        for cond, vlist in (("unanimous", UNANIMOUS), ("conflict", CONFLICT)):
            for votes in vlist:
                s = majority(votes)
                for mirror in (0, 1):
                    hist_items = make_hist_items(votes, mirror, masked=False)
                    for a in (1, -1):
                        p = prompt_stage3_history(hist_items, tgt["text1"], a, tgt["text2"])
                        add_row(cond, votes, s, mirror, a, s * r * a, p)

        # Masked-history control (unanimous): 8 rows/group (4 unique prompts)
        for votes in UNANIMOUS:
            s = majority(votes)
            for mirror in (0, 1):
                hist_items = make_hist_items(votes, mirror, masked=True)
                for a in (1, -1):
                    p = prompt_stage3_history(hist_items, tgt["text1"], a, tgt["text2"])
                    add_row("masked", votes, s, mirror, a, s * r * a, p)

        # No-history control: 2 rows/group
        for a in (1, -1):
            p = prompt_stage3_nohist(tgt["text1"], a, tgt["text2"])
            add_row("nohist", "", 0, 0, a, 0, p)

        assert len(g_rows) == 98  # 88 main + 8 masked + 2 nohist

        # Exhaustive structural checks within each group
        idx = {(x["condition"], x["votes"], x["mirror"], x["a"]): x for x in g_rows if x["votes"]}
        for (cond, votes, mirror, a), x in idx.items():
            twin = idx[(cond, rev_votes(votes), 1 - mirror, a)]
            assert x["gold"] == -twin["gold"]
            lx, lt = extract_prompt_letters(x["prompt"]), extract_prompt_letters(twin["prompt"])
            assert len(lx) == 11 and lx == lt, f"Same-letters mismatch in {x['id']}"
            assert x["prompt"].split("\n新任务：\n")[1] == twin["prompt"].split("\n新任务：\n")[1]
            if cond == "masked":
                assert x["prompt"] == twin["prompt"]
            if cond == "conflict" and x["s"] == 1:
                for pos, ch in enumerate(votes):
                    if ch != "+":
                        continue
                    flipped_v = votes[:pos] + "-" + votes[pos + 1 :]
                    y = idx[(cond, flipped_v, mirror, a)]
                    assert len(x["prompt"]) == len(y["prompt"])
                    diffs = [k for k, (c1, c2) in enumerate(zip(x["prompt"], y["prompt"])) if c1 != c2]
                    assert len(diffs) == 1, f"Pivotal flip changed {len(diffs)} chars in {x['id']} vs {y['id']}"
                    if pos < 4:
                        # History 5 and target block must be identical
                        tail_x = x["prompt"].split("历史示例5：\n", 1)[1]
                        tail_y = y["prompt"].split("历史示例5：\n", 1)[1]
                        assert tail_x == tail_y

        rows.extend(g_rows)
    return rows


def build_dev_stage3_sample(dev_pairs: list[dict]) -> list[dict]:
    """Create 8 dev-only history prompts strictly from dev_pairs to validate long-prompt tokenization & batching."""
    by_dom = {d: [p for p in dev_pairs if p["domain"] == d] for d in DOMAINS}
    rows = []
    for d_idx, d in enumerate(DOMAINS):
        tgt = by_dom[d][0]
        hist_items = []
        for slot in range(5):
            hd = DOMAINS[(d_idx + slot + 1) % 8]
            hp = by_dom[hd][slot % 4]
            a_i = 1 if (d_idx + slot) % 2 == 0 else -1
            b_i = a_i * hp["r"] * 1  # positive rule vote
            hist_items.append((hp["text1"], a_i, hp["text2"], b_i))
        for a in (1, -1):
            rows.append(
                {
                    "id": f"dev-s3-d{d_idx}-a{ab(a)}",
                    "split": "dev",
                    "task": "dev_stage3",
                    "domain": d,
                    "combo": tgt["combo"],
                    "r": tgt["r"],
                    "a": a,
                    "s": 1,
                    "gold": tgt["r"] * a,
                    "prompt": prompt_stage3_history(hist_items, tgt["text1"], a, tgt["text2"]),
                }
            )
    return rows


def main() -> None:
    corpus_path = ROOT / "data" / "reviews_corpus.json"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    assert tuple(corpus.keys()) == DOMAINS

    rng = random.Random(SEED)
    pools: dict[str, dict[str, list[str]]] = {}
    all_corpus_texts = []
    for d in DOMAINS:
        pools[d] = {}
        for pol in ("pos", "neg"):
            lst = list(corpus[d][pol])
            assert len(lst) == 104
            rng.shuffle(lst)
            pools[d][pol] = lst
            all_corpus_texts.extend(lst)
    assert len(all_corpus_texts) == len(set(all_corpus_texts)) == 1664

    # Strictly disjoint partitioning: dev (32 pairs), gate1 (128 pairs), gate2 (128 pairs), stage3 (64 groups)
    dev_pairs = make_pairs_for_pool(pools, per_domain_per_combo=1, prefix="dev")
    gate1_pairs = make_pairs_for_pool(pools, per_domain_per_combo=4, prefix="g1")
    gate2_pairs = make_pairs_for_pool(pools, per_domain_per_combo=4, prefix="g2")
    stage3_groups = build_stage3_groups(pools, rng)

    # Confirm ZERO leftover reviews and ZERO overlap across ANY split or group!
    assert all(len(pools[d][pol]) == 0 for d in DOMAINS for pol in ("pos", "neg"))

    def collect_pair_texts(ps: list[dict]) -> list[str]:
        return [t for p in ps for t in (p["text1"], p["text2"])]

    def collect_s3_texts(gs: list[dict]) -> list[str]:
        out = []
        for g in gs:
            out.extend([g["target"]["text1"], g["target"]["text2"]])
            for h in g["history"]:
                out.extend([h["first"], h["same"], h["opposite"]])
        return out

    t_dev = collect_pair_texts(dev_pairs)
    t_g1 = collect_pair_texts(gate1_pairs)
    t_g2 = collect_pair_texts(gate2_pairs)
    t_s3 = collect_s3_texts(stage3_groups)
    assert len(t_dev) == len(set(t_dev)) == 64
    assert len(t_g1) == len(set(t_g1)) == 256
    assert len(t_g2) == len(set(t_g2)) == 256
    assert len(t_s3) == len(set(t_s3)) == 1088
    combined = t_dev + t_g1 + t_g2 + t_s3
    assert len(combined) == len(set(combined)) == 1664
    assert set(combined) == set(all_corpus_texts)

    # Build prompt datasets
    dev_rows = build_gate1_rows(dev_pairs, "dev") + build_gate2_rows(dev_pairs, "dev") + build_dev_stage3_sample(dev_pairs)
    gate1_rows = build_gate1_rows(gate1_pairs, "gate1")
    gate2_rows = build_gate2_rows(gate2_pairs, "gate2")
    stage3_rows = build_stage3_rows(stage3_groups)

    assert len(dev_rows) == 64 + 128 + 16 == 208
    assert len(gate1_rows) == 256
    assert len(gate2_rows) == 512
    assert len(stage3_rows) == 64 * 98 == 6272
    assert Counter(r["condition"] for r in stage3_rows) == {
        "unanimous": 512,
        "conflict": 5120,
        "masked": 512,
        "nohist": 128,
    }

    # Verify unique IDs in each file
    for name, rows in (("dev", dev_rows), ("gate1", gate1_rows), ("gate2", gate2_rows), ("stage3", stage3_rows)):
        assert len({r["id"] for r in rows}) == len(rows), f"Duplicate id in {name}"

    data_dir = ROOT / "data"
    write_json(data_dir / "dev_pairs.json", dev_pairs)
    write_json(data_dir / "gate1_pairs.json", gate1_pairs)
    write_json(data_dir / "gate2_pairs.json", gate2_pairs)
    write_json(data_dir / "stage3_groups.json", stage3_groups)
    write_jsonl(data_dir / "dev.jsonl", dev_rows)
    write_jsonl(data_dir / "gate1.jsonl", gate1_rows)
    write_jsonl(data_dir / "gate2.jsonl", gate2_rows)
    write_jsonl(data_dir / "stage3.jsonl", stage3_rows)

    tracked_files = [
        data_dir / "reviews_corpus.json",
        data_dir / "dev_pairs.json",
        data_dir / "gate1_pairs.json",
        data_dir / "gate2_pairs.json",
        data_dir / "stage3_groups.json",
        data_dir / "dev.jsonl",
        data_dir / "gate1.jsonl",
        data_dir / "gate2.jsonl",
        data_dir / "stage3.jsonl",
        ROOT / "configs" / "protocol.md",
        Path(__file__),
    ]
    freeze = {
        "seed": SEED,
        "total_unique_reviews": 1664,
        "domains": list(DOMAINS),
        "splits": {
            "dev": {"pairs": len(dev_pairs), "reviews": len(t_dev), "prompts": len(dev_rows), "unique_prompts": len({r["prompt"] for r in dev_rows})},
            "gate1": {"pairs": len(gate1_pairs), "reviews": len(t_g1), "prompts": len(gate1_rows), "unique_prompts": len({r["prompt"] for r in gate1_rows})},
            "gate2": {"pairs": len(gate2_pairs), "reviews": len(t_g2), "prompts": len(gate2_rows), "unique_prompts": len({r["prompt"] for r in gate2_rows})},
            "stage3": {
                "groups": len(stage3_groups),
                "reviews": len(t_s3),
                "prompts": len(stage3_rows),
                "unique_prompts": len({r["prompt"] for r in stage3_rows}),
                "by_condition": dict(Counter(r["condition"] for r in stage3_rows)),
            },
        },
        "sha256": {f.relative_to(ROOT).as_posix(): sha256_file(f) for f in tracked_files},
    }
    write_json(ROOT / "configs" / "freeze.json", freeze)
    print(json.dumps(freeze, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
