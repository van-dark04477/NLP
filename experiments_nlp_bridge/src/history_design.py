"""Create a separate, demonstration-only test set without touching the original 5A."""
import json
import hashlib
import random
from collections import Counter
from itertools import product
from pathlib import Path

from history_pairs import build_pairs

ROOT = Path(__file__).resolve().parents[1]
SEED = 251205
SIGNS = (1, -1)
LENS = (0, 1, 5, 10, 20)


def read(name):
    return json.loads((ROOT / name).read_bytes())


def letter(y):
    return {1: "A", -1: "B"}[y]


def build_single():
    rng = random.Random(SEED)
    old = read("data/reviews.json")
    new = read("data/history_extra.json")
    domains = sorted(old)
    assert len(domains) == 8 and sorted(new) == domains
    used = {p[k] for b in read("data/groups.json") for p in b["text"]
            for k in ("first", "same", "opposite")}
    assert len(used) == 432
    hist, queries, all_texts = {}, {}, []
    for d in domains:
        for pol, key in zip(SIGNS, ("pos", "neg")):
            all_texts.extend(old[d][key] + new[d][key])
            queries[d, pol] = [x for x in old[d][key] if x not in used]
            # Mix sources before selecting positions. No source-specific length step.
            hist[d, pol] = [x for x in old[d][key] if x in used] + new[d][key]
            assert len(queries[d, pol]) == 5 and len(hist[d, pol]) == 52
            rng.shuffle(queries[d, pol])
            rng.shuffle(hist[d, pol])
    assert len(all_texts) == len(set(all_texts)) == 912
    assert all(x == x.strip() and not set("AB\n：") & set(x) for x in all_texts)
    rows, seen = [], set()
    for rep in range(5):
        ds = domains.copy()
        rng.shuffle(ds)
        for j, d in enumerate(ds):
            group = rep * 8 + j
            others = [ds[(j + t) % 8] for t in range(1, 6)]
            bank = {(h, b, p): hist[h, p].pop() for h, b, p in product(others, range(2), SIGNS)}
            targets = {p: queries[d, p].pop() for p in SIGNS}
            texts = set(bank.values()) | set(targets.values())
            assert len(texts) == 22 and not seen & texts and d not in others
            seen.update(texts)
            slots = []
            for b in (0, 1):
                signs = [1, 1, -1, -1, rng.choice(SIGNS)]
                rng.shuffle(signs)
                for orientation in SIGNS:
                    half = [(h, b, p * orientation) for h, p in zip(others, signs)]
                    rng.shuffle(half)
                    slots.extend(half)
            assert sum(p for h, b, p in slots[-10:]) == 0
            # Two corruptions preserve label counts AND the final example.
            # Count errors equally on both sides of five. They measure loss of
            # fidelity to the original mapping, not recovery of an objective truth.
            corrupt = {}
            for n in (4, 6):
                corrupt[n] = set()
                for pol in SIGNS:
                    indices = [i for i in range(10, 19) if slots[i][2] == pol]
                    corrupt[n].update(rng.sample(indices, n // 2))
            designs = [("clean", k, set()) for k in LENS] + [
                ("mixed4", 10, corrupt[4]), ("mixed6", 10, corrupt[6]),
                ("last_wrong", 10, {19})]
            for cond, k, err in designs:
                for order, s, t in product((0, 1), SIGNS, SIGNS):
                    lines = []
                    for i in range(20-k, 20):
                        h, b, p = slots[i]
                        p *= -1 if order else 1
                        lab = s * p * (-1 if i in err else 1)
                        lines.append(f"评论：{bank[h,b,p]}，标签：{letter(lab)}")
                    lines.append(f"评论：{targets[t]}，标签：")
                    prompt = "\n".join(lines)
                    rows.append(dict(id=f"single-{group:02d}-{cond}-{k}-{order}-{s}-{t}",
                                     task="single", group=group, domain=d, condition=cond,
                                     shots=k, s=s, target=str(t), order=order, gold=s*t,
                                     prompt=prompt, original_id=None))
    assert len(seen) == 880 and all(len(h) == 2 for h in hist.values())
    assert len(rows) == 2560
    index = {(r["group"],r["condition"],r["shots"],r["order"],r["s"],r["target"]): r["prompt"]
             for r in rows}
    for (g,c,k,m,s,t), x in index.items():
        y = index[g,c,k,m,-s,t]
        z = index[g,c,k,1-m,-s,t]
        assert len(x) == len(y) and sum(a != b for a,b in zip(x,y)) == k
        assert [v[-1] for v in x.splitlines()] == [v[-1] for v in z.splitlines()]
        assert x.splitlines()[-1] == z.splitlines()[-1]
        assert len(x.splitlines()) == k+1
        if c == "clean":
            assert index[g,c,20,m,s,t].endswith(x)
        else:
            base = index[g,"clean",k,m,s,t]
            assert sum(a != b for a,b in zip(x,base)) == {"mixed4":4,"mixed6":6,"last_wrong":1}[c]
            if c != "last_wrong":
                assert base.splitlines()[-2:] == x.splitlines()[-2:]
                assert Counter(base) == Counter(x)
    return rows


def build():
    rows = build_single() + build_pairs()
    old = {x["id"]: x for x in map(json.loads,(ROOT/"data/eval.jsonl").read_bytes().splitlines())}
    for x in list(rows):
        if x["task"] == "pair" and x["shots"] == 5:
            orig = old[x["original_id"]]
            assert orig["prompt"].split("\n\n", 1)[1] == x["prompt"]
            assert orig["gold"] == x["gold"]
            rows.append(dict(x, condition="preface", id=x["id"]+"-preface", prompt=orig["prompt"]))
    assert len({r["id"] for r in rows}) == len(rows) == 4480
    return rows


def write_once(path, raw):
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"{path} already contains a different design")
    path.write_bytes(raw)


if __name__ == "__main__":
    rows = build()
    data = "data/history.jsonl"
    write_once(ROOT/data, "".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows).encode())
    sources = [data, "data/groups.json", "data/eval.jsonl", "data/reviews.json", "data/history_extra.json",
               "src/history_design.py", "src/history_pairs.py", "src/history_run.py",
               "src/run.py", "configs/history_protocol.md", "configs/base_model.json", "configs/instruct_model.json"]
    freeze = dict(seed=SEED, rows=len(rows), unique=len({x["prompt"] for x in rows}),
                  counts=Counter(f"{x['task']}/{x['condition']}/{x['shots']}" for x in rows),
                  sha256={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in sources})
    text = json.dumps(freeze,indent=2,ensure_ascii=False)+"\n"
    write_once(ROOT/"configs/history_freeze.json", text.encode())
    print(text)
