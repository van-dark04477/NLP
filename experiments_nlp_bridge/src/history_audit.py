"""Read-only audit of the visible 5A follow-up stimuli. No generator/model calls."""
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
import re

from history_pairs import SUBJECTS, ENDINGS

ROOT = Path(__file__).resolve().parents[1]
SIGNS = (1, -1)
LABEL = {"A": 1, "B": -1, "": None}
SINGLE = re.compile(r"评论：([^\n]+?)，标签：([AB]?)")
PAIR = re.compile(r"甲：([^\n]+?)，标签：([AB])\n乙：([^\n]+?)，标签：([AB]?)")


def read(name):
    return json.loads((ROOT / name).read_bytes())


def records(name):
    return list(map(json.loads, (ROOT / "data" / name).read_bytes().splitlines()))


def corpus(name, size):
    bank = read("data/" + name)
    data = {t: (d, p) for d, polarities in bank.items()
            for key, p in (("pos", 1), ("neg", -1)) for t in polarities[key]}
    assert len(bank) == 8 and len(data) == 16 * size
    assert set(Counter(data.values()).values()) == {size}
    return data


def audit():
    spec = read("configs/history_freeze.json")
    for file, sha in spec["sha256"].items():
        assert hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == sha, file
    old, extra = corpus("reviews.json", 32), corpus("history_extra.json", 25)
    assert not old.keys() & extra.keys()
    single = old | extra
    # Parse the added pair texts by subject and ending, independently of the RNG.
    phrases = {u + v: (d, p) for d, words in SUBJECTS.items() for u in words.split()
               for p, endings in ENDINGS.items() for v in endings.split()}
    assert len(phrases) == 8 * 15 * 24
    groups = {g["group"]: g for g in read("data/groups.json")}
    used = {t[key] for g in groups.values() for t in g["text"]
            for key in ("first", "same", "opposite")}
    assert len(used) == 432 and used <= old.keys()
    held = old.keys() - used
    prior = "\n".join(r["prompt"] for name in ("eval.jsonl", "supplement.jsonl") for r in records(name))
    assert all(u not in prior for u in held)
    original = {x["id"]: x for x in records("eval.jsonl") if x["condition"] == "clean"}
    assert len(groups) == 24 and len(original) == 384
    rows = records("history.jsonl")
    assert len(rows) == len({r["id"] for r in rows}) == spec["rows"] == 4480
    assert len({r["prompt"] for r in rows}) == spec["unique"] == 3952
    counts = Counter((x["task"], x["condition"], x["shots"]) for x in rows)
    assert {f"{t}/{c}/{k}": n for (t, c, k), n in counts.items()} == spec["counts"]
    index, books, queries = {}, defaultdict(set), defaultdict(set)
    origins, texts, domains = Counter(), defaultdict(set), {}
    for x in rows:
        task, c, k = x["task"], x["condition"], x["shots"]
        g, d, s, m, t = x["group"], x["domain"], x["s"], x["order"], x["target"]
        p = x["prompt"]
        assert domains.setdefault((task, g), d) == d
        if task == "single":
            assert x["original_id"] is None
            lines = [SINGLE.fullmatch(line).groups() for line in p.split("\n")]
            names = [u for u, a in lines]
            assert len(set(names)) == len(names) == k + 1
            target = names[-1]
            assert target in held and single[target] == (d, int(t))
            assert not held.intersection(names[:-1]) and lines[-1][1] == ""
            assert x["gold"] == s * single[target][1]
            queries[g].add(target)
            books[g].update(names[:-1])
            seen_domains = [single[u][0] for u in names[:-1]]
            assert d not in seen_domains and len(set(seen_domains)) == min(k, 5)
            pol = [single[u][1] for u in names[:-1]]
            for i in range(0, k - 4, 5):
                assert len(set(seen_domains[i:i+5])) == 5 and abs(sum(pol[i:i+5])) == 1
            labels = [LABEL[a] for u, a in lines[:-1]]
            errors = [i for i, (a, y) in enumerate(zip(labels, pol)) if a != s*y]
            assert len(errors) == {"clean": 0, "mixed4": 4, "mixed6": 6, "last_wrong": 1}[c]
            if k >= 10:
                for i in range(0, k, 10):
                    assert len({single[u] for u in names[i:i+10]}) == 10
                if c == "last_wrong":
                    assert errors == [9]
                else:
                    assert sum(labels) == 0 and 9 not in errors
        else:
            assert task == "pair"
            ref = original[x["original_id"]]
            assert (g, d, s, m, x["gold"]) == tuple(ref[key] for key in
                    ("group", "domain", "s", "mirror", "gold"))
            origins[ref["id"], c, k] += 1
            if c == "preface":
                assert p == ref["prompt"]
                p = p.split("\n\n", 1)[1]
            if k == 5:
                assert p == ref["prompt"].split("\n\n", 1)[1]
            lines = [PAIR.fullmatch(line).groups() for line in p.split("\n\n")]
            assert len(lines) == k + 1
            assert len({u for a, _, b, _ in lines for u in (a, b)}) == 2 * len(lines)
            for i, (u, a, v, b) in enumerate(lines):
                bank = phrases if i < k - 5 else old
                du, pu = bank[u]
                dv, pv = bank[v]
                assert du == dv
                if bank is phrases:
                    assert u not in old and v not in old
                    texts[g].update((u, v))
                if i == k:
                    assert du == d and b == "" and t == f"{LABEL[a]}_{pu*pv}"
                    assert x["gold"] == s * LABEL[a] * pu * pv
                else:
                    assert du != d and du == groups[g]["text"][(i-k) % 5]["domain"]
                    assert LABEL[b] * LABEL[a] * pu * pv == s
        key = task, g, t, c, k, m, s
        assert key not in index
        index[key] = lines

    for task, n, targets, lens in [("single", 40, ["1", "-1"], (0, 1, 5, 10, 20)),
                                  ("pair", 24, ["1_1", "1_-1", "-1_1", "-1_-1"], (0, 1, 5, 10))]:
        assert set(Counter(domains[task, i] for i in range(n)).values()) == {n // 8}
        cells = [("clean", k) for k in lens] + ([("preface", 5)] if task == "pair"
                 else [(c, 10) for c in ("mixed4", "mixed6", "last_wrong")])
        for g, t, (c, k), m, s in product(range(n), targets, cells, (0, 1), SIGNS):
            z = index[task, g, t, c, k, m, s]
            base = index[task, g, t, "clean", max(lens), m, s][-k-1:]
            twin = index[task, g, t, c, k, 1-m, -s]
            flip = index[task, g, t, c, k, m, -s]
            assert z[-1] == twin[-1] == flip[-1] == base[-1]
            assert z[:-1] == index[task, g, targets[0], c, k, m, s][:-1]
            assert [a[:-1] for a in z] == [a[:-1] for a in flip] == [a[:-1] for a in base]
            assert [a[1::2] for a in z] == [a[1::2] for a in twin]
            assert all(a[-1] != b[-1] for a, b in zip(z[:-1], flip[:-1]))
            if c in ("clean", "preface"):
                assert z == base
            if task == "single":
                for (u, _), (v, _) in zip(z[:-1], twin[:-1]):
                    assert single[u] == (single[v][0], -single[v][1])
                if k >= 10:
                    assert {a[0] for a in z} == {a[0] for a in twin}
            else:
                assert all(a[0] == b[0] and a[2] != b[2] for a, b in zip(z[:-1], twin[:-1]))
        if task == "pair":
            assert all(origins[r, c, k] == 1 for r in original for c, k in cells)
    assert all(len(queries[g]) == 2 and len(books[g]) == 20 for g in range(40))
    assert set.union(*queries.values()) == held and len(set.union(*books.values())) == 800
    assert all(len(texts[g]) == 15 for g in range(24)) and len(set.union(*texts.values())) == 360
    return dict(status="ok", rows=len(rows), unique_prompts=spec["unique"], hashes=len(spec["sha256"]),
                single=dict(groups=len(books), held_out_targets=len(held), history_texts=800),
                pair=dict(groups=len(groups), original_clean_replays=len(original), added_texts=360))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable data checks.")
    print(json.dumps(audit(), indent=2))
