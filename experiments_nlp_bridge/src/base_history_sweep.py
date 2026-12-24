"""Base-only extensions to the frozen demonstration task. Never changes the original runs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data/base_sweep.jsonl"
SEED = 251205
FLIP = {"A": "B", "B": "A"}


def clean_index(data):
    return {(r["group"], r["shots"], r["order"], r["s"], r["target"]): r
            for r in data if r["task"] == "single" and r["condition"] == "clean" and r["shots"]}


def fixed_masks(seq, twin, group):
    """Use the original mirror at complete within-domain pairs in each ten.
    The last five contain one slot from each pair. All shorter histories are suffixes.
    """
    rng = Random(SEED + group)
    ranked = []
    for start in (0, 10):
        pairs = []
        for i in range(start + 5, start + 10):
            j = seq.index(twin[i][:-1] + FLIP[twin[i][-1]])
            assert start <= j < start + 5
            assert twin[j][:-1] == seq[i][:-1]
            if i != 19:
                pairs.append((i, j))
        rng.shuffle(pairs)
        ranked.append(pairs)
    return {20*n: {i for block in ranked for pair in block[:n] for i in pair}
            for n in (1, 2, 3)}


def label_masks(seq, group, k):
    """Continue the original text-fixed perturbations at 5 and 20; reuse 10 as is."""
    rng = Random(SEED + 100*k + group)
    labels = [line[-1] for line in seq]
    masks = {"last": {k - 1}}
    for rate in (40, 60):
        count = k*rate//100
        mask = set()
        for y in "AB":
            pool = [i for i in range(k-1) if labels[i] == y]
            mask.update(rng.sample(pool, count//2))
        if count % 2:  # three of five: one extra error, balanced by the mirrored orientation
            mask.add(rng.choice(sorted(set(range(k-1)) - mask)))
        masks[str(rate)] = mask
    return masks


def generate(data):
    idx = clean_index(data)
    assert len(idx) == 1280
    result = []
    for (g, k, o, s, t), r in sorted(idx.items()):
        if k == 1:
            continue
        lines = r["prompt"].splitlines()
        twin = idx[g, k, 1-o, -s, t]["prompt"].splitlines()
        original = idx[g, 20, 0, 1, "1"]["prompt"].splitlines()[:-1]
        opposite = idx[g, 20, 1, -1, "1"]["prompt"].splitlines()[:-1]
        assert lines[-1] == twin[-1] and all(a[-1] == b[-1] for a,b in zip(lines, twin))
        for rate, slots in fixed_masks(original, opposite, g).items():
            mask = {i-(20-k) for i in slots if i >= 20-k}
            assert len(mask)*100 == rate*k and k-1 not in mask
            sample = [twin[i] if i in mask else v for i, v in enumerate(lines)]
            assert len({v[:-1] for v in sample[:-1]}) == k
            if k >= 10:
                assert sorted(v[:-1] for v in sample) == sorted(v[:-1] for v in lines)
            result.append(dict(r, id=f"reviews{rate}-{r['id']}", condition=f"reviews{rate}",
                               prompt="\n".join(sample), positions=sorted(mask), original_id=r["id"]))
        if k != 10:
            for code, mask in label_masks(original[-k:], g, k).items():
                sample = [v[:-1] + FLIP[v[-1]] if i in mask else v for i,v in enumerate(lines)]
                assert len(mask) == (1 if code == "last" else int(code)*k//100)
                assert (k-1 in mask) == (code == "last")
                if code != "last" and len(mask) % 2 == 0:
                    assert sorted(x[-1] for x in sample) == sorted(x[-1] for x in lines)
                result.append(dict(r, id=f"labels{code}-{r['id']}", condition=f"labels{code}",
                                   prompt="\n".join(sample), positions=sorted(mask), original_id=r["id"]))
    assert len(result) == len({r["id"] for r in result}) == 4800
    return result


def serialize(rows):
    return "".join(json.dumps(x, ensure_ascii=False)+"\n" for x in rows).encode()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, help="Local checkpoint root. Omit to build data only.")
    parser.add_argument("--batch", type=int, default=24)
    args = parser.parse_args()
    source = (ROOT/"data/history.jsonl").read_bytes()
    assert sha256(source).hexdigest() == json.loads((ROOT/"configs/history_freeze.json").read_bytes())["sha256"]["data/history.jsonl"]
    rows = generate(list(map(json.loads,source.splitlines())))
    raw = serialize(rows)
    if not PATH.exists():
        PATH.write_bytes(raw)
    assert PATH.read_bytes() == raw
    digest = sha256(raw).hexdigest()
    print("Base sweep", len(rows), digest, flush=True)
    if args.models:
        from history_run import torch, read_data, score
        read_data()
        torch.set_num_threads(3)
        torch.manual_seed(SEED)
        score(args, "base_sweep", rows, digest)
