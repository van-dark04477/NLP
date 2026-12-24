"""Diagnose mixed-batch differences on dev only. Never retry a formal question."""
import argparse

from score import (Engine, MANIFEST, Meter, ROOT, check_files, digest, load,
                   prepare, rows, save, timestamp)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int, choices=range(5))
    args = parser.parse_args()
    cache = ROOT.parent/"tmp/lm-large"
    registry = load(MANIFEST)
    spec = registry["models"][args.index]
    out = ROOT/"results"/spec["key"]
    path = out/"lock.json"
    lock = load(path)
    assert spec == lock["spec"]
    for rel, expected in lock["proof"].items():
        assert digest(ROOT.parent/rel) == expected
    assert digest(cache/spec["file"]) == spec["sha256"]
    sample = lock["dev"]["comparisons"]
    assert any(not pair["same_decision"] for pair in sample)
    dev = {r["id"]:r for r in rows("dev")}
    records = [dev[item["id"]] for item in sample]
    reference = check_files(cache, spec)
    engine = Engine(cache/"cuda13", cache/spec["file"], lock["config"], registry["llama_dll"])
    inp = prepare(records, spec, reference, engine)
    # Measure steady-state memory separately from mapping/loading the file.
    engine.score([inp[0]])
    meter = Meter()
    scores = {x["id"]:[] for x in records}
    for order in (range(6), reversed(range(6)), (3, 5, 1, 0, 4, 2)):
        for i in order:
            scores[records[i]["id"]].append(engine.score([inp[i]])[0]["g"])
    mem = meter.finish()
    engine.close()
    stable = sum(len({(x > 0)-(x < 0) for x in seq})==1 for seq in scores.values())
    report = dict(key=spec["key"], lock_sha256=digest(path), split="dev", at=timestamp(),
                  repetitions=3, comparison_ids=list(scores), g=scores, stable=stable,
                  maximum_range=max(max(v)-min(v) for v in scores.values()),
                  post_warmup=mem)
    save(out/"dev_repeat.json", report)
    print(spec["key"], "stable", stable, "max range", report["maximum_range"], mem, flush=True)


if __name__ == "__main__":
    main()
