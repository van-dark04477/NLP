"""Check an independent dev split, lock the deployment, then score one eligible stage."""
import argparse
import hashlib
import json
import os
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import psutil
import pynvml as nv
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from backend import Engine, digest

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "experiments_new_models"
STAGES = ("gate1", "gate2", "stage3")
MANIFEST = ROOT / "configs/models.json"


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    tmp.replace(path)


def rows(stage):
    freeze = load(OLD / "configs/freeze.json")
    rel = f"data/{stage}.jsonl"
    if digest(OLD / rel) != freeze["sha256"][rel]:
        raise ValueError("Test set changed")
    return [json.loads(line) for line in (OLD / rel).read_bytes().splitlines()]


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Meter:
    def __init__(self):
        nv.nvmlInit()
        self.device = nv.nvmlDeviceGetHandleByIndex(0)
        self.process = psutil.Process()
        self.done = threading.Event()
        self.values = []
        self.thread = threading.Thread(target=self.measure, daemon=True)
        self.sample()
        self.thread.start()

    def sample(self):
        gpu = nv.nvmlDeviceGetMemoryInfo(self.device)
        self.values.append((gpu.used, self.process.memory_info().rss, psutil.virtual_memory().available))

    def measure(self):
        while not self.done.wait(0.20):
            self.sample()

    def finish(self):
        self.done.set()
        self.thread.join()
        self.sample()
        gpu, rss, avail = zip(*self.values)
        return dict(gpu=nv.nvmlDeviceGetName(self.device), driver=nv.nvmlSystemGetDriverVersion(),
                    gpu_initial_mib=round(gpu[0]/2**20), gpu_device_peak_mib=round(max(gpu)/2**20),
                    process_peak_mib=round(max(rss)/2**20), min_free_ram_mib=round(min(avail)/2**20),
                    samples=len(gpu))


def check_files(cache, spec):
    def original(name):
        return cache / f"{spec['index']}-{name}"
    for name, sha in spec["files"].items():
        if digest(original(name)) != sha:
            raise ValueError(f"File mismatch {name}")
    config = load(original("tokenizer_config.json"))
    source = (original("chat_template.jinja").read_text(encoding="utf8")
              if "chat_template.jinja" in spec["files"] else config["chat_template"])
    # HF's assistant generation markers annotate training masks, no text emitted.
    source = source.replace("{%- generation %}", "{%- if true %}").replace("{%- endgeneration %}", "{%- endif %}")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    template = env.from_string(source)
    tok = Tokenizer.from_file(str(original("tokenizer.json")))
    if tok.truncation or tok.padding:
        raise ValueError("Unexpected padding/truncation")
    return config, template, tok.compile()


def prepare(records, spec, reference, engine):
    config, template, tok = reference
    inputs = []
    for r in records:
        text = template.render(messages=[dict(role="user", content=r["prompt"])],
                               add_generation_prompt=True, enable_thinking=False,
                               bos_token=config.get("bos_token"), eos_token=config.get("eos_token"))
        if text != spec["prefix"] + r["prompt"] + spec["suffix"]:
            raise ValueError("Unexpected chat template output")
        ref, a, b = [tok.encode(text + tag, add_special_tokens=False).ids for tag in ("", "A", "B")]
        if a != ref+[spec["a"]] or b != ref+[spec["b"]]:
            raise ValueError("Bad answer boundary in reference tokenizer")
        if engine:
            engine.check(text, ref)
            if engine.letters != (spec["a"], spec["b"]):
                raise ValueError("GGUF letter mismatch")
        inputs.append(ref)
    return inputs


def dev(engine, inp, records, spec, conf):
    # Check all 208 templates. Time a predetermined subset, never rank dev accuracy.
    by_task = defaultdict(list)
    for i, r in enumerate(records):
        by_task[r["task"]].append(i)
    sampled = []
    for task, idx in by_task.items():
        stride = {"gate1": 2, "gate2": 16, "dev_stage3": 8}[task]
        sampled.extend(sorted(set(idx[::stride]+[max(idx, key=lambda i: len(inp[i]))])))
    engine.score([inp[sampled[0]]])
    single, summary = {}, {}
    for task, idx in by_task.items():
        selected = [i for i in sampled if i in idx]
        start = time.perf_counter()
        for i in selected:
            single[i] = engine.score([inp[i]])[0]["g"]
        dt = time.perf_counter()-start
        summary[task] = dict(checked=len(idx), timed=len(selected), max_tokens=max(len(inp[i]) for i in idx),
                             questions_per_minute=round(len(selected)*60/dt, 3))
        print("dev", task, summary[task], flush=True)
    comparisons = []
    for i, j in [(sampled[0], sampled[-1]), (sampled[-2], sampled[1]), (sampled[2], sampled[-4])]:
        if conf["slots"] > 1:
            check = engine.score([inp[i], inp[j]])
        else:
            check = [engine.score([inp[k]])[0] for k in (i, j)]
        for k, row in zip((i, j), check):
            a, b = single[k], row["g"]
            comparisons.append(dict(id=records[k]["id"], abs_gap_difference=abs(a-b),
                                    same_decision=(a > 0)-(a < 0) == (b > 0)-(b < 0)))
    # Single-sequence scoring is fixed for all formal runs, even on a perfect match.
    return dict(key=spec["key"], checked=len(inp), throughput=summary, comparisons=comparisons,
                comparison_batch=conf["slots"], letter_ids=engine.letters, layers=engine.layers,
                vocabulary=engine.n_vocab, at=timestamp())


def row_output(r, result, lock_sha, elapsed):
    rec = {k: v for k, v in r.items() if k not in ("prompt", "text1", "text2")}
    return dict(**rec, **result, prompt_sha256=hashlib.sha256(r["prompt"].encode()).hexdigest(),
                lock_sha256=lock_sha, seconds=round(elapsed, 6))


def score(engine, inp, records, out, stage, lock_sha):
    pending = out / f"{stage}.pending"
    prior = []
    if pending.exists():
        with pending.open("rb+") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    f.truncate(f.tell()-len(line))
                    break
                item = json.loads(line)
                if item["lock_sha256"] != lock_sha or item["id"] != records[len(prior)]["id"]:
                    raise ValueError("Resume mismatch")
                prior.append(item)
    total = sum(z["seconds"] for z in prior)
    with pending.open("ab") as f:
        for k in range(len(prior), len(records)):
            t = time.perf_counter()
            result = engine.score([inp[k]])[0]
            elapsed = time.perf_counter()-t
            total += elapsed
            item = row_output(records[k], result, lock_sha, elapsed)
            f.write((json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n").encode())
            f.flush()
            if k % 32 == 0 or k+1 == len(inp):
                print(timestamp(), stage, k+1, "/", len(inp), round((k+1)*60/total, 1), "q/min", flush=True)
    return dict(forward_seconds=round(total, 3), resumed=len(prior), count=len(inp),
                max_tokens=max(map(len, inp)), questions_per_minute=round(60*len(inp)/total, 3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int, choices=range(5))
    p.add_argument("stage", choices=("check", "dev", *STAGES))
    p.add_argument("--cache", type=Path, default=ROOT.parent/"tmp/lm-large")
    p.add_argument("--layers", type=int, help="dev only, 999 for maximum offload")
    p.add_argument("--ubatch", type=int, default=512)
    p.add_argument("--slots", type=int, default=2, choices=[1, 2])
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()
    cache, stage = args.cache.resolve(), args.stage
    meta = load(MANIFEST)
    spec = meta["models"][args.index]
    weight, out = cache/spec["file"], ROOT/"results"/spec["key"]
    reference = check_files(cache, spec)
    if stage == "check":
        sizes = list(map(len, prepare(rows("dev"), spec, reference, None)))
        print(spec["key"], len(sizes), min(sizes), max(sizes))
        return
    out.mkdir(exist_ok=True, parents=True)
    lock = out/"lock.json"
    proof = {str(path.relative_to(ROOT.parent).as_posix()): digest(path) for path in
             [MANIFEST, Path(__file__).resolve(), ROOT/"src/backend.py", ROOT/"configs/protocol.md",
              OLD/"configs/freeze.json", OLD/"src/analyze.py"]}
    if stage == "dev":
        if lock.exists() or args.layers is None:
            raise ValueError("Supply --layers for a new, unlocked deployment")
        conf = dict(gpu_layers=args.layers, ubatch=args.ubatch, threads=args.threads,
                    slots=args.slots, ctx_per_seq=1024, formal_batch=1, thinking=False)
    else:
        if args.layers is not None or (out/f"{stage}.jsonl").exists():
            raise ValueError("No overrides or reruns on formal data")
        frozen = load(lock)
        if frozen["proof"] != proof or frozen["spec"] != spec:
            raise ValueError("Frozen implementation changed")
        conf = frozen["config"]
        for earlier in STAGES[:STAGES.index(stage)]:
            check = load(out/f"{earlier}_analysis.json")
            if not check["passed"] or check["score_sha256"] != digest(out/f"{earlier}.jsonl"):
                raise ValueError("Not eligible")
    if weight.stat().st_size != spec["size"] or digest(weight) != spec["sha256"]:
        raise ValueError("Invalid model checksum")
    records = rows(stage)
    start = timestamp()
    meter = Meter()
    engine = Engine(cache/"cuda13", weight, conf, meta["llama_dll"])
    inputs = prepare(records, spec, reference, engine)
    print("validated inputs", len(inputs), conf, flush=True)
    if stage == "dev":
        report = dev(engine, inputs, records, spec, conf)
    else:
        report = score(engine, inputs, records, out, stage, digest(lock))
    report.update(start=start, end=timestamp(), resources=meter.finish())
    engine.close()
    print(report, flush=True)
    if stage == "dev":
        if report["resources"]["gpu_device_peak_mib"] - report["resources"]["gpu_initial_mib"] < 500:
            raise ValueError("CUDA offload not observed")
        save(lock, dict(spec=spec, config=conf, proof=proof, dev=report))
    else:
        save(out/f"{stage}_run.json", report)
        os.replace(out/f"{stage}.pending", out/f"{stage}.jsonl")


if __name__ == "__main__":
    main()
