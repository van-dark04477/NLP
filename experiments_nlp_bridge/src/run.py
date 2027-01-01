"""Offline Qwen scoring for 5A. Run with --models <dir> --key base instruct."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = dict(base="8faed761d45a263340a0528343f099c05c9a4323",
                 instruct="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def dump(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2)+"\n").encode())

def load_data():
    spec = json.loads((ROOT/"configs/freeze.json").read_bytes())
    for name,digest in spec["sha256"].items():
        assert sha((ROOT/name.replace("\\","/")).read_bytes())==digest, name
    data = (ROOT/"data/eval.jsonl").read_bytes()
    rows = list(map(json.loads, data.splitlines()))
    assert len({x["id"] for x in rows})==len(rows)==spec["prompts"]
    assert dict(Counter(r["condition"] for r in rows))==spec["counts"]
    return rows, sha(data)

def encode(path, prompts, chat):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True, trust_remote_code=False)
    strings = prompts
    if chat:
        strings = [tok.apply_chat_template([dict(role="user",content=p)], tokenize=False,
                                           add_generation_prompt=True) for p in prompts]
    encoder = tok.backend_tokenizer
    def run(items):
        return [x.ids for x in encoder.encode_batch(items, add_special_tokens=False)]
    tokens = run(strings)
    labels = run(["A","B"])
    assert labels==[[32],[33]]
    for char, label in zip(["A","B"],labels):
        for pos in range(0,len(strings),512):
            continued = run([p+char for p in strings[pos:pos+512]])
            assert all(ids==tokens[pos+i]+label for i,ids in enumerate(continued)), (pos,char)
    return tokens, tok.pad_token_id, sha(json.dumps(tokens,separators=(",",":")).encode())

@torch.inference_mode()
def run(key, options):
    start = time.perf_counter()
    rows, datahash = load_data()
    prompts = list(dict.fromkeys(x["prompt"] for x in rows))
    index = {p:i for i,p in enumerate(prompts)}
    ckpt = key.split("_")[0]
    path = options.models / ("Qwen2.5-1.5B" + ("-Instruct" if ckpt=="instruct" else ""))
    manifest = json.loads((path/"manifest.json").read_bytes())
    assert manifest["revision"]==REVISIONS[ckpt]
    assert manifest["repo"]=="Qwen/"+path.name
    for name, spec in manifest["files"].items():
        assert (path/name).stat().st_size==spec["size"]
    dump(ROOT/f"configs/{ckpt}_model.json",manifest)
    tokens, pad, tokhash = encode(path,prompts,key.endswith("_chat"))
    lengths = list(map(len,tokens))
    meta = dict(key=key, model=manifest["repo"], revision=manifest["revision"],
                interface="native_chat" if key.endswith("_chat") else "raw",
                dataset_sha256=datahash, token_ids_sha256=tokhash, code_sha256=sha(Path(__file__).read_bytes()),
                prompts=len(rows), unique=len(tokens), min_tokens=min(lengths), max_tokens=max(lengths),
                total_unique_tokens=sum(lengths), token_ids={"A":32,"B":33},
                device=torch.cuda.get_device_name(0), pytorch=torch.__version__, cuda=torch.version.cuda,
                transformers=transformers.__version__, python=platform.python_version(),
                dtype="bf16 backbone, fp32 final projection",attention="sdpa",batch=options.batch,
                started_utc=datetime.now(timezone.utc).isoformat())
    print(json.dumps(meta), flush=True)
    assert torch.cuda.is_bf16_supported()
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True,
        use_safetensors=True, trust_remote_code=False, attn_implementation="sdpa").to("cuda").eval()
    weights = model.lm_head.weight[[32,33]].float().contiguous()
    def infer(batch):
        # Right padding cannot influence earlier hidden states under causal attention.
        ll = [len(t) for t in batch]
        inputs = torch.tensor([t+[pad]*(max(ll)-len(t)) for t in batch],device="cuda")
        hidden = model.model(input_ids=inputs, use_cache=False, return_dict=True).last_hidden_state
        last = hidden[torch.arange(len(ll),device="cuda"),torch.tensor(ll,device="cuda")-1]
        return torch.nn.functional.linear(last.float(),weights).cpu()
    order = sorted(range(len(tokens)), key=lambda i:lengths[i])
    # Compare a mixed-length batch against unpadded singletons and full HF head.
    checks = [tokens[i] for i in [order[0],order[len(order)//2],order[-1]]]
    efficient = infer(checks)
    single = torch.cat([infer([t]) for t in checks])
    direct = torch.cat([model(input_ids=torch.tensor([t],device="cuda"),use_cache=False,
        logits_to_keep=1).logits[:, -1,32:34].float().cpu() for t in checks])
    meta["check"] = dict(mixed_logits=efficient.tolist(),single_logits=single.tolist(),
                         full_bf16_head_logits=direct.tolist(),
                         max_abs_batch_vs_single=float((efficient-single).abs().max()),
                         max_abs_single_vs_full=float((single-direct).abs().max()))
    print(key,"checks",meta["check"],flush=True)
    root = ROOT/"results"
    root.mkdir(exist_ok=True)
    identity = sha(json.dumps([datahash,tokhash,meta["revision"],meta["code_sha256"],meta["batch"],meta["pytorch"]]).encode())
    cache = options.models.parent/"scores"/(key+"-"+identity+".jsonl")
    cache.parent.mkdir(exist_ok=True)
    scores = {}
    if cache.exists():
        for line in cache.read_bytes().splitlines():
            i,la,lb = json.loads(line)
            scores[i]=(la,lb)
    meta["resumed"] = len(scores)
    remain = [i for i in order if i not in scores]
    elapsed = time.perf_counter()
    with cache.open("a",encoding="utf8") as f:
        for offset in range(0,len(remain),options.batch):
            batch = remain[offset:offset+options.batch]
            result = infer([tokens[i] for i in batch]).tolist()
            for i,(la,lb) in zip(batch,result):
                assert math.isfinite(la) and math.isfinite(lb)
                scores[i]=(la,lb)
                f.write(json.dumps([i,la,lb])+"\n")
            f.flush()
            if offset%(options.batch*10)==0 or len(scores)==len(tokens):
                print(key,len(scores),"/",len(tokens),"sec",round(time.perf_counter()-elapsed,2),
                      "peak MiB",round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    assert len(scores)==len(tokens)
    out = root/(key+".jsonl")
    with out.open("wb") as f:
        for row in rows:
            row = row.copy()
            prompt = row.pop("prompt")
            i = index[prompt]
            la,lb = scores[i]
            row.update(g=la-lb, logit_a=la, logit_b=lb, ntokens=lengths[i], prompt_sha256=sha(prompt.encode()))
            f.write((json.dumps(row,ensure_ascii=False)+"\n").encode())
    meta.update(seconds=time.perf_counter()-start, scoring_seconds=time.perf_counter()-elapsed,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), output_sha256=sha(out.read_bytes()))
    dump(root/(key+"_run.json"),meta)
    print(key,"finished",round(meta["seconds"],2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--key",nargs="+",choices=["base","instruct","instruct_chat"],default=["base","instruct"])
    p.add_argument("--batch",type=int,default=24)
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(20261224)
    for key in args.key:
        run(key,args)
        torch.cuda.empty_cache()
