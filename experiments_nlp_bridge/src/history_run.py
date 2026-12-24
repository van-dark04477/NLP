"""Run 5A demonstrations on the original local checkpoints. Writes only results/history/."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import torch
import transformers
from transformers import AutoModelForCausalLM

from run import ROOT, REVISIONS, dump, encode, sha


def read_data():
    config = json.loads((ROOT/"configs/history_freeze.json").read_bytes())
    for name,digest in config["sha256"].items():
        assert sha((ROOT/name).read_bytes()) == digest, name
    raw = (ROOT/"data/history.jsonl").read_bytes()
    rows = list(map(json.loads,raw.splitlines()))
    assert len(rows) == config["rows"]
    assert len(set(x["prompt"] for x in rows)) == config["unique"]
    return rows,sha(raw)


def verify(folder, ckpt):
    frozen = json.loads((ROOT/f"configs/{ckpt}_model.json").read_bytes())
    assert frozen["revision"] == REVISIONS[ckpt] and frozen["repo"] == "Qwen/"+folder.name
    for name,spec in frozen["files"].items():
        digest = hashlib.sha256()
        with (folder/name).open("rb") as f:
            for block in iter(lambda:f.read(8*1024*1024),b""):
                digest.update(block)
        assert spec["sha256"] == digest.hexdigest(), name
    return frozen


@torch.inference_mode()
def score(args, key, rows, datahash):
    start = time.perf_counter()
    ckpt = key.split("_")[0]
    path = args.models/("Qwen2.5-1.5B" + ("-Instruct" if ckpt=="instruct" else ""))
    print(key,"verifying weights and tokenizer",flush=True)
    manifest = verify(path, ckpt)
    prompts = list(dict.fromkeys(x["prompt"] for x in rows))
    tokens,pad,tokenhash = encode(path,prompts,key.endswith("_chat"))
    lengths = list(map(len,tokens))
    out = ROOT/"results/history"
    out.mkdir(exist_ok=True)
    meta = dict(key=key,model=manifest["repo"],revision=manifest["revision"],
                dataset_sha256=datahash, token_ids_sha256=tokenhash,
                code_sha256=sha(Path(__file__).read_bytes()), prompts=len(rows),
                unique=len(prompts),total_tokens=sum(lengths),min_tokens=min(lengths),max_tokens=max(lengths),
                device=torch.cuda.get_device_name(0), cuda=torch.version.cuda, python=platform.python_version(),
                pytorch=torch.__version__, transformers=transformers.__version__, batch=args.batch,
                dtype="bf16 backbone, fp32 full final projection",attention="sdpa",
                token_ids={"A":32,"B":33})
    print(meta,flush=True)
    cache = args.models.parent/"scores"/("history-"+key+"-"+sha(json.dumps(meta).encode())+".jsonl")
    cache.parent.mkdir(exist_ok=True)
    scores = {}
    if cache.exists():
        for line in cache.read_bytes().splitlines():
            i,v = json.loads(line)
            assert i not in scores
            scores[i] = v
    meta.update(resumed=len(scores),started_utc=datetime.now(timezone.utc).isoformat())
    assert torch.cuda.is_bf16_supported()
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,local_files_only=True,
            use_safetensors=True,trust_remote_code=False,attn_implementation="sdpa").to("cuda").eval()
    assert model.lm_head.bias is None
    head = model.lm_head.weight.float()
    def infer(batch):
        ll = list(map(len,batch))
        x = torch.tensor([t+[pad]*(max(ll)-len(t)) for t in batch],device="cuda")
        h = model.model(input_ids=x,use_cache=False).last_hidden_state
        last = h[torch.arange(len(ll),device="cuda"),torch.tensor(ll,device="cuda")-1].float()
        logits = torch.nn.functional.linear(last,head)
        ab = logits[:,32:34]
        assert torch.isfinite(logits).all()
        return torch.cat([ab,logits.argmax(1,keepdim=True).float(),
                          logits.softmax(1)[:,32:34].sum(1,keepdim=True)],dim=1).cpu()

    order = sorted(range(len(tokens)), key=lambda i:lengths[i])
    checks = [tokens[order[j]] for j in (0,len(order)//2,-1)]
    batch = infer(checks)
    single = torch.cat([infer([x]) for x in checks])
    direct = torch.cat([model(input_ids=torch.tensor([x],device="cuda"),use_cache=False,
                        logits_to_keep=1).logits[:,-1,32:34].float().cpu() for x in checks])
    meta["checks"] = dict(mixed=batch.tolist(),single=single.tolist(),hf_bf16_AB=direct.tolist())
    remain = [i for i in order if i not in scores]
    t0 = time.perf_counter()
    with cache.open("a",encoding="utf8") as f:
        for offset in range(0,len(remain),args.batch):
            indices = remain[offset:offset+args.batch]
            vals = infer([tokens[i] for i in indices]).tolist()
            for i,v in zip(indices,vals):
                scores[i] = v
                f.write(json.dumps([i,v])+"\n")
            f.flush()
            if offset%(args.batch*16)==0 or len(scores)==len(tokens):
                print(key,len(scores),"/",len(tokens),round(time.perf_counter()-t0,1),"sec",flush=True)
    assert len(scores)==len(prompts)
    index = {p:i for i,p in enumerate(prompts)}
    output = out/f"{key}.jsonl"
    with output.open("wb") as f:
        for row in rows:
            i = index[row["prompt"]]
            a,b,top,mass = scores[i]
            rec = dict(id=row["id"],prompt_sha256=sha(row["prompt"].encode()),ntokens=lengths[i],
                       logit_a=a,logit_b=b,top=int(top),ab_mass=mass)
            f.write((json.dumps(rec)+"\n").encode())
    meta.update(seconds=time.perf_counter()-start, scoring_seconds=time.perf_counter()-t0,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),output_sha256=sha(output.read_bytes()))
    dump(out/f"{key}_run.json",meta)
    print(key,"finished",round(meta["seconds"],1),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,required=True)
    keys=["base","instruct","instruct_chat"]
    p.add_argument("--key",nargs="+",choices=keys,default=keys)
    p.add_argument("--batch",type=int,default=24)
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(251205)
    data,digest=read_data()
    for key in args.key:
        score(args,key,data,digest)
        torch.cuda.empty_cache()
