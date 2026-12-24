"""Frozen-weight next-token A/B scoring engine for Qwen3 / Qwen3.5 candidates.

Supports:
  - Native chat templates with thinking disabled
  - Dynamic verification that 'A' and 'B' each add strictly 1 token on EVERY rendered prompt
  - Zero-truncation enforcement
  - Strict BF16 priority -> batch shrink -> BF16 partial CPU offload -> tech_blocked reporting
  - Mandatory mixed-length batch vs unpadded single-item consistency verification
  - Crash-safe score caching outside the git repository
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261224


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def load_stage_rows(stage: str) -> tuple[list[dict], str]:
    freeze = json.loads((ROOT / "configs" / "freeze.json").read_text(encoding="utf-8"))
    rel = f"data/{stage}.jsonl"
    path = ROOT / rel
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    assert digest == freeze["sha256"][rel], f"Frozen file hash mismatch for {rel}"
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len({r["id"] for r in rows}) == len(rows)
    return rows, digest


def render_and_tokenize(
    model_dir: Path,
    manifest: dict,
    prompts: list[str],
    max_pos: int,
) -> dict:
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    uses_thinking = manifest["uses_thinking_kwarg"]
    enable_thinking = manifest["enable_thinking_kwarg"]

    rendered = []
    for p in prompts:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if uses_thinking:
            kwargs["enable_thinking"] = enable_thinking
        text = tok.apply_chat_template([{"role": "user", "content": p}], **kwargs)
        rendered.append(text)

    # Encode without extra special tokens since apply_chat_template already inserted them
    ids_list = [tok.encode(s, add_special_tokens=False) for s in rendered]
    id_a_list = tok.encode("A", add_special_tokens=False)
    id_b_list = tok.encode("B", add_special_tokens=False)
    assert len(id_a_list) == 1 and len(id_b_list) == 1, f"A/B not single tokens: {id_a_list}, {id_b_list}"
    id_a, id_b = id_a_list[0], id_b_list[0]
    assert id_a != id_b

    # Verify strictly 1 appended token on EVERY rendered prompt (no BPE merge with trailing chars)
    for idx, (s, base_ids) in enumerate(zip(rendered, ids_list)):
        assert len(base_ids) + 1 <= max_pos, f"Prompt {idx} exceeds max_position_embeddings ({len(base_ids)} > {max_pos})"
        cont_a = tok.encode(s + "A", add_special_tokens=False)
        cont_b = tok.encode(s + "B", add_special_tokens=False)
        assert cont_a == base_ids + [id_a], f"Token merge for A at prompt {idx}: tail={cont_a[-3:]}"
        assert cont_b == base_ids + [id_b], f"Token merge for B at prompt {idx}: tail={cont_b[-3:]}"

    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.eos_token_id
    assert pad_id is not None

    return {
        "tokenizer": tok,
        "rendered_sample_tail": rendered[0][-120:],
        "ids_list": ids_list,
        "id_a": id_a,
        "id_b": id_b,
        "pad_id": pad_id,
        "token_ids_sha256": sha256_bytes(json.dumps(ids_list, separators=(",", ":")).encode("utf-8")),
        "min_tokens": min(len(x) for x in ids_list),
        "max_tokens": max(len(x) for x in ids_list),
        "total_tokens": sum(len(x) for x in ids_list),
    }


def load_model_bf16(model_dir: Path, offload: bool, gpu_mem_gib: str = "6.2GiB"):
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    model_type = getattr(cfg, "model_type", "")
    cls = AutoModelForImageTextToText if model_type == "qwen3_5" else AutoModelForCausalLM

    common = dict(
        dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    if not offload:
        model = cls.from_pretrained(str(model_dir), **common)
        model = model.to("cuda").eval()
        placement = "cuda_full_bf16"
    else:
        model = cls.from_pretrained(
            str(model_dir),
            device_map="auto",
            max_memory={0: gpu_mem_gib, "cpu": "28GiB"},
            **common,
        ).eval()
        placement = f"bf16_partial_cpu_offload_gpu_{gpu_mem_gib}"
    return model, cls.__name__, placement


def get_input_device(model) -> torch.device:
    emb = model.get_input_embeddings()
    return emb.weight.device


def get_text_backbone_and_head(model):
    """Return (backbone_module, lm_head_weight_tensor) for efficient last-token projection, or (None, None)."""
    head = model.get_output_embeddings()
    if head is None or not hasattr(head, "weight"):
        return None, None
    # Qwen3ForCausalLM: model.model -> last_hidden_state
    # Qwen3_5ForConditionalGeneration: model.model.language_model -> last_hidden_state
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "language_model"):
            return inner.language_model, head.weight
        return inner, head.weight
    return None, None


@torch.inference_mode()
def forward_single_full(model, seq: list[int], id_a: int, id_b: int, return_topk: int = 0):
    dev = get_input_device(model)
    inp = torch.tensor([seq], dtype=torch.long, device=dev)
    attn = torch.ones_like(inp)
    try:
        out = model(input_ids=inp, attention_mask=attn, use_cache=False, logits_to_keep=1)
        last_logits = out.logits[0, -1].float()
    except TypeError:
        out = model(input_ids=inp, attention_mask=attn, use_cache=False)
        last_logits = out.logits[0, -1].float()
    ab_logits = torch.stack([last_logits[id_a], last_logits[id_b]]).cpu()
    if return_topk > 0:
        probs = torch.softmax(last_logits, dim=-1)
        vals, idxs = torch.topk(probs, return_topk)
        return ab_logits, [(int(i), float(v), float(last_logits[i])) for i, v in zip(idxs.cpu(), vals.cpu())]
    return ab_logits


@torch.inference_mode()
def forward_batch_ab(
    model,
    batch_seqs: list[list[int]],
    pad_id: int,
    id_a: int,
    id_b: int,
    use_backbone_slice: bool,
    ab_weights_fp32: torch.Tensor | None,
    pass_attention_mask: bool = True,
) -> torch.Tensor:
    if len(batch_seqs) == 1 and not use_backbone_slice:
        return forward_single_full(model, batch_seqs[0], id_a, id_b).unsqueeze(0)

    dev = get_input_device(model)
    lens = [len(s) for s in batch_seqs]
    max_len = max(lens)
    padded = [s + [pad_id] * (max_len - len(s)) for s in batch_seqs]
    inp = torch.tensor(padded, dtype=torch.long, device=dev)

    if use_backbone_slice and ab_weights_fp32 is not None:
        backbone, _ = get_text_backbone_and_head(model)
        if pass_attention_mask and len(batch_seqs) > 1:
            mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in batch_seqs]
            attn = torch.tensor(mask, dtype=torch.long, device=dev)
            out = backbone(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True)
        else:
            out = backbone(input_ids=inp, use_cache=False, return_dict=True)
        hidden = out.last_hidden_state
        h_dev = hidden.device
        idx_b = torch.arange(len(lens), device=h_dev)
        idx_t = torch.tensor(lens, dtype=torch.long, device=h_dev) - 1
        last_h = hidden[idx_b, idx_t].float()
        w = ab_weights_fp32.to(h_dev)
        return torch.nn.functional.linear(last_h, w).cpu()

    # Fallback: left-padding with logits_to_keep=1 so position -1 is the last real token
    lpadded = [[pad_id] * (max_len - len(s)) + s for s in batch_seqs]
    lmask = [[0] * (max_len - len(s)) + [1] * len(s) for s in batch_seqs]
    linp = torch.tensor(lpadded, dtype=torch.long, device=dev)
    lattn = torch.tensor(lmask, dtype=torch.long, device=dev)
    out = model(input_ids=linp, attention_mask=lattn, use_cache=False, logits_to_keep=1)
    logits = out.logits[:, -1, [id_a, id_b]].float().cpu()
    return logits


def run_scoring(model_key: str, stage: str, models_dir: Path, initial_batch: int, force_offload: bool) -> None:
    start_t = time.perf_counter()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    model_dir = models_dir / model_key
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    rows, data_sha = load_stage_rows(stage)
    unique_prompts = list(dict.fromkeys(r["prompt"] for r in rows))
    prompt_to_idx = {p: i for i, p in enumerate(unique_prompts)}

    max_pos = manifest["config_summary"]["max_position_embeddings"]
    assert isinstance(max_pos, int) and max_pos > 0
    tok_info = render_and_tokenize(model_dir, manifest, unique_prompts, max_pos)
    ids_list = tok_info["ids_list"]
    id_a, id_b, pad_id = tok_info["id_a"], tok_info["id_b"], tok_info["pad_id"]
    lengths = [len(x) for x in ids_list]
    order = sorted(range(len(ids_list)), key=lambda i: lengths[i])

    out_dir = ROOT / "results" / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    run_meta_path = out_dir / f"{stage}_run.json"

    base_meta = {
        "status": "running",
        "model_key": model_key,
        "repo": manifest["repo"],
        "revision": manifest["revision"],
        "stage": stage,
        "seed": SEED,
        "dataset_sha256": data_sha,
        "token_ids_sha256": tok_info["token_ids_sha256"],
        "code_sha256": sha256_file(Path(__file__)),
        "uses_thinking_kwarg": manifest["uses_thinking_kwarg"],
        "enable_thinking_kwarg": manifest["enable_thinking_kwarg"],
        "chat_template_sha256": manifest["tokenizer_summary"]["chat_template_sha256"],
        "rendered_sample_tail": tok_info["rendered_sample_tail"],
        "token_ids": {"A": id_a, "B": id_b, "pad": pad_id},
        "truncation_checked": True,
        "max_position_embeddings": max_pos,
        "single_token_ab_verified_all_prompts": True,
        "rows": len(rows),
        "unique_prompts": len(unique_prompts),
        "min_tokens": tok_info["min_tokens"],
        "max_tokens": tok_info["max_tokens"],
        "total_unique_tokens": tok_info["total_tokens"],
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }

    # Try full GPU BF16 first (unless force_offload), then fallback to BF16 CPU offload
    attempts = []
    if not force_offload:
        attempts.append((False, "full"))
    attempts.extend([(True, "6.2GiB"), (True, "5.2GiB"), (True, "4.0GiB")])

    model = None
    model_cls_name = None
    placement = None
    load_errors = []

    for use_offload, mem_tag in attempts:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model, model_cls_name, placement = load_model_bf16(model_dir, offload=use_offload, gpu_mem_gib=mem_tag)
            # Quick smoke forward on longest prompt to confirm VRAM fits at least batch=1
            _ = forward_single_full(model, ids_list[order[-1]], id_a, id_b)
            print(f"Loaded {model_key} ({model_cls_name}) with placement={placement}", flush=True)
            break
        except Exception as exc:
            err = f"offload={use_offload} ({mem_tag}): {type(exc).__name__}: {exc}"
            print("Load attempt failed:", err, flush=True)
            load_errors.append(err)
            model = None
            gc.collect()
            torch.cuda.empty_cache()

    if model is None:
        base_meta.update(
            status="tech_blocked",
            load_errors=load_errors,
            seconds=time.perf_counter() - start_t,
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(run_meta_path, base_meta)
        print(f"TECH BLOCKED: {model_key} on {stage}", flush=True)
        return

    base_meta.update(
        model_class=model_cls_name,
        placement=placement,
        load_errors=load_errors,
        dtype="bfloat16 backbone, float32 A/B logits",
    )

    # Check if we can use efficient right-padded backbone slicing (only when model is fully on cuda and pure causal)
    model_type = manifest["config_summary"].get("model_type", "")
    backbone, head_w = get_text_backbone_and_head(model)
    can_slice = (placement == "cuda_full_bf16") and (backbone is not None) and (head_w is not None) and (model_type == "qwen3")
    ab_weights = head_w[[id_a, id_b]].detach().float().contiguous() if can_slice else None
    pass_attn_mask = (model_type != "qwen3")

    # Mandatory consistency check: compare unpadded singletons against mixed-length batch AND full HF head
    check_indices = [order[0], order[len(order) // 2], order[-1]]
    check_seqs = [ids_list[i] for i in check_indices]
    full_bf16_single = torch.stack([forward_single_full(model, s, id_a, id_b) for s in check_seqs])
    if can_slice:
        single_ref = torch.cat(
            [
                forward_batch_ab(model, [s], pad_id, id_a, id_b, use_backbone_slice=True, ab_weights_fp32=ab_weights, pass_attention_mask=False)
                for s in check_seqs
            ]
        )
    else:
        single_ref = full_bf16_single

    batch_size = initial_batch if placement == "cuda_full_bf16" else min(initial_batch, 4)
    use_backbone_slice = can_slice
    consistency = {}

    # Try validating batched mode; if OOM or numeric drift or decision mismatch, step down cleanly to batch=1
    while batch_size > 1:
        try:
            mixed_logits = forward_batch_ab(
                model,
                check_seqs,
                pad_id,
                id_a,
                id_b,
                use_backbone_slice=use_backbone_slice,
                ab_weights_fp32=ab_weights,
                pass_attention_mask=pass_attn_mask,
            )
            ref = single_ref if use_backbone_slice else full_bf16_single
            max_diff = float((mixed_logits - ref).abs().max().item())
            max_diff_vs_full = float((mixed_logits - full_bf16_single).abs().max().item())
            ref_g = (ref[:, 0] - ref[:, 1]).tolist()
            full_g = (full_bf16_single[:, 0] - full_bf16_single[:, 1]).tolist()
            mixed_g = (mixed_logits[:, 0] - mixed_logits[:, 1]).tolist()
            same_sign = all(
                ((a > 0) == (b > 0) and (a < 0) == (b < 0)) and ((a > 0) == (c > 0) and (a < 0) == (c < 0))
                for a, b, c in zip(ref_g, mixed_g, full_g)
            )
            consistency = {
                "checked_indices": check_indices,
                "checked_lengths": [len(s) for s in check_seqs],
                "mode": "right_pad_causal_fp32_head" if use_backbone_slice else "left_pad_full_logits",
                "single_ref_logits": ref.tolist(),
                "full_bf16_single_logits": full_bf16_single.tolist(),
                "mixed_batch_logits": mixed_logits.tolist(),
                "max_abs_batch_vs_single": max_diff,
                "max_abs_batch_vs_full_bf16": max_diff_vs_full,
                "same_decisions": same_sign,
            }
            print("Consistency check:", json.dumps(consistency), flush=True)
            if same_sign and max_diff <= 0.25:
                break
            if use_backbone_slice:
                print(f"Backbone-slice drift (max_diff={max_diff:.4f}); trying left-pad full logits.", flush=True)
                use_backbone_slice = False
                continue
            print(f"Batch drift/mismatch (max_diff={max_diff:.4f}, same_sign={same_sign}); falling back to batch=1 unpadded.", flush=True)
            batch_size = 1
            use_backbone_slice = False
            break
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
        except Exception as exc:
            if use_backbone_slice:
                print(f"Backbone-slice check error ({exc}); trying left-pad full logits.", flush=True)
                use_backbone_slice = False
                continue
            print(f"Batched consistency check error ({exc}); falling back to batch=1 unpadded.", flush=True)
            batch_size = 1
            use_backbone_slice = False
            break

    if batch_size == 1:
        consistency["final_mode"] = "unpadded_single_full"
        consistency["single_logits"] = full_bf16_single.tolist()
        consistency["max_abs_diff_effective"] = 0.0
        consistency["same_decisions_effective"] = True
    else:
        consistency["final_mode"] = consistency.get("mode", "batched")
        consistency["max_abs_diff_effective"] = consistency["max_abs_batch_vs_single"]
        consistency["same_decisions_effective"] = consistency["same_decisions"]

    base_meta["consistency_check"] = consistency

    # On dev stage, also record top-5 next-token probability diagnostics across task types
    if stage == "dev":
        tok = tok_info["tokenizer"]
        sample_rows = []
        seen_tasks = set()
        for r in rows:
            if r["task"] not in seen_tasks:
                seen_tasks.add(r["task"])
                sample_rows.append(r)
        dev_topk = []
        for r in sample_rows:
            idx = prompt_to_idx[r["prompt"]]
            ab_l, top5 = forward_single_full(model, ids_list[idx], id_a, id_b, return_topk=5)
            dev_topk.append(
                {
                    "id": r["id"],
                    "task": r["task"],
                    "gold": r["gold"],
                    "logit_a": float(ab_l[0]),
                    "logit_b": float(ab_l[1]),
                    "top5": [
                        {"token_id": tid, "token": tok.decode([tid]), "prob": round(prob, 6), "logit": round(lg, 4)}
                        for tid, prob, lg in top5
                    ],
                }
            )
        base_meta["dev_top5_next_token"] = dev_topk
        print("Dev top5 check:", json.dumps(dev_topk, ensure_ascii=False), flush=True)

    # Crash-safe resume cache outside git repo
    cache_dir = models_dir.parent / "scores"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_id = sha256_bytes(
        json.dumps(
            [
                model_key,
                stage,
                data_sha,
                tok_info["token_ids_sha256"],
                manifest["revision"],
                placement,
                consistency["final_mode"],
            ]
        ).encode("utf-8")
    )[:16]
    cache_path = cache_dir / f"{model_key}_{stage}_{cache_id}.jsonl"
    scores: dict[int, tuple[float, float]] = {}
    if cache_path.exists():
        for line in cache_path.read_bytes().splitlines():
            i, la, lb = json.loads(line)
            scores[i] = (la, lb)
    base_meta["resumed_from_cache"] = len(scores)

    remain = [i for i in order if i not in scores]
    score_t0 = time.perf_counter()
    pos = 0
    cur_batch = batch_size

    try:
        with cache_path.open("a", encoding="utf-8") as cf:
            while pos < len(remain):
                chunk = remain[pos : pos + cur_batch]
                try:
                    if cur_batch == 1:
                        res = forward_single_full(model, ids_list[chunk[0]], id_a, id_b).unsqueeze(0).tolist()
                    else:
                        res = forward_batch_ab(
                            model,
                            [ids_list[i] for i in chunk],
                            pad_id,
                            id_a,
                            id_b,
                            use_backbone_slice=use_backbone_slice,
                            ab_weights_fp32=ab_weights,
                            pass_attention_mask=pass_attn_mask,
                        ).tolist()
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                    if cur_batch > 1:
                        cur_batch = max(1, cur_batch // 2)
                        print(f"OOM during scoring; shrinking batch -> {cur_batch}", flush=True)
                        continue
                    raise

                for idx, (la, lb) in zip(chunk, res):
                    assert math.isfinite(la) and math.isfinite(lb), f"Non-finite logit at {idx}"
                    scores[idx] = (float(la), float(lb))
                    cf.write(json.dumps([idx, float(la), float(lb)]) + "\n")
                cf.flush()
                pos += len(chunk)
                if pos % max(cur_batch * 10, 32) < cur_batch or pos == len(remain):
                    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                    print(
                        f"[{model_key}/{stage}] {len(scores)}/{len(unique_prompts)} "
                        f"batch={cur_batch} elapsed={time.perf_counter()-score_t0:.1f}s peak_gpu={peak_mib:.0f}MiB",
                        flush=True,
                    )
    except Exception as exc:
        base_meta.update(
            status="tech_blocked",
            scoring_error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc()[-1500:],
            completed_unique=len(scores),
            seconds=time.perf_counter() - start_t,
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(run_meta_path, base_meta)
        print(f"TECH BLOCKED DURING SCORING: {model_key}/{stage}: {exc}", flush=True)
        return

    assert len(scores) == len(unique_prompts)
    out_jsonl = out_dir / f"{stage}.jsonl"
    with out_jsonl.open("wb") as f:
        for r in rows:
            prompt = r["prompt"]
            idx = prompt_to_idx[prompt]
            la, lb = scores[idx]
            rec = {k: v for k, v in r.items() if k != "prompt"}
            rec.update(
                logit_a=la,
                logit_b=lb,
                g=la - lb,
                ntokens=lengths[idx],
                prompt_sha256=sha256_bytes(prompt.encode("utf-8")),
            )
            f.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))

    base_meta.update(
        status="ok",
        initial_batch=batch_size,
        final_batch=cur_batch,
        seconds=time.perf_counter() - start_t,
        scoring_seconds=time.perf_counter() - score_t0,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        output_sha256=sha256_file(out_jsonl),
        finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    write_json(run_meta_path, base_meta)
    print(f"FINISHED {model_key}/{stage} in {base_meta['seconds']:.2f}s -> {out_jsonl}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["Qwen3-1.7B", "Qwen3.5-2B", "Qwen3-4B-Instruct-2507"])
    p.add_argument("--stage", required=True, choices=["dev", "gate1", "gate2", "stage3"])
    p.add_argument("--models-dir", type=Path, default=Path.home() / ".icl-runtime" / "models")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--force-offload", action="store_true")
    args = p.parse_args()
    run_scoring(args.model, args.stage, args.models_dir, args.batch, args.force_offload)


if __name__ == "__main__":
    main()
