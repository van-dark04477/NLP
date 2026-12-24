"""Download pinned HuggingFace checkpoints to a directory outside the git repo and save manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "Qwen3-1.7B": {
        "repo": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "enable_thinking_kwarg": False,
        "uses_thinking_kwarg": True,
    },
    "Qwen3.5-2B": {
        "repo": "Qwen/Qwen3.5-2B",
        "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "enable_thinking_kwarg": False,
        "uses_thinking_kwarg": True,
    },
    "Qwen3-4B-Instruct-2507": {
        "repo": "Qwen/Qwen3-4B-Instruct-2507",
        "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "enable_thinking_kwarg": None,
        "uses_thinking_kwarg": False,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_one(model_key: str, models_dir: Path) -> None:
    spec = MODELS[model_key]
    local_dir = models_dir / model_key
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {spec['repo']}@{spec['revision']} -> {local_dir}", flush=True)
    snapshot_download(
        repo_id=spec["repo"],
        revision=spec["revision"],
        local_dir=str(local_dir),
    )

    files_meta = {}
    total_bytes = 0
    for p in sorted(local_dir.rglob("*")):
        if p.is_file() and ".cache" not in p.parts:
            rel = p.relative_to(local_dir).as_posix()
            size = p.stat().st_size
            total_bytes += size
            files_meta[rel] = {
                "size": size,
                "sha256": sha256_file(p),
            }

    cfg = AutoConfig.from_pretrained(str(local_dir), local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True, trust_remote_code=False)
    chat_template = getattr(tok, "chat_template", None)

    manifest = {
        "model_key": model_key,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "total_bytes": total_bytes,
        "uses_thinking_kwarg": spec["uses_thinking_kwarg"],
        "enable_thinking_kwarg": spec["enable_thinking_kwarg"],
        "config_summary": {
            "model_type": getattr(cfg, "model_type", None),
            "architectures": getattr(cfg, "architectures", None),
            "dtype": str(getattr(cfg, "dtype", getattr(cfg, "torch_dtype", None))),
            "max_position_embeddings": getattr(
                getattr(cfg, "text_config", cfg), "max_position_embeddings", None
            ),
            "vocab_size": getattr(getattr(cfg, "text_config", cfg), "vocab_size", None),
            "text_model_type": getattr(getattr(cfg, "text_config", None), "model_type", None),
        },
        "tokenizer_summary": {
            "class": tok.__class__.__name__,
            "vocab_size": tok.vocab_size,
            "bos_token": tok.bos_token,
            "eos_token": tok.eos_token,
            "pad_token": tok.pad_token,
            "pad_token_id": tok.pad_token_id,
            "chat_template_sha256": hashlib.sha256(chat_template.encode("utf-8")).hexdigest()
            if isinstance(chat_template, str)
            else None,
            "chat_template": chat_template,
        },
        "files": files_meta,
    }
    (local_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cfg_out = ROOT / "configs" / f"{model_key}_model.json"
    cfg_out.parent.mkdir(parents=True, exist_ok=True)
    cfg_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved manifest: {cfg_out} ({total_bytes / 1e9:.2f} GB)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models-dir", type=Path, default=Path.home() / ".icl-runtime" / "models")
    p.add_argument("--model", nargs="+", choices=list(MODELS.keys()), required=True)
    args = p.parse_args()
    for m in args.model:
        download_one(m, args.models_dir)


if __name__ == "__main__":
    main()
