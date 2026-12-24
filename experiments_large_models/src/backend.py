"""Minimal Windows x64 bindings to the b13694 llama.cpp ABI. No generation."""
import ctypes as ct
import hashlib
import os
from pathlib import Path

import numpy as np

P, S, I, U, B, F, Z = (ct.c_void_p, ct.c_char_p, ct.c_int32, ct.c_uint32,
                        ct.c_bool, ct.c_float, ct.c_size_t)


def fields(typ, names):
    return [(n, typ) for n in names.split()]


# https://github.com/ggml-org/llama.cpp/blob/b13694/include/llama.h
class ModelParams(ct.Structure):
    _fields_ = (fields(P, "devices overrides") +
                fields(I, "n_gpu_layers split_mode load_mode lazy_mode main_gpu") +
                fields(P, "split progress user kv") +
                fields(B, "vocab_only check_tensors extra_bufts no_host no_alloc load_mtp"))


class ContextParams(ct.Structure):
    _fields_ = (fields(U, "n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max outputs_per_seq") +
                fields(I, "n_threads n_threads_batch ctx_type rope pooling attention flash") +
                fields(F, "freq_base freq_scale yarn_ext yarn_attn yarn_fast yarn_slow") +
                fields(U, "orig_ctx") + fields(P, "eval user") + fields(I, "type_k type_v") +
                fields(Z, "moe_size") + fields(F, "moe_cpu") + fields(P, "offload_dir abort data") +
                fields(B, "embeddings offload_kqv no_perf op_offload swa_full kv_unified") +
                fields(P, "samplers") + fields(Z, "n_samplers") + fields(P, "ctx_other"))


class Batch(ct.Structure):
    _fields_ = fields(I, "n_tokens") + fields(P, "token embd pos n_seq_id seq_id logits")


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def bind(lib, name, out, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = out, args
    return fn


class Engine:
    def __init__(self, directory, weight, conf, library_hash):
        directory = Path(directory).resolve()
        if ct.sizeof(P) != 8 or digest(directory / "llama.dll") != library_hash:
            raise RuntimeError("ctypes bindings require the pinned b13694 x64 build")
        self.dll_path = os.add_dll_directory(str(directory))
        self.ggml = ct.CDLL(str(directory / "ggml.dll"))
        # LoadLibrary as used by ggml may otherwise miss sibling CUDA dependencies.
        self.cuda = ct.CDLL(str(directory / "ggml-cuda.dll"))
        bind(self.ggml, "ggml_backend_load_all_from_path", None, S)(str(directory).encode())
        self.lib = ll = ct.CDLL(str(directory / "llama.dll"))
        bind(ll, "llama_backend_init", None)()
        mp = bind(ll, "llama_model_default_params", ModelParams)()
        mp.n_gpu_layers = conf["gpu_layers"]
        mp.load_mode = 1  # mmap, to keep the host side of split models file-backed
        self.model = bind(ll, "llama_model_load_from_file", P, S, ModelParams)(str(weight).encode(), mp)
        if not self.model:
            raise RuntimeError("GGUF load failed")
        self.layers = bind(ll, "llama_model_n_layer", I, P)(self.model)
        self.vocab = bind(ll, "llama_model_get_vocab", P, P)(self.model)
        self.n_vocab = bind(ll, "llama_vocab_n_tokens", I, P)(self.vocab)
        self.tokenize = bind(ll, "llama_tokenize", I, P, S, I, P, I, B, B)
        cp = bind(ll, "llama_context_default_params", ContextParams)()
        self.cap, self.slots = conf["ctx_per_seq"], conf["slots"]
        cp.n_ctx = cp.n_batch = self.cap * self.slots
        cp.n_seq_max, cp.n_ubatch = self.slots, conf["ubatch"]
        cp.n_threads = cp.n_threads_batch = conf["threads"]
        cp.flash = 1
        self.ctx = bind(ll, "llama_init_from_model", P, P, ContextParams)(self.model, cp)
        if not self.ctx:
            raise RuntimeError("Failed to initialize llama context")
        self.mem = bind(ll, "llama_get_memory", P, P)(self.ctx)
        self.clear = bind(ll, "llama_memory_clear", None, P, B)
        self.decode = bind(ll, "llama_decode", I, P, Batch)
        self.logits = bind(ll, "llama_get_logits_ith", ct.POINTER(F), P, I)
        self.letters = None

    def encode(self, text):
        data = text.encode("utf-8")
        buf = (I * (len(data) + 16))()
        # Rendered templates already include all required special tokens.
        n = self.tokenize(self.vocab, data, len(data), buf, len(buf), False, True)
        if n <= 0:
            raise ValueError(f"Tokenization failed ({n})")
        return buf[:n]

    def check(self, text, reference):
        ids = self.encode(text)
        if ids != reference or len(ids) > self.cap:
            raise ValueError(f"Tokenizer mismatch or context exceeded ({len(ids)}, {len(reference)})")
        both = [self.encode(text + tag) for tag in "AB"]
        if any(y[:-1] != ids for y in both):
            raise ValueError("A/B not single-token continuations")
        letters = tuple(y[-1] for y in both)
        if letters[0] == letters[1] or self.letters not in (None, letters):
            raise ValueError("Ambiguous answer tokens")
        self.letters = letters
        return ids

    def score(self, inputs):
        """Score full sequences at independent positions with a fresh KV/recurrent state."""
        if not 1 <= len(inputs) <= self.slots or any(not 0 < len(x) <= self.cap for x in inputs):
            raise ValueError("Invalid batch")
        self.clear(self.mem, True)
        n = sum(map(len, inputs))
        tok = (I*n)(*(tid for x in inputs for tid in x))
        pos = (I*n)(*(k for x in inputs for k in range(len(x))))
        counts = (I*n)(*([1]*n))
        seq = [I(i) for i in range(len(inputs))]
        which = (P*n)(*(ct.addressof(v) for v, x in zip(seq, inputs) for _ in x))
        ends = np.cumsum([len(x) for x in inputs]) - 1
        mask = (ct.c_int8*n)()
        for k in ends:
            mask[k] = 1
        batch = Batch(n, ct.addressof(tok), None, ct.addressof(pos), ct.addressof(counts),
                      ct.addressof(which), ct.addressof(mask))
        rc = self.decode(self.ctx, batch)
        if rc:
            raise RuntimeError(f"llama_decode returned {rc}")
        out = []
        for k in ends:
            ptr = self.logits(self.ctx, int(k))
            if not ptr:
                raise RuntimeError("Missing final logits")
            values = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,))
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite vocabulary logits")
            a, b = (float(values[t]) for t in self.letters)
            peak = values.max()
            ab_mass = float((np.exp(a-peak) + np.exp(b-peak)) / np.exp(values-peak).sum(dtype=np.float64))
            out.append(dict(logit_a=a, logit_b=b, g=a-b, p_ab=ab_mass, n_tokens=len(inputs[len(out)])))
        return out

    def close(self):
        bind(self.lib, "llama_free", None, P)(self.ctx)
        bind(self.lib, "llama_model_free", None, P)(self.model)
        bind(self.lib, "llama_backend_free", None)()
