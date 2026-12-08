"""Minimal batched generation + hidden-state access for local HF checkpoints.

Designed for the NC-LLM-Psych project: everything runs from the local HF cache,
bfloat16, one model per GPU unless device_map needs more.
"""
from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HF_HOME = os.environ.get("HF_HOME", "/home/star/.cache/huggingface/hub")

REGISTRY = {
    "qwen3b": "models--Qwen--Qwen2.5-3B-Instruct",
    "qwen7b": "models--Qwen--Qwen2.5-7B-Instruct",
    "qwen14b": "models--Qwen--Qwen2.5-14B-Instruct",
    "qwen32b": "models--Qwen--Qwen2.5-32B-Instruct",
    "llama8b": "models--meta-llama--Llama-3.1-8B-Instruct",
    "mistral7b": "models--mistralai--Mistral-7B-Instruct-v0.3",
    "phi35": "hub/models--microsoft--Phi-3.5-mini-instruct",
    "olmo7b": "models--allenai--OLMo-2-1124-7B-Instruct",
}


# The commit each reported number was produced from (paper/ENVIRONMENT.md). When the cache holds that
# snapshot it is used; otherwise the newest one is used and the substitution is printed, so a run can
# never silently report numbers from a different checkpoint revision.
REVISIONS = {
    "qwen3b": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "qwen7b": "a09a35458c702b33eeacc393d103063234e8bc28",
    "qwen14b": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    "qwen32b": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
    "mistral7b": "c170c708c41dac9275d15a8fff4eca08d52bab71",
    "phi35": "2fe192450127e6a83f7441aef6e3ca586c338b77",
    "olmo7b": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
}


def snapshot_path(key: str) -> str:
    repo = REGISTRY.get(key, key)
    base = os.path.join(HF_HOME, repo, "snapshots")
    want = REVISIONS.get(key)
    if want:
        pinned = os.path.join(base, want)
        if os.path.isdir(pinned):
            return pinned
        # 不再静默回退：稿中每个数字都绑定在 paper/ENVIRONMENT.md 记录的 revision 上，
        # 换一个 snapshot 就等于换了被测模型。要显式允许回退，设 LLM_ALLOW_REVISION_FALLBACK=1。
        msg = (f"{key}: revision {want[:12]} is not in the local cache "
               f"({base}). Either fetch that revision or set "
               f"LLM_ALLOW_REVISION_FALLBACK=1 to accept the newest snapshot instead.")
        if os.environ.get("LLM_ALLOW_REVISION_FALLBACK") != "1":
            raise FileNotFoundError(msg)
        print(f"[llm] WARNING: {msg}", flush=True)
    hits = glob.glob(os.path.join(base, "*"))
    if not hits:
        raise FileNotFoundError(f"no snapshot for {key} ({repo})")
    return sorted(hits)[-1]


@dataclass
class Model:
    key: str
    path: str
    tok: object
    net: object
    device: str = "cuda:0"
    n_layers: int = 0
    hidden: int = 0
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, key: str, device: str = "cuda:0", dtype=torch.bfloat16, device_map=None,
             attn_implementation=None) -> "Model":
        path = snapshot_path(key)
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        kw = {}
        if attn_implementation:
            kw["attn_implementation"] = attn_implementation
        net = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, device_map=device_map or device, **kw
        )
        net.eval()
        cfg = net.config
        m = cls(key=key, path=path, tok=tok, net=net, device=device,
                n_layers=cfg.num_hidden_layers, hidden=cfg.hidden_size,
                extra={"load_s": round(time.time() - t0, 1), "family": cfg.model_type})
        return m

    # ---------- prompting ----------
    def chat_ids(self, messages: Sequence[dict] | Sequence[Sequence[dict]], add_generation_prompt: bool = True):
        """messages = single conversation, or list of conversations (batch)."""
        if len(messages) and isinstance(messages[0], dict):
            messages = [messages]
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=add_generation_prompt)
                 for m in messages]
        return texts

    def _batch_encode(self, texts: Sequence[str], device: str | None = None):
        dev = device or self.device
        self.tok.padding_side = "left"
        enc = self.tok(list(texts), return_tensors="pt", padding=True, add_special_tokens=False)
        return {k: v.to(dev) for k, v in enc.items()}

    @torch.no_grad()
    def generate(self, messages, max_new_tokens: int = 64, temperature: float = 0.0,
                 top_p: float = 1.0, n: int = 1, device: str | None = None,
                 return_hidden_layers: Sequence[int] | None = None,
                 batch_size: int = 16) -> list[dict]:
        """Returns one dict per conversation: {text, prompt_text, ids_len, hidden?}."""
        texts = self.chat_ids(messages)
        out: list[dict] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            enc = self._batch_encode(chunk, device)
            kw = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                      temperature=max(temperature, 1e-5), top_p=top_p,
                      num_return_sequences=n, pad_token_id=self.tok.pad_token_id)
            if return_hidden_layers:
                with torch.no_grad():
                    gen = self.net.generate(**enc, output_hidden_states=True,
                                            return_dict_in_generate=True, **kw)
                hidden = gen.hidden_states  # tuple over steps, each tuple over layers
                seqs = gen.sequences
            else:
                hidden = None
                seqs = self.net.generate(**enc, **kw)
            prompt_len = enc["input_ids"].shape[1]
            for j, s in enumerate(seqs):
                rec = {
                    "text": self.tok.decode(s[prompt_len:], skip_special_tokens=True),
                    "prompt_text": chunk[j // n],
                    "gen_ids": s[prompt_len:].tolist(),
                }
                if hidden is not None:
                    # last generated step, all layers, all batch rows
                    rec["hidden"] = {int(L): hidden[-1][L].float().cpu() for L in return_hidden_layers}
                out.append(rec)
        return out

    @torch.no_grad()
    def logits_at(self, messages, positions: str = "last", device: str | None = None,
                  batch_size: int = 8) -> dict:
        """Forward-only pass; returns next-token logits (and full vocab probs) at the last position."""
        texts = self.chat_ids(messages)
        dev = device or self.device
        all_logits = []
        for i in range(0, len(texts), batch_size):
            enc = self._batch_encode(texts[i:i + batch_size], dev)
            o = self.net(**enc)
            idx = torch.tensor([-1], device=dev)
            lg = o.logits[:, -1, :]
            all_logits.append(lg.float().cpu())
        return {"logits": torch.cat(all_logits, 0), "texts": texts}

    # ---------- scoring ----------
    @torch.no_grad()
    def score_continuations(self, contexts: Sequence[str], continuations: Sequence[str],
                            batch_size: int = 8, device: str | None = None,
                            reduce: str = "sum") -> list[dict]:
        """Teacher-forced logprob of each continuation given its context (no chat template)."""
        dev = device or self.device
        res = []
        for i in range(0, len(contexts), batch_size):
            ctx = contexts[i:i + batch_size]
            con = continuations[i:i + batch_size]
            full = [c + x for c, x in zip(ctx, con)]
            self.tok.padding_side = "right"
            enc_full = self.tok(full, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            enc_ctx = self.tok(ctx, return_tensors="pt", padding=True, add_special_tokens=False)
            ctx_len = enc_ctx["attention_mask"].sum(1)
            o = self.net(**enc_full)
            logp = torch.log_softmax(o.logits.float(), dim=-1)
            tgt = enc_full["input_ids"]
            for b in range(len(full)):
                L = int(enc_full["attention_mask"][b].sum())
                c0 = int(ctx_len[b])
                # token t predicted from position t-1
                lp = logp[b, c0 - 1:L - 1, :].gather(1, tgt[b, c0:L].unsqueeze(1)).squeeze(1)
                res.append({"sum_logp": float(lp.sum()), "mean_logp": float(lp.mean()),
                            "n_tok": int(L - c0), "ppl": float(torch.exp(-lp.mean()))})
        return res

    def unload(self):
        del self.net
        torch.cuda.empty_cache()


def save_jsonl(path: str, rows: Iterable[dict]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------- hidden states & steering ----------------
class Steer:
    """Add alpha * v to the residual stream output of a decoder layer (all positions)."""

    def __init__(self, model: "Model", layer: int, vec: torch.Tensor, alpha: float,
                 positions: str = "all"):
        self.m = model
        self.layer = layer
        self.vec = vec.to(model.net.device, dtype=torch.bfloat16)
        self.alpha = alpha
        self.positions = positions
        self.handle = None

    def _hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        v = self.vec.view(1, 1, -1) * self.alpha
        if self.positions == "all":
            h = h + v
        else:  # last token only
            h = h.clone()
            h[:, -1:, :] = h[:, -1:, :] + v
        if isinstance(output, tuple):
            return (h,) + output[1:]
        return h

    def __enter__(self):
        blk = self.m.net.model.layers[self.layer]
        self.handle = blk.register_forward_hook(self._hook)
        return self

    def __exit__(self, *a):
        if self.handle is not None:
            self.handle.remove()


@torch.no_grad()
def collect_last_hidden(model: "Model", messages, layers, batch_size: int = 8,
                        steer: "Steer|None" = None):
    """Last-token hidden states for a batch of conversations -> [n, len(layers), hidden]."""
    texts = model.chat_ids(messages)
    out = []
    for i in range(0, len(texts), batch_size):
        enc = model._batch_encode(texts[i:i + batch_size])
        kw = {"output_hidden_states": True}
        if steer is not None:
            with steer:
                o = model.net(**enc, **kw)
        else:
            o = model.net(**enc, **kw)
        hs = o.hidden_states
        grab = torch.stack([hs[L][:, -1, :].float().cpu() for L in layers], dim=1)
        out.append(grab)
    return torch.cat(out, 0)


class Project:
    """Remove the component along unit vector(s) from the residual stream at one layer.

    vec: [hidden] unit vector (or [k, hidden] for a subspace)
    positions: "all" | "last"
    """

    def __init__(self, model: "Model", layer: int, vec: torch.Tensor, positions: str = "last"):
        self.m = model
        v = vec.float()
        if v.dim() == 1:
            v = v[None, :]
        q, _ = torch.linalg.qr(v.T)          # orthonormal basis of the subspace
        self.P = (q @ q.T).to(model.net.device, dtype=torch.bfloat16)
        self.layer = layer
        self.positions = positions
        self.handle = None

    def _hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if self.positions == "all":
            h2 = h - h @ self.P
        else:
            h2 = h.clone()
            h2[:, -1:, :] = h2[:, -1:, :] - h2[:, -1:, :] @ self.P
        if isinstance(output, tuple):
            return (h2,) + output[1:]
        return h2

    def __enter__(self):
        blk = self.m.net.model.layers[self.layer]
        self.handle = blk.register_forward_hook(self._hook)
        return self

    def __exit__(self, *a):
        if self.handle is not None:
            self.handle.remove()


class Patch:
    """Replace the residual-stream vector at one token position with a donor vector."""

    def __init__(self, model: "Model", layer: int, pos: int, vec: torch.Tensor):
        self.m = model
        self.layer = layer
        self.pos = pos
        self.vec = vec.to(model.net.device, dtype=torch.bfloat16).view(1, 1, -1)
        self.handle = None

    def _hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h.clone()
        p = self.pos if self.pos >= 0 else h.shape[1] + self.pos
        h[:, p:p + 1, :] = self.vec
        return (h,) + output[1:] if isinstance(output, tuple) else h

    def __enter__(self):
        self.handle = self.m.net.model.layers[self.layer].register_forward_hook(self._hook)
        return self

    def __exit__(self, *a):
        if self.handle is not None:
            self.handle.remove()


class ProjectSpan:
    """Project a direction out of the residual stream only inside a token span [s, e)."""

    def __init__(self, model: "Model", layer: int, vec: torch.Tensor, spans):
        self.m = model
        v = vec.float()
        if v.dim() == 1:
            v = v[None, :]
        q, _ = torch.linalg.qr(v.T)
        self.P = (q @ q.T).to(model.net.device, dtype=torch.bfloat16)
        self.layer = layer
        self.spans = spans          # list of (start, end) per batch row
        self.handle = None

    def _hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h.clone()
        for b, (s, e) in enumerate(self.spans):
            if e > s:
                h[b, s:e, :] = h[b, s:e, :] - h[b, s:e, :] @ self.P
        return (h,) + output[1:] if isinstance(output, tuple) else h

    def __enter__(self):
        self.handle = self.m.net.model.layers[self.layer].register_forward_hook(self._hook)
        return self

    def __exit__(self, *a):
        if self.handle is not None:
            self.handle.remove()
