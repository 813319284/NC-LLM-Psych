"""E46: where does the tag enter the answer computation?  Attention knockout from the answer
position to the label tokens, layer by layer.

E45 (mean ablation of the label tokens) could not separate the label from "any six tokens".  This
script blocks a *path* instead of a state: at layer L, the answer position's query is not allowed to
attend to the label tokens, and nothing else changes.  If the repair is carried by the tag reaching
the answer position through attention, blocking it should restore the leak; a matched control blocks
the same number of content tokens at the same layer.

Conditions per (layer, item):
  lab      labelled story, no intervention
  lab_ko   labelled story, answer -> label tokens blocked at layer(s) L
  ctrl_ko  labelled story, answer -> k content tokens blocked at layer(s) L (same k)
  plain    unlabelled story, no intervention

recovered = (leak_ko - leak_lab) / (leak_plain - leak_lab); 1.0 means the knockout removes the whole
repair, 0.0 means it removes none.

    python src/e46_attention_knockout.py --model qwen7b --gpu 1 --n_per_cell 2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e41_binding import Q, letter_ids
from e45_label_ablation import build, label_positions


def span_positions(tok, text, rendered):
    """Token indices of the last token of each evidence sentence inside the rendered prompt."""
    enc = tok(rendered, return_offsets_mapping=True, add_special_tokens=False)
    off = enc["offset_mapping"]
    out = []
    for marker in ("What you know:", "What Ana knows:"):
        k = rendered.find(marker)
        if k < 0:
            continue
        # the sentence that follows runs to the next period
        end = rendered.find(".", k + len(marker))
        if end < 0:
            continue
        idx = [i for i, (a, b) in enumerate(off) if a is not None and a <= end < b]
        if not idx:
            idx = [i for i, (a, b) in enumerate(off) if a is not None and b <= end + 1]
            idx = idx[-1:]
        out += idx
    return sorted(set(out))


class Knockout:
    """Add -inf at [.., answer_pos, keys] of a layer's attention mask."""

    def __init__(self, model, layer, keys_per_row):
        self.m, self.layer, self.keys = model, layer, keys_per_row
        self.h = None

    def _hook(self, module, args, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is None and len(args) >= 3:
            mask = args[2]
        if mask is None:
            return None
        new = mask.clone()
        # sdpa masks arrive either additive (float) or boolean depending on the model/version
        fill = (torch.finfo(new.dtype).min if new.dtype.is_floating_point
                else (False if new.dtype == torch.bool else -1))
        for b, keys in enumerate(self.keys):
            for k in keys:
                new[b, :, -1, k] = fill
        if "attention_mask" in kwargs:
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = new
            return (args, kwargs)
        if len(args) >= 3:
            args = list(args)
            args[2] = new
            return (tuple(args), kwargs)
        return None

    def __enter__(self):
        self.h = self.m.net.model.layers[self.layer].self_attn.register_forward_pre_hook(
            self._hook, with_kwargs=True)
        return self

    def __exit__(self, *a):
        self.h.remove()


@torch.no_grad()
def margins(m, texts, positions, batch_size, layer=None, cumulative=False):
    """positions: per-item key indices to block (None -> plain forward)."""
    lids = letter_ids(m.tok)
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = m.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(m.device) for k, v in enc.items()}
        hooks = []
        if layer is not None:
            maxlen = enc["input_ids"].shape[1]
            lens = [len(x) for x in m.tok(chunk, add_special_tokens=False)["input_ids"]]
            keys = [[k + (maxlen - L) for k in positions[i + j]] for j, L in enumerate(lens)]
            layers = range(0, layer + 1) if cumulative else (layer,)
            hooks = [Knockout(m, L, keys) for L in layers]
        for h in hooks:
            h.__enter__()
        lg = m.net(**enc).logits[:, -1, :].float().cpu()
        for h in reversed(hooks):
            h.__exit__()
        out += [float(r[lids["A"]] - r[lids["B"]]) for r in lg]
    return out


def leak(items, ms):
    cells = {}
    for it, mv in zip(items, ms):
        cells.setdefault((it["self_v"] == it["vA"], it["other_v"] == it["vA"]), []).append(mv)
    if len(cells) < 4:
        return float("nan")
    mu = {k: float(np.mean(v)) for k, v in cells.items()}
    c_mine = (mu[(1, 1)] + mu[(1, 0)] - mu[(0, 1)] - mu[(0, 0)]) / 2
    c_hers = (mu[(1, 1)] + mu[(0, 1)] - mu[(1, 0)] - mu[(0, 0)]) / 2
    return c_mine / c_hers if c_hers else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--n_per_cell", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--layers", default="")
    ap.add_argument("--keys", default="label", choices=("label", "span", "both", "evidence"))
    ap.add_argument("--cumulative", action="store_true",
                    help="block at every layer from 0 to L, not only at L")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    items = build(a.n_per_cell, a.seed)
    # eager attention is required: under sdpa the 4D causal mask is not passed to self_attn for
    # unpadded batches, so a mask hook silently does nothing (see DECISIONS 2026-12-07 11:00)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None),
                       attn_implementation="eager")
    conv = lambda s: m.chat_ids([{"role": "user", "content": s}])[0]
    t_lab = [conv(it["labelled"] + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    t_plain = [conv(it["plain"] + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    t_tok = [m.tok(t, add_special_tokens=False)["input_ids"] for t in t_lab]
    pos_lab = [label_positions(m.tok, it["labelled"], t) for it, t in zip(items, t_lab)]
    pos_span = [span_positions(m.tok, it["labelled"], t) for it, t in zip(items, t_lab)]
    if a.keys == "evidence":
        pos = []
        for it, t in zip(items, t_lab):
            n = len(m.tok(t, add_special_tokens=False)["input_ids"])
            # everything up to the question tail, which starts at the last blank line
            cut = t.rfind("\n\nAccording to Ana")
            k = len(m.tok(t[:cut], add_special_tokens=False)["input_ids"]) if cut > 0 else n - 12
            pos.append(list(range(k)))
    else:
        pos = (pos_lab if a.keys == "label" else
               pos_span if a.keys == "span" else
               [sorted(set(x) | set(y)) for x, y in zip(pos_lab, pos_span)])
    print(f"model={a.model} items={len(items)} keys={a.keys} "
          f"tokens/item={np.mean([len(p) for p in pos]):.1f}",
          flush=True)

    base_lab = leak(items, margins(m, t_lab, [None] * len(items), a.batch_size))
    base_plain = leak(items, margins(m, t_plain, [None] * len(items), a.batch_size))
    print(f"labelled {base_lab:+.3f}  unlabelled {base_plain:+.3f}", flush=True)

    nL = m.n_layers
    layers = ([int(x) for x in a.layers.split(",")] if a.layers
              else sorted({int(round(x)) for x in np.linspace(0, nL - 1, 8)}))
    rng = random.Random(0)
    ctrl = []
    for p, tk in zip(pos, t_tok):
        k = max(1, len(p))
        cand = [j for j in range(len(tk) - 1) if j not in set(p)]
        ctrl.append(sorted(rng.sample(cand, min(k, len(cand)))))

    out = {"model": a.model, "n_items": len(items), "n_layers": nL,
           "leak_labelled": base_lab, "leak_unlabelled": base_plain, "layers": {}}
    denom = (base_plain - base_lab)
    for L in layers:
        lk = leak(items, margins(m, t_lab, pos, a.batch_size, layer=L))
        ck = leak(items, margins(m, t_lab, ctrl, a.batch_size, layer=L))
        rec = (lk - base_lab) / denom if denom else float("nan")
        recc = (ck - base_lab) / denom if denom else float("nan")
        out["layers"][L] = dict(label=lk, control=ck, recovered=rec, recovered_control=recc)
        print(f"  L{L:>2d} knock label {lk:+.3f} (rec {rec*100:6.1f}%)   "
              f"control {ck:+.3f} (rec {recc*100:6.1f}%)", flush=True)

    os.makedirs("reports/e46", exist_ok=True)
    path = f"reports/e46/{a.out or f'{a.model}_e46_s{a.seed}'}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
