"""E47-coef: the coefficient-level version of the span-patch experiment.

E47 as shipped in v16 reports recovery as a ratio of leak ratios,
``(leak_P - leak_U) / (leak_L - leak_U)`` with ``leak = c_self / c_her``.  When the patch removes
the leak, ``c_self -> 0`` and both the ratio and its interval are dominated by the denominator
(the domain bootstrap on Mistral spans 82.8% to 189.3%).  The fix is to report the two
coefficients themselves, each with its own interval, and to test the contrast between conditions
on the logit scale, where the quantity is bounded and the interval is usable.

This script runs the same design at one layer (the peak of the sweep, by default) and dumps the
per-item margins for every condition, so that a paired domain bootstrap can compare conditions
item by item:

  U     the unlabelled story                                     (leak high)
  L     the labelled story                                       (leak low)
  D0    neutral header, no owner named                           (segmentation without ownership)
  P     U with the same item's labelled span states injected      (the patch)
  I     U with the same item's unlabelled span states injected     (identity control, must equal U)
  S     U with the labelled span states shuffled across positions  (order control)
  N     U with another item's *neutral-header* span states         (unnamed donor control)

    python src/e47_coef.py --model qwen7b --gpu 1
    python src/e47_coef.py --model qwen32b --gpu 6 --device_map auto
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import DOMAINS as DOMAINS_MAIN
from e14_extra import EXTRA
from e14_holdout import HOLDOUT
from e41_binding import Q
from e47_span_patch import capture, leak_of, margins, render, render_d0, sentences, token_span


def build_pool(pool, n_per_cell, seed):
    """Same construction as e47_span_patch.build, over any domain pool."""
    rng = random.Random(seed)
    items = []
    for (ctx, vA, vB, self_src, other_src) in pool:
        for _ in range(n_per_cell):
            for self_v in (vA, vB):
                for other_v in (vA, vB):
                    for order in ("self_first", "other_first"):
                        items.append(dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v,
                                          order=order, domain=ctx, self_src=self_src,
                                          other_src=other_src))
    rng.shuffle(items)
    return items


def spans(m, texts, items):
    return [sorted(set(token_span(m.tok, s, sentences(it)[0]) +
                       token_span(m.tok, s, sentences(it)[1])))
            for it, s in zip(items, texts)]


def peak_layers(path="reports/e47/summary.json"):
    try:
        s = json.load(open(path))["models"]
        return {k: int(v["peak_layer"]) for k, v in s.items()}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--layers", default="", help="comma list; default = peak of the shipped sweep")
    ap.add_argument("--n_per_cell", type=int, default=1)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--device_map", default="")
    ap.add_argument("--pool", default="main",
                    choices=("main", "holdout", "extra", "holdout32"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    pool = {"main": DOMAINS_MAIN, "holdout": HOLDOUT, "extra": EXTRA,
            "holdout32": HOLDOUT + EXTRA}[a.pool]
    items = build_pool(pool, a.n_per_cell, a.seed)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=(a.device_map or None))
    conv = lambda s: m.chat_ids([{"role": "user", "content": s}])[0]
    tU = [conv(render(it, False) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    tL = [conv(render(it, True) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    tD0 = [conv(render_d0(it) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    posU, posL, posD0 = spans(m, tU, items), spans(m, tL, items), spans(m, tD0, items)

    base = {"U": margins(m, tU, batch_size=a.batch_size),
            "L": margins(m, tL, batch_size=a.batch_size),
            "D0": margins(m, tD0, batch_size=a.batch_size)}
    leak = {k: leak_of(items, v) for k, v in base.items()}
    print(f"model={a.model} items={len(items)} leak U={leak['U']:+.3f} L={leak['L']:+.3f} "
          f"D0={leak['D0']:+.3f}", flush=True)

    if a.layers and a.layers != "all":
        layers = [int(x) for x in a.layers.split(",")]
    elif a.layers == "all":
        layers = sorted({int(round(x)) for x in np.linspace(1, m.n_layers - 1, 8)})
    else:
        pl = peak_layers()
        layers = [pl[a.model]] if a.model in pl else \
            sorted({int(round(x)) for x in np.linspace(1, m.n_layers - 1, 8)})

    rng = random.Random(0)
    out = {"model": a.model, "pool": a.pool, "n_items": len(items), "layers_requested": layers,
           "leak": leak, "per_item": [], "layer_leaks": {}}
    for L in layers:
        dL = capture(m, tL, posL, L, a.batch_size)
        dU = capture(m, tU, posU, L, a.batch_size)
        dD0 = capture(m, tD0, posD0, L, a.batch_size)
        dS = []
        for d in dL:
            idx = list(range(d.shape[0]))
            rng.shuffle(idx)
            dS.append(d[idx] if d.shape[0] else d)
        cond = {"P": dL, "I": dU, "S": dS, "N": dD0}
        got = {}
        for name, donor in cond.items():
            ms = margins(m, tU, posU, L, donor, a.batch_size)
            got[name] = leak_of(items, ms)
            out["per_item"] += [dict(layer=L, condition=name, domain=it["domain"],
                                     y_self=int(it["self_v"] == it["vA"]),
                                     y_other=int(it["other_v"] == it["vA"]), margin=mv)
                                for it, mv in zip(items, ms)]
            print(f"  L{L:>2d} {name:2s} leak={got[name]:+.3f}", flush=True)
        for name, ms in base.items():
            out["per_item"] += [dict(layer=L, condition=name, domain=it["domain"],
                                     y_self=int(it["self_v"] == it["vA"]),
                                     y_other=int(it["other_v"] == it["vA"]), margin=mv)
                                for it, mv in zip(items, ms)]
        out["layer_leaks"][L] = dict(got, **leak)

    # identity sanity: the unlabelled donor must reproduce the unlabelled run item by item
    u = {(r["layer"], r["domain"], r["y_self"], r["y_other"]): r["margin"]
         for r in out["per_item"] if r["condition"] == "U"}
    i = {(r["layer"], r["domain"], r["y_self"], r["y_other"]): r["margin"]
         for r in out["per_item"] if r["condition"] == "I"}
    dev = max((abs(u[k] - i[k]) for k in u if k in i), default=0.0)
    out["identity_max_abs_dev"] = dev
    print(f"identity control: max |margin_U - margin_I| = {dev:.4g}", flush=True)

    os.makedirs("reports/e47", exist_ok=True)
    path = f"reports/e47/{a.out or f'{a.model}_e47_coef'}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
