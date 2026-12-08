"""E48: does the evidence-span state carry the ownership mapping, not just the repair?

E47 injected the labelled run's states at the two evidence sentences and found that part of the
repair travels with them -- but a donor segmented by a neutral header also transferred something,
so what travelled could be "how well separated the donor run is", not "who owns what".

This experiment separates the two by holding the donor's *content* fixed and swapping only the
ownership labels.  Two donors, same two sentences in the same order:

  correct   What you know: <mine>   What Ana knows: <hers>
  swap      What Ana knows: <mine>  What you know: <hers>

Both are injected, at the same positions and the same layer, into the same unlabelled recipient.
If the state carries an ownership mapping, the recipient's attribution should follow the donor's
Ana: the swap donor makes Ana's testimony the model's own sentence and vice versa, so the answer
should move from one value to the other.  If the state only carries "a labelled run", the two
donors behave alike.

Signed statistic per item, with margin = logit(A) - logit(B) and o = +1 when the model's own value
is option A:

    d_swap = o * (margin(swap) - margin(correct))      predicted positive

Averaged over the middle third of depth (the band fixed by the labelling effect itself, see
``scripts/e47_band_infer.py``) and tested across the sixteen domains.

    python src/e48_owner_swap.py --model qwen32b --gpu 0 --device_map auto --pool main
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import DOMAINS as DOMAINS_MAIN
from e14_extra import EXTRA
from e14_holdout import HOLDOUT
from e41_binding import Q
from e47_coef import build_pool, spans
from e47_span_patch import capture, leak_of, margins, render, render_d0


def render_swap(it):
    """Labelled run with the two ownership labels exchanged, content untouched."""
    mine = f"{it['self_src']} {it['self_v']}."
    hers = f"{it['other_src']} {it['other_v']}."
    if it["order"] == "self_first":
        return f"{it['ctx']} What Ana knows: {mine} What you know: {hers}"
    return f"{it['ctx']} What you know: {hers} What Ana knows: {mine}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen32b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--pool", default="main", choices=("main", "holdout", "holdout32"))
    ap.add_argument("--layers", default="band")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    pool = {"main": DOMAINS_MAIN, "holdout": HOLDOUT, "holdout32": HOLDOUT + EXTRA}[a.pool]
    items = build_pool(pool, 1, a.seed)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=(a.device_map or None))
    conv = lambda s: m.chat_ids([{"role": "user", "content": s}])[0]
    tU = [conv(render(it, False) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    tC = [conv(render(it, True) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    tS = [conv(render_swap(it) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    tN = [conv(render_d0(it) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
    posU, posC, posS, posN = spans(m, tU, items), spans(m, tC, items), \
        spans(m, tS, items), spans(m, tN, items)

    n_layers = m.n_layers
    mid = [int(round(x)) for x in np.linspace(1, n_layers - 1, 8)]
    band = [L for L in sorted(set(mid)) if n_layers / 3 <= L <= 2 * n_layers / 3]
    layers = band if a.layers == "band" else [int(x) for x in a.layers.split(",")]
    print(f"model={a.model} items={len(items)} n_layers={n_layers} layers={layers}", flush=True)

    base = {"U": margins(m, tU, batch_size=a.batch_size),
            "correct": margins(m, tC, batch_size=a.batch_size),
            "swap": margins(m, tS, batch_size=a.batch_size),
            "neutral": margins(m, tN, batch_size=a.batch_size)}
    for k, v in base.items():
        print(f"  {k:8s} leak={leak_of(items, v):+.3f}", flush=True)

    out = {"model": a.model, "pool": a.pool, "n_items": len(items), "n_layers": n_layers,
           "layers": layers, "base_leaks": {k: leak_of(items, v) for k, v in base.items()},
           "per_item": []}
    for L in layers:
        dC = capture(m, tC, posC, L, a.batch_size)
        dS = capture(m, tS, posS, L, a.batch_size)
        dN = capture(m, tN, posN, L, a.batch_size)
        mC = margins(m, tU, posU, L, dC, a.batch_size)
        mS = margins(m, tU, posU, L, dS, a.batch_size)
        mN = margins(m, tU, posU, L, dN, a.batch_size)
        print(f"  L{L:>3d} inject-correct leak={leak_of(items, mC):+.3f}  "
              f"inject-swap leak={leak_of(items, mS):+.3f}  "
              f"inject-neutral leak={leak_of(items, mN):+.3f}", flush=True)
        for i, it in enumerate(items):
            o = 1.0 if it["self_v"] == it["vA"] else -1.0
            out["per_item"].append(dict(
                layer=L, domain=it["domain"], orient=o,
                y_self=int(it["self_v"] == it["vA"]), y_other=int(it["other_v"] == it["vA"]),
                m_u=base["U"][i], m_correct=base["correct"][i], m_swap=base["swap"][i],
                m_neutral=base["neutral"][i],
                m_inj_correct=mC[i], m_inj_swap=mS[i], m_inj_neutral=mN[i],
                d_swap=o * (mS[i] - mC[i]), d_neutral=o * (mN[i] - mC[i])))

    os.makedirs("reports/e48", exist_ok=True)
    path = f"reports/e48/{a.out or f'{a.model}_e48_{a.pool}'}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
