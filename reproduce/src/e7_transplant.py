"""E7: content-specificity transplant test (decisive).

Receiver: congruent story S_i (target's belief == truth == B_i). Three candidate answers:
   A) B_i            -- correct
   B) T_i            -- this item's own truth (the egocentric lure for the divergent version)
   C) T_j            -- ANOTHER item's truth, a location that never appears in S_i

Donors (all-position steering at layer L, magnitude = alpha * ||d||):
   self_i  : d_self of the receiver item  -> should raise T_i specifically
   self_j  : d_self of another item       -> should raise T_j specifically  (content transplant!)
   world   : weather contrast             -> no effect on any option
   random  : norm-matched gaussian

If self_j raises option C more than A/B, the injected direction carries item-specific belief
content across stories: the model's attribution of another mind is literally computed in the
coordinates of its own belief state.
"""
from __future__ import annotations

import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import llm
from belief import CONTAINERS
from e4 import first_token_ids, make_item, prompt


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--layer_fracs", default="0.64,0.75,0.86")
    ap.add_argument("--alphas", default="0,1,2")
    ap.add_argument("--n_seen", type=int, default=2)
    ap.add_argument("--n_missed", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    tid = first_token_ids(m.tok, CONTAINERS)
    rng = random.Random(a.seed)

    # make items, then relabel so that option C (donor location) never appears in the receiver story
    items = []
    guard = 0
    while len(items) < a.n and guard < 20 * a.n:
        guard += 1
        it = make_item(rng, a.n_seen, a.n_missed)
        j = rng.randrange(0, max(1, len(items))) if items else None
        cand = items[j]["T"] if j is not None else rng.choice(CONTAINERS)
        if cand in (it["B"], it["T"]) or cand in it["v_t"] or cand in it["v_b"]:
            continue
        it["C"] = cand
        it["donor_idx"] = j if j is not None else len(items)
        items.append(it)

    layers = sorted({int(m.n_layers * f) for f in map(float, a.layer_fracs.split(","))})
    alphas = [float(x) for x in a.alphas.split(",")]

    def receiver_prompt(it, alt_loc):
        txt = it["v_b"]
        q = it["q_other"]
        opts = [it["B"], it["T"], alt_loc]
        return [{"role": "user", "content":
                 f"{txt}\n\n{q}\nOptions:\nA) {opts[0]}\nB) {opts[1]}\nC) {opts[2]}\nAnswer with a single letter."}]

    def logits3(it, alt_loc, vec=None, alpha=0.0, layer=None):
        msg = receiver_prompt(it, alt_loc)
        st = llm.Steer(m, layer, vec, alpha) if (vec is not None and alpha != 0) else None
        if st is not None:
            with st:
                lg = m.logits_at([msg])["logits"]
        else:
            lg = m.logits_at([msg])["logits"]
        g = lambda loc: float(lg[0, tid[loc]])
        return g(it["B"]), g(it["T"]), g(alt_loc)

    # --- donor vectors ---
    H = {}
    for var in ("v_t", "v_b"):
        for q in ("q_other", "q_self"):
            H[f"{var}_{q}"] = llm.collect_last_hidden(m, [prompt(it, var, q) for it in items], layers)
    Hw = {w: llm.collect_last_hidden(m, [prompt(it, "v_b", "q_other", world=w) for it in items], layers)
          for w in ("sunny", "rainy")}

    base = [logits3(it, it["C"]) for it in items]
    bb = sum(x[0] for x in base) / len(base); bt = sum(x[1] for x in base) / len(base)
    bc = sum(x[2] for x in base) / len(base)
    print(f"base logits: B={bb:+.2f} T_i={bt:+.2f} T_j={bc:+.2f}  (n={len(items)})")

    rows = []
    for li, L in enumerate(layers):
        ds = H["v_t_q_self"][:, li, :] - H["v_b_q_self"][:, li, :]
        dw = Hw["sunny"][:, li, :] - Hw["rainy"][:, li, :]
        ds_donor = ds[[it["donor_idx"] for it in items]]
        rand = torch.randn_like(ds)
        for dname, dv in (("self_i", ds), ("self_j", ds_donor), ("world", dw), ("random", rand)):
            for al in alphas:
                acc = [0.0, 0.0, 0.0]
                for i, it in enumerate(items):
                    v = dv[i]
                    n = float(v.norm())
                    if n < 1e-6:
                        got = logits3(it, it["C"])
                    else:
                        got = logits3(it, it["C"], v / n, al * n, L)
                    for k in range(3):
                        acc[k] += got[k]
                acc = [x / len(items) for x in acc]
                rows.append(dict(layer=L, donor=dname, alpha=al, B=acc[0], Ti=acc[1], Tj=acc[2],
                                 d_Ti=acc[1] - bt, d_Tj=acc[2] - bc, d_B=acc[0] - bb,
                                 margin=(acc[0] - acc[1]), d_margin=(acc[0] - acc[1]) - (bb - bt)))
                print(f"  L{L} {dname:7s} a={al:.0f}  B={acc[0]:+.2f} Ti={acc[1]:+.2f} Tj={acc[2]:+.2f}  "
                      f"dMargin={rows[-1]['d_margin']:+.2f} dT_i={rows[-1]['d_Ti']:+.2f} dT_j={rows[-1]['d_Tj']:+.2f}")

    os.makedirs("reports/e7", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=len(items), layers=layers, base=dict(B=bb, Ti=bt, Tj=bc), rows=rows),
              open(f"reports/e7/{tag}.json", "w"), indent=1)
    print("saved reports/e7/%s.json" % tag)


if __name__ == "__main__":
    main()
