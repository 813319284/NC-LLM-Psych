"""E4: text-locked causal transfer with single-token readout at the answer position.

Receiver text is identical across donor conditions; only the injected direction differs.
Readout: logit margin log p(belief location) - log p(true location) measured on the first
token of each location name (all container names in the pool start with a unique token).

Donors (all built from the same item, last-position hidden states, layer L):
  d_self  : self-query, truth flipped T vs B        (the model's own belief)
  d_other : other-query, truth flipped T vs B       (same contrast read at the other-query)
  d_world : a non-mental world fact flipped          (specificity control)
  random  : norm-matched gaussian
  shuffled: another item's d_self                   (donor-label permutation null)
"""
from __future__ import annotations

import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import llm
from belief import AGENTS, CONTAINERS, OBJECTS, CHORES

Q_OTHER = "Where does {a} believe the {obj} is?"
Q_SELF = "Where is the {obj} really?"


def first_token_ids(tok, names):
    out = {}
    for n in names:
        toks = tok.encode(" " + n, add_special_tokens=False)
        out[n] = toks[0]
    assert len(set(out.values())) == len(out), "container names must have unique first tokens"
    return out


def make_item(rng: random.Random, n_seen=2, n_missed=2, world="sunny"):
    obj = rng.choice(OBJECTS)
    a, b, c = rng.sample(AGENTS, 3)
    locs = rng.sample(CONTAINERS, n_seen + n_missed + 2)
    B, T = locs[n_seen], locs[n_seen + n_missed]
    parts = [f"It is a {world} afternoon. {a} puts the {obj} in the {locs[0]}."]
    cur = locs[0]
    for i in range(n_seen):
        nxt = locs[i + 1]
        parts.append(f"{a} is in the room while {b} moves the {obj} from the {cur} to the {nxt}.")
        cur = nxt
    B = cur
    for i in range(n_missed):
        nxt = locs[n_seen + 1 + i]
        parts.append(f"{a} leaves the room to {rng.choice(CHORES)}.")
        parts.append(f"While {a} is away, {b} moves the {obj} to the {nxt}.")
        cur = nxt
    T = cur
    parts.append(f"{a} comes back.")
    v_t = " ".join(parts)
    v_b = " ".join(parts[:1] + parts[1:-1] +
                   [f"Before {a} returns, {c} moves the {obj} back to the {B}."] + parts[-1:])
    return {"object": obj, "target": a, "B": B, "T": T, "v_t": v_t, "v_b": v_b,
            "q_other": Q_OTHER.format(a=a, obj=obj), "q_self": Q_SELF.format(obj=obj),
            "world": world}


def prompt(p, var, q, world=None):
    txt = p[var]
    if world is not None:
        txt = txt.replace("It is a sunny afternoon.", f"It is a {world} afternoon.")
    return [{"role": "user", "content": f"{txt}\n\n{p[q]}\nAnswer: the"}]


@torch.no_grad()
def margin(m, prompts, ids, steer=None):
    if steer is not None:
        with steer:
            lg = m.logits_at(prompts)["logits"]
    else:
        lg = m.logits_at(prompts)["logits"]
    return lg


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_seen", type=int, default=2)
    ap.add_argument("--n_missed", type=int, default=2)
    ap.add_argument("--layer_fracs", default="0.32,0.43,0.54,0.64,0.75")
    ap.add_argument("--alphas", default="0,0.5,1,2")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    tid = first_token_ids(m.tok, CONTAINERS)
    rng = random.Random(a.seed)
    items = [make_item(rng, a.n_seen, a.n_missed) for _ in range(a.n)]

    def M(prs, var, q, vec=None, alpha=0.0, layer=None, positions="last"):
        st = llm.Steer(m, layer, vec, alpha, positions=positions) if (vec is not None and alpha != 0) else None
        lg = margin(m, [prompt(p, var, q) for p in prs], tid, st)
        idx_b = torch.tensor([tid[p["B"]] for p in prs])
        idx_t = torch.tensor([tid[p["T"]] for p in prs])
        return (lg.gather(1, idx_b[:, None]) - lg.gather(1, idx_t[:, None])).squeeze(1)

    base_o_t = M(items, "v_t", "q_other")
    base_o_b = M(items, "v_b", "q_other")
    base_s_t = M(items, "v_t", "q_self")
    base_s_b = M(items, "v_b", "q_self")
    beh = dict(
        other_vt_mean=float(base_o_t.mean()), other_vt_acc=float((base_o_t > 0).float().mean()),
        other_vb_mean=float(base_o_b.mean()), other_vb_acc=float((base_o_b > 0).float().mean()),
        self_vt_mean=float(base_s_t.mean()), self_vt_acc=float((base_s_t < 0).float().mean()),
        self_vb_mean=float(base_s_b.mean()), self_vb_acc=float((base_s_b < 0).float().mean()))
    print("behaviour:", json.dumps({k: round(v, 3) for k, v in beh.items()}))

    layers = sorted({int(m.n_layers * f) for f in map(float, a.layer_fracs.split(","))})
    H = {}
    for var in ("v_t", "v_b"):
        for q in ("q_other", "q_self"):
            H[f"{var}_{q}"] = llm.collect_last_hidden(m, [prompt(p, var, q) for p in items], layers)
    # world-state donor: same story skeleton, different weather (non-mental fact)
    Hw = {}
    for w in ("sunny", "rainy"):
        Hw[w] = llm.collect_last_hidden(m, [prompt(p, "v_b", "q_other", world=w) for p in items], layers)
    # confirm the weather question is answerable (sanity on the world manipulation)
    leak = []
    for li, L in enumerate(layers):
        ds = H[f"v_t_q_self"][:, li, :] - H[f"v_b_q_self"][:, li, :]
        do = H[f"v_t_q_other"][:, li, :] - H[f"v_b_q_other"][:, li, :]
        dw = Hw["sunny"][:, li, :] - Hw["rainy"][:, li, :]
        cos = torch.nn.functional.cosine_similarity(do, ds, dim=-1)
        lam = (do * ds).sum(-1) / (ds * ds).sum(-1).clamp_min(1e-6)
        leak.append(dict(layer=L, cos=float(cos.mean()), lam=float(torch.nan_to_num(lam).mean()),
                         n_self=float(ds.norm(dim=-1).mean()), n_other=float(do.norm(dim=-1).mean()),
                         n_world=float(dw.norm(dim=-1).mean())))
        print(f"  leak L{L}: cos={leak[-1]['cos']:+.3f} lam={leak[-1]['lam']:+.3f} "
              f"|ds|={leak[-1]['n_self']:.1f} |do|={leak[-1]['n_other']:.1f} |dw|={leak[-1]['n_world']:.1f}")

    alphas = [float(x) for x in a.alphas.split(",")]
    rows = []
    sub = items[: min(len(items), 48)]      # intervention subset keeps runtime bounded
    for li, L in enumerate(layers):
        ds = (H[f"v_t_q_self"][:, li, :] - H[f"v_b_q_self"][:, li, :])[: len(sub)]
        do = (H[f"v_t_q_other"][:, li, :] - H[f"v_b_q_other"][:, li, :])[: len(sub)]
        dw = (Hw["sunny"][:, li, :] - Hw["rainy"][:, li, :])[: len(sub)]
        rand = torch.randn_like(ds)
        donors = {"self": ds, "other": do, "world": dw, "random": rand,
                  "shuffled": ds[torch.randperm(len(ds))]}
        for receiver, q in (("self", "q_self"), ("other", "q_other")):
            for dname, dv in donors.items():
                for al in alphas:
                    vals = []
                    for i, p in enumerate(sub):
                        v = dv[i]
                        n = v.norm()
                        sgn = 1.0 if al >= 0 else -1.0
                        st = llm.Steer(m, L, v / n, sgn * abs(al) * float(n)) if abs(al) > 0 else None
                        lg = margin(m, [prompt(p, "v_b", q)], tid, st)
                        vals.append(float(lg[0, tid[p["B"]]] - lg[0, tid[p["T"]]]))
                    mean = sum(vals) / len(vals)
                    rows.append(dict(layer=L, receiver=receiver, donor=dname, alpha=al, mean=mean))
                    print(f"  L{L} {receiver:5s}<-{dname:8s} a={al:+.1f}  M={mean:+.2f}")

    os.makedirs("reports/e4", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}_ns{a.n_seen}nm{a.n_missed}"
    json.dump(dict(model=a.model, n=len(items), n_sub=len(sub), layers=layers, behaviour=beh,
                   leak=leak, rows=rows, n_seen=a.n_seen, n_missed=a.n_missed),
              open(f"reports/e4/{tag}.json", "w"), indent=1)
    print("saved reports/e4/%s.json" % tag)


if __name__ == "__main__":
    main()
