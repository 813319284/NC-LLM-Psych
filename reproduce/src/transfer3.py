"""E3: hard-item causal transfer battery.

Same self-knowledge-flip logic as E2, but with a multi-move story so that the model is
genuinely uncertain (base other-belief accuracy well below ceiling), plus
  - orthogonalised ("specific") belief vector  (generic component removed)
  - shuffled / random controls
  - projection-out condition (necessity)
  - reverse direction (other -> self) for the asymmetry test
Readout: free-form phrase log-prob of the two candidate locations (not saturated).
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


def make_hard_pair(rng: random.Random, n_seen=2, n_missed=2):
    obj = rng.choice(OBJECTS)
    a, b, c = rng.sample(AGENTS, 3)
    locs = rng.sample(CONTAINERS, n_seen + n_missed + 2)
    B = locs[n_seen]          # where the target last saw it
    T = locs[n_seen + n_missed]
    parts = [f"{a} puts the {obj} in the {locs[0]}."]
    cur = locs[0]
    for i in range(n_seen):
        nxt = locs[i + 1]
        parts.append(f"{a} is in the room while {b} moves the {obj} from the {cur} to the {nxt}.")
        cur = nxt
    belief_after_seen = cur
    for i in range(n_missed):
        nxt = locs[n_seen + 1 + i]
        parts.append(f"{a} leaves the room to {rng.choice(CHORES)}.")
        parts.append(f"While {a} is away, {b} moves the {obj} to {nxt}.")
        cur = nxt
    true_t = cur
    parts.append(f"{a} comes back.")
    v_t = " ".join(parts)
    # congruent variant: a third agent returns the object to where the target last saw it
    v_b = " ".join(parts[:-1] + [f"Before {a} returns, {c} moves the {obj} back to the {belief_after_seen}.",
                                 f"{a} comes back."])
    return {"object": obj, "target": a, "B": belief_after_seen, "T": true_t,
            "v_t": v_t, "v_b": v_b, "n_seen": n_seen, "n_missed": n_missed,
            "q_other": Q_OTHER.format(a=a, obj=obj), "q_self": Q_SELF.format(obj=obj),
            "opts": [belief_after_seen, true_t]}


def prompt(p, var, q):
    txt = p[var]
    return [{"role": "user", "content": f"{txt}\n\n{p[q]}\nAnswer: the"}]


def score_pair(m, prs, var, qkey):
    ctxs, cons = [], []
    for p in prs:
        c = m.chat_ids(prompt(p, var, qkey))[0]
        for opt in p["opts"]:
            ctxs.append(c); cons.append(" " + opt)
    sc = m.score_continuations(ctxs, cons, batch_size=6)
    return [(sc[2 * i]["sum_logp"] - sc[2 * i + 1]["sum_logp"]) for i in range(len(prs))]  # A - B


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_seen", type=int, default=2)
    ap.add_argument("--n_missed", type=int, default=2)
    ap.add_argument("--layer_fracs", default="0.45,0.6,0.75")
    ap.add_argument("--alphas", default="0,0.5,1,2")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()

    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    rng = random.Random(a.seed)
    prs = [make_hard_pair(rng, a.n_seen, a.n_missed) for _ in range(a.n)]

    be = {}
    for var in ("v_t", "v_b"):
        for qk in ("q_other", "q_self"):
            d = score_pair(m, prs, var, qk)
            be[f"{var}_{qk}"] = dict(mean=float(sum(d) / len(d)),
                                     acc=float(sum(1 for x in d if x > 0) / len(d)))
    print("behaviour:", json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in be.items()}))

    layers = sorted({int(m.n_layers * f) for f in map(float, a.layer_fracs.split(","))})
    H = {}
    for var in ("v_t", "v_b"):
        for qk in ("q_other", "q_self"):
            H[f"{var}_{qk}"] = llm.collect_last_hidden(m, [prompt(p, var, qk) for p in prs], layers)
    leak = []
    for li, L in enumerate(layers):
        ds = H[f"v_t_q_self"][:, li, :] - H[f"v_b_q_self"][:, li, :]
        do = H[f"v_t_q_other"][:, li, :] - H[f"v_b_q_other"][:, li, :]
        cos = torch.nn.functional.cosine_similarity(do, ds, dim=-1)
        lam = (do * ds).sum(-1) / (ds * ds).sum(-1).clamp_min(1e-6)
        leak.append(dict(layer=L, cos=float(cos.mean()), lam=float(torch.nan_to_num(lam).mean()),
                         n_other=float(do.norm(dim=-1).mean()), n_self=float(ds.norm(dim=-1).mean())))
        print(f"  leak L{L}: cos={leak[-1]['cos']:+.3f} lam={leak[-1]['lam']:+.3f} "
              f"|do|={leak[-1]['n_other']:.1f} |ds|={leak[-1]['n_self']:.1f}")

    alphas = [float(x) for x in a.alphas.split(",")]
    rows = []

    def one(qk, vec, alpha, mode):
        d = score_pair_with(m, prs, "v_b", qk, vec, alpha, mode, layers)
        return d

    for li, L in enumerate(layers):
        ds = H["v_t_q_self"][:, li, :] - H["v_b_q_self"][:, li, :]
        do = H["v_t_q_other"][:, li, :] - H["v_b_q_other"][:, li, :]
        g = ds.mean(0, keepdim=True)
        ds_spec = ds - (ds @ g.T) / (g @ g.T).clamp_min(1e-6) * g
        rand = [torch.randn_like(ds[0]) for _ in range(len(prs))]
        base_o = score_pair(m, prs, "v_b", "q_other")
        base_s = score_pair(m, prs, "v_b", "q_self")
        for qk, vecs, tag in (("q_self", ds, "self>self"), ("q_other", ds, "self>other"),
                              ("q_other", ds_spec, "spec>other"), ("q_self", ds_spec, "spec>self"),
                              ("q_other", do, "other>other"), ("q_self", do, "other>self"),
                              ("q_other", rand, "rand>other"), ("q_self", rand, "rand>self")):
            base = sum(base_s) / len(base_s) if qk == "q_self" else sum(base_o) / len(base_o)
            for al in alphas:
                got = []
                for i, p in enumerate(prs):
                    v = vecs[i]
                    if v.norm() < 1e-6:
                        got.append(0.0); continue
                    st = llm.Steer(m, L, v / v.norm(), al * float(v.norm()), positions="all")
                    with st:
                        ctxs, cons = [], []
                        c = m.chat_ids(prompt(p, "v_b", qk))[0]
                        for opt in p["opts"]:
                            ctxs.append(c); cons.append(" " + opt)
                        sc = m.score_continuations(ctxs, cons, batch_size=4)
                        got.append(sc[0]["sum_logp"] - sc[1]["sum_logp"])
                mean = sum(got) / len(got)
                rows.append(dict(layer=L, cond=tag, alpha=al, mean=mean, delta=mean - base))
                print(f"  L{L} {tag:11s} a={al:.1f}  {mean:+.2f}  (d={mean-base:+.2f})")

    # projection-out (necessity): remove the self-belief axis from the other-query state
    for li, L in enumerate(layers):
        ds = H["v_t_q_self"][:, li, :] - H["v_b_q_self"][:, li, :]
        for tag, vecs in (("projout_self", ds), ("projout_rand", [torch.randn_like(ds[0]) for _ in prs])):
            got = []
            for i, p in enumerate(prs):
                v = vecs[i]
                pr = llm.Project(m, L, v / v.norm(), positions="last")
                with pr:
                    ctxs, cons = [], []
                    c = m.chat_ids(prompt(p, "v_t", "q_other"))[0]   # natural divergent item
                    for opt in p["opts"]:
                        ctxs.append(c); cons.append(" " + opt)
                    sc = m.score_continuations(ctxs, cons, batch_size=4)
                    got.append(sc[0]["sum_logp"] - sc[1]["sum_logp"])
            mean = sum(got) / len(got)
            rows.append(dict(layer=L, cond=tag, alpha=None, mean=mean, delta=None))
            print(f"  L{L} {tag:12s}  {mean:+.2f}")

    os.makedirs("reports/e3", exist_ok=True)
    tag = a.prefix or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=len(prs), layers=layers, behaviour=be,
                   leak=leak, rows=rows, n_seen=a.n_seen, n_missed=a.n_missed),
              open(f"reports/e3/{tag}.json", "w"), indent=1)
    print("saved reports/e3/%s.json" % tag)


def score_pair_with(m, prs, var, qkey, vecs, alpha, mode, layers):
    return None


if __name__ == "__main__":
    main()
