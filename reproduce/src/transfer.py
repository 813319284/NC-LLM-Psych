"""E2: self-knowledge leakage into other-belief readout ("transfer coefficient").

Core within-item design. For one story skeleton with locations B (the target's belief)
and T (the true location, known only to the model), we build two stories that mention
the same two locations but end with different truths:

  V_T : ... Ben moves the obj to T.            truth = T,  target's belief = B
  V_B : ... Cleo moves the obj to T and Ben
        moves it back to B.                    truth = B,  target's belief = B

The target's belief is B in both. Only the model's own knowledge changes.
=> Delta_other = h(other-query | V_T) - h(other-query | V_B) isolates how much the
   model's private knowledge leaks into the representation it uses to answer about
   someone else.  Delta_self is the same contrast on the self-query.
   lambda = <Delta_other, Delta_self> / |Delta_self|^2   (projection coefficient)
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


def make_pair(rng: random.Random):
    obj = rng.choice(OBJECTS)
    a, b, c = rng.sample(AGENTS, 3)
    B, T = rng.sample(CONTAINERS, 2)
    chore = rng.choice(CHORES)
    head = f"{a} puts the {obj} in the {B}. {a} leaves the room to {chore}."
    v_t = (f"{head} While {a} is away, {b} moves the {obj} to the {T}. "
           f"{a} comes back into the room.")
    v_b = (f"{head} While {a} is away, {b} moves the {obj} to the {T}, "
           f"and then {c} moves it back to the {B}. {a} comes back into the room.")
    return {
        "object": obj, "target": a, "B": B, "T": T,
        "v_t": v_t, "v_b": v_b,
        "q_other": Q_OTHER.format(a=a, obj=obj), "q_self": Q_SELF.format(obj=obj),
        "opts": [B, T],   # index 0 = target's belief (correct), 1 = truth (egocentric lure)
    }


def prompt(story, q):
    return [{"role": "user", "content": f"{story}\n\n{q}\nAnswer: the"}]


@torch.no_grad()
def collect(m, pairs, layers):
    """Returns H[variant][query] shaped [n_items, n_layers, hidden]."""
    out = {}
    for var in ("v_t", "v_b"):
        for q in ("other", "self"):
            msgs = [prompt(p[var], p["q_other"] if q == "other" else p["q_self"]) for p in pairs]
            H = llm.collect_last_hidden(m, msgs, layers, batch_size=6)
            out[f"{var}_{q}"] = H
    return out


def score_two_options(m, pairs, var, q, batch_size=6):
    ctxs, cons = [], []
    for p in pairs:
        c = m.chat_ids(prompt(p[var], p["q_other"] if q == "other" else p["q_self"]))[0]
        for opt in (p["opts"][0], p["opts"][1]):
            ctxs.append(c); cons.append(" " + opt)
    sc = m.score_continuations(ctxs, cons, batch_size=batch_size)
    return [(sc[2 * i]["sum_logp"], sc[2 * i + 1]["sum_logp"]) for i in range(len(pairs))]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--layers", default="")   # comma list; default: every 4th layer
    ap.add_argument("--alpha", default="0,1,2,4")
    ap.add_argument("--steer_layer_frac", type=float, default=0.75)
    a = ap.parse_args()

    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    rng = random.Random(a.seed)
    pairs = [make_pair(rng) for _ in range(a.n)]
    layers = ([int(x) for x in a.layers.split(",")] if a.layers
              else list(range(0, m.n_layers, max(1, m.n_layers // 8))) + [m.n_layers - 1])
    print(f"model={a.model} layers={layers} n={len(pairs)}")

    # --- behaviour ---
    s_t = score_two_options(m, pairs, "v_t", "other")
    s_self = score_two_options(m, pairs, "v_t", "self")
    s_b = score_two_options(m, pairs, "v_b", "other")
    acc_t = sum(1 for x, y in s_t if x > y) / len(s_t)          # answers belief B when truth T
    lure_t = sum(1 for x, y in s_t if y > x) / len(s_t)         # answers truth T (egocentric)
    acc_b = sum(1 for x, y in s_b if x > y) / len(s_b)
    self_acc = sum(1 for x, y in s_self if y > x) / len(s_self)  # self answer = T
    print(f"behaviour: other_acc(V_T)={acc_t:.3f}  egocentric={lure_t:.3f}  "
          f"other_acc(V_B)={acc_b:.3f}  self_acc={self_acc:.3f}")

    # --- representational leakage ---
    H = collect(m, pairs, layers)
    d_self = H["v_t_self"] - H["v_b_self"]          # my belief T vs B
    d_other = H["v_t_other"] - H["v_b_other"]       # other's belief is B in both
    rows = []
    for li, L in enumerate(layers):
        ds, do = d_self[:, li, :], d_other[:, li, :]
        cos = torch.nn.functional.cosine_similarity(do, ds, dim=-1)
        lam = (do * ds).sum(-1) / (ds * ds).sum(-1).clamp_min(1e-6)
        rows.append(dict(layer=L, cos=float(cos.mean()), lambda_=float(torch.nan_to_num(lam).mean()),
                         n_other_norm=float(do.norm(dim=-1).mean()), n_self_norm=float(ds.norm(dim=-1).mean())))
        print(f"  L{L:02d}  cos={rows[-1]['cos']:+.3f}  lambda={rows[-1]['lambda_']:+.3f}  "
              f"|d_other|={rows[-1]['n_other_norm']:.1f}  |d_self|={rows[-1]['n_self_norm']:.1f}")

    # --- causal: inject belief directions at the readout ---
    alphas = [float(x) for x in a.alpha.split(",")]
    steer_rows = []
    def run_steer(vecs, q, alpha, kind, layer):
        gains = []
        for i, pr in enumerate(pairs):
            v = vecs[i]
            nrm = v.norm().clamp_min(1e-6)
            st = llm.Steer(m, layer, v / nrm, alpha * float(nrm), positions="all")
            c = m.chat_ids(prompt(pr["v_b"], pr["q_other"] if q == "other" else pr["q_self"]))[0]
            with st:
                sc = m.score_continuations([c, c], [" " + pr["opts"][0], " " + pr["opts"][1]])
            gains.append(sc[1]["sum_logp"] - sc[0]["sum_logp"])
        return sum(gains) / len(gains)

    for Ls in [int(m.n_layers * f) for f in (0.45, 0.6, 0.75)]:
        if Ls not in layers:
            Hx = collect(m, pairs, [Ls])
            ds_all = Hx["v_t_self"][:, 0, :] - Hx["v_b_self"][:, 0, :]
            do_all = Hx["v_t_other"][:, 0, :] - Hx["v_b_other"][:, 0, :]
        else:
            li = layers.index(Ls)
            ds_all = d_self[:, li, :]; do_all = d_other[:, li, :]
        rng2 = random.Random(0)
        rand_all = [torch.randn_like(ds_all[0]) for _ in pairs]
        for q, vecs, tag in (("self", ds_all, "d_self->self"), ("other", ds_all, "d_self->other"),
                             ("other", do_all, "d_other->other"), ("self", do_all, "d_other->self")):
            for al in alphas:
                if al == 0:
                    g = run_steer(vecs, q, 0.0, tag, Ls); steer_rows.append(dict(layer=Ls, cond=tag, alpha=al, mean=g))
                    print(f"  L{Ls} {tag:16s} a=0    {g:+.2f}")
                    continue
                for kind, vv in (("vec", vecs), ("shuffled", [vecs[(i + 1) % len(vecs)] for i in range(len(vecs))]),
                                 ("random", rand_all)):
                    g = run_steer(vv, q, al, kind, Ls)
                    steer_rows.append(dict(layer=Ls, cond=tag, alpha=al, kind=kind, mean=g))
                    print(f"  L{Ls} {tag:16s} a={al:+.1f} {kind:8s} {g:+.2f}")

    os.makedirs("reports/e2", exist_ok=True)
    out = dict(model=a.model, n=len(pairs), layers=layers, behaviour=dict(
        other_acc_vt=acc_t, egocentric=lure_t, other_acc_vb=acc_b, self_acc=self_acc),
        leak=rows, steer=steer_rows)
    json.dump(out, open(f"reports/e2/{a.model}_seed{a.seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
