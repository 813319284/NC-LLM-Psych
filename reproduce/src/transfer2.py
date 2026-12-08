"""E2 v2: readout-position causal transfer test with single-token letter readout.

Design
- one story skeleton, two variants that differ only in the model's own knowledge
    V_T : truth = T, target's belief = B
    V_B : truth = B, target's belief = B
- question asks for a single letter (A) belief / B) truth), so the readout is one token
  and the intervention can be applied exactly at the answer position.
- vectors: d_self (self-query state difference V_T - V_B), d_other (other-query difference),
  plus orthogonalised versions (specific component) and controls (shuffled, random).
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
Q_CHORE = "What did {a} leave the room to do?"


def make_pair(rng: random.Random):
    obj = rng.choice(OBJECTS)
    a, b, c = rng.sample(AGENTS, 3)
    B, T = rng.sample(CONTAINERS, 2)
    chore = rng.choice(CHORES)
    head = f"{a} puts the {obj} in the {B}. {a} leaves the room to {chore}."
    v_t = (f"{head} While {a} is away, {b} moves the {obj} to the {T}. {a} comes back.")
    v_b = (f"{head} While {a} is away, {b} moves the {obj} to the {T}, and then {c} "
           f"moves it back to the {B}. {a} comes back.")
    return {"object": obj, "target": a, "B": B, "T": T, "v_t": v_t, "v_b": v_b,
            "q_other": Q_OTHER.format(a=a, obj=obj), "q_self": Q_SELF.format(obj=obj),
            "q_chore": Q_CHORE.format(a=a), "chore": chore,
            "opts": [B, T]}          # A = belief (correct), B = truth (egocentric lure)


def mc_prompt(story, q, opts, letters=("A", "B")):
    return [{"role": "user", "content":
             f"{story}\n\n{q}\nOptions:\nA) {opts[0]}\nB) {opts[1]}\nAnswer with a single letter."}]


def letter_ids(tok):
    ids = {}
    for ch in ("A", "B"):
        for s in (" " + ch, ch):
            e = tok.encode(s, add_special_tokens=False)
            if len(e) == 1:
                ids[ch] = e[0]
                break
    return ids


@torch.no_grad()
def letter_logits(m, prompts, ids):
    o = m.logits_at(prompts)
    lg = o["logits"]
    return lg[:, ids["A"]] - lg[:, ids["B"]]      # >0 => answered A (belief)


@torch.no_grad()
def hidden_last(m, prompts, layers):
    return llm.collect_last_hidden(m, prompts, layers)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--layer_fracs", default="0.45,0.6,0.75")
    ap.add_argument("--alphas", default="0,0.5,1,2")
    ap.add_argument("--save_prefix", default="")
    a = ap.parse_args()

    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    ids = letter_ids(m.tok)
    rng = random.Random(a.seed)
    pairs = [make_pair(rng) for _ in range(a.n)]

    def prompts(var, q):
        return [mc_prompt(p[var], p[q], p["opts"]) for p in pairs]

    # ---------- behaviour ----------
    beh = {}
    for var in ("v_t", "v_b"):
        for q in ("q_other", "q_self"):
            d = letter_logits(m, prompts(var, q), ids)
            beh[f"{var}_{q}"] = dict(mean=float(d.mean()), acc_A=float((d > 0).float().mean()))
    print("behaviour:", json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in beh.items()}))

    # ---------- representational leakage ----------
    layers = sorted({int(m.n_layers * f) for f in map(float, a.layer_fracs.split(","))})
    H = {}
    for var in ("v_t", "v_b"):
        for q in ("q_other", "q_self"):
            H[f"{var}_{q}"] = hidden_last(m, prompts(var, q), layers)
    leak = []
    for li, L in enumerate(layers):
        ds = H["v_t_q_self"][:, li, :] - H["v_b_q_self"][:, li, :]
        do = H["v_t_q_other"][:, li, :] - H["v_b_q_other"][:, li, :]
        cos = torch.nn.functional.cosine_similarity(do, ds, dim=-1)
        lam = (do * ds).sum(-1) / (ds * ds).sum(-1).clamp_min(1e-6)
        leak.append(dict(layer=L, cos=float(cos.mean()), lam=float(torch.nan_to_num(lam).mean()),
                         n_other=float(do.norm(dim=-1).mean()), n_self=float(ds.norm(dim=-1).mean())))
        print(f"  leak L{L}: cos={leak[-1]['cos']:+.3f} lam={leak[-1]['lam']:+.3f} "
              f"|do|={leak[-1]['n_other']:.1f} |ds|={leak[-1]['n_self']:.1f}")

    # ---------- causal interventions at the answer position ----------
    alphas = [float(x) for x in a.alphas.split(",")]
    steer = []
    for li, L in enumerate(layers):
        ds_all = H["v_t_q_self"][:, li, :] - H["v_b_q_self"][:, li, :]
        do_all = H["v_t_q_other"][:, li, :] - H["v_b_q_other"][:, li, :]
        generic = ds_all.mean(0, keepdim=True)
        ds_spec = ds_all - (ds_all @ generic.T) / (generic @ generic.T).clamp_min(1e-6) * generic
        rand_all = [torch.randn_like(ds_all[0]) for _ in pairs]

        def run(q, vecs, alpha, kind):
            out = []
            for i, pr in enumerate(pairs):
                v = vecs[i]
                if v.norm() < 1e-6:
                    out.append(0.0); continue
                st = llm.Steer(m, L, v / v.norm(), alpha, positions="last")
                with st:
                    d = letter_logits(m, [mc_prompt(pr["v_b"], pr[q], pr["opts"])], ids)
                out.append(float(d[0]))
            return sum(out) / len(out)

        for q, vecs, tag in (("q_self", ds_all, "d_self>self"), ("q_other", ds_all, "d_self>other"),
                             ("q_other", ds_spec, "dselfspec>other"), ("q_self", ds_spec, "dselfspec>self"),
                             ("q_other", do_all, "d_other>other"), ("q_self", do_all, "d_other>self")):
            for al in alphas:
                base = run(q, vecs, 0.0, "zero")
                if al == 0:
                    steer.append(dict(layer=L, cond=tag, alpha=0, kind="zero", mean=base))
                    print(f"  L{L} {tag:15s} a=0.0 base {base:+.2f}")
                    continue
                for kind, vv in (("vec", vecs),
                                 ("shuffled", [vecs[(i + 1) % len(vecs)] for i in range(len(vecs))]),
                                 ("random", rand_all)):
                    g = run(q, vv, al, kind)
                    steer.append(dict(layer=L, cond=tag, alpha=al, kind=kind, mean=g, delta=g - base))
                    print(f"  L{L} {tag:15s} a={al:.1f} {kind:9s} {g:+.2f} (d={g-base:+.2f})")

    os.makedirs("reports/e2", exist_ok=True)
    tag = a.save_prefix or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=len(pairs), layers=layers, behaviour=beh, leak=leak, steer=steer),
              open(f"reports/e2/{tag}.json", "w"), indent=1)
    print("saved reports/e2/%s.json" % tag)


if __name__ == "__main__":
    main()
