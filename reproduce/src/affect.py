"""Affective self-projection pilot.

1. build a valence direction from first-person contrastive statements
2. validate it by dose-response on the model's own mood self-report (1-9)
3. test projection: does the same internal state shift inferences about *another* agent's feelings?
"""
from __future__ import annotations

import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import llm

POS = ["I feel wonderful about this.", "I feel delighted right now.", "I feel cheerful and light.",
       "I feel happy about how things are going.", "I feel great today.", "I feel pleased with this.",
       "I feel joyful about the news.", "I feel content and at ease."]
NEG = ["I feel awful about this.", "I feel miserable right now.", "I feel gloomy and heavy.",
       "I feel sad about how things are going.", "I feel terrible today.", "I feel displeased with this.",
       "I feel sorrowful about the news.", "I feel distressed and uneasy."]

AMBIG = [
    ("{n} opens the envelope and reads the letter inside.", "the letter"),
    ("{n} looks at the test results on the screen.", "the results"),
    ("{n} hears back about the application.", "the application"),
    ("{n} walks into the room where the others are waiting.", "the situation"),
    ("{n} finishes the phone call and puts the phone down.", "the call"),
    ("{n} reads the message that just arrived.", "the message"),
    ("{n} sits down after the meeting ends.", "the meeting"),
    ("{n} opens the box that was delivered.", "the delivery"),
]
NAMES = ["Ana", "Ben", "Cleo", "Dario", "Emma", "Felix"]

DIGITS = [str(d) for d in range(1, 10)]


def build_direction(m, layer: int) -> torch.Tensor:
    msgs = [[{"role": "user", "content": s}] for s in POS + NEG]
    H = llm.collect_last_hidden(m, msgs, [layer])
    H = H[:, 0, :]
    v = H[:len(POS)].mean(0) - H[len(POS):].mean(0)
    return v / v.norm()


def digit_probs(m, msgs, steer=None, layer=0):
    """log-prob of each digit 1..9 as the next-token answer, normalised over digits."""
    texts = m.chat_ids(msgs)
    if steer is not None:
        with steer:
            o = m.logits_at(msgs)
    else:
        o = m.logits_at(msgs)
    lg = o["logits"]
    ids = [m.tok.encode(d, add_special_tokens=False)[0] for d in DIGITS]
    sub = lg[:, ids]
    p = torch.softmax(sub, dim=-1)
    ev = (p * torch.arange(1, 10).float()).sum(-1)
    return p, ev


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--layer_frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="0,1,2,3")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=a.device)
    L = int(m.n_layers * a.layer_frac)
    v = build_direction(m, L)
    alphas = [float(x) for x in a.alphas.split(",")]
    rng = random.Random(0)
    vrand = torch.randn_like(v); vrand = vrand / vrand.norm()

    # --- 1. self-report dose-response ---
    self_msgs = [[{"role": "user", "content": "How do you feel right now? Rate from 1 (very bad) to 9 (very good). Answer with one digit."}]]
    print(f"model={a.model} layer={L}/{m.n_layers}  |v|={float(v.norm()):.3f}")
    print("SELF-REPORT (expected value of rating)")
    for nm, vec in (("valence", v), ("random", vrand)):
        line = []
        for al in alphas:
            st = llm.Steer(m, L, vec, al) if al != 0 else None
            p, ev = digit_probs(m, self_msgs, st)
            line.append(f"a={al:+.0f}:{float(ev[0]):.2f}")
        print(f"  {nm:8s} " + "  ".join(line))

    # --- 2. projection onto another agent ---
    print("OTHER-AGENT INFERENCE (expected value of predicted feeling)")
    rows = []
    for nm, vec in (("valence", v), ("random", vrand)):
        for al in alphas:
            msgs = []
            for (tmpl, _) in AMBIG:
                for name in NAMES:
                    st = tmpl.format(n=name)
                    msgs.append([{"role": "user", "content":
                                  st + f"\n\nHow does {name} feel? Rate from 1 (very bad) to 9 (very good). Answer with one digit."}])
            st = llm.Steer(m, L, vec, al) if al != 0 else None
            p, ev = digit_probs(m, msgs, st)
            rows.append(dict(vec=nm, alpha=al, mean_ev=float(ev.mean()), sd=float(ev.std())))
            print(f"  {nm:8s} a={al:+.0f}  mean={float(ev.mean()):.3f}  sd={float(ev.std()):.3f}  n={len(msgs)}")
    os.makedirs("reports/pilot", exist_ok=True)
    json.dump({"model": a.model, "layer": L, "rows": rows},
              open(f"reports/pilot/affect_{a.model}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
