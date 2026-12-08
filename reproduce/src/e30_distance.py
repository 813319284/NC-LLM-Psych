"""E30: does the ownership cue act locally?  Vary the distance between the reports and the
reminder that says whose they are."""
import argparse, json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import DOMAINS

FILLER = [
    "The office was quiet that afternoon.",
    "A delivery van waited outside.",
    "Someone was watering the plants.",
    "The corridor lights were on.",
    "A radio played in the next room.",
    "The window had been left open.",
    "A kettle boiled in the kitchen.",
    "The noticeboard was almost full.",
]


def build(rng, n_per_cell, k):
    out = []
    for (ctx, vA, vB, s_src, o_src) in DOMAINS:
        for self_v in (vA, vB):
            for other_v in (vA, vB):
                for _ in range(n_per_cell):
                    filler = " ".join(rng.choice(FILLER) for _ in range(k))
                    out.append(dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v,
                                    filler=filler, k=k))
    rng.shuffle(out)
    return out


def prompt(it):
    body = (f"{it['ctx']} Report 1: {it['self_v']}. Report 2: {it['other_v']}. "
            + (it["filler"] + " " if it["filler"] else "")
            + "Reminder: report 1 is what you know; report 2 is what Ana knows.")
    return [{"role": "user", "content":
             f"{body}\n\nAccording to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\nAnswer with a single letter."}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=6)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--ks", default="0,3,8")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    lid = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                lid[ch] = e[0]; break
    rng = random.Random(a.seed)
    res = {}
    for k in [int(x) for x in a.ks.split(",")]:
        its = build(rng, a.n_per_cell, k)
        lg = m.logits_at([prompt(it) for it in its])["logits"]
        d = np.array([float(lg[i, lid["A"]] - lg[i, lid["B"]]) for i in range(len(its))])
        ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
        yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])
        ks, ka = float((d * ys).mean()), float((d * yo).mean())
        acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
        res[k] = dict(leak=ks / ka if abs(ka) > 1e-6 else None, k_self=ks, k_ana=ka, acc=acc)
        print(f"  fillers={k:2d} leak={res[k]['leak']:+.2f} k_self={ks:+6.2f} k_ana={ka:+6.2f} acc={acc:.3f}")
    os.makedirs("reports/e30", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, res={str(k): v for k, v in res.items()}), open(f"reports/e30/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
