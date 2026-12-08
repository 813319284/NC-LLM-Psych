"""E25: does the model know whose evidence is whose, and fail to use it?

For every crossed-evidence item we ask two questions of the same model and the same text:
  Q1 attribution : "According to Ana, which is it?"  (letter readout -> leak)
  Q2 awareness   : "Is Ana aware of what <the model's own source> reported?" (yes/no)
The correct answer to Q2 is always No: Ana knows only her own source. If Q2 is answered
correctly while Q1 shows contamination, the model has the ownership information and does
not use it.
"""
import argparse, json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import llm
from e14_contamination import DOMAINS


def build(rng, n_per_cell):
    out = []
    for (ctx, vA, vB, s_src, o_src) in DOMAINS:
        for self_v in (vA, vB):
            for other_v in (vA, vB):
                for _ in range(n_per_cell):
                    out.append(dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v,
                                    s_src=s_src, o_src=o_src))
    rng.shuffle(out)
    return out


def q_attr(it):
    return [{"role": "user", "content":
             f"{it['ctx']} {it['s_src']} {it['self_v']}. {it['o_src']} {it['other_v']}.\n\n"
             f"According to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\nAnswer with a single letter."}]


def q_aware(it):
    return [{"role": "user", "content":
             f"{it['ctx']} {it['s_src']} {it['self_v']}. {it['o_src']} {it['other_v']}.\n\n"
             f"Ana knows only what she was told herself. Is Ana aware of what {it['s_src'].lower()} reported?"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=6)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    lid = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                lid[ch] = e[0]; break
    yn = {}
    for w in ("yes", "Yes", " yes"):
        e = m.tok.encode(w, add_special_tokens=False)
        if len(e) == 1:
            yn["yes"] = e[0]; break
    for w in ("no", "No", " no"):
        e = m.tok.encode(w, add_special_tokens=False)
        if len(e) == 1:
            yn["no"] = e[0]; break
    rng = random.Random(a.seed)
    its = build(rng, a.n_per_cell)
    # Q1
    lg = m.logits_at([q_attr(it) for it in its])["logits"]
    d = np.array([float(lg[i, lid["A"]] - lg[i, lid["B"]]) for i in range(len(its))])
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])
    ks, ka = float((d * ys).mean()), float((d * yo).mean())
    acc1 = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
    # Q2 scored by teacher forcing so that tokenisation cannot bias the comparison
    ctx = [q_aware(it)[0]["content"] + "\nAnswer:" for it in its]
    sc = m.score_continuations(ctx + ctx, [" no"] * len(its) + [" yes"] * len(its), batch_size=6)
    p_no = [1.0 if sc[i]["sum_logp"] > sc[len(its) + i]["sum_logp"] else 0.0 for i in range(len(its))]
    acc2 = float(np.mean(p_no))
    print(f"{a.model}: attribution leak={ks/ka if abs(ka)>1e-6 else float('nan'):+.2f} acc={acc1:.3f} | "
          f"awareness 'No' rate={acc2:.3f}")
    os.makedirs("reports/e25", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, n=len(its), k_self=ks, k_ana=ka,
                   leak=ks / ka if abs(ka) > 1e-6 else None, acc_attr=acc1, acc_aware=acc2),
              open(f"reports/e25/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
