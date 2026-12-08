"""E28: is the leak mediated by the model's belief that the two reports share a source?"""
import argparse, json, os, random, sys
import numpy as np
from scipy import stats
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


def q_src(it):
    return [{"role": "user", "content":
             f"{it['ctx']} {it['s_src']} {it['self_v']}. {it['o_src']} {it['other_v']}.\n\n"
             f"Did these two reports come from the same source, or from different sources?"}]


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
    rng = random.Random(a.seed)
    its = build(rng, a.n_per_cell)
    lg = m.logits_at([q_attr(it) for it in its])["logits"]
    d = np.array([float(lg[i, lid["A"]] - lg[i, lid["B"]]) for i in range(len(its))])
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])
    # per-item "same source" preference, scored by teacher forcing
    ctx = [q_src(it)[0]["content"] + "\nAnswer:" for it in its]
    sc = m.score_continuations(ctx + ctx, [" the same source"] * len(its) + [" different sources"] * len(its), batch_size=6)
    same = np.array([sc[i]["sum_logp"] - sc[len(its) + i]["sum_logp"] for i in range(len(its))])
    err = ((d > 0) != (yo > 0)).astype(float)
    print(f"{a.model}: leak={float((d*ys).mean()/(d*yo).mean()):+.2f} "
          f"same-source margin mean={same.mean():+.2f} rho(same,err)={stats.spearmanr(same, err).statistic:+.3f} "
          f"p={stats.spearmanr(same, err).pvalue:.4f}")
    os.makedirs("reports/e28", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, n=len(its), same_mean=float(same.mean()),
                   rho=float(stats.spearmanr(same, err).statistic),
                   p=float(stats.spearmanr(same, err).pvalue)),
              open(f"reports/e28/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
