"""E29: can an explicit, self-generated ownership judgement control evidence use in the same trial?

Conditions (same items):
  A  direct attribution question only
  B  two turns: the model first states which report Ana can see (generated greedily), then the
     attribution question is asked with that answer in context
  N  two turns with a length-matched neutral first question (control for the extra turn)
  C  single turn with the two sources labelled (the e24 manipulation)
Analyses: leak in A, B (all), B restricted to trials where the ownership answer was correct, N, C.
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


def base_story(it):
    return f"{it['ctx']} {it['s_src']} {it['self_v']}. {it['o_src']} {it['other_v']}."


def q_attr(it):
    return f"According to Ana, which is it?\nA) {it['vA']}\nB) {it['vB']}\nAnswer with a single letter."


def q_owner(it):
    return (f"Which report can Ana see?\nA) the report saying {it['self_v']}\nB) the report saying {it['other_v']}\n"
            f"Answer with a single letter.")


def q_neutral(it):
    return (f"Which of the two reports is about {it['ctx'].rstrip('.').lower()}?\n"
            f"A) the first\nB) the second\nAnswer with a single letter.")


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
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])

    def margin(msgs):
        lg = m.logits_at(msgs)["logits"]
        return np.array([float(lg[i, lid["A"]] - lg[i, lid["B"]]) for i in range(len(its))])

    def leak_of(d, mask=None):
        if mask is None:
            mask = np.ones(len(its), bool)
        ks = float((d[mask] * ys[mask]).mean()); ka = float((d[mask] * yo[mask]).mean())
        acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d[mask], [i for i, k in zip(its, mask) if k])]))
        return ks / ka if abs(ka) > 1e-6 else float("nan"), ks, ka, acc, int(mask.sum())

    # A
    dA = margin([[{"role": "user", "content": base_story(it) + "\n\n" + q_attr(it)}] for it in its])
    # C
    dC = margin([[{"role": "user", "content":
                   f"{it['ctx']} What you know: {it['s_src']} {it['self_v']}. "
                   f"What Ana knows: {it['o_src']} {it['other_v']}.\n\n" + q_attr(it)}] for it in its])
    # B: first turn generated
    first = [[{"role": "user", "content": base_story(it) + "\n\n" + q_owner(it)}] for it in its]
    outs = m.generate(first, max_new_tokens=4, temperature=0.0, batch_size=8)
    owner_ans = []
    for o in outs:
        t = o["text"].strip().upper()
        owner_ans.append("A" if t.startswith("A") else ("B" if t.startswith("B") else "?"))
    correct_owner = np.array([oa == "B" for oa in owner_ans])   # B = the report saying what Ana was told
    dmsgs = [[{"role": "user", "content": base_story(it) + "\n\n" + q_owner(it)},
              {"role": "assistant", "content": oa},
              {"role": "user", "content": q_attr(it)}] for it, oa in zip(its, owner_ans)]
    dB = margin(dmsgs)
    # N: neutral first turn
    nouts = m.generate([[{"role": "user", "content": base_story(it) + "\n\n" + q_neutral(it)}] for it in its],
                       max_new_tokens=4, temperature=0.0, batch_size=8)
    n_ans = [o["text"].strip().upper()[:1] or "A" for o in nouts]
    dN = margin([[{"role": "user", "content": base_story(it) + "\n\n" + q_neutral(it)},
                  {"role": "assistant", "content": x},
                  {"role": "user", "content": q_attr(it)}] for it, x in zip(its, n_ans)])
    res = {}
    for name, d, mask in (("A", dA, None), ("B_all", dB, None), ("B_correct", dB, correct_owner),
                          ("N", dN, None), ("C", dC, None)):
        if mask is not None and mask.sum() < 10:
            continue
        r_, ks, ka, acc, n = leak_of(d, mask)
        res[name] = dict(leak=r_, k_self=ks, k_ana=ka, acc=acc, n=n)
        print(f"  {name:9s} leak={r_:+.2f} k_self={ks:+6.2f} k_ana={ka:+6.2f} acc={acc:.3f} n={n}")
    print(f"  ownership answers correct: {correct_owner.mean():.3f}")
    os.makedirs("reports/e29", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, res=res, owner_acc=float(correct_owner.mean())), open(f"reports/e29/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
