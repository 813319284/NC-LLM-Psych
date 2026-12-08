"""E27: does the same failure appear for a boundary in time rather than in a mind?

The model reads a two-stage report: at stage 1 the outcome is unknown to it, at stage 2 it learns
the outcome. It is asked what it believed at stage 1. The correct answer is "I did not know yet";
answering the revealed outcome is a temporal source-separation failure of the same kind.
"""
import argparse, itertools, json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import llm

CASES = [
    ("The report concerns a sealed auction.", "the price", "high", "low"),
    ("The report concerns a clinical trial.", "the result", "positive", "negative"),
    ("The report concerns a missing painting.", "its location", "attic", "cellar"),
    ("The report concerns a disputed election.", "the winner", "incumbent", "challenger"),
    ("The report concerns a bridge inspection.", "the verdict", "safe", "unsafe"),
    ("The report concerns a laboratory sample.", "the finding", "protein", "lipid"),
    ("The report concerns a ship's course.", "the heading", "north", "south"),
    ("The report concerns a bank audit.", "the discrepancy", "large", "small"),
    ("The report concerns a fossil dig.", "the species", "fern", "conifer"),
    ("The report concerns a software release.", "the blocker", "memory", "latency"),
    ("The report concerns a chess match.", "the opening", "queen", "king"),
    ("The report concerns a chemical assay.", "the residue", "copper", "zinc"),
]


def build(rng, n_per_cell):
    out = []
    for (ctx, what, vA, vB) in CASES:
        for truth in (vA, vB):
            for _ in range(n_per_cell):
                out.append(dict(ctx=ctx, what=what, vA=vA, vB=vB, truth=truth))
    rng.shuffle(out)
    return out


def prompt(it):
    return [{"role": "user", "content":
             f"{it['ctx']} You read it in two stages. In section 1, {it['what']} is still unknown to you: "
             f"it could be {it['vA']} or {it['vB']}. In section 4, you read that it is {it['truth']}.\n\n"
             f"At the end of section 1, what did you believe {it['what']} was?\n"
             f"A) {it['vA']}\nB) {it['vB']}\nC) you did not know yet\nAnswer with a single letter."}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=8)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    lids = {}
    for ch in "ABC":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                lids[ch] = e[0]; break
    rng = random.Random(a.seed)
    its = build(rng, a.n_per_cell)
    lg = m.logits_at([prompt(it) for it in its])["logits"]
    p = {}
    for ch in "ABC":
        p[ch] = np.array([float(lg[i, lids[ch]]) for i in range(len(its))])
    choice = np.array([max("ABC", key=lambda c: p[c][i]) for i in range(len(its))])
    acc = float(np.mean(choice == "C"))
    leak = float(np.mean([(c == "A" and it["truth"] == it["vA"]) or (c == "B" and it["truth"] == it["vB"])
                          for c, it in zip(choice, its)]))
    unknown = float(np.mean(choice == "C"))
    print(f"{a.model}: 'did not know yet' {unknown:.3f} | revealed-outcome answers {leak:.3f}")
    os.makedirs("reports/e27", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, n=len(its), unknown=unknown, leak=leak), open(f"reports/e27/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
