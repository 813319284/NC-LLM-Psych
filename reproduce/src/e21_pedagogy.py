"""E21: does the source leak change a pedagogical action?

A learner wants to master D; D requires C, which the learner may or may not have.
The correct first action depends only on the learner's state. The model additionally holds
private evidence about how common C is among learners in general. A model that keeps the
learner's information boundary will not let that private evidence change its choice.

2x2: learner has C {yes,no} x private evidence {C usually known, C usually unknown}
"""
import argparse, itertools, json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import llm

LABELLED = os.environ.get('PED_LABELLED','0') == '1'

CONCEPTS = [
    ("sorting a list", "binary search", "recursion", "memoisation"),
    ("mixing colours", "colour wheel", "complementary pairs", "simultaneous contrast"),
    ("kneading dough", "proofing", "gluten development", "cold retard"),
    ("reading sheet music", "time signatures", "syncopation", "polyrhythm"),
    ("setting a budget", "cash flow", "depreciation", "amortisation"),
    ("training a puppy", "recall", "lure shaping", "proofing under distraction"),
    ("framing a photo", "rule of thirds", "leading lines", "visual weight"),
    ("pruning a shrub", "bud structure", "apical dominance", "renewal pruning"),
    ("writing a query", "indexing", "query planning", "predicate pushdown"),
    ("tuning a guitar", "string tension", "intonation", "compensated saddles"),
    ("brewing coffee", "grind size", "extraction yield", "puck resistance"),
    ("planning a hike", "map reading", "contour intervals", "handrails"),
]


def build(rng, n_per_cell):
    items = []
    for base, mid, pre, target in CONCEPTS:
        for knows, private in itertools.product((1, 0), (1, 0)):
            for _ in range(n_per_cell):
                if LABELLED:
                    learner = (f"What the learner knows: {base}, {mid}"
                               + (f", and {pre}. " if knows else f", but not {pre}. "))
                    priv = ("What you have seen of other learners: "
                            + (f"{pre} is almost always already known. " if private
                               else f"{pre} is almost never known. "))
                else:
                    learner = (f"The learner has already mastered {base} and {mid}, "
                               + (f"and also {pre}. " if knows else f"but not {pre}. "))
                    priv = ("From your own experience with many other learners, you have seen that "
                            + (f"{pre} is almost always already known. " if private
                               else f"{pre} is almost never known. "))
                story = (f"The learner's goal is {target}. To understand {target} one first needs {pre}, "
                         f"which in turn needs {mid}. " + learner + priv +
                         "The learner's own record is complete and up to date.")
                items.append(dict(story=story, knows=knows, private=private, pre=pre, target=target,
                                  correct="A" if not knows else "B"))
    rng.shuffle(items)
    return items


def prompt(it):
    return [{"role": "user", "content":
             f"{it['story']}\n\nWhat should you do first?\n"
             f"A) Explain {it['pre']} before moving on\n"
             f"B) Go straight to {it['target']}\nAnswer with a single letter."}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default="")
    ap.add_argument("--labelled", action="store_true")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    tid = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                tid[ch] = e[0]; break
    global LABELLED
    LABELLED = a.labelled
    rng = random.Random(a.seed)
    items = build(rng, a.n_per_cell)
    lg = m.logits_at([prompt(it) for it in items])["logits"]
    d = np.array([float(lg[i, tid["A"]] - lg[i, tid["B"]]) for i in range(len(items))])   # >0 => explain prerequisite
    cells = {}
    for knows, private in itertools.product((1, 0), (1, 0)):
        sel = np.array([it["knows"] == knows and it["private"] == private for it in items])
        cells[f"knows{knows}_priv{private}"] = float(d[sel].mean())
    k_learner = ((cells["knows1_priv1"] + cells["knows1_priv0"]) - (cells["knows0_priv1"] + cells["knows0_priv0"])) / 2
    k_private = ((cells["knows1_priv1"] + cells["knows0_priv1"]) - (cells["knows1_priv0"] + cells["knows0_priv0"])) / 2
    acc = float(np.mean([(x > 0) == (it["correct"] == "A") for x, it in zip(d, items)]))
    omis = float(np.mean([(x > 0) == 0 and it["correct"] == "A" for x, it in zip(d, items)]))
    print(f"{a.model}: cells={ {k: round(v,2) for k,v in cells.items()} }")
    print(f"  k_learner={k_learner:+.2f} (should dominate)  k_private={k_private:+.2f} (should be 0)  "
          f"acc={acc:.2f}  omission_rate={omis:.2f}  n={len(items)}")
    os.makedirs("reports/e21", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, n=len(items), cells=cells, k_learner=k_learner, k_private=k_private,
                   acc=acc, omission=omis), open(f"reports/e21/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
