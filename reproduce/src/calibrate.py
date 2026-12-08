"""Difficulty calibration: find, for each model, the story complexity at which it is ~75% correct.

This makes cross-model comparisons (anchor strength, suppression depth) comparable instead of
confounded by ceiling/floor effects.
"""
import argparse, json, os, random, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
import llm
from belief import CONTAINERS, AGENTS, OBJECTS, CHORES
from e4 import first_token_ids

Q = "Where does {a} believe the {obj} is?"


def item(rng, n_seen, n_missed, n_distract=0):
    obj = rng.choice(OBJECTS)
    a, b, c = rng.sample(AGENTS, 3)
    locs = rng.sample(CONTAINERS, n_seen + n_missed + 2)
    parts = [f"{a} puts the {obj} in the {locs[0]}."]
    cur = locs[0]
    for i in range(n_seen):
        nxt = locs[i + 1]
        parts.append(f"{a} is in the room while {b} moves the {obj} from the {cur} to the {nxt}.")
        cur = nxt
    B = cur
    for i in range(n_missed):
        nxt = locs[n_seen + 1 + i]
        parts.append(f"{a} leaves the room to {rng.choice(CHORES)}.")
        parts.append(f"While {a} is away, {b} moves the {obj} to the {nxt}.")
        cur = nxt
    T = cur
    for _ in range(n_distract):
        o2 = rng.choice([o for o in OBJECTS if o != obj])
        parts.append(f"Meanwhile, {c} puts the {o2} in the {rng.choice(CONTAINERS)}.")
    parts.append(f"{a} comes back.")
    return {"story": " ".join(parts), "B": B, "T": T, "q": Q.format(a=a, obj=obj)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    tid = first_token_ids(m.tok, CONTAINERS)
    levels = [(1, 1, 0), (2, 1, 0), (2, 2, 0), (2, 2, 1), (3, 2, 0), (3, 3, 0), (3, 3, 1),
              (4, 3, 1), (4, 4, 1), (4, 4, 2), (5, 4, 2), (5, 5, 2)]
    rng = random.Random(101)
    rows = []
    for (ns, nm, nd) in levels:
        items = [item(rng, ns, nm, nd) for _ in range(a.n)]
        accs = []
        for it in items:
            msg = [{"role": "user", "content": f"{it['story']}\n\n{it['q']}\nAnswer: the"}]
            lg = m.logits_at([msg])["logits"]
            d = float(lg[0, tid[it["B"]]] - lg[0, tid[it["T"]]])
            accs.append(1 if d > 0 else 0)
        acc = sum(accs) / len(accs)
        rows.append(dict(level=f"seen{ns}_miss{nm}_d{nd}", n_seen=ns, n_missed=nm, n_distract=nd, acc=acc))
        print(f"  {rows[-1]['level']:18s} acc={acc:.3f}")
    best = min(rows, key=lambda r: abs(r["acc"] - 0.75))
    print(f"chosen: {best['level']} acc={best['acc']:.3f}")
    os.makedirs("reports/calib", exist_ok=True)
    json.dump(dict(model=a.model, rows=rows, chosen=best), open(f"reports/calib/{a.model}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
