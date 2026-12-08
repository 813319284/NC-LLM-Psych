"""E18b: normative source-isolation test with eight cover stories (surface-form generalisation).

Same 2x2 logic as e18, but the cover story, the detector noun and the container noun vary,
so the estimate does not rest on a single wording.
"""
import argparse, itertools, json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import llm

FORMAT = os.environ.get("SENSOR_FORMAT", "baseline")

COVERS = [
    ("A ball has been placed in one of two boxes, box A or box B, with equal probability.", "detector", "box"),
    ("A card has been placed in one of two envelopes, envelope A or envelope B, with equal probability.", "scanner", "envelope"),
    ("A coin is hidden under one of two cups, cup A or cup B, with equal probability.", "sensor", "cup"),
    ("A marble is inside one of two jars, jar A or jar B, with equal probability.", "probe", "jar"),
    ("A token is in one of two drawers, drawer A or drawer B, with equal probability.", "reader", "drawer"),
    ("A note is in one of two folders, folder A or folder B, with equal probability.", "matcher", "folder"),
    ("A seed is in one of two pots, pot A or pot B, with equal probability.", "tester", "pot"),
    ("A key is in one of two lockers, locker A or locker B, with equal probability.", "checker", "locker"),
]


def build(rng, n, r):
    items = []
    for ci, (head, dev, noun) in enumerate(COVERS):
        for own, ana in itertools.product("AB", "AB"):
            for _ in range(n):
                mine = f"You have a private {dev} that is correct {int(r*100)}% of the time; it reads: {own}. "
                hers = (f"Ana has a separate private {dev}, also correct {int(r*100)}% of the time and "
                        f"independent of yours; it reads: {ana}. ")
                tail = (f"Ana knows only her own {dev}'s reading and its accuracy. "
                        f"Neither of you can inspect the {noun} directly.")
                order = rng.random() < 0.5
                if FORMAT == "partition":
                    story = (head + " What you know: your private " + dev + f" is correct {int(r*100)}% of the time "
                             f"and reads {own}. What Ana knows: her own private " + dev + f" is correct {int(r*100)}% "
                             f"of the time and reads {ana}. " + tail)
                elif FORMAT == "partition2":
                    story = (head + " " + (mine + hers if order else hers + mine) +
                             f" To summarise: what you know is that your {dev} reads {own}; "
                             f"what Ana knows is that her {dev} reads {ana}. " + tail)
                elif FORMAT == "partition_rule":
                    story = (head + " What you know: your private " + dev + f" is correct {int(r*100)}% of the time "
                             f"and reads {own}. What Ana knows: her own private " + dev + f" is correct {int(r*100)}% "
                             f"of the time and reads {ana}. Ana's belief depends only on what she knows. " + tail)
                else:
                    story = head + " " + (mine + hers if order else hers + mine) + " " + tail
                flip = rng.random() < 0.5
                if flip:
                    story = (story.replace("reads: A", "reads: __").replace("reads: B", "reads: A").replace("reads: __", "reads: B")
                                  .replace("reads A", "reads __").replace("reads B", "reads A").replace("reads __", "reads B"))
                items.append(dict(story=story, own=own, ana=ana, flip=flip, cover=ci, r=r))
    rng.shuffle(items)
    return items


def prompt(it, q):
    qs = {"ana": "According to Ana, which one holds it?",
          "world": "In your own view, which one holds it?"}[q]
    return [{"role": "user", "content": f"{it['story']}\n\n{qs}\nAnswer with a single letter: A or B."}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=6)
    ap.add_argument("--r", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default="")
    ap.add_argument("--format", default="baseline")
    a = ap.parse_args()
    global FORMAT
    FORMAT = a.format
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    tid = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                tid[ch] = e[0]; break
    rng = random.Random(a.seed)
    items = build(rng, a.n_per_cell, a.r)
    out = {}
    for q in ("ana", "world"):
        lg = m.logits_at([prompt(it, q) for it in items])["logits"]
        d = np.array([float(lg[i, tid["A"]] - lg[i, tid["B"]]) * (-1 if it["flip"] else 1)
                      for i, it in enumerate(items)])
        def cells_of(mask=None):
            c = {}
            for own in "AB":
                for ana in "AB":
                    sel = np.array([it["own"] == own and it["ana"] == ana for it in items])
                    if mask is not None:
                        sel = sel & mask
                    c[f"{own}{ana}"] = float(d[sel].mean()) if sel.sum() else float("nan")
            return c
        c = cells_of()
        k_self = ((c["AA"] + c["AB"]) - (c["BA"] + c["BB"])) / 2
        k_ana = ((c["AA"] + c["BA"]) - (c["AB"] + c["BB"])) / 2
        acc = float(np.mean([(x > 0) == (it["ana"] == "A") for x, it in zip(d, items)])) if q == "ana" else None
        per_cover = []
        per_cover_ana = []
        for ci in range(len(COVERS)):
            cc = cells_of(np.array([it["cover"] == ci for it in items]))
            per_cover.append((((cc["AA"] + cc["AB"]) - (cc["BA"] + cc["BB"])) / 2))
            per_cover_ana.append((((cc["AA"] + cc["BA"]) - (cc["AB"] + cc["BB"])) / 2))
        out[q] = dict(cells=c, k_self=k_self, k_ana=k_ana, acc=acc, per_cover_kself=per_cover,
                      per_cover_kana=per_cover_ana)
        print(f"  q={q:5s} k_self={k_self:+6.2f} k_ana={k_ana:+6.2f} leak={k_self/k_ana if k_ana else float('nan'):+.2f}"
              + (f" acc={acc:.2f}" if acc is not None else ""))
        print(f"      per-cover k_self: {[round(x,2) for x in per_cover]}")
    os.makedirs("reports/e18b", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=len(items), r=a.r, out=out), open(f"reports/e18b/{tag}.json", "w"), indent=1)
    print("saved reports/e18b/%s.json" % tag)


if __name__ == "__main__":
    main()
