"""The assignment-exchange effect, aligned before it is averaged.

`e42_exchange.analyse()` averages the raw A-B margin difference between the two assignments. For
one pair of report contents that swap moves Ana from the report carrying option A to the report
carrying option B; for the mirrored pair the same swap points the other way. A model that follows
the assignment perfectly therefore averages to zero, which is what the archived `delta` field does.

Here each pair's difference is multiplied by the direction the correct answer moves, and the result
is divided by the content coefficient of the same experiment. A value near 1 means the attribution
follows the assignment as strongly as it follows the content.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "src")
from e42_exchange import build          # noqa: E402


def main():
    its = build(2, 11)
    n = len(its)
    A = np.array([it["vA"] for it in its])
    vX = np.array([it["vX"] for it in its])
    vY = np.array([it["vY"] for it in its])
    style = np.array([it["style"] for it in its])
    order = np.array([it["order"] for it in its])
    ctx = np.array([it["ctx"] for it in its])
    first_map = np.array([it["map"] == "ana_first_report" for it in its])

    out = {}
    for p in sorted(glob.glob("reports/e42/*_e42_s11.json")):
        d = json.load(open(p))
        pi = d.get("per_item") or []
        if len(pi) != n:
            continue
        m = np.array([r["margin"] for r in pi], float)
        row = {}
        for st in ("named", "position"):
            deltas = []
            for c in sorted(set(ctx)):
                for od in ("first", "second"):
                    sel = (style == st) & (order == od) & (ctx == c) & (vX != vY)
                    for xv, yv in {(vX[i], vY[i]) for i in np.where(sel)[0]}:
                        s2 = sel & (vX == xv) & (vY == yv)
                        holds_x = s2 & first_map
                        holds_y = s2 & ~first_map
                        if od == "second":
                            holds_x, holds_y = holds_y, holds_x
                        if not (holds_x.any() and holds_y.any()):
                            continue
                        raw = m[holds_x].mean() - m[holds_y].mean()
                        sign = 1.0 if xv == A[np.where(holds_x)[0][0]] else -1.0
                        deltas.append(raw * sign)
            c_ana = d["cells"][f"{st}|all"]["c_ana"]
            row[st] = dict(delta=round(float(np.mean(deltas)), 2) if deltas else None,
                           c_ana=round(c_ana, 2),
                           ratio=round(float(np.mean(deltas)) / c_ana, 2) if deltas and c_ana else None,
                           raw=d["rebind"].get(f"{st}|all", {}).get("delta"))
        out[d["model"]] = row
    json.dump(out, open("reports/e42/align_summary.json", "w"), indent=1)
    for m, row in sorted(out.items()):
        print(f"  {m:10} named {row['named']['delta']:+.2f} ({row['named']['ratio']:+.2f} of content)  "
              f"position {row['position']['delta']:+.2f} ({row['position']['ratio']:+.2f})")


if __name__ == "__main__":
    main()
