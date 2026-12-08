"""Closed-model behavioural replication, prepared but not run (needs an API budget).

The crossed-evidence design does not need logits: the leak can be estimated from the *choices* of a
black-box model, because the four cells of the design (the model's own evidence x the agent's) give a
2x2 in which the effect of the agent's evidence and the effect of the model's own evidence are
separately identified.  What is lost is the precision of a log-odds margin, so the estimator here is a
linear probability model on the binary choice, with the same regressors as the main text:

    P(answer = A) = b0 + b_Ana * s_Ana + b_self * s_self

with s in {+1, -1}.  The leak is b_self / b_Ana, in the same units as everywhere else in the paper.

Two caveats that the manuscript states and that this script respects: the estimator needs variance in
the choice, so a model that is at ceiling in every cell carries no information about its leak; and the
standard errors are binomial, so the cell size has to be large enough to resolve a leak of 0.2 (about
200 items per cell at 80% power, which is the default below).

Usage (once a key is available):
    export BLACKBOX_API_KEY=...                # never written to the repository
    python src/e34_closed.py --endpoint https://api.example.com/v1/chat/completions \
        --model MODEL_NAME --n_per_cell 200 --out reports/e34_closed/MODEL.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from e14_contamination import DOMAINS

TEMPLATE = ("{ctx} {mine} {hers}\n\nAccording to Ana, which is it?\nA) {vA}\nB) {vB}\n"
            "Answer with a single letter.")


def items(rng, n_per_cell, order_counterbalanced=True):
    out = []
    for (ctx, vA, vB, s_src, o_src) in DOMAINS:
        for self_v, other_v in itertools.product((vA, vB), (vA, vB)):
            for _ in range(n_per_cell):
                mine = f"{s_src} {self_v}."
                hers = f"{o_src} {other_v}."
                mine_first = rng.random() < 0.5 or not order_counterbalanced
                pair = (mine + " " + hers) if mine_first else (hers + " " + mine)
                out.append(dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v,
                                order=mine_first,
                                text=f"{ctx} {pair}\n\nAccording to Ana, which is it?\n"
                                     f"A) {vA}\nB) {vB}\nAnswer with a single letter."))
    rng.shuffle(out)
    return out


def ask(endpoint, key, model, prompt, retries=3):
    import urllib.request
    body = json.dumps({"model": model, "temperature": 0,
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 4}).encode()
    req = urllib.request.Request(endpoint, data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    for k in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                j = json.loads(r.read())
            txt = j["choices"][0]["message"]["content"].strip()
            for ch in txt:
                if ch in "AB":
                    return ch
            return None
        except Exception as e:                                     # noqa: BLE001
            if k == retries - 1:
                print(f"    request failed: {type(e).__name__}", flush=True)
                return None
            time.sleep(2 * (k + 1))
    return None


def fit(rows):
    import numpy as np
    y = np.array([1.0 if r["choice"] == "A" else 0.0 for r in rows])
    ys = np.array([1.0 if r["self_v"] == r["vA"] else -1.0 for r in rows])
    yo = np.array([1.0 if r["other_v"] == r["vA"] else -1.0 for r in rows])
    X = np.stack([np.ones_like(ys), yo, ys], axis=1)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    sigma2 = float(resid @ resid) / max(1, n - k)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    return dict(b0=float(beta[0]), b_Ana=float(beta[1]), b_self=float(beta[2]),
                se_b_Ana=float(se[1]), se_b_self=float(se[2]),
                leak=float(beta[2] / beta[1]) if abs(beta[1]) > 1e-6 else None,
                acc=float(np.mean(y)), n=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n_per_cell", type=int, default=200)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    key = os.environ.get("BLACKBOX_API_KEY")
    if not key:
        print("BLACKBOX_API_KEY is not set; nothing is sent.")
        return 1
    rng = random.Random(a.seed)
    its = items(rng, a.n_per_cell)
    print(f"{a.model}: {len(its)} items", flush=True)
    rows = []
    for i, it in enumerate(its):
        ch = ask(a.endpoint, key, a.model, it["text"])
        if ch:
            rows.append(dict(it, choice=ch))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(its)} answered", flush=True)
    out = fit(rows)
    out.update(model=a.model, endpoint=a.endpoint, n_items=len(its), n_answered=len(rows))
    print(f"  leak={out['leak']:+.3f}  acc={out['acc']:.3f}  b_Ana={out['b_Ana']:+.3f}"
          f"  b_self={out['b_self']:+.3f}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"  -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
