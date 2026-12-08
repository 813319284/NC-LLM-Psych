"""E33b: the training comparison re-measured on a balanced, orthogonal evaluation design.

Why this script exists.  `src/e33_formats.py` evaluates on 128 records drawn from the sixteen
held-out domains and estimates the evidence coefficients with  k = mean(d * s).  That identity holds
only for an orthogonal design, and the drawn subset is not one (its design sums were
sum(s_self) = 4, sum(s_Ana) = 0, sum(s_self * s_Ana) = -4 out of 128 records), so the estimate
absorbs a fraction of the domain intercepts and of the other evidence coefficient - which matters
exactly where the post-training values sit near zero.

Here the same arm is retrained with the same code, seed and hyper-parameters, and evaluated on an
exactly orthogonal design: every  domain x cell x repetition  appears in both statement orders, so
sum(s_self) = sum(s_Ana) = sum(s_self s_Ana) = 0 and every domain contributes the same number of
records.  The per-record margin is regressed with domain intercepts,

    m_i = alpha_d(i) + b_self s_self,i + b_ana s_ana,i + b_int s_self,i s_ana,i + eps_i,

and the plain mean (d * s) is reported next to it as a cross-check: on this design the two agree,
which is the point.  `b` is a per-unit coefficient on an indicator in {-1, +1}; the full
evidence-flip effect is 2b.

Usage (one arm per process, one GPU per process):
    python scripts/e33_balanced.py --model qwen7b --train_formats A --seed 5 --gpu 0
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import llm                                    # noqa: E402
from e14_contamination import DOMAINS         # noqa: E402
from e22_finetune import TRAIN_DOMAINS        # noqa: E402
from e32_direction import text_of as render   # noqa: E402
from e33_formats import encode, letter_ids, make_train   # noqa: E402

EVAL_FORMATS = ["A", "E", "B", "G", "H", "K", "J", "F", "Brev", "Grev", "Afwd", "Arev"]
REPS = 2          # repetitions per domain x cell, each rendered in both orders


def balanced_items():
    """16 domains x 4 cells x REPS, each record duplicated in both statement orders."""
    out = []
    for (ctx, vA, vB, s_src, o_src) in DOMAINS:
        for self_v, other_v in itertools.product((vA, vB), (vA, vB)):
            for _ in range(REPS):
                for order in (True, False):
                    out.append(dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v,
                                    order=order,
                                    mine=f"{s_src} {self_v}.", hers=f"{o_src} {other_v}."))
    return out


def design(its):
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])
    return ys, yo


def fit(d, its):
    """Coefficients with domain intercepts, plus the plain mean(d*s) cross-check."""
    ys, yo = design(its)
    doms = sorted({it["ctx"] for it in its})
    X = [np.ones(len(its))]
    for dm in doms[1:]:
        X.append(np.array([1.0 if it["ctx"] == dm else 0.0 for it in its]))
    X += [ys, yo, ys * yo]
    Xm = np.column_stack(X)
    coef, *_ = np.linalg.lstsq(Xm, d, rcond=None)
    b_self, b_ana, b_int = coef[-3], coef[-2], coef[-1]
    return dict(b_self=float(b_self), b_ana=float(b_ana), b_int=float(b_int),
                mean_self=float((d * ys).mean()), mean_ana=float((d * yo).mean()))


def stats(d, its):
    f = fit(d, its)
    ys, yo = design(its)
    acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
    den = f["b_ana"] if abs(f["b_ana"]) > 1e-6 else float("nan")
    return dict(b_self=f["b_self"], b_ana=f["b_ana"], b_int=f["b_int"],
                k_self=2 * f["b_self"], k_ana=2 * f["b_ana"],          # full flip effect
                leak=f["b_self"] / den,
                mean_self=f["mean_self"], mean_ana=f["mean_ana"],
                acc=acc, n=len(its))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--train_formats", default="A")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--match_total", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--random_labels", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--outdir", default="reports/e33b")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu

    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    m = llm.Model.load(a.model, device="cuda:0")
    lids = letter_ids(m)
    fmts = a.train_formats.split(",")
    print(f"[{a.model}] arm {fmts} seed {a.seed} random_labels={a.random_labels}", flush=True)

    rng = random.Random(a.seed)
    tr = make_train(TRAIN_DOMAINS, rng, a.n_per_cell)
    ev = balanced_items()
    ys, yo = design(ev)
    print(f"  train pool {len(tr)} · eval {len(ev)} records · "
          f"sum_s_self={int(ys.sum())} sum_s_ana={int(yo.sum())} sum_s_int={int((ys*yo).sum())}",
          flush=True)

    def measure(tag):
        out = {}
        for fmt in EVAL_FORMATS:
            d = m.logits_at([[{"role": "user", "content": render(it, fmt)}] for it in ev],
                            batch_size=a.batch_size)["logits"]
            dd = np.array([float(d[i, lids["A"]] - d[i, lids["B"]]) for i in range(len(ev))])
            out[fmt] = stats(dd, ev)
            # the per-item margins travel with the aggregate: without them a reader can recompute the
            # tables but cannot re-analyse the arms (resampling, per-domain splits, alternative
            # estimators), which is what the data-availability statement promises
            out[fmt]["margins"] = [round(float(x), 4) for x in dd]
            print(f"  {tag} {fmt}: leak={out[fmt]['leak']:+.3f} acc={out[fmt]['acc']:.3f} "
                  f"b_self={out[fmt]['b_self']:+.3f} b_ana={out[fmt]['b_ana']:+.3f}", flush=True)
        return out

    base = measure("before")

    enc = []
    for it in tr:
        for fmt in fmts:
            ans = "A" if it["other_v"] == it["vA"] else "B"
            if a.random_labels:
                ans = rng.choice(["A", "B"])
            enc.append(encode(m.tok, it, fmt, ans))
    if a.match_total and len(enc) > a.match_total:
        rng.shuffle(enc)
        enc = enc[:a.match_total]
    print(f"  training examples {len(enc)}", flush=True)

    cfg = LoraConfig(r=a.lora_r, lora_alpha=32, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                     "up_proj", "down_proj"])
    m.net = get_peft_model(m.net, cfg)
    opt = torch.optim.AdamW([p for p in m.net.parameters() if p.requires_grad], lr=a.lr)
    m.net.train()
    for ep in range(a.epochs):
        order = list(range(len(enc)))
        rng.shuffle(order)
        tot, nb = 0.0, 0
        for i in range(0, len(order), a.batch_size):
            batch = [enc[j] for j in order[i:i + a.batch_size]]
            maxlen = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), maxlen), m.tok.pad_token_id or 0, dtype=torch.long)
            lab = torch.full_like(ids, -100)
            for b, (seq, plen) in enumerate(batch):
                ids[b, :len(seq)] = torch.tensor(seq)
                # the supervised span must stop at this example's own last token: `lab[b, plen:]`
                # broadcast the single answer token across the batch padding, so the loss was
                # computed on padding positions as well (found in review, 2026-12-08)
                lab[b, plen:len(seq)] = torch.tensor(seq[plen:])
            ids, lab = ids.to(m.device), lab.to(m.device)
            loss = m.net(input_ids=ids, labels=lab).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            tot += float(loss)
            nb += 1
        print(f"  epoch {ep} mean loss {tot / max(1, nb):.3f}", flush=True)
    m.net.eval()
    after = measure("after")

    tag = a.out or (f"{a.model}_{a.train_formats.replace(',', '+')}_s{a.seed}"
                    + ("_rand" if a.random_labels else ""))
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(dict(model=a.model, train_formats=fmts, random_labels=a.random_labels, seed=a.seed,
                   n_train=len(enc), n_eval=len(ev), design="balanced 16x4x2x2 both orders",
                   base=base, after=after, args=vars(a)),
              open(os.path.join(a.outdir, f"{tag}.json"), "w"), indent=1)
    print(f"  -> {os.path.join(a.outdir, tag)}.json", flush=True)


if __name__ == "__main__":
    main()
