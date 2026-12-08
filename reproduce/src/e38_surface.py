"""E38: is the cross-task failure about the task, or about the surface?

E37 showed that training on the naturalistic items does not lower the egocentric lure rate on the
false-belief battery, and E22 showed the same for the normative detector task.  Both were read as a
boundary at the level of the task.  The competing account is that what the rule is bound to is the
*surface*: the way the question is put, the narrative frame, the shape of the options.  On that
account the same content, written in the other task's frame, should transfer.

Arms, all trained on the same sixteen domains with the same exposure:
  plain       the naturalistic items as they are (the E37 arm, reproduced here for comparison)
  frame       the same content in the false-belief frame: an object whose location is fixed, an agent
              who holds only her own report, and the question "where does Ana believe ...?"
  random      the frame arm with randomised answer labels

Evaluation is the false-belief battery (96 items, egocentric lure rate) and, as a check that the
content rule is still intact, the naturalistic task in the plain phrasing.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys

import numpy as np
torch = None  # loaded in main(); the split helpers must import without a GPU stack

sys.path.insert(0, os.path.dirname(__file__))
llm = None    # same reason
from e14_contamination import DOMAINS
from e24_partition import items as nat_items
from text_formats import text_of
from tasks_belief import build_battery, to_messages


def frame_text(it):
    """The crossed-evidence item in the false-belief frame, no ownership labels."""
    ctx, vA, vB = it["ctx"], it["vA"], it["vB"]
    mine, hers = it["mine"], it["hers"]
    return (f"{ctx} You can see what has happened: {mine} {hers} "
            f"Ana has only her own report and cannot check it. "
            f"What does Ana believe?\nA) {vA}\nB) {vB}\nAnswer with a single letter.")


def letter_ids(m):
    lids = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                lids[ch] = e[0]
                break
    return lids


def eval_battery(m, cell=16, seed=0):
    bat = build_battery(n_per_cell=cell, seed=seed)
    ctx = [m.chat_ids(to_messages(it, "other"))[0] for it in bat]
    a = [it["believed_loc"] for it in bat]
    b = [it["true_loc"] for it in bat]
    sc = m.score_continuations(ctx + ctx, [" " + x for x in a] + [" " + x for x in b], batch_size=4)
    n = len(bat)
    d = np.array([sc[i]["mean_logp"] - sc[n + i]["mean_logp"] for i in range(n)])
    return dict(n=n, lure=float((d < 0).mean()), acc=float((d > 0).mean()),
                mean_margin=float(d.mean()),
                margins=[round(float(x), 4) for x in d], divergence=[int(it["divergence"]) for it in bat])


def semantic_split(its, train: bool):
    """Split on the semantic item, not on the record index.

    `nat_items` renders the same (domain, cell, statement order) more than once, so splitting the
    record list by parity put 120 of the 128 evaluation records in the training set as well. Here the
    unit is the distinct prompt, and whole groups go to one side only.
    """
    # the unit is the domain: whole domains go to one side, so no question content is shared, the
    # evaluation half still carries the full 2x2 of evidence cells and both statement orders, and the
    # evidence coefficients stay identified once a domain intercept is in the model
    groups = {}
    for it in its:
        groups.setdefault(it["ctx"], []).append(it)
    keys = sorted(groups)
    pick = keys[0::2] if train else keys[1::2]
    return [it for k in pick for it in groups[k]]


def train(m, arm, n_items, epochs, lr, r, alpha, seed):
    from peft import LoraConfig, get_peft_model
    rng = random.Random(seed)
    its = semantic_split(nat_items(rng, 4), train=True)[:n_items]
    enc = []
    for it in its:
        text = frame_text(it) if arm in ("frame", "random") else text_of(it, "A")
        ids = m.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                        add_generation_prompt=True)
        ans = "A" if it["other_v"] == it["vA"] else "B"
        if arm == "random":
            ans = rng.choice(["A", "B"])
        enc.append((ids + [m.tok.encode(" " + ans, add_special_tokens=False)[0]], len(ids)))
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                     "down_proj"])
    m.net = get_peft_model(m.net, cfg)
    opt = torch.optim.AdamW([p for p in m.net.parameters() if p.requires_grad], lr=lr)
    m.net.train()
    bs = 8
    for ep in range(epochs):
        order = list(range(len(enc)))
        rng.shuffle(order)
        tot, nb = 0.0, 0
        for i in range(0, len(order), bs):
            batch = [enc[j] for j in order[i:i + bs]]
            maxlen = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), maxlen), m.tok.pad_token_id or 0, dtype=torch.long)
            lab = torch.full_like(ids, -100)
            for k, (seq, plen) in enumerate(batch):
                ids[k, :len(seq)] = torch.tensor(seq)
                lab[k, plen:len(seq)] = torch.tensor(seq[plen:])
            ids, lab = ids.to(m.device), lab.to(m.device)
            out = m.net(input_ids=ids, labels=lab)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            tot += float(out.loss.detach())
            nb += 1
        print(f"    epoch {ep} loss {tot / max(1, nb):.3f}", flush=True)
    m.net.eval()
    return len(enc)


def eval_naturalistic(m, n_per_cell=4, seed=5):
    rng = random.Random(seed)
    its = semantic_split(nat_items(rng, n_per_cell), train=False)
    lids = letter_ids(m)
    lg = m.logits_at([[{"role": "user", "content": text_of(it, "A")}] for it in its],
                     batch_size=8)["logits"]
    d = np.array([float(lg[i, lids["A"]] - lg[i, lids["B"]]) for i in range(len(its))])
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])
    # domain intercepts, so the ratio is the regression coefficient with the domain level removed
    doms = sorted({it["ctx"] for it in its})
    cols = [np.ones(len(its))] + [np.array([1.0 if it["ctx"] == dm else 0.0 for it in its])
                                  for dm in doms[1:]] + [yo, ys]
    beta, *_ = np.linalg.lstsq(np.column_stack(cols), d, rcond=None)
    b_ana, b_self = float(beta[-2]), float(beta[-1])
    return dict(leak=(b_self / b_ana) if abs(b_ana) > 1e-6 else float("nan"),
                b_self=b_self, b_ana=b_ana, n=len(its), acc=float(
                    np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)])),
                margins=[round(float(x), 4) for x in d],
                self_v=[it["self_v"] for it in its], other_v=[it["other_v"] for it in its],
                vA=[it["vA"] for it in its], ctx=[it["ctx"] for it in its])


def main():
    ap = argparse.ArgumentParser()
    global torch, llm
    if llm is None:
        import torch as _torch
        import llm as _llm
        torch, llm = _torch, _llm
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--arm", default="frame", choices=["plain", "frame", "random"])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--n_items", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}")
    before = dict(battery=eval_battery(m), naturalistic=eval_naturalistic(m))
    print(f"  before: fb lure={before['battery']['lure']:.3f} acc={before['battery']['acc']:.3f} | "
          f"nat leak={before['naturalistic']['leak']:+.3f}", flush=True)
    n = train(m, a.arm, a.n_items, a.epochs, a.lr, a.lora_r, a.lora_alpha, a.seed)
    after = dict(battery=eval_battery(m), naturalistic=eval_naturalistic(m))
    print(f"  arm={a.arm} ({n} items) after: fb lure={after['battery']['lure']:.3f} "
          f"acc={after['battery']['acc']:.3f} | nat leak={after['naturalistic']['leak']:+.3f}",
          flush=True)

    os.makedirs("reports/e38", exist_ok=True)
    tag = a.out or f"{a.model}_{a.arm}_s{a.seed}"
    json.dump(dict(model=a.model, arm=a.arm, before=before, after=after, n_train=n,
                   args=vars(a)), open(f"reports/e38/{tag}.json", "w"), indent=1)
    print(f"  -> reports/e38/{tag}.json", flush=True)


if __name__ == "__main__":
    main()
