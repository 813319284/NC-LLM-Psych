"""E33: does the ownership boundary generalise across formats, and what does it take?

E22 showed that fine-tuning on one format repairs that format and does not transfer to the
normative detector task.  The Discussion currently asserts the consequence: source separation has to
be trained across the formats in which it is needed.  This script tests that assertion.

Same content, six phrasings (A plain, E neutral headers, B ownership labels, G speaker tags,
H report labels, K "your source / her source").  LoRA is trained on crossed-evidence items from
sixteen domains that never appear at evaluation, in a chosen subset of the phrasings, and the leak is
then measured in every phrasing on the sixteen held-out domains.  The result is a train-by-test
matrix: a cell is off the diagonal when the boundary generalises to a phrasing the model was never
trained on.

Arms: A (no boundary), E (segmentation without ownership), B (labels), B+G, B+G+K+H (four
phrasings), and a random-label control trained on the four-phrasing set, which learns the answer
format but not the rule.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e22_finetune import TRAIN_DOMAINS
from e24_partition import items as eval_items
from e32_direction import text_of as _text_of


def render(it, fmt):
    """The item in one phrasing, plus the attribution question."""
    return _text_of(it, fmt)


def make_train(domains, rng, n_per_cell):
    out = []
    for (ctx, vA, vB, s_src, o_src) in domains:
        for self_v, other_v in itertools.product((vA, vB), (vA, vB)):
            for _ in range(n_per_cell):
                mine = f"{s_src} {self_v}."
                hers = f"{o_src} {other_v}."
                out.append(dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v,
                                order=rng.random() < 0.5, mine=mine, hers=hers))
    rng.shuffle(out)
    return out


def encode(tok, it, fmt, answer):
    text = render(it, fmt)
    ids = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                  add_generation_prompt=True)
    ans = tok.encode(" " + answer, add_special_tokens=False)[0]
    return ids + [ans], len(ids)


def letter_ids(m):
    lids = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                lids[ch] = e[0]
                break
    return lids


def stats(d, ys, yo, its):
    ks = float((d * ys).mean())
    ka = float((d * yo).mean())
    acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
    return dict(k_self=ks, k_ana=ka, leak=(ks / ka if abs(ka) > 1e-6 else float("nan")), acc=acc)


EVAL_FORMATS = ["A", "E", "B", "G", "H", "K", "J", "F", "Brev", "Grev", "Afwd", "Arev"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--train_formats", default="B")     # comma separated subset of A,E,B,G,H,K,J
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random_labels", action="store_true")
    ap.add_argument("--eval_n_per_cell", type=int, default=4)
    ap.add_argument("--match_total", type=int, default=0,
                    help="subsample the training pool to this many examples per epoch")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}")
    lids = letter_ids(m)
    fmts = a.train_formats.split(",")
    print(f"[{a.model}] train formats {fmts} random_labels={a.random_labels}", flush=True)

    rng = random.Random(a.seed)
    tr = make_train(TRAIN_DOMAINS, rng, a.n_per_cell)
    print(f"  train items {len(tr)} x {len(fmts)} formats", flush=True)

    # ---- evaluation set: the sixteen held-out domains, test half only
    rng2 = random.Random(5)
    ev_all = eval_items(rng2, a.eval_n_per_cell)
    ev = [it for i, it in enumerate(ev_all) if i % 2 == 1]
    ys, yo = (np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in ev]),
              np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in ev]))
    print(f"  eval items {len(ev)}", flush=True)

    base = {}
    for fmt in EVAL_FORMATS:
        d = m.logits_at([[{"role": "user", "content": render(it, fmt)}] for it in ev],
                        batch_size=a.batch_size)["logits"]
        dd = np.array([float(d[i, lids["A"]] - d[i, lids["B"]]) for i in range(len(ev))])
        base[fmt] = stats(dd, ys, yo, ev)
        print(f"  before {fmt}: leak={base[fmt]['leak']:+.3f} acc={base[fmt]['acc']:.3f}", flush=True)

    # ---- training set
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

    cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                     "down_proj"])
    m.net = get_peft_model(m.net, cfg)
    m.net.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in m.net.parameters() if p.requires_grad], lr=a.lr)
    m.net.train()
    bs = a.batch_size
    for ep in range(a.epochs):
        order = list(range(len(enc)))
        rng.shuffle(order)
        tot, nb = 0.0, 0
        for i in range(0, len(order), bs):
            batch = [enc[j] for j in order[i:i + bs]]
            maxlen = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), maxlen), m.tok.pad_token_id or 0, dtype=torch.long)
            lab = torch.full_like(ids, -100)
            for b, (seq, plen) in enumerate(batch):
                ids[b, :len(seq)] = torch.tensor(seq)
                lab[b, plen:len(seq)] = torch.tensor(seq[plen:])
            ids, lab = ids.to(m.device), lab.to(m.device)
            out = m.net(input_ids=ids, labels=lab)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            tot += float(out.loss)
            nb += 1
            if nb % 25 == 1:
                print(f"  ep{ep} step{nb}/{len(enc)//bs} loss={tot/nb:.3f}", flush=True)
        print(f"  epoch {ep} mean loss {tot / max(1, nb):.3f}", flush=True)
    m.net.eval()

    # ---- evaluation after training, every phrasing
    after = {}
    for fmt in EVAL_FORMATS:
        d = m.logits_at([[{"role": "user", "content": render(it, fmt)}] for it in ev],
                        batch_size=a.batch_size)["logits"]
        dd = np.array([float(d[i, lids["A"]] - d[i, lids["B"]]) for i in range(len(ev))])
        after[fmt] = stats(dd, ys, yo, ev)
        tag = "TRAINED" if fmt in fmts else "held-out"
        print(f"  after {fmt} ({tag}): leak={after[fmt]['leak']:+.3f} acc={after[fmt]['acc']:.3f} "
              f"(was {base[fmt]['leak']:+.3f}/{base[fmt]['acc']:.3f})", flush=True)

    os.makedirs("reports/e33", exist_ok=True)
    tag = a.out or (f"{a.model}_{a.train_formats.replace(',', '+')}_s{a.seed}"
                     + ("_rand" if a.random_labels else ""))
    json.dump(dict(model=a.model, train_formats=fmts, random_labels=a.random_labels,
                   n_train=len(enc), n_eval=len(ev), base=base, after=after, args=vars(a)),
              open(f"reports/e33/{tag}.json", "w"), indent=1)
    print(f"  -> reports/e33/{tag}.json", flush=True)


if __name__ == "__main__":
    main()
