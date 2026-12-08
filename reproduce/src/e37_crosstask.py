"""E37: does a rule trained on one task transfer to a task with a different surface and the same
underlying demand?

The boundary trained on the naturalistic crossed-evidence items survives a change of phrasing, of
domain and of evidence order, and it does not survive the change to the normative detector task,
where ownership is given by the structure of the question rather than inferred from the text.  That
leaves one hypothesis untested: the rule may be "work out who owns what from the text", in which case
it should also transfer to a task whose surface is entirely different but whose demand is the same.

The false-belief battery is that task.  The story states, in narrative, which moves the agent saw;
the question asks where she believes the object is; and the egocentric lure is the true location,
which is exactly the model's own evidence.  Nothing about the battery resembles the crossed-evidence
items except the demand.

Reported: egocentric lure rate and accuracy on the battery, before and after training without labels,
and for a random-label control adapter.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e24_partition import items as nat_items
from e32_direction import text_of
from tasks_belief import build_battery, to_messages


def eval_battery(m, cell=16, seed=0):
    bat = build_battery(n_per_cell=cell, seed=seed)
    ctx = [m.chat_ids(to_messages(it, "other"))[0] for it in bat]
    # the two options differ per item, so score them in two passes
    a = [it["believed_loc"] for it in bat]
    b = [it["true_loc"] for it in bat]
    sc = m.score_continuations(ctx + ctx, [" " + x for x in a] + [" " + x for x in b], batch_size=4)
    n = len(bat)
    d = np.array([sc[i]["mean_logp"] - sc[n + i]["mean_logp"] for i in range(n)])
    lure = float((d < 0).mean())            # names the true location instead of the belief
    acc = float((d > 0).mean())
    # per-item margins ship with the aggregate so the battery result can be re-analysed
    return dict(n=n, lure=lure, acc=acc, mean_margin=float(d.mean()),
                margins=[round(float(x), 4) for x in d], divergence=[int(it["divergence"]) for it in bat])


def train(m, n_per_cell, epochs, lr, r, alpha, seed, random_labels=False):
    from peft import LoraConfig, get_peft_model
    rng = random.Random(seed)
    its = [it for i, it in enumerate(nat_items(rng, n_per_cell)) if i % 2 == 0]
    rng.shuffle(its)
    its = its[:256]
    enc = []
    for it in its:
        text = text_of(it, "A")
        ids = m.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                        add_generation_prompt=True)
        ans = "A" if it["other_v"] == it["vA"] else "B"
        if random_labels:
            ans = rng.choice(["A", "B"])
        tok = m.tok.encode(" " + ans, add_special_tokens=False)[0]
        enc.append((ids + [tok], len(ids)))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--random_labels", action="store_true")
    ap.add_argument("--cell", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}")
    print(f"[{a.model}] battery before training", flush=True)
    before = eval_battery(m, a.cell)
    print(f"  lure={before['lure']:.3f} acc={before['acc']:.3f} margin={before['mean_margin']:+.3f}",
          flush=True)

    n = train(m, a.n_per_cell, a.epochs, a.lr, a.lora_r, a.lora_alpha, a.seed, a.random_labels)
    after = eval_battery(m, a.cell)
    print(f"  trained on {n} naturalistic items "
          f"({'random labels' if a.random_labels else 'no labels'})", flush=True)
    print(f"  lure={after['lure']:.3f} acc={after['acc']:.3f} margin={after['mean_margin']:+.3f}",
          flush=True)

    os.makedirs("reports/e37", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}" + ("_rand" if a.random_labels else "")
    json.dump(dict(model=a.model, before=before, after=after, n_train=n,
                   random_labels=a.random_labels, args=vars(a)),
              open(f"reports/e37/{tag}.json", "w"), indent=1)
    print(f"  -> reports/e37/{tag}.json", flush=True)


if __name__ == "__main__":
    main()
