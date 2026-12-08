"""E22: can the leak be trained away?

LoRA fine-tuning on crossed-evidence items from SIXTEEN NEW domains, then evaluation on the
sixteen held-out domains used in the main text (and on the normative sensor task).
Control: identical training with random answer labels (format-only adaptation).
"""
import argparse, itertools, json, os, random, sys
torch = None   # loaded in main(): TRAIN_DOMAINS must import without a GPU stack
sys.path.insert(0, os.path.dirname(__file__))
llm = None
from e14_contamination import DOMAINS, prompt_other

TRAIN_DOMAINS = [
    ("A ferry is due to dock this evening.", "six", "seven", "The harbour app confirms", "Ana's cousin said"),
    ("The orchestra will play an encore.", "yes", "no", "The programme confirms", "Ana heard"),
    ("The bridge will reopen next week.", "Monday", "Friday", "The council notice confirms", "Ana was told"),
    ("The recipe needs a raising agent.", "yeast", "soda", "The cookbook specifies", "Ana's mother said"),
    ("The flight has a layover.", "Madrid", "Rome", "The itinerary confirms", "Ana was told"),
    ("The interview will be held online.", "online", "in person", "The calendar invite confirms", "Ana heard"),
    ("The vaccine is stored cold.", "frozen", "chilled", "The label states", "Ana's nurse said"),
    ("The film is suitable for children.", "suitable", "unsuitable", "The rating confirms", "Ana read"),
    ("The bike needs a new chain.", "chain", "brake", "The mechanic confirms", "Ana's friend said"),
    ("The soup is too salty.", "salty", "bland", "The taster confirms", "Ana thought"),
    ("The essay is due at noon.", "noon", "midnight", "The syllabus confirms", "Ana was told"),
    ("The shop accepts returns.", "accepts", "refuses", "The receipt states", "Ana heard"),
    ("The river is high after the rain.", "high", "low", "The gauge confirms", "Ana's neighbour said"),
    ("The battery is almost empty.", "empty", "full", "The indicator shows", "Ana said"),
    ("The concert is seated.", "seated", "standing", "The ticket confirms", "Ana heard"),
    ("The app needs an update.", "update", "reinstall", "The store page says", "Ana's colleague said"),
]


def make_train(rng, n_per_cell, shuffle_labels=False):
    items = []
    for (ctx, vA, vB, s_src, o_src) in TRAIN_DOMAINS:
        for self_v, other_v in itertools.product((vA, vB), (vA, vB)):
            for _ in range(n_per_cell):
                mine = f"{s_src} {self_v}."
                hers = f"{o_src} {other_v}."
                order = rng.random() < 0.5
                story = f"{ctx} " + (mine + " " + hers if order else hers + " " + mine)
                it = dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v, story=story)
                correct = "A" if other_v == vA else "B"
                if shuffle_labels:
                    correct = rng.choice(["A", "B"])
                it["answer"] = correct
                items.append(it)
    rng.shuffle(items)
    return items


def encode(tok, it):
    msgs = prompt_other(it, True)
    text = msgs[0]["content"]
    prompt_ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                         tokenize=True, add_generation_prompt=True)
    ans = tok.encode(" " + it["answer"], add_special_tokens=False)[0]
    return prompt_ids + [ans], len(prompt_ids)


def main():
    ap = argparse.ArgumentParser()
    global torch, llm
    if llm is None:
        import torch as _torch
        import llm as _llm
        torch, llm = _torch, _llm
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--mode", default="correct", choices=["correct", "random", "none"])
    ap.add_argument("--seed", type=int, default=0, help="seeds the item draw and the LoRA init")
    ap.add_argument("--out", default="")
    ap.add_argument("--eval_all", action="store_true")
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}")
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    if a.mode != "none":
        items = make_train(rng, a.n_per_cell, shuffle_labels=(a.mode == "random"))
        enc = [encode(m.tok, it) for it in items]
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        m.net = get_peft_model(m.net, cfg)
        m.net.print_trainable_parameters()
        opt = torch.optim.AdamW([p for p in m.net.parameters() if p.requires_grad], lr=a.lr)
        m.net.train()
        bs = 8
        for ep in range(a.epochs):
            tot, nb = 0.0, 0
            order = list(range(len(enc))); rng.shuffle(order)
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
                out.loss.backward(); opt.step(); opt.zero_grad()
                tot += float(out.loss); nb += 1
                if nb % 20 == 1:
                    print(f"  ep{ep} step{nb} loss={tot/nb:.3f}", flush=True)
            print(f"epoch {ep} mean loss {tot/max(1,nb):.3f}", flush=True)
        m.net.eval()
    # evaluation on held-out naturalistic domains
    import numpy as np
    from e14_contamination import build
    ev = build(8, 5)
    lids = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                lids[ch] = e[0]; break
    lg = m.logits_at([prompt_other(it, True) for it in ev])["logits"]
    d = np.array([float(lg[i, lids["A"]] - lg[i, lids["B"]]) for i in range(len(ev))])
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in ev])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in ev])
    b_other = float((d * yo).mean()); b_self = float((d * ys).mean())
    acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, ev)]))
    print(f"EVAL mode={a.mode} held-out: b_other={b_other:+.2f} b_self={b_self:+.2f} "
          f"ratio={b_self/b_other:+.2f} acc={acc:.3f}")
    extra = {}
    if getattr(a, "eval_all", False):
        # (i) word-format naturalistic
        lgw = m.logits_at([prompt_other(it) for it in ev])["logits"]
        wid = {}
        for v in {it["vA"] for it in ev} | {it["vB"] for it in ev}:
            e = m.tok.encode(" " + v, add_special_tokens=False)
            if len(e) >= 1:
                wid[v] = e[0]
        dw = np.array([float(lgw[i, wid[it["vA"]]] - lgw[i, wid[it["vB"]]]) for i, it in enumerate(ev)])
        bw_o, bw_s = float((dw * yo).mean()), float((dw * ys).mean())
        extra["word_ratio"] = bw_s / bw_o if abs(bw_o) > 1e-6 else float("nan")
        extra["word_acc"] = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(dw, ev)]))
        extra["word_margins"] = [round(float(x), 4) for x in dw]
        print(f"  word-format: b_other={bw_o:+.2f} b_self={bw_s:+.2f} ratio={extra['word_ratio']:+.2f} acc={extra['word_acc']:.3f}")
        # (ii) normative sensor task
        import e18b_sensor_covers as S
        rng2 = random.Random(17)
        sitems = S.build(rng2, 6, 0.8)
        tid2 = {}
        for ch in "AB":
            for cand in (" " + ch, ch):
                e = m.tok.encode(cand, add_special_tokens=False)
                if len(e) == 1:
                    tid2[ch] = e[0]; break
        lgs = m.logits_at([S.prompt(it, "ana") for it in sitems])["logits"]
        ds = np.array([float(lgs[i, tid2["A"]] - lgs[i, tid2["B"]]) * (-1 if it["flip"] else 1)
                       for i, it in enumerate(sitems)])
        ys2 = np.array([1.0 if it["own"] == "A" else -1.0 for it in sitems])
        yo2 = np.array([1.0 if it["ana"] == "A" else -1.0 for it in sitems])
        ks, ka = float((ds * ys2).mean()), float((ds * yo2).mean())
        extra["sensor_leak"] = ks / ka if abs(ka) > 1e-6 else float("nan")
        extra["sensor_acc"] = float(np.mean([(x > 0) == (it["ana"] == "A") for x, it in zip(ds, sitems)]))
        extra["sensor_margins"] = [round(float(x), 4) for x in ds]
        extra["sensor_ana"] = [it["ana"] for it in sitems]
        print(f"  normative: k_self={ks:+.2f} k_ana={ka:+.2f} leak={extra['sensor_leak']:+.2f} acc={extra['sensor_acc']:.3f}")
    os.makedirs("reports/e22", exist_ok=True)
    tag = a.out or f"{a.model}_{a.mode}"
    json.dump(dict(model=a.model, mode=a.mode, b_other=b_other, b_self=b_self,
                   ratio=b_self / b_other, acc=acc, extra=extra), open(f"reports/e22/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
