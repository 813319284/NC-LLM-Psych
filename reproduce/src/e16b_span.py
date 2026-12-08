"""E16b: selective ablation of the model's own-evidence clause, with the span found correctly.

The archived E16 (`src/e16_span.py`) located the "self" clause as the first sentence of the story and
the "other" clause as the second. The story is `f"{ctx} " + mine + " " + hers` (or the reverse order),
so the first sentence is the domain context and the second is whichever evidence clause comes first:
the run labelled "self" was ablating the background sentence, and the run labelled "other" was
ablating a clause whose identity alternates with the counterbalanced evidence order.

This script finds the two clauses by their text (the `mine` and `hers` strings of the item, which are
part of the story verbatim), maps the character offsets into the chat-templated prompt, and verifies
the mapping by decoding the selected tokens before any intervention starts.

Conditions, per layer:
  span_self   project the cross-fitted self axis out of the self-evidence clause
  span_other  same projection out of the agent's clause            (control: different location)
  span_ctx    same projection out of the context sentence          (control: what the old code did)
  span_self_rand  a random direction inside the self clause        (control: different vector)

Usage:
    python src/e16b_span.py --model qwen7b --n_per_cell 4 --seed 5 --gpu 0
    python src/e16b_span.py --dry-run --n_per_cell 1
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
from e14_contamination import DOMAINS, build, prompt_other
from e15_causal_contam import value_ids


def clauses(it):
    """The two evidence sentences of an item, rebuilt from the domain it came from.

    Items store `self_v`/`other_v` and the story, not the clauses themselves; the source phrases live
    in `DOMAINS`, which is keyed by the context sentence, so the clauses can be recovered exactly.
    """
    dom = next(d for d in DOMAINS if d[0] == it["ctx"])
    mine = f"{dom[3]} {it['self_v']}."
    hers = f"{dom[4]} {it['other_v']}."
    return mine, hers


def clause_span(story: str, needle: str) -> tuple[int, int]:
    """Character span of the sentence of `story` that carries `needle`."""
    i = story.index(needle)
    start = story.rfind(". ", 0, i)
    start = 0 if start < 0 else start + 2
    end = story.find(".", i)
    end = len(story) if end < 0 else end + 1
    return start, end


def token_span(tok, text: str, char_start: int, char_end: int) -> tuple[int, int]:
    """Map a character span of `text` onto token indices, honouring the tokenizer's own boundaries.

    The span sits inside a chat-templated prompt, so the prefix is templated text, not a bare
    sentence.  A fast tokenizer answers this exactly with its offset mapping; when that is not
    available the prefix is tokenised and the boundary is checked by decoding the span back.
    """
    try:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        # a token that straddles the boundary belongs to the clause: BPE merges the leading space
        # with the first word, so requiring full containment drops the first word of the span
        idx = [i for i, (a, b) in enumerate(offs) if b > char_start and a < char_end and b > a]
        if idx:
            return min(idx), max(idx) + 1
    except Exception:
        pass
    pre = tok(text[:char_start], add_special_tokens=False)["input_ids"]
    upto = tok(text[:char_end], add_special_tokens=False)["input_ids"]
    return len(pre), len(upto)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n_per_cell", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--layer_fracs", default="0.43,0.54,0.64")
    ap.add_argument("--batch", type=int, default=8, help="unused: batch size is fixed at 1")
    ap.add_argument("--dry-run", action="store_true", help="print the spans and exit, no model")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    items = build(a.n_per_cell, a.seed)

    if a.dry_run:
        from transformers import AutoTokenizer  # noqa: F401  (only for the dry run)
        tok = llm.Model.load(a.model, device="cpu").tok if False else None
        print("dry run without weights: spans are reported in characters")
        for it in items[:4]:
            mine, hers = clauses(it)
            ms, me = clause_span(it["story"], mine)
            os_, oe = clause_span(it["story"], hers)
            print(f"  order={it['order']!s:11s} self=[{ms},{me}) {it['story'][ms:me]!r}")
            print(f"                     other=[{os_},{oe}) {it['story'][os_:oe]!r}")
        return 0

    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    ids = value_ids(m.tok, items)
    n = len(items)
    layers = sorted({int(m.n_layers * f) for f in map(float, a.layer_fracs.split(","))})
    y_self = np.array([it["self_v"] == it["vA"] for it in items])
    y_other = np.array([it["other_v"] == it["vA"] for it in items])
    texts = [prompt_other(it)[0]["content"] for it in items]
    prompts = [[{"role": "user", "content": t}] for t in texts]
    # the span lives in the templated prompt, not in the raw story: render it once and search there
    templ = m.chat_ids(prompts)

    spans = {"self": [], "other": [], "ctx": []}
    for it, full in zip(items, templ):
        mine, hers = clauses(it)
        base = full.index(it["story"])
        cs, ce = clause_span(it["story"], mine)
        os_, oe = clause_span(it["story"], hers)
        ctx_end = it["story"].index(". ") + 1
        spans["self"].append(token_span(m.tok, full, base + cs, base + ce))
        spans["other"].append(token_span(m.tok, full, base + os_, base + oe))
        spans["ctx"].append(token_span(m.tok, full, base, base + ctx_end))

    # verify the mapping once, on the first item, before any GPU time is spent on interventions
    got = m.tok.decode(m.tok(templ[0], add_special_tokens=False)["input_ids"][spans["self"][0][0]:spans["self"][0][1]])
    mine0, _ = clauses(items[0])
    print(f"span check · self clause of item 0 decodes to {got!r} (expected {mine0!r})")
    assert mine0.strip(". ") in got, "self span does not contain the self evidence"

    def margins(vecs=None, layer=None, which="self"):
        """Per-item margins, one prompt at a time.

        Batching is deliberately not used here. Two things break under padding: the token positions of
        a span are counted from the start of an unpadded prompt, so a left-padded row shifts them; and
        handing a whole batch of directions to `ProjectSpan` makes it project out the subspace those
        directions span jointly instead of each item's own rank-one direction. One prompt per forward
        pass keeps both exact, at a few minutes per model.
        """
        out = []
        for j in range(n):
            it = items[j]
            msg = [prompts[j]]
            if vecs is None:
                lg = m.logits_at(msg, batch_size=1)["logits"]
            else:
                proj = llm.ProjectSpan(m, layer, vecs[j], [spans[which][j]])
                with proj:
                    lg = m.logits_at(msg, batch_size=1)["logits"]
            out.append(float(lg[0, ids[it["vA"]]] - lg[0, ids[it["vB"]]]))
        return np.array(out)

    def effects(v):
        c = {}
        for sa in (0, 1):
            for oa in (0, 1):
                sel = (y_self == bool(sa)) & (y_other == bool(oa))
                c[f"{int(sa)}{int(oa)}"] = float(v[sel].mean())
        comp = (c["11"] + c["01"] - c["10"] - c["00"]) / 2
        cont = (c["11"] + c["10"] - c["01"] - c["00"]) / 2
        return c, comp, cont

    base = margins()
    c0, comp0, cont0 = effects(base)
    print(f"base: competence={comp0:+.2f} contamination={cont0:+.2f}  (n={n})")

    Hself = llm.collect_last_hidden(m, prompts, layers)
    idx = np.arange(n)
    rng = random.Random(1)
    rng.shuffle(idx)
    A, B = idx[: n // 2], idx[n // 2:]
    rows = []
    for li, L in enumerate(layers):
        X = Hself[:, li, :].numpy()
        wA = X[A][y_self[A]].mean(0) - X[A][~y_self[A]].mean(0)
        wB = X[B][y_self[B]].mean(0) - X[B][~y_self[B]].mean(0)
        w = np.zeros_like(X)
        w[A] = wB
        w[B] = wA
        w = torch.tensor(w)
        rand = torch.randn_like(w)
        for tag, which, vecs in (("span_self", "self", w), ("span_other", "other", w),
                                 ("span_ctx", "ctx", w), ("span_self_rand", "self", rand)):
            got_v = margins(vecs, L, which)
            c, comp, cont = effects(got_v)
            rows.append(dict(layer=L, cond=tag, comp=comp, cont=cont, cells=c))
            print(f"  L{L} {tag:15s} competence={comp:+.2f} contamination={cont:+.2f} "
                  f"cells={ {k: round(v, 2) for k, v in c.items()} }")

    os.makedirs("reports/e16b", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=n, layers=layers, spans=spans,
                   base=dict(cells=c0, comp=comp0, cont=cont0), rows=rows),
              open(f"reports/e16b/{tag}.json", "w"), indent=1)
    print("saved reports/e16b/%s.json" % tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
