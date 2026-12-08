"""E6: question-swap state transplant (text-locked, position-aligned).

Same story, two questions (self: "where is it really?" -> T ; other: "where does Ana
believe it is?" -> B). Because the story text is identical, hidden states are aligned,
so we can transplant the state at the answer position of one question into the other.

  self->other : donor = self-query state   -> does the other-answer become T?
  other->self : donor = other-query state  -> does the self-answer become B?
Asymmetry between these two is the signature of a directed self-to-other pathway.
"""
import argparse, json, os, random, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
import llm
from e4 import make_item, prompt, first_token_ids
from belief import CONTAINERS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--layer_fracs", default="0.32,0.43,0.54,0.64,0.75")
    ap.add_argument("--n_seen", type=int, default=2)
    ap.add_argument("--n_missed", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    tid = first_token_ids(m.tok, CONTAINERS)
    rng = random.Random(a.seed)
    items = [make_item(rng, a.n_seen, a.n_missed) for _ in range(a.n)]
    layers = sorted({int(m.n_layers * f) for f in map(float, a.layer_fracs.split(","))})

    def margin_of(lg, p):
        return float(lg[0, tid[p["B"]]] - lg[0, tid[p["T"]]])

    def run(var, q, patch=None, L=None, donor_msg=None, donor_item=None, kind="none"):
        outs = []
        for i, p in enumerate(items):
            msg = prompt(p, var, q)
            if patch is None:
                lg = m.logits_at([msg])["logits"]
            else:
                if kind == "shuffled":
                    src_msg = prompt(items[(i + 7) % len(items)], "v_t", "q_self")
                elif kind == "rand":
                    src_msg = None
                else:
                    src_msg = donor_msg(p)
                if kind == "rand":
                    v = torch.randn(m.hidden, dtype=torch.float32)
                else:
                    v = llm.collect_last_hidden(m, [src_msg], [L])[0, 0, :]
                with llm.Patch(m, L, -1, v):
                    lg = m.logits_at([msg])["logits"]
            outs.append(margin_of(lg, p))
        return outs

    def mean(x): return sum(x) / len(x)

    base_o = run("v_t", "q_other")
    base_s = run("v_t", "q_self")
    print(f"base: other margin (B-T)={mean(base_o):+.2f} acc={sum(1 for x in base_o if x>0)/len(base_o):.2f} | "
          f"self margin={mean(base_s):+.2f} acc(T)={sum(1 for x in base_s if x<0)/len(base_s):.2f}")

    rows = []
    for L in layers:
        for tag, var, q, donorq, kind in (("self->other", "v_t", "q_other", "q_self", "donor"),
                                          ("other->self", "v_t", "q_self", "q_other", "donor"),
                                          ("shuff->other", "v_t", "q_other", "q_self", "shuffled"),
                                          ("rand->other", "v_t", "q_other", "q_self", "rand"),
                                          ("rand->self", "v_t", "q_self", "q_other", "rand")):
            got = run(var, q, patch=True, L=L,
                      donor_msg=(lambda p, dq=donorq: prompt(p, "v_t", dq)),
                      kind=kind)
            base = base_o if q == "q_other" else base_s
            rows.append(dict(layer=L, cond=tag, mean=mean(got), delta=mean(got) - mean(base),
                             frac_shift=sum(1 for x, y in zip(got, base) if (x - y) * (1 if q == "q_other" else -1) < 0) / len(got)))
            print(f"  L{L} {tag:13s} M={mean(got):+.2f} (d={mean(got)-mean(base):+.2f}) "
                  f"frac_moved_toward_donor={rows[-1]['frac_shift']:.2f}")

    os.makedirs("reports/e6", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, base_o=base_o, base_s=base_s, rows=rows, layers=layers),
              open(f"reports/e6/{tag}.json", "w"), indent=1)
    print("saved reports/e6/%s.json" % tag)


if __name__ == "__main__":
    main()
