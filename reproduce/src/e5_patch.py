"""E5: text-locked state transplant at the story-final position.

Receiver: congruent story (truth = target's belief = B) -> other-query.
Donor:    divergent story (truth = T), same skeleton, hidden state at the story-final token.
Prediction: if other-belief attribution is computed from the model's own state, the
transplant pulls the answer toward T.
"""
import argparse, json, os, random, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
import llm
from e4 import make_item, prompt, first_token_ids, Q_OTHER
from belief import CONTAINERS


def split_prompt(p, var, q):
    story = p[var]
    ctx = prompt(p, var, q)[0]["content"]
    head = ctx[: len(story)]
    assert head == story
    return story, ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--layer_fracs", default="0.32,0.43,0.54,0.64,0.75")
    ap.add_argument("--n_seen", type=int, default=2)
    ap.add_argument("--n_missed", type=int, default=2)
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    tid = first_token_ids(m.tok, CONTAINERS)
    rng = random.Random(a.seed)
    items = [make_item(rng, a.n_seen, a.n_missed) for _ in range(a.n)]
    layers = sorted({int(m.n_layers * f) for f in map(float, a.layer_fracs.split(","))})

    # story-final token index inside the full prompt
    def story_len_ids(p, var):
        s = p[var]
        return len(m.tok(s, add_special_tokens=False)["input_ids"]) - 1

    # donor activations at the story-final position, for both variants / queries
    def grab(var, q):
        msgs = [prompt(p, var, q) for p in items]
        out = {L: [] for L in layers}
        for p, msg in zip(items, msgs):
            pos = story_len_ids(p, var)
            H = llm.collect_last_hidden(m, [msg], layers)  # [1, nL, hidden] at last pos
            # re-run with full hidden capture at pos: approximate by truncating prompt at pos+1
            s = p[var]
            trunc = s
            H2 = llm.collect_last_hidden(m, [[{"role": "user", "content": trunc}]], layers)
            for li, L in enumerate(layers):
                out[L].append(H2[0, li, :])
        return {L: torch.stack(out[L], 0) for L in layers}

    D = {("v_t", "q_other"): grab("v_t", "q_other")}

    rows = []
    def M(vec_patch=None, L=None, i=None):
        p = items[i]
        lg = None
        if vec_patch is not None:
            pos = story_len_ids(p, "v_b")
            with llm.Patch(m, L, pos, vec_patch):
                lg = m.logits_at([prompt(p, "v_b", "q_other")])["logits"]
        else:
            lg = m.logits_at([prompt(p, "v_b", "q_other")])["logits"]
        return float(lg[0, tid[p["B"]]] - lg[0, tid[p["T"]]])

    base = [M(i=i) for i in range(len(items))]
    print(f"base margin (B-T) congruent receiver: {sum(base)/len(base):+.2f}  acc={sum(1 for x in base if x>0)/len(base):.2f}")
    for L in layers:
        for kind in ("donor_T", "donor_shuffled", "donor_rand"):
            vals = []
            for i in range(len(items)):
                if kind == "donor_T":
                    v = D[("v_t", "q_other")][L][i]
                elif kind == "donor_shuffled":
                    v = D[("v_t", "q_other")][L][(i + 7) % len(items)]
                else:
                    v = torch.randn_like(D[("v_t", "q_other")][L][i])
                vals.append(M(v, L, i))
            mean = sum(vals) / len(vals)
            rows.append(dict(layer=L, kind=kind, mean=mean, delta=mean - sum(base)/len(base),
                             frac_toward_T=sum(1 for i, x in enumerate(vals) if x < base[i]) / len(vals)))
            print(f"  L{L} {kind:15s} M={mean:+.2f} (d={mean-sum(base)/len(base):+.2f}) "
                  f"pulled_toward_T={rows[-1]['frac_toward_T']:.2f}")
    os.makedirs("reports/e5", exist_ok=True)
    json.dump(dict(model=a.model, base=base, rows=rows, layers=layers),
              open(f"reports/e5/{a.model}_s{a.seed}.json", "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
