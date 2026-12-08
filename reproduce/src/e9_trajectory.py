"""E9: layer-wise trajectory of the self-anchor component and its link to behaviour.

For each layer L:
  w_L      : global self-belief axis = mean_i [h_self(v_t_i) - h_self(v_b_i)]
  s_i(L)   : projection of the OTHER-query state (v_t) onto w_L, z-scored within layer
  lambda_L : <d_other, d_self>/|d_self|^2   (aggregate transfer coefficient)
  auc      : how well s_i(L) predicts an egocentric error (margin < 0)
Cross-fitted: w_L is built on half the items, s is measured on the other half.
"""
import argparse, json, os, random, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
import llm
from belief import CONTAINERS
from e4 import first_token_ids, make_item, prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n_seen", type=int, default=2)
    ap.add_argument("--n_missed", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    tid = first_token_ids(m.tok, CONTAINERS)
    rng = random.Random(a.seed)
    items = [make_item(rng, a.n_seen, a.n_missed) for _ in range(a.n)]
    layers = list(range(0, m.n_layers, max(1, m.n_layers // 14))) + [m.n_layers - 1]

    def margin_all():
        out = []
        for p in items:
            lg = m.logits_at([prompt(p, "v_t", "q_other")])["logits"]
            out.append(float(lg[0, tid[p["B"]]] - lg[0, tid[p["T"]]]))
        return torch.tensor(out)

    marg = margin_all()
    H = {}
    for var in ("v_t", "v_b"):
        for q in ("q_other", "q_self"):
            H[f"{var}_{q}"] = llm.collect_last_hidden(m, [prompt(it, var, q) for it in items], layers)

    n = len(items)
    half = n // 2
    idx = list(range(n)); rng.shuffle(idx)
    A, B = idx[:half], idx[half:]
    rows = []
    def auc(score, y):
        # y=1 error ; rank-based AUC
        s = np.asarray(score); yy = np.asarray(y)
        pos, neg = s[yy == 1], s[yy == 0]
        if len(pos) == 0 or len(neg) == 0: return float("nan")
        return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))
    for li, L in enumerate(layers):
        ds_all = H["v_t_q_self"][:, li, :] - H["v_b_q_self"][:, li, :]
        do_all = H["v_t_q_other"][:, li, :] - H["v_b_q_other"][:, li, :]
        lam = float(((do_all * ds_all).sum(-1) / (ds_all * ds_all).sum(-1).clamp_min(1e-6)).mean())
        cos = float(torch.nn.functional.cosine_similarity(do_all, ds_all, dim=-1).mean())
        # cross-fitted global axis
        wA = ds_all[A].mean(0)
        wB = ds_all[B].mean(0)
        s = torch.zeros(n)
        s[B] = H["v_t_q_other"][B, li, :] @ wA / wA.norm()
        s[A] = H["v_t_q_other"][A, li, :] @ wB / wB.norm()
        s_self = torch.zeros(n)
        s_self[B] = H["v_t_q_self"][B, li, :] @ wA / wA.norm()
        s_self[A] = H["v_t_q_self"][A, li, :] @ wB / wB.norm()
        err = (marg < 0).float().numpy()
        rows.append(dict(layer=L, lam=lam, cos=cos,
                         auc_other=auc(s.numpy(), err), auc_self=auc(s_self.numpy(), err),
                         rel_comp=float((s / s_self.clamp_min(1e-6)).mean())))
        print(f"  L{L:02d} lam={lam:+.3f} cos={cos:+.3f} | AUC(other-state)={rows[-1]['auc_other']:.3f} "
              f"AUC(self-state)={rows[-1]['auc_self']:.3f} rel={rows[-1]['rel_comp']:+.3f}")
    base_acc = float((marg > 0).float().mean())
    print(f"base other-acc={base_acc:.3f} n={n}")
    os.makedirs("reports/e9", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=n, base_acc=base_acc, rows=rows, layers=layers),
              open(f"reports/e9/{tag}.json", "w"), indent=1)
    print("saved reports/e9/%s.json" % tag)


if __name__ == "__main__":
    main()
