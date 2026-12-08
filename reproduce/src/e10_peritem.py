"""E10: item-level anchor measure and its relation to behaviour.

Per item i and layer L:
  ds_i = h_self(v_t,i) - h_self(v_b,i)            (this item's self-belief contrast)
  do_i = h_other(v_t,i) - h_other(v_b,i)
  lam_i = <do_i, ds_i> / |ds_i|^2                 (item transfer coefficient)
  r_i   = <h_other(v_t,i), ds_i/|ds_i|>           (absolute self-anchor level in the other readout)
Behaviour: margin_i = logit(B) - logit(T) ; error = margin<0
Reports Spearman(lam_i, margin_i), AUC(r_i -> error), per layer.
"""
import argparse, json, os, random, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
import llm
from belief import CONTAINERS
from e4 import first_token_ids, make_item, prompt
from scipy import stats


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
    layers = list(range(2, m.n_layers - 1, max(1, m.n_layers // 12))) + [m.n_layers - 1]

    marg = []
    for p in items:
        lg = m.logits_at([prompt(p, "v_t", "q_other")])["logits"]
        marg.append(float(lg[0, tid[p["B"]]] - lg[0, tid[p["T"]]]))
    marg = np.array(marg)
    err = (marg < 0).astype(int)

    H = {}
    for var in ("v_t", "v_b"):
        for q in ("q_other", "q_self"):
            H[f"{var}_{q}"] = llm.collect_last_hidden(m, [prompt(it, var, q) for it in items], layers)

    rows = []
    for li, L in enumerate(layers):
        ds = H["v_t_q_self"][:, li, :] - H["v_b_q_self"][:, li, :]
        do = H["v_t_q_other"][:, li, :] - H["v_b_q_other"][:, li, :]
        dn = ds / ds.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        lam = ((do * ds).sum(-1) / (ds * ds).sum(-1).clamp_min(1e-6)).numpy()
        h = H["v_t_q_other"][:, li, :]
        r = (h * dn).sum(-1).numpy() / h.norm(dim=-1).numpy().clip(1e-6)
        r_self = (H["v_t_q_self"][:, li, :] * dn).sum(-1).numpy() / H["v_t_q_self"][:, li, :].norm(dim=-1).numpy().clip(1e-6)
        rho, p = stats.spearmanr(lam, marg)
        auc = roc(r, err)
        rows.append(dict(layer=L, lam_mean=float(lam.mean()), rho=float(rho), p=float(p),
                         auc_r=auc, r_mean=float(r.mean()), r_self_mean=float(r_self.mean())))
        print(f"  L{L:02d} lam={rows[-1]['lam_mean']:+.3f}  rho(lam,margin)={rho:+.3f}(p={p:.3f})  "
              f"AUC(r,err)={auc:.3f}  r={rows[-1]['r_mean']:+.3f} r_self={rows[-1]['r_self_mean']:+.3f}")
    print(f"base acc={1-err.mean():.3f} n={len(items)}")
    os.makedirs("reports/e10", exist_ok=True)
    tag = a.out or f"{a.model}_s{a.seed}"
    json.dump(dict(model=a.model, n=len(items), base_acc=float(1 - err.mean()), rows=rows,
                   margins=marg.tolist()), open(f"reports/e10/{tag}.json", "w"), indent=1)
    print("saved reports/e10/%s.json" % tag)


def roc(score, y):
    s = np.asarray(score); yy = np.asarray(y)
    pos, neg = s[yy == 1], s[yy == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


if __name__ == "__main__":
    main()
