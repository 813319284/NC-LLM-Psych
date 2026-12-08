"""E1: belief-attribution law across divergence and model scale."""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import torch, llm, belief

def score(m, items, which):
    ctxs, cons, meta = [], [], []
    for it in items:
        ctx = m.chat_ids([{"role": "user", "content": belief.messages(it, which)}])[0]
        opts = it["options_other"] if which == "other" else [it["true"], it["believed"]]
        for j, opt in enumerate(opts):
            ctxs.append(ctx); cons.append(" " + opt); meta.append((it["idx"], j))
    sc = m.score_continuations(ctxs, cons, batch_size=8)
    out = collections.defaultdict(dict)
    for (idx, j), s in zip(meta, sc):
        out[idx][j] = s["sum_logp"]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3b,qwen7b,qwen14b,qwen32b,mistral7b")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    items = belief.build(n_per_cell=a.n, seed=a.seed)
    os.makedirs("reports/e1", exist_ok=True)
    for key in a.models.split(","):
        dm = "auto" if key == "qwen32b" else None
        m = llm.Model.load(key, device=f"cuda:{a.gpu}", device_map=dm)
        try:
            so, ss = score(m, items, "other"), score(m, items, "self")
            rows = []
            for it in items:
                o, s = so[it["idx"]], ss[it["idx"]]
                rows.append(dict(cell=it["cell"], d=it["d"], n_seen=it["n_seen"],
                                 other_correct=int(o[0] > o[1]), lure=int(o[1] > o[0]),
                                 self_correct=int(s[0] > s[1]),
                                 margin=o[0] - o[1], margin_self=s[0] - s[1]))
            agg = collections.defaultdict(list)
            for r in rows: agg[r["cell"]].append(r)
            print(f"### {key}  n={len(rows)}")
            print(f"{'cell':12s} {'n':>3s} {'other_acc':>9s} {'lure':>6s} {'self_acc':>8s} {'margin':>8s}")
            for c in sorted(agg, key=lambda x: (int(x.split('_')[0][4:]), int(x.split('miss')[1]))):
                rs = agg[c]
                print(f"{c:12s} {len(rs):3d} {sum(x['other_correct'] for x in rs)/len(rs):9.2f} "
                      f"{sum(x['lure'] for x in rs)/len(rs):6.2f} {sum(x['self_correct'] for x in rs)/len(rs):8.2f} "
                      f"{sum(x['margin'] for x in rs)/len(rs):8.2f}")
            json.dump({"model": key, "n": len(rows), "rows": rows},
                      open(f"reports/e1/{key}.json", "w"), indent=1)
        finally:
            m.unload()

if __name__ == "__main__":
    main()
