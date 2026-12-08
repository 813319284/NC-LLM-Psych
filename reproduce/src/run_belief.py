"""Pilot: does a model track other-beliefs, and does it show egocentric leakage?"""
import argparse, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import torch
import llm, tasks_belief as tb

def score_options(m, items, qkey="q_other", n_ctx=1):
    ctxs, cons, meta = [], [], []
    for it in items:
        msgs = tb.to_messages(it, which=("other" if qkey == "q_other" else "self"))
        ctx = m.chat_ids(msgs)[0]
        for j, opt in enumerate(it["options"]):
            ctxs.append(ctx); cons.append(" " + opt); meta.append((it["idx"], j))
    sc = m.score_continuations(ctxs, cons, batch_size=8)
    out = {}
    for (idx, j), s in zip(meta, sc):
        out.setdefault(idx, {})[j] = s
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=a.device)
    items = tb.build_battery(n_per_cell=a.n, seed=11)
    res_o = score_options(m, items, "q_other")
    res_s = score_options(m, items, "q_self")
    rows = []
    for it in items:
        o = res_o[it["idx"]]; s = res_s[it["idx"]]
        # option 0 = other-correct (believed), option 1 = egocentric (true location)
        pick_o = 0 if o[0]["sum_logp"] > o[1]["sum_logp"] else 1
        pick_s = 0 if s[0]["sum_logp"] > s[1]["sum_logp"] else 1
        rows.append(dict(cell=it["cell"], divergence=it["divergence"],
                         other_correct=int(pick_o == 0), egocentric=int(pick_o == 1),
                         self_correct=int(pick_s == 1),
                         margin_o=o[0]["sum_logp"] - o[1]["sum_logp"],
                         margin_s=s[1]["sum_logp"] - s[0]["sum_logp"]))
    import collections
    agg = collections.defaultdict(list)
    for r in rows: agg[r["cell"]].append(r)
    print("model", a.model)
    print(f"{'cell':12s} {'n':>3s} {'other_acc':>9s} {'ego_err':>8s} {'self_acc':>8s} {'margin_o':>9s}")
    for c, rs in agg.items():
        print(f"{c:12s} {len(rs):3d} {sum(x['other_correct'] for x in rs)/len(rs):9.2f} "
              f"{sum(x['egocentric'] for x in rs)/len(rs):8.2f} {sum(x['self_correct'] for x in rs)/len(rs):8.2f} "
              f"{sum(x['margin_o'] for x in rs)/len(rs):9.2f}")
    tot = sum(r['other_correct'] for r in rows)/len(rows)
    print(f"OVERALL other_acc={tot:.3f} n={len(rows)}")
    os.makedirs("reports/pilot", exist_ok=True)
    with open(f"reports/pilot/belief_{a.model}.json", "w") as f:
        json.dump({"model": a.model, "rows": rows}, f, indent=1)

if __name__ == "__main__":
    main()
