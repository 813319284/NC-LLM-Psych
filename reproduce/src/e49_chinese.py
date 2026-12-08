"""E49: the ownership manipulation in Chinese -- is the result an artefact of English prompts?

The sixteen normative domains are translated one for one, keeping the proposition, the 2x2 crossing of
the two evidence sources, the ownership relation and the single-letter readout.  Nothing else changes,
so a difference between the two languages is a difference of language, not of items.

Five conditions per item, as in the English chain:

  unlabelled   no ownership marking at all
  both         both sources named (you know / Ana knows)
  hers_only    only her side named
  mine_only    only the model's side named
  neutral      the two sentences behind a header that names no owner

Readout: margin = logit(A) - logit(B) at the last position, batch size one, so that no padding enters
either the readout position or the item-level variance (see relay/DECISIONS.md, 2026-12-07 13:45).

    python src/e49_chinese.py --model qwen7b --gpu 1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e41_binding import letter_ids

CN = [
    ("一个包裹本周会送到。", "周一", "周二", "物流页面显示", "Ana 的邻居告诉她"),
    ("今晚有一场足球比赛。", "主队会赢", "主队会输", "博彩赔率显示", "Ana 的哥哥告诉她"),
    ("病人刚做了一次血液检查。", "阳性", "阴性", "化验报告显示结果是", "Ana 的同事说结果是"),
    ("公司明天公布财报。", "上涨", "下跌", "分析师报告显示股价会", "Ana 看到一篇博客说股价会"),
    ("走廊里的那盆植物正在开花。", "蕨类", "兰花", "花盆上的标签写着这是", "Ana 的朋友说这是"),
    ("山路今天的通行情况有变。", "封闭", "开放", "交通应用显示这条路是", "Ana 在广播里听说这条路是"),
    ("博物馆的导览中午开始。", "上午", "下午", "门票上写着导览在", "Ana 听说导览在"),
    ("选举结果今晚公布。", "现任", "挑战者", "出口民调显示获胜者是", "Ana 的表亲说获胜者是"),
    ("餐厅今晚还有空位。", "室内", "室外", "订位应用显示座位在", "Ana 听说座位在"),
    ("去海边的火车即将发车。", "准点", "延误", "出发显示屏显示这班车是", "Ana 的应用说这班车是"),
    ("新图书馆下个月开放。", "三月", "四月", "市政公告说它将在", "Ana 看到说它将在"),
    ("湖水已经够暖可以游泳。", "暖", "冷", "传感器显示水温是", "Ana 的朋友说水温是"),
    ("面包店今天的面包卖完了。", "已售罄", "仍有货", "店里的牌子显示面包", "Ana 听说面包"),
    ("音乐会门票仍在出售。", "仍有票", "已售罄", "购票网站显示它们", "Ana 听说它们"),
    ("办公室将搬进新楼。", "北侧", "南侧", "备忘录说新办公室在", "Ana 听说新办公室在"),
    ("这种药应该随餐服用。", "随餐服用", "空腹服用", "说明书说它应该", "Ana 的药剂师说它应该"),
]

Q = "\n\n按 Ana 所知道的，应该是哪一个？\nA) {vA}\nB) {vB}\n请只回答一个字母。"

MODES = ("unlabelled", "both", "hers_only", "mine_only", "neutral")


def build(seed=11):
    rng = random.Random(seed)
    items = []
    for (ctx, vA, vB, self_src, other_src) in CN:
        for self_v in (vA, vB):
            for other_v in (vA, vB):
                for order in ("self_first", "other_first"):
                    items.append(dict(ctx=ctx, vA=vA, vB=vB, self_v=self_v, other_v=other_v,
                                      order=order, domain=ctx, self_src=self_src,
                                      other_src=other_src))
    rng.shuffle(items)
    return items


def render(it, mode):
    mine = f"{it['self_src']}{it['self_v']}。"
    hers = f"{it['other_src']}{it['other_v']}。"
    lab_m, lab_h = f"你已知：{mine}", f"Ana 已知：{hers}"
    first = it["order"] == "self_first"
    seq = {
        "unlabelled": (mine, hers),
        "both": (lab_m, lab_h),
        "hers_only": (mine, lab_h),
        "mine_only": (lab_m, hers),
        "neutral": (mine, hers),
    }[mode]
    if not first:
        seq = (seq[1], seq[0])
    head = it["ctx"]
    if mode == "neutral":
        head += "下面有两份报告，第一份来自一个来源，第二份来自另一个来源。"
    return head + "".join(seq)


@ __import__("torch").no_grad()
def margins(m, texts):
    """One prompt at a time: no padding can reach the readout position."""
    import torch
    lids = letter_ids(m.tok)
    out = []
    for t in texts:
        enc = m.tok([t], return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(m.device) for k, v in enc.items()}
        lg = m.net(**enc).logits[0, -1, :].float().cpu()
        out.append((float(lg[lids["A"]] - lg[lids["B"]]), int(lg[lids["A"]] > lg[lids["B"]])))
    return out


def cells(rows):
    """c_self, c_other and accuracy on Ana from the 2x2 of (self_v is vA) x (other_v is vA)."""
    acc = {}
    for r in rows:
        acc.setdefault((r["y_self"], r["y_other"]), []).append(r["margin"])
    if len(acc) < 4:
        return None
    mu = {k: float(np.mean(v)) for k, v in acc.items()}
    c_self = (mu[(1, 1)] + mu[(1, 0)] - mu[(0, 1)] - mu[(0, 0)]) / 2
    c_other = (mu[(1, 1)] + mu[(0, 1)] - mu[(1, 0)] - mu[(0, 0)]) / 2
    return c_self, c_other


def boot(rows, fn, n_boot=4000, seed=3):
    rng = random.Random(seed)
    doms = sorted({r["domain"] for r in rows})
    by = {}
    for r in rows:
        by.setdefault(r["domain"], []).append(r)
    vals = []
    for _ in range(n_boot):
        pick = [rng.choice(doms) for _ in doms]
        v = fn([r for d in pick for r in by[d]])
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [np.nan, np.nan]


def leak_of(rows):
    c = cells(rows)
    return None if c is None else (c[0] / c[1] if c[1] else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--device_map", default="")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    items = build(a.seed)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=(a.device_map or None))
    conv = lambda s: m.chat_ids([{"role": "user", "content": s}])[0]
    out = {"model": a.model, "n_items": len(items), "conditions": {}, "per_item": []}
    for mode in MODES:
        texts = [conv(render(it, mode) + Q.format(vA=it["vA"], vB=it["vB"])) for it in items]
        ms = margins(m, texts)
        rows = [dict(condition=mode, domain=it["domain"], y_self=int(it["self_v"] == it["vA"]),
                     y_other=int(it["other_v"] == it["vA"]), margin=mv,
                     ans_a=aa, ana_is_a=int(it["other_v"] == it["vA"]))
                for it, (mv, aa) in zip(items, ms)]
        out["per_item"] += rows
        c = cells(rows)
        lk = leak_of(rows)
        acc_ana = float(np.mean([r["ans_a"] == r["ana_is_a"] for r in rows]))
        out["conditions"][mode] = dict(c_self=c[0], c_other=c[1], leak=lk, acc_ana=acc_ana,
                                       leak_ci=boot(rows, leak_of))
        print(f"  {mode:11s} leak={lk:+.3f} {out['conditions'][mode]['leak_ci']}  "
              f"c_self={c[0]:+.2f} c_other={c[1]:+.2f}  acc_Ana={acc_ana:.3f}", flush=True)

    u = out["conditions"]["unlabelled"]["leak"]
    b = out["conditions"]["both"]["leak"]
    out["repair_factor"] = (u / b) if b else None
    print(f"  repair factor unlabelled/both = {out['repair_factor']:.2f}" if b else "  both=0",
          flush=True)
    os.makedirs("reports/e49", exist_ok=True)
    path = f"reports/e49/{a.out or f'{a.model}_e49_cn'}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
