"""Figure: the repair in a second language, and the leak in a second action class.

(a) Chinese items: leak with no label (filled) and with both sources named (open), 95% bootstrap
    intervals over the sixteen domains, for the six checkpoints.
(b) The second action task: the coefficient on the operator's record (filled) and on the private base
    rate the instructions exclude (open), same intervals.

Values come from reports/e49/*.json and reports/e51/summary.json only.
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "paper/figures"
MODELS = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"]
LABEL = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "qwen14b": "Qwen2.5-14B",
         "qwen32b": "Qwen2.5-32B", "mistral7b": "Mistral-7B", "phi35": "Phi-3.5-mini"}
COL = {"qwen3b": "#9ecae1", "qwen7b": "#4292c6", "qwen14b": "#2171b5",
       "qwen32b": "#08306b", "mistral7b": "#e6550d", "phi35": "#31a354"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 330, "savefig.bbox": "tight", "pdf.fonttype": 42})

cn = {}
for f in glob.glob("reports/e49/*_e49_cn.json"):
    d = json.load(open(f))
    cn[d["model"]] = d["conditions"]
tri = json.load(open("reports/e51/summary.json"))
ms = [m for m in MODELS if m in cn and m in tri]

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9),
                         gridspec_kw={"width_ratios": [1, 1], "wspace": 0.62})

# ---- (a) Chinese: unlabelled against both named
ax = axes[0]
y = np.arange(len(ms))[::-1]
for i, m in enumerate(ms):
    u, b = cn[m]["unlabelled"], cn[m]["both"]
    ax.plot([u["leak_ci"][0], u["leak_ci"][1]], [y[i] + 0.12] * 2, color=COL[m], lw=0.9, alpha=0.55)
    ax.plot([b["leak_ci"][0], b["leak_ci"][1]], [y[i] - 0.12] * 2, color=COL[m], lw=0.9, alpha=0.55)
    ax.plot(u["leak"], y[i] + 0.12, "o", ms=3.6, color=COL[m], zorder=5)
    ax.plot(b["leak"], y[i] - 0.12, "o", ms=3.6, mfc="white", mec=COL[m], mew=0.9, zorder=5)
    ax.text(1.88, y[i], f"{u['leak'] / b['leak']:.0f}×" if b["leak"] > 0.001 else "—",
            fontsize=5.6, va="center", ha="right", color="#333333")
ax.axvline(0, color="k", lw=0.5)
ax.axhline(len(ms) - 0.5, color="k", lw=0.4, alpha=0.4)
ax.set_yticks(y)
ax.set_yticklabels([LABEL[m] for m in ms], fontsize=5.8)
ax.set_xlim(-0.30, 1.95)
ax.set_xlabel("leak  $k_{\\mathrm{self}}/k_{\\mathrm{Ana}}$  (Chinese items)")
ax.set_title("a   The repair in a second language", fontsize=7.2, loc="left")
ax.text(1.88, len(ms) - 0.35, "ratio", fontsize=5.2, va="center", ha="right", style="italic",
        color="#333333")

# ---- (b) second action: record vs private coefficient
ax = axes[1]
for i, m in enumerate(ms):
    r, p = tri[m], tri[m]
    ax.plot([r["c_record_ci"][0], r["c_record_ci"][1]], [y[i] + 0.12] * 2, color=COL[m], lw=0.9, alpha=0.55)
    ax.plot([p["c_private_ci"][0], p["c_private_ci"][1]], [y[i] - 0.12] * 2, color=COL[m], lw=0.9, alpha=0.55)
    ax.plot(r["c_record"], y[i] + 0.12, "o", ms=3.6, color=COL[m], zorder=5)
    ax.plot(p["c_private"], y[i] - 0.12, "o", ms=3.6, mfc="white", mec=COL[m], mew=0.9, zorder=5)
    ax.text(47, y[i], f"{p['c_private'] / r['c_record']:.2f}", fontsize=5.6, va="center",
            ha="right", color="#333333")
ax.axvline(0, color="k", lw=0.5)
ax.set_yticks(y)
ax.set_yticklabels([LABEL[m] for m in ms], fontsize=5.8)
ax.set_xlim(-4, 48)
ax.set_xlabel("coefficient (logits), second action task")
ax.set_title("b   A second action class", fontsize=7.2, loc="left")
ax.text(47, len(ms) - 0.35, "ratio", fontsize=5.2, va="center", ha="right", style="italic",
        color="#333333")

os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig9_second.{ext}"))
print("wrote", os.path.join(OUT, "fig9_second.pdf"))
