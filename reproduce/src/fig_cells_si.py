"""Supplementary figure: the four cells of the normative design (moved out of Figure 1 when the
main figure took a teaser panel).

Same data and same drawing as the original panel (a) of fig_main.py: log-odds that the model reports
Ana as believing A, for each combination of the model's own reading and Ana's reading.

    python src/fig_cells_si.py
"""
from __future__ import annotations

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
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 330, "savefig.bbox": "tight", "pdf.fonttype": 42})

sen = {}
for m in MODELS:
    p = f"reports/e18b/{m}.json"
    if os.path.exists(p):
        j = json.load(open(p))
        sen[j["model"]] = j["out"]["ana"]["cells"]

cells = ["AA", "AB", "BA", "BB"]
fig, ax = plt.subplots(figsize=(4.6, 2.6))
w = 0.16
sm = [m for m in MODELS if m in sen]
for k, m in enumerate(sm):
    ax.bar(np.arange(4) + (k - 2) * w, [sen[m][c] for c in cells], w, color=COL[m],
           edgecolor="white", linewidth=0.3, label=LABEL[m])
ax.axhline(0, color="k", lw=0.5)
ax.set_xticks(range(4))
ax.set_xticklabels(["A/A", "A/B", "B/A", "B/B"], fontsize=7)
ax.set_xlabel("model's reading / Ana's reading", fontsize=7.5)
ax.set_ylabel("log-odds that Ana believes A", fontsize=7.5)
ax.legend(fontsize=6.2, ncol=2, frameon=False, loc="upper left", handlelength=1.0)
fig.savefig(f"{OUT}/fig1_cells.pdf")
fig.savefig(f"{OUT}/fig1_cells.png")
print("cells figure ok")
