"""Figure: normative source-isolation test."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "paper/figures"
MODELS = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b"]
LABEL = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "qwen14b": "Qwen2.5-14B",
         "qwen32b": "Qwen2.5-32B", "mistral7b": "Mistral-7B"}
COL = {"qwen3b": "#c6dbef", "qwen7b": "#6baed6", "qwen14b": "#2171b5",
       "qwen32b": "#08306b", "mistral7b": "#e6550d"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 330, "savefig.bbox": "tight", "pdf.fonttype": 42})

d = {}
for f in glob.glob("reports/e18/*.json"):
    j = json.load(open(f)); d[j["model"]] = j["rows"]
ms = [m for m in MODELS if m in d]

fig = plt.figure(figsize=(7.2, 2.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.45)

# (a) cells at r=0.8 for the Ana question
ax = fig.add_subplot(gs[0, 0])
cells = ["AA", "AB", "BA", "BB"]
names = ["own A\nAna A", "own A\nAna B", "own B\nAna A", "own B\nAna B"]
w = 0.16
for k, m in enumerate(ms):
    row = [r for r in d[m] if abs(r["r"] - 0.8) < 1e-6 and r["q"] == "ana"][0]
    ax.bar(np.arange(4) + (k - 2) * w, [row["cells"][c] for c in cells], w, color=COL[m],
           label=LABEL[m], edgecolor="white", linewidth=0.35)
ax.axhline(0, color="k", lw=0.5)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=5.6)
ax.set_ylabel(r"log-odds that Ana believes A")
ax.set_title("a   Normative test: what Ana believes", fontsize=7.2, loc="left")
ax.legend(fontsize=4.6, loc="lower left", handlelength=0.8, borderpad=0.2, ncol=2, columnspacing=0.6)

# (b) contamination ratio in the normative test
ax = fig.add_subplot(gs[0, 1])
ratios, labels = [], []
for m in ms:
    row = [r for r in d[m] if abs(r["r"] - 0.8) < 1e-6 and r["q"] == "ana"][0]
    r_ = row["k_self"] / row["k_ana"] if row["k_ana"] > 0.5 else np.nan
    ratios.append(r_); labels.append(m)
xs = np.arange(len(ms))
vals = [0 if np.isnan(x) else min(x, 1.0) for x in ratios]
ax.bar(xs, vals, 0.6, color=[COL[m] for m in ms], edgecolor="white")
for i, x in enumerate(ratios):
    ax.text(i, (0 if np.isnan(x) else min(x, 1.0)) + 0.03,
            "n/a" if np.isnan(x) else f"{x:.2f}", ha="center", fontsize=5.2)
ax.set_ylim(0, 1.05)
ax.set_xticks(xs); ax.set_xticklabels([LABEL[m].replace("Qwen2.5-", "Q") for m in ms], rotation=25, fontsize=5.4)
ax.set_ylabel(r"$k_{self}/k_{Ana}$")
ax.set_title("b   Leak relative to the agent", fontsize=7.2, loc="left")

# (c) world question: weight on own evidence
ax = fig.add_subplot(gs[0, 2])
ws = []
for m in ms:
    row = [r for r in d[m] if abs(r["r"] - 0.8) < 1e-6 and r["q"] == "world"][0]
    tot = abs(row["k_self"]) + abs(row["k_ana"])
    ws.append(abs(row["k_self"]) / tot if tot > 1e-6 else np.nan)
ax.bar(range(len(ms)), ws, 0.6, color=[COL[m] for m in ms], edgecolor="white")
ax.axhline(0.5, color="k", ls="--", lw=0.7)
ax.text(0.1, 0.52, "normative 0.5", fontsize=5.2)
ax.set_ylim(0, 1)
ax.set_xticks(range(len(ms)))
ax.set_xticklabels([LABEL[m].replace("Qwen2.5-", "Q") for m in ms], rotation=25, fontsize=5.4)
ax.set_ylabel("share of weight on own evidence")
ax.set_title("c   The same bias in world judgements", fontsize=7.2, loc="left")
fig.savefig(f"{OUT}/fig5_sensor.pdf"); fig.savefig(f"{OUT}/fig5_sensor.png")
print("ok", [round(w, 2) for w in ws])
