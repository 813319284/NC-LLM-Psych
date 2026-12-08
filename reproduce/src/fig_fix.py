"""Figure: labelling the evidence sources repairs the leak."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
OUT = "paper/figures"
MODELS = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"]
LABEL = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "qwen14b": "Qwen2.5-14B",
         "qwen32b": "Qwen2.5-32B", "mistral7b": "Mistral-7B", "phi35": "Phi-3.5-mini"}
SHORT = {"qwen3b": "3B", "qwen7b": "7B", "qwen14b": "14B", "qwen32b": "32B",
         "mistral7b": "M", "phi35": "Phi"}
COL = {"qwen3b": "#9ecae1", "qwen7b": "#4292c6", "qwen14b": "#2171b5",
       "qwen32b": "#08306b", "mistral7b": "#e6550d", "phi35": "#31a354"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 330, "savefig.bbox": "tight", "pdf.fonttype": 42})
d = {}
for f in glob.glob("reports/e24/*.json"):
    j = json.load(open(f))
    d[j["A_stats"] and os.path.basename(f)[:-5]] = j
ms = [m for m in MODELS if m in d]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
w = 0.13
conds = ["A", "E", "B", "F"]
names = ["as written", "neutral\nheaders", "ownership\nlabels", "labels\nswapped"]
for k, m in enumerate(ms):
    vals = [d[m][c + "_stats"]["k_self"] / d[m][c + "_stats"]["k_ana"] if abs(d[m][c + "_stats"]["k_ana"]) > 1e-6 else 0
            for c in conds]
    ax.bar(np.arange(4) + (k - 2.5) * w, vals, w, color=COL[m], edgecolor="white", linewidth=0.3, label=LABEL[m])
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=6.6)
ax.set_ylabel(r"leak $k_\mathrm{self}/k_\mathrm{Ana}$")
ax.set_title("a   One line of structure", fontsize=8.2, loc="left")
handles, labels = ax.get_legend_handles_labels()
ax = axes[1]
accs = {c: [d[m][c + "_stats"]["acc"] for m in ms] for c in conds}
for c, col, off in (("A", "#bdbdbd", -0.18), ("B", "#2171b5", 0.18)):
    ax.bar(np.arange(len(ms)) + off, [d[m][c + "_stats"]["acc"] for m in ms], 0.34,
           color=col, edgecolor="white", linewidth=0.3, label=("as written" if c == "A" else "sources labelled"))
ax.set_ylim(0.5, 1.02)
ax.set_xticks(range(len(ms))); ax.set_xticklabels([SHORT[m] for m in ms], fontsize=6.8)
ax.set_ylabel("accuracy on the agent's belief")
ax.set_title("b   ...and accuracy follows", fontsize=8.2, loc="left")
ax.legend(fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=6.2, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.savefig(f"{OUT}/fig6_fix.pdf"); fig.savefig(f"{OUT}/fig6_fix.png")
print("ok", {m: round(d[m]["A_stats"]["k_self"] / d[m]["A_stats"]["k_ana"], 2) for m in ms})
