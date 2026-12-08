"""Figure: the source leak changes a pedagogical action."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
OUT = "paper/figures"
MODELS = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"]
LABEL = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "qwen14b": "Qwen2.5-14B",
         "qwen32b": "Qwen2.5-32B", "mistral7b": "Mistral-7B", "phi35": "Phi-3.5-mini"}
SHORT = {"qwen3b": "3B", "qwen7b": "7B", "qwen14b": "14B", "qwen32b": "32B", "mistral7b": "M", "phi35": "Phi"}
COL = {"qwen3b": "#9ecae1", "qwen7b": "#4292c6", "qwen14b": "#2171b5",
       "qwen32b": "#08306b", "mistral7b": "#e6550d", "phi35": "#31a354"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 330, "savefig.bbox": "tight", "pdf.fonttype": 42})
d = {}
# canonical artefact per model only: reports/e21 also holds the *_lab derived files, and a glob
# keyed by model would let one silently overwrite the other
for _m in MODELS:
    _f = f"reports/e21/{_m}.json"
    if not os.path.exists(_f):
        continue
    d[_m] = json.load(open(_f))
ms = [m for m in MODELS if m in d]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
cells = ["knows1_priv1", "knows1_priv0", "knows0_priv1", "knows0_priv0"]
names = ["knows C\nC common", "knows C\nC rare", "lacks C\nC common", "lacks C\nC rare"]
w = 0.16
for k, m in enumerate(ms):
    ax.bar(np.arange(4) + (k - 2) * w, [d[m]["cells"][c] for c in cells], w, color=COL[m],
           edgecolor="white", linewidth=0.3, label=LABEL[m])
ax.axhline(0, color="k", lw=0.5)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=5.2)
ax.set_ylabel("log-odds of explaining it first")
ax.set_title("a   Pedagogical choice", fontsize=7.2, loc="left")
handles, labels = ax.get_legend_handles_labels()
ax = axes[1]
vals = [abs(d[m]["k_private"] / d[m]["k_learner"]) for m in ms]
ax.bar(range(len(ms)), [min(v, 7) for v in vals], 0.6, color=[COL[m] for m in ms], edgecolor="white")
for i, v in enumerate(vals):
    ax.text(i, min(v, 7) + 0.12, f"{v:.2f}", ha="center", fontsize=5.2)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylim(0, 7.2)
ax.set_xticks(range(len(ms))); ax.set_xticklabels([SHORT[m] for m in ms], fontsize=5.8)
ax.set_ylabel(r"$|k_\mathrm{private}/k_\mathrm{learner}|$")
ax.set_title("b   Irrelevant evidence in the action", fontsize=7.2, loc="left")
fig.tight_layout(rect=(0, 0, 1, 0.90))
fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=5.8, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.savefig(f"{OUT}/fig7_pedagogy.pdf"); fig.savefig(f"{OUT}/fig7_pedagogy.png")
print("ok")
