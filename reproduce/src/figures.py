"""Build paper figures from reports/. Real data only."""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_final as A

OUT = "paper/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 160, "savefig.dpi": 330,
    "savefig.bbox": "tight", "legend.frameon": False, "pdf.fonttype": 42,
})

MODELS = ["qwen3b", "qwen7b", "qwen14b", "qwen32b", "mistral7b", "phi35"]
LABEL = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "qwen14b": "Qwen2.5-14B",
         "qwen32b": "Qwen2.5-32B", "mistral7b": "Mistral-7B", "phi35": "Phi-3.5-mini"}
COL = {"qwen3b": "#c6dbef", "qwen7b": "#6baed6", "qwen14b": "#2171b5",
       "qwen32b": "#08306b", "mistral7b": "#e6550d", "phi35": "#31a354"}


def load14():
    out = {}
    for f in glob.glob("reports/e14/*_cb.json"):
        d = json.load(open(f))
        if len(d.get("per_item", [])) < 100:
            continue
        out[d["model"]] = d
    return out


def fig1():
    d = load14()
    ms = [m for m in MODELS if m in d]
    fig = plt.figure(figsize=(7.2, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.05], wspace=0.62)

    # (a) four cells
    ax = fig.add_subplot(gs[0, 0])
    cells = [(1, 1), (1, 0), (0, 1), (0, 0)]
    names = ["own=A\nAna=A", "own=A\nAna=B", "own=B\nAna=A", "own=B\nAna=B"]
    w = 0.16
    for k, m in enumerate(ms):
        rec = d[m]["per_item"]
        c, _, _ = A.effects(rec)
        ax.bar(np.arange(4) + (k - 2) * w, [c[x] for x in cells], w, color=COL[m],
               label=LABEL[m], edgecolor="white", linewidth=0.35)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=5.8)
    ax.set_ylabel("log-odds that Ana believes A")
    ax.set_title("a   Belief attribution", fontsize=7.2, loc="left")
    ax.legend(fontsize=5.0, loc="lower left", handlelength=0.8, borderpad=0.2)

    # (b) competence vs contamination
    ax = fig.add_subplot(gs[0, 1])
    for m in ms:
        rec = d[m]["per_item"]
        _, comp, cont = A.effects(rec)
        ax.scatter(comp, cont, s=26, color=COL[m], edgecolor="k", linewidth=0.35, zorder=3)
        ax.annotate(LABEL[m].replace("Qwen2.5-", "Q"), (comp, cont), fontsize=5.0,
                    xytext=(3, 2.5), textcoords="offset points")
    # range and axes follow the data: 32B and Phi sit above 30 logits of competence effect
    xs = [A.effects(d[m]["per_item"])[1] for m in ms]
    ys = [A.effects(d[m]["per_item"])[2] for m in ms]
    top = max(max(xs), max(ys)) * 1.08
    lim = [0, top]
    ax.plot(lim, lim, "k--", lw=0.5)
    ax.plot(lim, [0.6 * v for v in lim], ":", color="grey", lw=0.8)
    ax.text(0.72 * top, 0.44 * top, "0.6", fontsize=5.0, color="grey", rotation=33)
    ax.set_xlim(*lim); ax.set_ylim(0, top)
    ax.set_xlabel("competence effect (logits)")
    ax.set_ylabel("contamination effect (logits)")
    ax.set_title("b   Own vs other evidence", fontsize=7.2, loc="left")

    # (c) per-cell accuracy vs margin
    ax = fig.add_subplot(gs[0, 2])
    accs, margs = [], []
    for x in cells:
        a_cell, m_cell = [], []
        for m in ms:
            rec = [r for r in d[m]["per_item"] if (r["y_self"], r["y_other"]) == x]
            if not rec:
                continue
            correct = 1 if x[1] == 1 else -1
            a_cell.append(np.mean([1 if np.sign(r["other_m"]) == correct else 0 for r in rec]))
            m_cell.append(np.mean([r["other_m"] for r in rec]))
        accs.append(np.mean(a_cell)); margs.append(np.mean(m_cell))
    xs = np.arange(4)
    ax.bar(xs, margs, 0.6, color="#9ecae1", edgecolor="white")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("mean margin (logits)")
    ax.set_xticks(xs); ax.set_xticklabels(["A/A\nagree", "A/B\nconflict", "B/A\nconflict", "B/B\nagree"], fontsize=5.6)
    ax2 = ax.twinx()
    ax2.plot(xs, accs, "o-", color="#08306b", ms=3.2, lw=0.9)
    ax2.set_ylim(0.4, 1.05); ax2.set_ylabel("accuracy", fontsize=6)
    ax2.spines["right"].set_visible(True)
    ax.set_title("c   Conflict cells", fontsize=7.2, loc="left")
    fig.savefig(f"{OUT}/fig1_contamination.pdf"); fig.savefig(f"{OUT}/fig1_contamination.png")
    print("fig1 ok")


def fig2():
    d = load14()
    ms = [m for m in MODELS if m in d]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for i, m in enumerate(ms):
        pd = A.per_domain(d[m]["per_item"])
        vals = [v["ratio"] for v in pd.values() if v["ratio"] is not None]
        xs = np.random.RandomState(0).normal(i, 0.055, len(vals))
        ax.scatter(xs, vals, s=7, color=COL[m], alpha=0.85, edgecolor="none")
        ax.plot([i - 0.22, i + 0.22], [np.median(vals)] * 2, color="k", lw=1.0)
    ax.axhline(0, color="grey", lw=0.5, ls=":")
    ax.axhline(1, color="grey", lw=0.5, ls=":")
    ax.set_xticks(range(len(ms)))
    ax.set_xticklabels([LABEL[m].replace("Qwen2.5-", "Q") for m in ms], fontsize=5.8, rotation=20)
    ax.set_ylabel("contamination ratio per domain")
    ax.set_title("Domain-by-domain", fontsize=7.2, loc="left")
    fig.savefig(f"{OUT}/fig2_perdomain.pdf"); fig.savefig(f"{OUT}/fig2_perdomain.png")
    print("fig2 ok")


def fig3():
    files = sorted(glob.glob("reports/e9/*_ns3nm3.json"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for f in files:
        d = json.load(open(f)); m = d["model"]
        rows = [r for r in d["rows"] if r["lam"] != 0]
        lmax = max(x["layer"] for x in d["rows"]) or 1
        ax.plot([r["layer"] / lmax for r in rows], [r["lam"] for r in rows], "-o", ms=2.0, lw=1.0,
                color=COL.get(m, "grey"), label=LABEL.get(m, m))
    ax.set_xlabel("relative depth"); ax.set_ylabel(r"self-anchor transfer $\lambda$")
    ax.set_ylim(0, 0.9); ax.legend(fontsize=5.4, loc="lower left")
    fig.savefig(f"{OUT}/fig3_layers.pdf"); fig.savefig(f"{OUT}/fig3_layers.png")
    print("fig3 ok")


def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    e7 = sorted(glob.glob("reports/e7/*.json"))
    ax = axes[0]
    if e7:
        d = json.load(open(e7[-1]))
        layers = d["layers"]
        rows = [r for r in d["rows"] if r["layer"] == layers[-1]]
        for donor, c, lab in (("self_i", "#08519c", "own-belief direction"),
                              ("self_j", "#6baed6", "another item's direction"),
                              ("world", "#969696", "world-fact direction"),
                              ("random", "#d9d9d9", "random")):
            rr = sorted([r for r in rows if r["donor"] == donor], key=lambda r: r["alpha"])
            if rr:
                ax.plot([r["alpha"] for r in rr], [r["d_Ti"] for r in rr], "-o", ms=2.6, lw=1.0,
                        color=c, label=lab)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel(r"injection strength $\alpha$")
        ax.set_ylabel(r"$\Delta$ logit of own-belief option")
        ax.set_title("a   Injecting the self direction", fontsize=7.2, loc="left")
        ax.legend(fontsize=4.8)
    ax = axes[1]
    e16 = glob.glob("reports/e16/*.json")
    if e16:
        d = json.load(open(e16[-1])); base = d["base"]
        lay = [r["layer"] for r in d["rows"] if r["cond"] == "span_self"]
        cont = [r["cont"] for r in d["rows"] if r["cond"] == "span_self"]
        ctrl = [r["cont"] for r in d["rows"] if r["cond"] == "span_other"]
        ax.plot(lay, cont, "-o", ms=2.6, color="#08519c", label="ablate self-evidence span")
        ax.plot(lay, ctrl, "-o", ms=2.6, color="#d9d9d9", label="same ablation, other span")
        ax.axhline(base["cont"], ls="--", color="k", lw=0.6, label="no intervention")
        ax.set_xlabel("layer"); ax.set_ylabel("contamination (logits)")
        ax.set_title("b   Removing it", fontsize=7.2, loc="left")
        ax.legend(fontsize=4.8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_interventions.pdf"); fig.savefig(f"{OUT}/fig4_interventions.png")
    print("fig4 ok")




def fig_fb():
    """Classical false-belief figure."""
    files = sorted(glob.glob("reports/e1/*.json"))
    if not files:
        return
    data = {}
    for f in files:
        d = json.load(open(f)); data[d["model"]] = d["rows"]
    ms = [m for m in MODELS if m in data]
    # only the divergent cells: with divergence 0 the agent's belief equals the true location, so the
    # two options are the same string and the "lure" carries no information about the model
    cells = sorted({r["cell"] for r in data[ms[0]] if int(r["cell"].split("miss")[1]) >= 1},
                   key=lambda c: (int(c.split("_")[0][4:]), int(c.split("miss")[1])))
    fig, axes = plt.subplots(1, 1, figsize=(4.6, 2.5))
    ax = axes
    M = np.zeros((len(ms), len(cells)))
    for i, m in enumerate(ms):
        for j, c in enumerate(cells):
            rs = [r for r in data[m] if r["cell"] == c]
            M[i, j] = np.mean([r["lure"] for r in rs]) if rs else np.nan
    im = ax.imshow(M, cmap="Reds", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([LABEL[m] for m in ms], fontsize=5.8)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([c.replace("_", " ") for c in cells], rotation=45, ha="right", fontsize=5.0)
    for i in range(len(ms)):
        for j in range(len(cells)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=4.4,
                        color="white" if M[i, j] > 0.55 else "k")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.ax.tick_params(labelsize=4.5)
    ax.set_title("Egocentric lure rate", fontsize=7.2, loc="left")
    fig.tight_layout()
    # the heatmap is the only raster content in the manuscript; the effective resolution of an
    # imshow at text width is set by savefig dpi, and 330 gave 235 ppi, below the 300 dpi floor
    fig.savefig(f"{OUT}/fig2_falsebelief.pdf", dpi=460)
    fig.savefig(f"{OUT}/fig2_falsebelief.png", dpi=460)
    print("falsebelief ok")

if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig_fb()
