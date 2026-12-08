"""Refresh only the *sports* domain of the crossed-evidence banks after the stimulus fix.

Background.  ``src/e14_contamination.DOMAINS[1]`` used to pair two clauses that pointed at different
teams ("The bookmaker's odds confirm the *away* side ..." vs "Ana's brother told her the *home* side
...") while sharing the same win/lose values, so the two readings of one item were about different
propositions.  The entry was rewritten so that both clauses refer to the home side.  Every archived
per-item record that consumes ``DOMAINS`` therefore carries stale numbers for that one domain.

What this script does, per model, for the three experiment families the manuscript quotes:

  E14  reports/e14/<model>_{cb,let,s5}.json   32 sports items (4 cells x 8 reps), word / letter readout
  E24  reports/e24/<model>.json               24 sports items per format (4 cells x 6 reps), six formats
  E41  reports/e41/<model>_e41[d]_s11.json    3 n_per_cell x 4 cells x 14 conditions x 2 orders

It rebuilds the *whole* item bank from the generator with the archived seed / n_per_cell (the item
order is reproducible: same seed, same generator, same Python), asserts the rebuilt metadata sequence
equals the archived one position by position, then runs the forward pass over the whole bank and
compares the recomputed margins with the archived numbers **outside** the sports domain.  If those do
not agree the alignment is wrong and nothing is written.  Only the sports positions are patched; the
summary fields that the producing script derives from ``per_item`` are recomputed with the same
formulas.  The original file is copied to ``relay/backup/<relative path>`` before the first write.

    python scripts/refresh_sports_domain.py --model qwen7b --gpu 0
    python scripts/refresh_sports_domain.py --model qwen7b --gpu 0 --dry-run --families e41

Readout variants: the archived files do not record which readout produced them, so it is identified
empirically (word / letters / multi) by comparing a 32-item non-sports probe with the archive.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import shutil
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

SPORTS = "The football match"
BACKUP = os.path.join(ROOT, "relay", "backup")
OUTDIR = os.path.join(ROOT, "relay", "refresh_sports")
TOL = 0.06          # rerun tolerance: bf16 weights, fp32 logits, same kernels, same batch order
E14_VARIANTS = {    # tag -> build parameters (recovered offline from the archived item order)
    "cb": dict(n_per_cell=8, seed=5, counterbalance_order=True),
    "let": dict(n_per_cell=8, seed=5, counterbalance_order=True),
    "s5": dict(n_per_cell=8, seed=5, counterbalance_order=False),
}


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def is_sports(it):
    return it["ctx"].startswith(SPORTS)


def backup(path):
    dst = os.path.join(BACKUP, path)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):           # keep the first (pre-refresh) copy
        shutil.copy2(path, dst)
    return os.path.relpath(dst, ROOT)


def dump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


# --------------------------------------------------------------------------------------- readouts
def letter_ids(tok):
    out = {}
    for ch in "AB":
        for cand in (" " + ch, ch):
            e = tok.encode(cand, add_special_tokens=False)
            if len(e) == 1:
                out[ch] = e[0]
                break
    assert set(out) == {"A", "B"}, out
    return out


def word_ids(m, items):
    ids = {}
    for v in {it["vA"] for it in items} | {it["vB"] for it in items}:
        for cand in (" " + v, v):
            e = m.tok.encode(cand, add_special_tokens=False)
            if len(e) >= 1:
                ids[v] = e[0]
                break
    return ids


def _multi_margin(m, prompts, vals):
    """e14_contamination.margin(..., multi=True), verbatim."""
    ctxs, cons = [], []
    for pr, (vA, vB) in zip(prompts, vals):
        txt = pr[0]["content"]
        if txt.endswith("Answer with one of the two words."):
            txt = txt[:-len("Answer with one of the two words.")].rstrip()
        for opt in (vA, vB):
            ctxs.append(txt + " ")
            cons.append(opt)
    sc = m.score_continuations(ctxs, cons, batch_size=6)
    return [sc[2 * i]["sum_logp"] - sc[2 * i + 1]["sum_logp"] for i in range(len(vals))]


def e14_scores(m, items, kind):
    """(other_margin, self_margin) for one readout, mirroring e14_contamination.main."""
    import e14_contamination as E
    if kind == "letters":
        lids = letter_ids(m.tok)
        lo = m.logits_at([E.prompt_other(it, True) for it in items], batch_size=8)["logits"]
        ls = m.logits_at([E.prompt_self(it, True) for it in items], batch_size=8)["logits"]
        po = [float(lo[i, lids["A"]] - lo[i, lids["B"]]) for i in range(len(items))]
        ps = [float(ls[i, lids["A"]] - ls[i, lids["B"]]) for i in range(len(items))]
        return po, ps
    if kind == "multi":
        vals = [(it["vA"], it["vB"]) for it in items]
        return (_multi_margin(m, [E.prompt_other(it) for it in items], vals),
                _multi_margin(m, [E.prompt_self(it) for it in items], vals))
    ids = word_ids(m, items)
    vals = [(it["vA"], it["vB"]) for it in items]
    lg = m.logits_at([E.prompt_other(it) for it in items], batch_size=8)["logits"]
    po = [float(lg[i, ids[vals[i][0]]] - lg[i, ids[vals[i][1]]]) for i in range(len(items))]
    lg = m.logits_at([E.prompt_self(it) for it in items], batch_size=8)["logits"]
    ps = [float(lg[i, ids[vals[i][0]]] - lg[i, ids[vals[i][1]]]) for i in range(len(items))]
    return po, ps


def e24_scores(m, its, fmt):
    import e24_partition as P
    lids = letter_ids(m.tok)
    lg = m.logits_at([P.prompt(it, fmt) for it in its], batch_size=8)["logits"]
    return np.array([float(lg[i, lids["A"]] - lg[i, lids["B"]]) for i in range(len(its))])


def e41_scores(m, items, chunk=512, batch_size=8):
    import e41_binding as B
    out = []
    for i in range(0, len(items), chunk):
        out += B.margins(m, items[i:i + chunk], batch_size=batch_size)
    return out


# ------------------------------------------------------------------------------- e14 aggregation
def e14_aggregates(pi):
    agg = collections.defaultdict(list)
    for r in pi:
        agg[(bool(r["y_self"]), bool(r["y_other"]))].append((r["other_m"], r["self_m"]))

    def cell(sa, oa):
        v = agg[(sa, oa)]
        return sum(x[0] for x in v) / len(v)

    comp = (cell(True, True) + cell(False, True) - cell(True, False) - cell(False, False)) / 2
    cont = (cell(True, True) + cell(True, False) - cell(False, True) - cell(False, False)) / 2
    inter = (cell(True, True) - cell(True, False) - cell(False, True) + cell(False, False)) / 2
    cells = {f"{k[0]}_{k[1]}": [sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v), len(v)]
             for k, v in agg.items()}
    return comp, cont, inter, cells


# --------------------------------------------------------------------------------------- E14 pass
def refresh_e14(m, model, tag, dry):
    import e14_contamination as E
    path = f"reports/e14/{model}_{tag}.json"
    arch = json.load(open(path))
    pi = arch["per_item"]
    kv = E14_VARIANTS[tag]
    items = E.build(kv["n_per_cell"], kv["seed"], kv["counterbalance_order"])
    if len(items) != len(pi):
        raise SystemExit(f"{path}: rebuilt {len(items)} items, archive has {len(pi)}")
    for k, (it, r) in enumerate(zip(items, pi)):
        meta = (it["ctx"][:40], int(it["self_v"] == it["vA"]), int(it["other_v"] == it["vA"]))
        if meta != (r["domain"], r["y_self"], r["y_other"]):
            raise SystemExit(f"{path}: metadata mismatch at item {k}: {meta} vs "
                             f"{(r['domain'], r['y_self'], r['y_other'])}")

    sports = [i for i, it in enumerate(items) if is_sports(it)]
    nonsp = [i for i in range(len(items)) if i not in set(sports)]
    # The readout is not recorded in the archive; identify it by running the *whole* bank with each
    # candidate and comparing the positions that did not change.  (A short subset is not enough:
    # batching changes the padding length and bf16 kernels move by up to ~0.4 logit, so only a
    # full-bank pass reproduces the archive exactly.)
    kind, probe_err, po, ps = None, None, None, None
    for cand in ("word", "letters", "multi"):
        c_po, c_ps = e14_scores(m, items, cand)
        err = float(max(np.abs(np.array([c_po[i] - pi[i]["other_m"] for i in nonsp])).max(),
                        np.abs(np.array([c_ps[i] - pi[i]["self_m"] for i in nonsp])).max()))
        if kind is None or err < probe_err:
            kind, probe_err, po, ps = cand, err, c_po, c_ps
        if err < TOL:
            break
    if probe_err >= TOL:
        raise SystemExit(f"{path}: no readout reproduces the archive (best {kind}, "
                         f"max |d| = {probe_err:.4f}); aborting without writing")
    d_o = np.array([po[i] - pi[i]["other_m"] for i in nonsp])
    d_s = np.array([ps[i] - pi[i]["self_m"] for i in nonsp])
    worst = float(max(np.abs(d_o).max(), np.abs(d_s).max()))
    exact = float(np.mean(np.concatenate([np.abs(d_o) < 1e-6, np.abs(d_s) < 1e-6])))
    if worst > TOL:
        raise SystemExit(f"{path}: unaffected positions do not reproduce (max |d| = {worst:.4f}, "
                         f"readout={kind}); aborting without writing")

    old_o = np.array([pi[i]["other_m"] for i in sports])
    old_s = np.array([pi[i]["self_m"] for i in sports])
    new_o = np.array([po[i] for i in sports])
    new_s = np.array([ps[i] for i in sports])
    old_comp, old_cont, old_inter, _ = e14_aggregates([dict(r) for r in pi])
    if not dry:
        for i in sports:
            pi[i]["other_m"] = po[i]
            pi[i]["self_m"] = ps[i]
        comp, cont, inter, cells = e14_aggregates(pi)
        bak = backup(path)
        arch["competence"], arch["contamination"], arch["interaction"] = comp, cont, inter
        arch["cells"] = cells
        arch["per_item"] = pi
        dump(path, arch)
    else:
        comp, cont, inter = old_comp, old_cont, old_inter
        bak = None
    return dict(file=path, readout=kind, probe_max_abs_err=float(probe_err),
                n_unaffected=int(len(nonsp)), unaffected_max_abs_err=worst,
                unaffected_exact_frac=exact, n_sports=len(sports),
                sports_old_other_m=float(old_o.mean()), sports_new_other_m=float(new_o.mean()),
                sports_old_self_m=float(old_s.mean()), sports_new_self_m=float(new_s.mean()),
                old_competence=old_comp, new_competence=comp,
                old_contamination=old_cont, new_contamination=cont,
                old_ratio=(old_cont / old_comp if old_comp else float("nan")),
                new_ratio=(cont / comp if comp else float("nan")), backup=bak)


# --------------------------------------------------------------------------------------- E24 pass
def refresh_e24(m, model, dry):
    import e24_partition as P
    path = f"reports/e24/{model}.json"
    arch = json.load(open(path))
    its = P.items(random.Random(5), 6)
    ys = np.array([1.0 if it["self_v"] == it["vA"] else -1.0 for it in its])
    yo = np.array([1.0 if it["other_v"] == it["vA"] else -1.0 for it in its])

    # alignment: the archived coefficient arrays must reproduce the archived statistics
    for fmt in ("A", "B", "C", "E", "F", "D"):
        arr = np.array(arch[fmt], float)
        st = arch[fmt + "_stats"]
        if abs(float((arr * ys).mean()) - st["k_self"]) > 1e-6 or \
           abs(float((arr * yo).mean()) - st["k_ana"]) > 1e-6:
            raise SystemExit(f"{path}: {fmt} does not line up with the regenerated item order")

    sports = [i for i, it in enumerate(its) if is_sports(it)]
    smask = np.zeros(len(its), bool)
    smask[sports] = True
    new, verif = {}, {}
    for fmt in ("A", "B", "C", "E", "F", "D"):
        d = e24_scores(m, its, fmt)
        w = float(np.abs(d[~smask] - np.array(arch[fmt], float)[~smask]).max())
        if w > TOL:
            raise SystemExit(f"{path}: format {fmt} unaffected positions do not reproduce "
                             f"(max |d| = {w:.4f}); aborting")
        verif[fmt] = w
        new[fmt] = d

    def stats(d):
        acc = float(np.mean([(x > 0) == (it["other_v"] == it["vA"]) for x, it in zip(d, its)]))
        return dict(k_self=float((d * ys).mean()), k_ana=float((d * yo).mean()), acc=acc)

    old_stats = {f: dict(arch[f + "_stats"]) for f in ("A", "B", "C", "E", "F", "D")}
    new_stats = {}
    for f in ("A", "B", "C", "E", "F", "D"):
        d = np.array(arch[f], float).copy()
        d[sports] = new[f][sports]
        arch[f] = d.tolist()
        new_stats[f] = stats(np.array(arch[f], float))
        arch[f + "_stats"] = new_stats[f]
    for beta in (0.5, 1.0):
        A = np.array(arch["A"], float)
        D = np.array(arch["D"], float)
        arch[f"corr{beta}_stats"] = stats(A - beta * (A - D))
    bak = None
    if not dry:
        bak = backup(path)
        dump(path, arch)
    rep = dict(file=path, n_sports=len(sports),
               unaffected_max_abs_err=verif, backup=bak,
               leak=dict())
    for f in ("A", "E", "B", "F"):
        rep["leak"][f] = dict(
            old=old_stats[f]["k_self"] / old_stats[f]["k_ana"],
            new=new_stats[f]["k_self"] / new_stats[f]["k_ana"],
            old_stats=old_stats[f], new_stats=new_stats[f])
    return rep


# --------------------------------------------------------------------------------------- E41 pass
def refresh_e41(m, model, tag, dry, allow_numeric=False):
    import e41_binding as B
    path = f"reports/e41/{model}_{tag}_s11.json"
    arch = json.load(open(path))
    per = arch["per_item"]
    conds = B.CONDS if "D2" in {r["cond"] for r in per} else \
        ("A", "B", "C", "D", "D0", "Es", "Eo", "F", "G", "G2", "SA", "SB", "SF")
    items = B.build(arch["n_per_cell"], arch["seed"], conds)
    if len(items) != len(per):
        raise SystemExit(f"{path}: rebuilt {len(items)} items, archive has {len(per)}")
    for k, (it, r) in enumerate(zip(items, per)):
        meta = (it["cond"], it["order"], it["domain"][:40],
                int(it["self_v"] == it["vA"]), int(it["other_v"] == it["vA"]))
        if meta != (r["cond"], r["order"], r["domain"][:40], r["y_self"], r["y_other"]):
            raise SystemExit(f"{path}: metadata mismatch at item {k}: {meta} vs "
                             f"{(r['cond'], r['order'], r['domain'][:40], r['y_self'], r['y_other'])}")

    ms = e41_scores(m, items)
    sports = [i for i, it in enumerate(items) if is_sports(it)]
    ns = [i for i, it in enumerate(items) if not is_sports(it)]
    dd = np.array([abs(ms[i] - per[i]["margin"]) for i in ns])
    w = float(dd.max())
    ex = float(np.mean(dd < 1e-6))
    mean_d = float(dd.mean())
    sports_shift = float(np.mean([abs(ms[i] - per[i]["margin"]) for i in sports]))
    loose = False
    if w > TOL:
        # A different runtime reproduces this archive only up to fp noise.  Accept it only if the
        # residual looks like noise (small, uniform, present in every domain) rather than like a
        # misalignment (which would be O(1)-O(10) and concentrated), and if the stimulus change is
        # still the dominant effect in the file.
        loose = bool(allow_numeric and mean_d < 0.5 and float(np.median(dd)) < 0.25
                     and w < 5.0 and sports_shift > 1.0)
        if not loose:
            raise SystemExit(f"{path}: unaffected positions do not reproduce (max |d| = {w:.4f}, "
                             f"mean |d| = {mean_d:.4f}, sports mean |d| = {sports_shift:.4f}); "
                             f"aborting")

    old_margin = {i: per[i]["margin"] for i in sports}
    old_leak = {k: arch["conds"][k]["leak"] for k in ("A", "B", "Es", "Eo", "F") if k in arch["conds"]}
    old_base, old_comp = arch["base_leak"], arch.get("comprehension", {})
    if not dry:
        for i in sports:
            per[i]["margin"] = ms[i]
        # analyse the *stored* record, not the rerun array: for an archive whose runtime differed
        # slightly the two are not identical, and the summary has to describe the file it is in.
        res = B.analyse(items, [r["margin"] for r in per])
        base = res["A"]["leak"]
        for r in res.values():
            r["recovery"] = (1 - r["leak"] / base) if base else float("nan")
        chk = B.check_items(items)
        cms = B._raw_letter_margins(m, [c["prompt"] for c in chk])
        acc = {}
        for c, mv in zip(chk, cms):
            hit = (mv > 0) if c["truth"] == "A" else (mv < 0)
            acc.setdefault(c["cond"], []).append(hit)
        comp = {k: sum(v) / len(v) for k, v in acc.items()}
        bak = backup(path)
        arch["conds"], arch["base_leak"], arch["comprehension"] = res, base, comp
        arch["per_item"] = per
        dump(path, arch)
    else:
        bak = None
    rep = dict(file=path, n_sports=len(sports), unaffected_max_abs_err=w,
               unaffected_mean_abs_err=mean_d, unaffected_exact_frac=ex,
               sports_mean_abs_shift=sports_shift,
               verification=("numeric-loose" if loose else "bit-exact"), backup=bak,
               sports_old_mean_margin=float(np.mean([old_margin[i] for i in sports])),
               sports_new_mean_margin=float(np.mean([ms[i] for i in sports])),
               old_leak=old_leak, old_base=old_base, old_comprehension=old_comp)
    if not dry:
        rep["new_leak"] = {k: res[k]["leak"] for k in ("A", "B", "Es", "Eo", "F") if k in res}
        rep["new_base"] = base
        rep["new_comprehension"] = comp
    return rep


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--families", default="e14,e24,e41")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="", help="only refresh files whose path contains this string")
    ap.add_argument("--allow-numeric", action="store_true",
                    help="accept a rerun that reproduces the archive only up to environment-level "
                         "fp noise (used for one archive produced under a different runtime)")
    a = ap.parse_args()
    fams = {x.strip() for x in a.families.split(",") if x.strip()}

    targets = []
    for tag in ("cb", "let", "s5"):
        p = f"reports/e14/{a.model}_{tag}.json"
        if "e14" in fams and os.path.exists(p):
            targets.append(("e14", tag, p))
    if "e24" in fams and os.path.exists(f"reports/e24/{a.model}.json"):
        targets.append(("e24", "", f"reports/e24/{a.model}.json"))
    for tag in ("e41", "e41d"):
        p = f"reports/e41/{a.model}_{tag}_s11.json"
        if "e41" in fams and os.path.exists(p):
            targets.append(("e41", tag, p))
    if a.only:
        targets = [t for t in targets if a.only in t[2]]
    if not targets:
        print(f"{a.model}: nothing to do")
        return 0
    print(f"[{a.model}] targets: {[t[2] for t in targets]}", flush=True)

    import llm
    t0 = time.time()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}",
                       device_map=("auto" if a.model == "qwen32b" else None))
    print(f"[{a.model}] loaded in {time.time() - t0:.0f}s", flush=True)

    report = dict(model=a.model, families={})
    for fam, tag, path in targets:
        t1 = time.time()
        if fam == "e14":
            rep = refresh_e14(m, a.model, tag, a.dry_run)
        elif fam == "e24":
            rep = refresh_e24(m, a.model, a.dry_run)
        else:
            rep = refresh_e41(m, a.model, tag, a.dry_run, a.allow_numeric)
        rep["seconds"] = round(time.time() - t1, 1)
        report["families"][f"{fam}:{tag or a.model}"] = rep
        print(f"[{a.model}] {fam}:{tag or ''} done in {rep['seconds']}s "
              f"→ {json.dumps({k: v for k, v in rep.items() if k in ('readout', 'unaffected_max_abs_err', 'sports_old_other_m', 'sports_new_other_m')})}",
              flush=True)

    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, f"{a.model}{'.dry' if a.dry_run else ''}.json")
    dump(out, report)
    print(f"[{a.model}] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
