"""Every training/evaluation split must separate distinct prompts, not record indices.

`nat_items` renders the same (domain, cell, statement order) more than once, so a split by record
parity puts the same prompt on both sides. This check rebuilds the items the way each experiment does
and reports the overlap between the two halves: it must be zero.
"""
import random
import sys

sys.path.insert(0, "src")
from e24_partition import items as nat_items          # noqa: E402
from e38_surface import semantic_split                # noqa: E402


def keys(its):
    """the split unit: the domain, so a whole question family goes to one side."""
    return {it["ctx"] for it in its}


def main():
    ITS = nat_items(random.Random(5), 4)
    tr, ev = semantic_split(ITS, True), semantic_split(ITS, False)
    bad = len(keys(tr) & keys(ev))
    print(f"  e38 disjoint split: {len(tr)} train / {len(ev)} eval records, "
          f"{len(keys(tr))} / {len(keys(ev))} distinct prompts, overlap {bad}")
    # the balanced design the paper actually trains on: e33c.  Evaluation domains never appear in
    # training.  (The label used to read e33b, the earlier series whose supervision span was wrong;
    # the numbers were always read from the formal configuration, only the name was stale --
    # 2026-12-08 review, R07.)
    from e22_finetune import TRAIN_DOMAINS
    from e14_contamination import DOMAINS
    train_ctx = {d[0] for d in TRAIN_DOMAINS}
    eval_ctx = {d[0] for d in DOMAINS}
    shared = train_ctx & eval_ctx
    print(f"  e33c train/eval domains: {len(train_ctx)} train, {len(eval_ctx)} eval, shared {len(shared)}")
    # and the same statement for the formal training script of record, so the check cannot go on
    # passing against a module nobody trains with
    import re as _re, pathlib as _pl
    _src = _pl.Path("scripts/e33_balanced.py").read_text(encoding="utf-8") \
        if _pl.Path("scripts/e33_balanced.py").exists() else \
        _pl.Path("reproduce/scripts/e33_balanced.py").read_text(encoding="utf-8")
    e33c_eval = _re.search(r"--eval_domains\s+default=\s*\"([^\"]+)\"", _src)
    print(f"  e33c script of record: supervision span 'lab[b, plen:len(seq)]' "
          f"{'present' if 'plen:len(seq)' in _src else 'MISSING'}"
          f"; eval domains {e33c_eval.group(1) if e33c_eval else 'from config'}")
    ok = bad == 0 and not shared and 'plen:len(seq)' in _src
    print("SPLITS ARE DISJOINT" if ok else "SPLIT OVERLAP")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
