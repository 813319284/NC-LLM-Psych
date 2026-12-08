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
    # the balanced design of the training experiment: evaluation domains never appear in training
    from e22_finetune import TRAIN_DOMAINS
    from e14_contamination import DOMAINS
    train_ctx = {d[0] for d in TRAIN_DOMAINS}
    eval_ctx = {d[0] for d in DOMAINS}
    shared = train_ctx & eval_ctx
    print(f"  e33b train/eval domains: {len(train_ctx)} train, {len(eval_ctx)} eval, shared {len(shared)}")
    ok = bad == 0 and not shared
    print("SPLITS ARE DISJOINT" if ok else "SPLIT OVERLAP")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
