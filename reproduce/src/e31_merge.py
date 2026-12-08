"""Merge layer-sharded E31 sweeps into one file."""
import argparse, json, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True, help="comma separated json paths")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    shards = [json.load(open(p)) for p in a.shards.split(",")]
    sweep = []
    for s in shards:
        sweep += s["sweep"]
    base = shards[0]["base"]
    for s in shards[1:]:
        for k, v in s["base"].items():
            if abs(v["leak"] - base[k]["leak"]) > 0.05:
                print(f"  WARN base mismatch {k}: {base[k]['leak']:.3f} vs {v['leak']:.3f}")
    sweep.sort(key=lambda r: (r["layer"], r["head"]))
    seen = {(r["layer"], r["head"]) for r in sweep}
    print(f"  merged {len(sweep)} heads, unique {len(seen)}, "
          f"layers {min(r['layer'] for r in sweep)}-{max(r['layer'] for r in sweep)}")
    json.dump(dict(model=shards[0]["model"], n_items=shards[0]["n_items"],
                   n_sel=shards[0]["n_sel"], n_test=shards[0]["n_test"], base=base, sweep=sweep),
              open(a.out, "w"), indent=1)
    print(f"  -> {a.out}")


if __name__ == "__main__":
    main()
