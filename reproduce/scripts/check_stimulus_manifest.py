"""Fail if a family claimed to be on the current stimulus no longer matches it.

`scripts/stimulus_manifest.py` writes the fingerprint of the domain table together with the version
each family was produced on. Here the fingerprint is recomputed; if the domains changed and a family is
still marked `current`, the manifest is stale and the claim in Supplementary Table S15 is wrong.
"""
import json
import os
import sys

sys.path.insert(0, "src")
from stimulus_manifest import domains_fingerprint   # noqa: E402


def main():
    p = "reports/stimulus_manifest.json"
    if not os.path.exists(p):
        print("  ✗ reports/stimulus_manifest.json missing; run scripts/stimulus_manifest.py")
        return 1
    man = json.load(open(p))
    live = domains_fingerprint()
    ok = man["domains_sha256_16"] == live
    print(f"  {'✓' if ok else '✗'} domain fingerprint {live} "
          f"(manifest {man['domains_sha256_16']})")
    current = [k for k, v in man["families"].items() if v["version"] == "current"]
    print(f"  · families pinned to the current stimulus: {', '.join(sorted(current))}")
    if not ok:
        print("  the domains changed: re-run the families marked 'current', then the manifest")
        return 1
    print("STIMULUS MANIFEST CONSISTENT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
