"""Record which stimulus version stands behind each artefact, and check it stays true.

The naturalistic domains were corrected once (two sentences in the sports domain now refer to the same
proposition). Artefacts produced before that correction cannot be regenerated from the current
generator, so instead of claiming they match, this script pins each family to a stimulus fingerprint:
the SHA-256 of the domain table as it is today, marked as current, or a recorded note that the family
predates the correction.

`check_stimulus_manifest.py` fails if a family marked "current" stops matching the live fingerprint,
which is what would happen if someone edited the domains again without re-running it.
"""
import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, "src")

FAMILIES = {
    "e14": ("reports/e14/*_cb.json", "current"),
    "e24": ("reports/e24/*.json", "current"),
    "e25": ("reports/e25/*_v2.json", "current"),
    "e38": ("reports/e38/*_v4.json", "current"),
    "e41": ("reports/e41/*_e41_s11.json", "current"),
    "e42": ("reports/e42/*_e42_s11.json", "current"),
    "e18b": ("reports/e18b/*.json", "unaffected"),
    "e9": ("reports/e9/*_ns3nm3.json", "current"),
    "e28": ("reports/e28/*.json", "earlier"),
    "e29": ("reports/e29/*.json", "earlier"),
    "e30": ("reports/e30/*.json", "earlier"),
    "e32": ("reports/e32/*_dirs.json", "earlier"),
}


def domains_fingerprint():
    from e14_contamination import DOMAINS
    payload = json.dumps(DOMAINS, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def main():
    fp = domains_fingerprint()
    out = {"domains_sha256_16": fp, "families": {}}
    for name, (pat, version) in FAMILIES.items():
        files = sorted(glob.glob(pat))
        out["families"][name] = dict(version=version, n_files=len(files),
                                    sample=os.path.basename(files[0]) if files else None)
    json.dump(out, open("reports/stimulus_manifest.json", "w"), indent=1)
    print(f"domains fingerprint {fp}")
    for name, row in sorted(out["families"].items()):
        print(f"  {name:6} {row['version']:9} {row['n_files']:>3} files  {row['sample']}")


if __name__ == "__main__":
    main()
