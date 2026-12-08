"""Wording gate: the two classes of error the number gates cannot see.

The ten numeric gates recompute every quoted number, which is why they all passed while the manuscript
still (a) described a 1-point drop as "does not lower", (b) kept an exclusivity claim the table
contradicts, and (c) counted a 0.38 as "exceeds 0.5".  All three are wording errors: the number is in
the artefact and typed correctly, the sentence around it says something the artefact does not support.
This gate reads the manuscript prose, not the numbers.

Three checks:

1. banned phrases --- a short list of formulations that a review round has already falsified.  Each
   entry keeps the reason, so the failure message says what to write instead.
2. claim conflicts --- a sentence may not carry both a point estimate pair and a phrase that denies a
   change between them (the 0.208 -> 0.198 sentence).
3. threshold counts --- "N of them exceed X" about the detector-accuracy ladder is recomputed from
   reports/e18/*_s3.json, because that count is text, not a table cell, so no cell gate covers it.

Run from the repository root:

    python scripts/check_wording.py
"""
from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS: list[str] = []


def strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def load(name: str) -> str:
    return strip_comments(open(os.path.join(ROOT, "paper", name), encoding="utf-8").read())


def bad(msg: str) -> None:
    FAILS.append(msg)


def sentences(text: str) -> list[str]:
    """Prose sentences with table bodies blanked, so a cell cannot trip a phrase rule."""
    text = re.sub(r"\\begin\{table\}.*?\\end\{table\}", " ", text, flags=re.S)
    text = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", " ", text, flags=re.S)
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", text)
    text = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# 1. banned phrases -------------------------------------------------------------------------------
# (pattern, reason, what to write instead).  Case-insensitive; matched inside one sentence.
BANNED = [
    (r"\bdoes not lower\b",
     "a point estimate that moves the other way was described as unchanged",
     "report the two point estimates"),
    (r"\bdoes not carry the repair\b",
     "partial transfer was described as no transfer",
     "say the transfer is weaker, or give both values"),
    (r"\bdoes not carry the repair to the phrasing\b",
     "partial transfer was described as no transfer",
     "say the transfer is weaker, or give both values"),
    (r"repair every phrasing",
     "Table S6 has two labelled-arm cells above the rest (0.399, 0.514)",
     "give the range and name the exceptions"),
    (r"\bTraining crosses phrasings only when\b",
     "the labelled arms do transfer, by a smaller amount",
     "say furthest, or give the two values"),
    (r"\bitems that carry the labels do not\b",
     "the labelled arms do transfer, by a smaller amount",
     "say they transfer less far"),
    (r"\bwhere the bystander effect is detectable\b",
     "the three-source control reports coefficients, not detectability",
     "report the coefficients per checkpoint"),
    (r"\bno interval is computed for this control\b",
     "the control reports coefficients; the caveat is not needed here",
     "drop the caveat or move it to the caption"),
    (r"\bbyte-for-byte rebuild\b",
     "the release check finds 0 byte-identical figures and 9 text-layer matches",
     "state the split the check actually prints"),
    (r"\bthree of them exceed\b",
     "two of the eight ladder ratios exceed 0.5 (0.75, 0.51)",
     "count the ratios from Table S16"),
    (r"changes sign with the draw",
     "the two Mistral ratios come from different detector accuracies, not different draws",
     "say across the two detector-accuracy conditions"),
    (r"\baccuracy cannot see it\b",
     "accuracy is one measurement, not a proof of invisibility",
     "accuracy alone cannot establish source separation"),
    (r"\bseparates them only when told whose they are\b",
     "the model separates partially without labels",
     "explicit ownership assignments improve source separation"),
    (r"\bThe number of items is not the constraint\b",
     "self-weakening lead-in; the exposure series states it positively",
     "state the exposure series"),
    (r"\bWhat the repair is not\b",
     "section title framed as a negative",
     "name what the repair is"),
]

# 2. claim conflicts -------------------------------------------------------------------------------
# (number pair, denying phrase) -> the pair moves, so the denial is false.
PAIR_RULES = [
    (("0.198", "0.208"), r"\bdoes not\b|\bunchanged\b|\beither\b",
     "0.208 -> 0.198 moves; do not deny the change in the same sentence"),
]

# 3. threshold counts ------------------------------------------------------------------------------
# The ladder sentence in SI section 20 quantifies over the eight Qwen ratios.
QWEN = ("qwen3b", "qwen7b", "qwen14b", "qwen32b")


def check_banned(texts: dict[str, str]) -> int:
    n = 0
    for fname, text in texts.items():
        for sent in sentences(text):
            for pat, reason, fix in BANNED:
                if re.search(pat, sent, re.I):
                    n += 1
                    bad(f"{fname}: '{pat.strip(chr(92) + 'b')}' --- {reason}; write: {fix}")
    return n


def check_pairs(texts: dict[str, str]) -> int:
    n = 0
    for fname, text in texts.items():
        for sent in sentences(text):
            for (a, b), denial, why in PAIR_RULES:
                if a in sent and b in sent and re.search(denial, sent, re.I):
                    n += 1
                    bad(f"{fname}: sentence carries {a} and {b} and a denial --- {why}")
    return n


def blank_floats(text: str) -> str:
    """Prose with floats removed, so a table cannot trip a phrase rule, but \\num{...} is kept:
    the threshold rule has to read the threshold, which lives inside \\num."""
    text = re.sub(r"\\begin\{table\}.*?\\end\{table\}", " ", text, flags=re.S)
    text = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", " ", text, flags=re.S)
    return re.sub(r"\s+", " ", text)


def check_threshold(texts: dict[str, str]) -> int:
    """'N of them exceed X' must equal the count recomputed from the ladder artefact."""
    ratios = []
    for m in QWEN:
        path = os.path.join(ROOT, "reports", "e18", f"{m}_s3.json")
        if not os.path.exists(path):
            bad(f"ladder artefact missing: reports/e18/{m}_s3.json")
            return 0
        for row in json.load(open(path))["rows"]:
            if row["q"] == "ana" and abs(row["r"] - 0.8) > 1e-6:
                ratios.append(row["k_self"] / row["k_ana"])
    n = 0
    for fname, text in texts.items():
        for sent in re.split(r"(?<=[.!?])\s+", blank_floats(text)):
            m = re.search(r"\b(one|two|three|four|five|six|seven|eight)\b[^.]{0,40}?"
                          r"(?:of them|of the eight|of the ratios)\s+exceed\s+\\num\{([\d.]+)\}", sent)
            if not m:
                continue
            word = {"one": 1, "two": 2, "three": 3, "four": 4,
                    "five": 5, "six": 6, "seven": 7, "eight": 8}[m.group(1)]
            thr = float(m.group(2))
            want = sum(1 for x in ratios if x > thr)
            n += 1
            if word != want:
                bad(f"{fname}: '{m.group(1)} of them exceed {thr}' but {want} do "
                    f"({sorted(round(x, 2) for x in ratios)})")
    return n


def main() -> int:
    texts = {"main.tex": load("main.tex"), "supplementary.tex": load("supplementary.tex")}
    readme = os.path.join(ROOT, "relay", "outbox", "pkg_template", "README.md")
    if os.path.exists(readme):
        texts["README.md"] = strip_comments(open(readme, encoding="utf-8").read())

    banned = check_banned(texts)
    pairs = check_pairs(texts)
    thr = check_threshold(texts)

    if FAILS:
        for f in FAILS:
            print(f"✗ {f}")
        print(f"\nWORDING CHECK FAILED ({len(FAILS)} finding(s))")
        return 1
    print(f"✓ {banned} banned-phrase scan, {pairs} pair rule, {thr} threshold count --- no finding "
          f"({len(BANNED)} phrases, {len(PAIR_RULES)} pair rules) ")
    print("WORDING CONSISTENT WITH THE ARTEFACTS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
