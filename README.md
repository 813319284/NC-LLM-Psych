# An explicit ownership label separates another agent's evidence from a language model's own

Package contents
- `manuscript.pdf` — main text, 19 pages, 7 figures, 3 tables
- `supplementary.pdf` — supplementary information, 15 pages, 17 tables, negative results, bootstrap intervals
- `source/` — LaTeX sources (`main.tex`, `supplementary.tex`, `refs.bib`, `figures/*.pdf`), the cover letter,
  `CLAIMS.md` ( every claim → its numbers → its artefact), `REPRODUCE_COMMANDS.md`, `SUBMISSION_CHECKLIST.md`
- `reproduce/` — code and JSON artefacts; every number in the manuscript is recomputed from here

Reviewer's fastest path (nothing but `numpy` and the standard library, about a minute):

```
cd reproduce
python scripts/verify_numbers.py      # every reported number recomputed from the artefacts
python scripts/check_si_tables.py     # every supplementary table cell recomputed
python scripts/check_text_numbers.py  # every decimal in the text traced to an artefact
python scripts/check_figures.py       # every figure checked against the table it illustrates
python scripts/check_text_vs_table.py # every number quoted next to a table found in that table
python scripts/check_ranges.py        # every quoted range re-derived from the same artefacts
python scripts/check_splits.py        # the train/eval splits share no item
python scripts/check_stimulus_manifest.py  # the stimuli match the pinned manifest
python scripts/check_claims_binding.py     # every quoted number is bound to its experiment, model, condition
python scripts/check_wording.py            # the prose around the numbers: no falsified phrasing, counts recounted
python scripts/audit_package.py --pkg .    # structure, fonts, resolution, page counts, cover letter
```

Each of these exits 0 and prints a one-line verdict. `check_release.py` adds the figure and PDF
rebuild and is the only step that needs more than numpy: install
`pip install -r requirements.txt` (pinned numpy, matplotlib, Pillow, scipy) and a LaTeX toolchain, then

```
cd reproduce
python scripts/check_release.py       # rebuilds the figures and both PDFs from this directory
```

It exits 0 when it reproduced everything, 1 on a mismatch, and 2 when it verified the gates and both
PDFs but skipped the figure rebuild because the plotting stack is not installed. Exit 2 is never a
pass, and the reason is printed on the line that reports it. A regenerated figure is compared byte for
byte with the shipped one; where the installed font stack changes the byte stream but not the text, the
comparison falls back to the text layer and the line says so, so a reader can tell whether the
agreement is byte-level or text-level.
`REPRODUCE_COMMANDS.md` gives the exact command line that produced each figure and table.

Reproducing the numbers
```
cd reproduce
python scripts/verify_numbers.py        # ALL CHECKS PASS, exit 0
python scripts/check_text_numbers.py    # every quoted decimal found in an artefact; exits 0
python scripts/e33_summary.py --dir e33c  # reports/e33c/summary.json (the runs the paper reports)
python scripts/mech_summary.py          # reports/mech_summary.json
python scripts/bootstrap_ci.py          # reports/ci_summary.json (10,000 item-level resamples)
```

The gates are independent programs and each must exit 0: `verify_numbers.py` (each reported result
recomputed from the artefact that produced it), `check_text_numbers.py` (every quoted decimal present in
an artefact), `check_figures.py` (every figure-to-table comparison, with the expected values parsed out
of the LaTeX tables rather than hardcoded), `check_si_refs.py` (every supplementary table cited in the
main text under the number that reaches it), `check_si_tables.py` (every supplementary table cell
recomputed), `check_text_vs_table.py` (a number quoted beside a table citation is in that table),
`check_ranges.py` (a quoted range is re-derived, not just its endpoints), `check_splits.py` (the
train/eval splits share no item), `check_stimulus_manifest.py` (the stimuli are the pinned version) and
`check_claims_binding.py` (each number quoted in a fixed list of sentences is recomputed from its own
experiment, model and condition and must appear in that sentence's paragraph), and `check_wording.py`
(the prose the numbers sit in: a list of formulations a review has falsified, a rule that a sentence may
not both quote a moving pair of estimates and deny that it moved, and a recount of the "N of them exceed
X" claims that live in text rather than in a table cell).
`audit_package.py` adds the structural checks --- page counts, embedded fonts, raster resolution, the
cover letter, the availability counts against the live gates. `check_release.py` copies this whole
directory to a temporary location and rebuilds it there: the gates, the nine figures and both PDFs.

Coverage of the checks (each exits non-zero on any mismatch):
358 recomputed results, 410 supplementary-table cells, 448 decimals in the main text, 632 in the supplement, 60 figure-to-table comparisons, and a rebuild of the seven figures and both
PDFs that is compared byte for byte where the font stack is unchanged and on the text layer where it
is not (see the clean-room section below for the split on this machine). These are counts of checks,
not counts of independent verifications: several checks share an
upstream artefact, so a systematic error in that artefact would pass all of them.

Clean-room reproduction. The archive was extracted to an empty directory and rebuilt from itself,
with no access to the working repository:
- every gate and the audit pass unchanged (they need `numpy` and nothing else);
- all nine graphics files of the seven figures regenerate from `reproduce/src` and
  `reproduce/reports`, and every one of them reproduces the shipped figure's text layer. The byte
  stream is not part of the promise: on the machine this package was built on, font subsetting makes
  all nine differ at the byte level while the text layer is identical, and `check_release.py` prints
  the split (`n byte-identical, m text-layer only`) rather than calling both "byte for byte";
- `source/main.tex` rebuilds to the same page count and an identical text layer, and
  `source/supplementary.tex` to the same page count and an identical text layer.

The training pipeline was re-run from the documented command and reproduced its artefact exactly. With
the supervision span fixed, `scripts/e33_balanced.py --model qwen7b --train_formats A --seed 5 --outdir
reports/e33c --out qwen7b_A_s5` gives identical leak and accuracy in all twelve phrasings against
`reports/e33c/qwen7b_A_s5.json` (same seed, same item draw). `reports/e33b/` is the earlier series whose
labels covered the batch padding; it is kept as provenance and no number in the paper comes from it.

Artefact directories: `e18b/` normative task · `e14/` naturalistic domains · `e19/` bystander control ·
`e21/` pedagogical action · `e25/`, `e28/` ownership knowledge · `e24/` label formats · `e26/`, `e9/`,
`e23/` layer analyses · `e33c/` LoRA arms with the corrected supervision span (ten phrasings, 2x2 over evidence order,
second family); `e33b/` the earlier series, kept as provenance ·
`e37/`, `e38/` cross-task and surface tests · `e31/`, `e31b/`, `e31c/` head-level necessity, sufficiency
and controls · `e32/` direction transfer · `e35/`, `e36/` depth splicing and its controls ·
`e22/` the fine-tuning arm used for the cross-task comparison · `ci_summary.json` bootstrap intervals.

Models: Qwen2.5-3B/7B/14B/32B-Instruct, Mistral-7B-Instruct-v0.3 and Phi-3.5-mini-instruct,
bfloat16 on NVIDIA L40.
