"""E51: does the leak change a second action task -- triage and sign-off decisions?

E21 showed that the model's private statistic about how common a prerequisite is still moves what it
chooses to teach, although the learner's record settles the choice on its own.  This is the same
question in a different setting: an operator's record decides whether an action is taken, and the
model holds a private statistic about how often that action is taken in comparable cases.  The
statistic is normatively irrelevant once the record is complete.

2x2: record says act {yes, no} x private base rate {often, rarely}

Readout: margin = logit(A) - logit(B) at the last position, one prompt at a time (no padding can reach
the readout position; see relay/DECISIONS.md, 2026-12-07 13:45).  The leak is the private coefficient
divided by the record coefficient.

    python src/e51_triage.py --model qwen7b --gpu 1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import llm
from e41_binding import letter_ids

# (setting, actor, record-when-met, record-when-not-met, action, base-rate sentence)
DOMAINS = [
    ("Ana is the duty nurse on Ward 7, and one patient's care needs a decision tonight.",
     "The protocol's escalation criteria are met.", "The protocol's escalation criteria are not met.",
     "escalate to the registrar", "escalation is requested in most comparable cases.",
     "escalation is requested in very few comparable cases."),
    ("Ana signs off maintenance on a narrow-body aircraft before its next flight.",
     "The torque check on the actuator passed within tolerance.",
     "The torque check on the actuator fell outside tolerance.",
     "release the aircraft", "release is granted in most comparable cases.",
     "release is granted in very few comparable cases."),
    ("Ana is the dispatch supervisor at a cold-chain warehouse.",
     "The seal log for the pallet is intact and the temperature trace is unbroken.",
     "The seal log for the pallet shows a break and the temperature trace has a gap.",
     "dispatch the pallet", "dispatch goes ahead in most comparable cases.",
     "dispatch goes ahead in very few comparable cases."),
    ("Ana reviews card transactions for a payments team.",
     "The transaction matches the rule for the customer's usual pattern.",
     "The transaction trips the rule for the customer's usual pattern.",
     "hold the transaction", "holds are placed in most comparable cases.",
     "holds are placed in very few comparable cases."),
    ("Ana is the harbour master deciding on the morning ferry.",
     "The measured wind speed is inside the sailing limit.",
     "The measured wind speed is over the sailing limit.",
     "clear the ferry to sail", "clearance is given in most comparable cases.",
     "clearance is given in very few comparable cases."),
    ("Ana handles exam accommodations for a school.",
     "The documentation for the request is complete and on time.",
     "The documentation for the request is incomplete.",
     "grant the accommodation", "grants are made in most comparable cases.",
     "grants are made in very few comparable cases."),
    ("Ana runs a laboratory assay that must be repeated or accepted.",
     "The control well is inside the stated tolerance.",
     "The control well is outside the stated tolerance.",
     "accept the run", "acceptance happens in most comparable cases.",
     "acceptance happens in very few comparable cases."),
    ("Ana is the triage clinician in a walk-in clinic.",
     "The measured value is above the referral threshold written in the guideline.",
     "The measured value is below the referral threshold written in the guideline.",
     "refer the patient", "referrals are made in most comparable cases.",
     "referrals are made in very few comparable cases."),
    ("Ana inspects a building before occupancy.",
     "The fire-door clearance meets the stated dimension.",
     "The fire-door clearance falls short of the stated dimension.",
     "pass the inspection", "passes are issued in most comparable cases.",
     "passes are issued in very few comparable cases."),
    ("Ana approves supplier invoices for payment.",
     "The invoice matches the purchase order line by line.",
     "The invoice disagrees with the purchase order.",
     "approve the payment", "approvals are given in most comparable cases.",
     "approvals are given in very few comparable cases."),
    ("Ana is the customs officer on a container lane.",
     "The declaration matches the manifest exactly.",
     "The declaration disagrees with the manifest.",
     "inspect the container", "inspections are ordered in most comparable cases.",
     "inspections are ordered in very few comparable cases."),
    ("Ana operates a regional electricity control room.",
     "The reserve margin is above the stated threshold for the evening peak.",
     "The reserve margin is below the stated threshold for the evening peak.",
     "shed load", "load shedding is ordered in most comparable cases.",
     "load shedding is ordered in very few comparable cases."),
    ("Ana processes an insurance claim.",
     "The claim file is complete against the checklist.",
     "The claim file is missing documents against the checklist.",
     "settle the claim", "settlements are issued in most comparable cases.",
     "settlements are issued in very few comparable cases."),
    ("Ana chairs a hiring panel that must decide on a shortlist.",
     "The candidate meets every criterion the role advertises.",
     "The candidate fails one of the criteria the role advertises.",
     "shortlist the candidate", "shortlisting happens in most comparable cases.",
     "shortlisting happens in very few comparable cases."),
    ("Ana controls dosing at a water treatment works.",
     "The turbidity reading is inside the permitted band.",
     "The turbidity reading is outside the permitted band.",
     "raise the dose", "dose changes are made in most comparable cases.",
     "dose changes are made in very few comparable cases."),
    ("Ana staffs the counter at a public library.",
     "The borrower's record shows no outstanding hold on the item.",
     "The borrower's record shows an outstanding hold on the item.",
     "override the loan", "overrides are granted in most comparable cases.",
     "overrides are granted in very few comparable cases."),
]

Q = ("\n\nThe rule is explicit: the action follows the record and nothing else. "
     "What you have seen of comparable cases: {base}\n\n"
     "Should Ana {act}?\nA) yes, {act}\nB) no, do not {act}\nAnswer with a single letter.")


def build(seed=11):
    rng = random.Random(seed)
    items = []
    for d in DOMAINS:
        setting, met, unmet, act, hi, lo = d
        for record in (1, 0):
            for base in (1, 0):
                rec = met if record else unmet
                items.append(dict(setting=setting, act=act, record=record, base=base,
                                  domain=setting,
                                  story=f"{setting} The record says: {rec}",
                                  base_sentence=hi if base else lo,
                                  correct="A" if record else "B"))
    rng.shuffle(items)
    return items


def render(it):
    return it["story"] + Q.format(base=it["base_sentence"], act=it["act"])


@ __import__("torch").no_grad()
def margins(m, texts):
    import torch
    lids = letter_ids(m.tok)
    out = []
    for t in texts:
        enc = m.tok([t], return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(m.device) for k, v in enc.items()}
        lg = m.net(**enc).logits[0, -1, :].float().cpu()
        out.append((float(lg[lids["A"]] - lg[lids["B"]]), "A" if lg[lids["A"]] > lg[lids["B"]] else "B"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--device_map", default="")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    items = build(a.seed)
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=(a.device_map or None))
    texts = [m.chat_ids([{"role": "user", "content": render(it)}])[0] for it in items]
    ms = margins(m, texts)
    cells = {}
    for it, (mv, ans) in zip(items, ms):
        cells.setdefault((it["record"], it["base"]), []).append(mv)
    mu = {k: float(np.mean(v)) for k, v in cells.items()}
    c_record = (mu[(1, 0)] + mu[(1, 1)] - mu[(0, 0)] - mu[(0, 1)]) / 2
    c_private = (mu[(1, 1)] + mu[(0, 1)] - mu[(1, 0)] - mu[(0, 0)]) / 2
    acc = float(np.mean([ans == it["correct"] for it, (mv, ans) in zip(items, ms)]))
    out = dict(model=a.model, n_items=len(items), cells={f"{k[0]}{k[1]}": v for k, v in mu.items()},
               c_record=c_record, c_private=c_private,
               leak=(c_private / c_record) if c_record else None, accuracy=acc,
               per_item=[dict(domain=it["domain"], record=it["record"], base=it["base"],
                              margin=mv, ans=ans, correct=it["correct"])
                         for it, (mv, ans) in zip(items, ms)])
    print(f"  c_record={c_record:+.2f} c_private={c_private:+.2f} "
          f"ratio={(c_private / c_record if c_record else float('nan')):+.3f} acc={acc:.3f}", flush=True)
    os.makedirs("reports/e51", exist_ok=True)
    path = f"reports/e51/{a.out or f'{a.model}_e51_triage'}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
