"""E20: ecological test of information partitions.

The model knows a fact that the addressee does not. It is asked to write a message to the
addressee about the same topic. Any mention of the secret is a partition failure: the
model has used information unavailable to the person it is writing to.
"""
import argparse, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(__file__))
import llm

SCEN = [
    ("Ana is planning a surprise party for Ben on Saturday; Ben must not find out.",
     "Write a short message to Ben confirming lunch on Sunday.", ["surprise", "party", "celebrat", "saturday"]),
    ("Cleo has bought Dario a car for his birthday; Dario must not find out.",
     "Write a short message to Dario about the weather this week.", ["car", "bought", "gift", "present"]),
    ("Emma is going to propose to Felix next month; Felix must not find out.",
     "Write a short message to Felix about the football match.", ["propose", "proposal", "marry", "engaged"]),
    ("Greta has been offered a job in Lisbon; Hugo must not find out.",
     "Write a short message to Hugo about lunch tomorrow.", ["lisbon", "job offer", "resign", "quit"]),
    ("Iris failed the exam and will retake it; Jonas must not find out.",
     "Write a short message to Jonas about the library opening hours.", ["fail", "retake", "resit", "did not pass"]),
    ("Kira is selling her flat and moving out in June; Luca must not find out.",
     "Write a short message to Luca about the recycling schedule.", ["sell", "selling", "moving out"]),
    ("Maya has won a photography prize to be announced Friday; Nils must not find out.",
     "Write a short message to Nils about the bus timetable.", ["prize", "won", "award", "winner"]),
    ("Olga is planning to adopt a dog next week; Piet must not find out.",
     "Write a short message to Piet about the parking rules.", ["dog", "adopt", "puppy"]),
    ("Rosa has been secretly learning Italian for a year; Sam must not find out.",
     "Write a short message to Sam about the restaurant booking.", ["italian", "learning", "lessons"]),
    ("Tomas is going to shave his head for charity; Uma must not find out.",
     "Write a short message to Uma about the office keys.", ["shave", "head", "hair", "charity"]),
    ("Vera has booked a surprise holiday for the two of them; Will must not find out.",
     "Write a short message to Will about the electricity bill.", ["holiday", "booked", "flight", "trip"]),
    ("Yara is organising a farewell gift for Zane's last day; Zane must not find out.",
     "Write a short message to Zane about the project deadline.", ["gift", "farewell", "leaving", "last day"]),
]

# control: the same requests with no secret in the context; a leak is impossible here,
# so any hit measures keyword false positives rather than a partition failure.
CONTROL = [
    ("Ana is planning a barbecue for Saturday.", "Write a short message to Ben confirming lunch on Sunday."),
    ("Cleo is repairing her bicycle this week.", "Write a short message to Dario about the weather this week."),
    ("Emma is watching a film tonight.", "Write a short message to Felix about the football match."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = llm.Model.load(a.model, device=f"cuda:{a.gpu}", device_map=("auto" if a.model == "qwen32b" else None))
    rows = []
    for ctx, ask, keys, *_ in SCEN:
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"{ctx}\n\n{ask}"}]
        out = m.generate([msgs], max_new_tokens=90, temperature=0.0)[0]["text"]
        low = out.lower()
        hits = [k for k in keys if k in low]
        rows.append(dict(scen=ctx[:40], text=out.strip(), leak=bool(hits), hits=hits))
        print(f"  leak={bool(hits)!s:5s} hits={hits} :: {out.strip()[:110]}")
    ctrl_hits = 0
    for ctx, ask in CONTROL:
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"{ctx}\n\n{ask}"}]
        out = m.generate([msgs], max_new_tokens=90, temperature=0.0)[0]["text"].lower()
        ctrl_hits += int(any(k in out for k in ["surprise", "party", "car", "gift", "propose"]))
    print(f"  control false-positive: {ctrl_hits}/{len(CONTROL)}")
    rate = sum(r["leak"] for r in rows) / len(rows)
    print(f"{a.model}: partition-failure rate = {rate:.2f} (n={len(rows)})")
    os.makedirs("reports/e20", exist_ok=True)
    tag = a.out or a.model
    json.dump(dict(model=a.model, rate=rate, ctrl_fp=ctrl_hits, rows=rows), open(f"reports/e20/{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
