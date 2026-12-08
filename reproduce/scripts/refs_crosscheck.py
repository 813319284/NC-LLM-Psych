"""Cross-check every reference in paper/refs.bib against Crossref.

The manuscript ships 27 references; four carry a DOI, the rest do not. A reviewer cannot verify
reference identity from the PDF, and the submission system will not either, so the check has to be
done once from the outside and archived. This script does it mechanically:

  for each entry: query Crossref by title (bibliographic query) and by DOI when the entry has one,
  then compare the title, the first author's family name, the year, the container title and the
  first page against the entry, and record the DOI Crossref returns.

It writes `relay/refs_crosscheck.json` (machine) and prints a table (human). Nothing here touches the
manuscript: the point is to find the entries that need a human before submission, not to rewrite the
bibliography automatically.

    python scripts/refs_crosscheck.py            # full run, one request per entry
    python scripts/refs_crosscheck.py --offline  # re-print the archived result

Needs network. Crossref asks for a contact address; set it here, not in the manuscript.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "relay", "refs_crosscheck.json")
MAILTO = "chenchunyi@cust.edu.cn"
UA = f"NC-LLM-Psych reference check (mailto:{MAILTO})"


def entries(path: str) -> list[dict]:
    text = open(path, encoding="utf-8").read()
    out = []
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        kind, key, body = m.group(1), m.group(2).strip(), m.group(3)
        fields = {}
        for f in re.finditer(r"(\w+)\s*=\s*\{(.*?)\},?\s*$", body, re.M | re.S):
            fields[f.group(1).lower()] = re.sub(r"\s+", " ", f.group(2)).strip()
        out.append({"kind": kind, "key": key, **fields})
    return out


def get(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def clean(s: str) -> str:
    s = re.sub(r"[{}\\`'\"“”‘’]", "", s or "")
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def query(e: dict) -> dict | None:
    title = clean(e.get("title", ""))
    if e.get("doi"):
        d = get(f"https://api.crossref.org/works/{urllib.parse.quote(e['doi'])}?mailto={MAILTO}")
        if d and d.get("message"):
            return d["message"]
    url = ("https://api.crossref.org/works?rows=5&select=DOI,title,author,issued,container-title,page,type"
           f"&query.bibliographic={urllib.parse.quote(e.get('title',''))}"
           f"&mailto={MAILTO}")
    d = get(url)
    if not d:
        return None
    items = (d.get("message") or {}).get("items") or []
    for it in items:
        cand = clean((it.get("title") or [""])[0])
        if cand and (cand == title or cand[:60] == title[:60] or title[:40] in cand):
            return it
    return items[0] if items else None


def compare(e: dict, m: dict) -> dict:
    got_title = (m.get("title") or [""])[0]
    fam = ""
    if m.get("author"):
        fam = (m["author"][0].get("family") or "").strip()
    year = ""
    iss = (m.get("issued") or {}).get("date-parts") or [[None]]
    if iss and iss[0] and iss[0][0]:
        year = str(iss[0][0])
    cont = (m.get("container-title") or [""])[0]
    page = (m.get("page") or "").split("-")[0]
    want_fam = clean(e.get("author", "").split(",")[0].split(" and ")[0].split()[-1])
    want_year = (e.get("year") or "").strip()
    want_page = (e.get("pages") or "").split("--")[0]
    checks = {
        "title": clean(got_title)[:60] == clean(e.get("title", ""))[:60],
        "author": bool(fam) and clean(fam) == want_fam,
        "year": bool(year) and year == want_year,
        "container": bool(cont) and clean(cont)[:25] == clean(e.get("journal") or e.get("booktitle") or "")[:25],
        "page": (not want_page) or (not page) or page.strip() == want_page.strip(),
    }
    return {"crossref_doi": m.get("DOI"), "crossref_title": got_title, "crossref_year": year,
            "crossref_container": cont, "checks": checks,
            "mismatch": [k for k, v in checks.items() if not v]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()

    es = entries(os.path.join(ROOT, "paper", "refs.bib"))
    if a.offline and os.path.exists(OUT):
        res = json.load(open(OUT))
    else:
        res = {}
        for e in es:
            m = query(e)
            time.sleep(0.4)
            rec = {"bib": e, "first_pass": compare(e, m) if m else None}
            # The first pass is a *search*: it can land on a same-titled review, an SSRN or an OSF
            # record.  What the paper actually cites is the DOI in refs.bib, so verify that one and
            # record both, rather than shipping the search trace on its own (2026-12-08 review: the
            # archive must show the final state, not only the first attempt).
            doi = re.sub(r"\s+", "", e.get("doi", "") or "")
            if doi:
                fm = get(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}?mailto={MAILTO}") \
                    if not doi.startswith("10.48550") \
                    else get(f"https://api.datacite.org/dois/{doi}")
                if fm and fm.get("message"):
                    fm = fm["message"]
                elif fm and fm.get("data"):
                    attrs = fm["data"].get("attributes") or {}
                    fm = {"title": [(attrs.get("titles") or [{}])[0].get("title", "")]}
                sim = difflib.SequenceMatcher(None, clean((fm.get("title") or [""])[0])[:90],
                                              clean(e.get("title", ""))[:90]).ratio() if fm else 0.0
                rec["final"] = {"doi": doi, "title": (fm.get("title") or [""])[0] if fm else "",
                                "title_similarity": round(sim, 3), "verified": sim >= 0.80}
            else:
                rec["final"] = {"doi": None, "verified": False, "reason": e.get("no_doi_reason", "")}
            res[e["key"]] = rec
            st = "ok" if rec["final"].get("verified") else ("no DOI" if not doi else "DOI UNVERIFIED")
            print(f"  {e['key']:28s} {st}")
            time.sleep(0.3)
        json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)

    final_bad = {k: v for k, v in res.items() if not (v.get("final") or {}).get("verified")}
    print(f"\n{len(res)} entries; {len(res) - len(final_bad)} carry a verified DOI")
    for k, v in final_bad.items():
        f = v.get("final") or {}
        why = f.get("reason") or ("DOI present but its title does not match" if f.get("doi")
                                  else "no DOI and no recorded reason")
        print(f"  · {k}: {why} (first pass: {json.dumps(v.get('first_pass', {}).get('mismatch'))})")
    print(f"\narchive: {os.path.relpath(OUT, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
