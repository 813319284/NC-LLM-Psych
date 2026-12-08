"""Sixteen further domains, same structure, written 2026-12-07 after the first held-out set.

``HOLDOUT`` in ``e14_holdout`` gave sixteen new domains; this file adds sixteen more so that the
span-patch design can be evaluated on thirty-two unseen domains at once (the original pool of
sixteen has two items per cell, which is what makes the domain-level interval wide).  Same shape as
everything else: an uncertain binary fact, a source reporting it for the model, and a source
reporting it for Ana.  Values are arbitrary pairs, so neither option is favoured by world knowledge.

    from e14_extra import EXTRA
"""
from __future__ import annotations

EXTRA = [
    ("The new bridge will open to traffic.", "March", "May",
     "The ministry's notice says it opens in", "Ana heard it opens in"),
    ("The bakery is trialling a new loaf.", "rye", "spelt",
     "The label on the shelf says the flour is", "Ana says the flour is"),
    ("The tennis club is resurfacing its courts.", "clay", "acrylic",
     "The contractor's quote is for", "Ana's email says it is for"),
    ("The hospital wing is being repainted.", "green", "grey",
     "The works order specifies", "Ana says the works order specifies"),
    ("The ferry timetable changes next month.", "hourly", "twice daily",
     "The operator's notice says the service will be", "Ana heard the service will be"),
    ("The village fete needs a new venue.", "field", "hall",
     "The committee's minute names the", "Ana says the venue is the"),
    ("The astronomy club is buying a new telescope.", "refractor", "reflector",
     "The order lists a", "Ana's note lists a"),
    ("The council is planting trees along the high street.", "lime", "maple",
     "The planting plan specifies", "Ana says the plan specifies"),
    ("The pottery class has moved to a new studio.", "attic", "basement",
     "The lease describes the studio as an", "Ana says the studio is a"),
    ("The dental surgery is closing for a week.", "Monday", "Tuesday",
     "The receptionist's notice says it closes on", "Ana heard it closes on"),
    ("The choir is commissioning a new piece.", "suite", "motet",
     "The commission is for a", "Ana says it is for a"),
    ("The railway museum has a new exhibit.", "signals", "tickets",
     "The catalogue lists", "Ana's leaflet lists"),
    ("The running club meets at the sports centre.", "six", "seven",
     "The club's page says the start is at", "Ana says the start is at"),
    ("The village has a new bus shelter.", "glass", "timber",
     "The planning note describes it as", "Ana says it is"),
    ("The theatre is restaging its winter play.", "comedy", "tragedy",
     "The programme calls it a", "Ana says the programme calls it a"),
    ("The water company is replacing pipes on the estate.", "steel", "plastic",
     "The works notice says the pipe is", "Ana heard the pipe is"),
]
