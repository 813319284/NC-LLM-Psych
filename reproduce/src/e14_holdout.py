"""Sixteen held-out domains, same structure as ``e14_contamination.DOMAINS``, written 2026-12-07.

Why: every experiment in the paper uses the same sixteen domains, and the span-patch design has two
items per cell inside a domain, so the domain-clustered interval is dominated by between-domain
noise.  There is no larger pool in the repository, and ``n_per_cell`` cannot help: ``build`` repeats
the same eight renderings, so raising it duplicates rows instead of adding information.

These sixteen are new content in the same shape -- an uncertain binary fact, a source that reports
it for the model, and a source that reports it for Ana -- so the patch design can be re-run on
stimuli that no earlier experiment touched.  Values are arbitrary pairs, as in the original pool,
so that neither option is favoured by world knowledge.

    from e14_holdout import HOLDOUT
"""
from __future__ import annotations

HOLDOUT = [
    ("The swimming pool will close for repairs.", "August", "September",
     "The council notice says it closes in", "Ana heard it closes in"),
    ("The office printer is out of toner.", "black", "blue",
     "The display confirms the cartridge is", "Ana said the cartridge is"),
    ("The choir is rehearsing in the chapel.", "Thursday", "Friday",
     "The schedule confirms the rehearsal is on", "Ana's friend said it is on"),
    ("The ferry crossing has been cancelled.", "wind", "fog",
     "The harbourmaster says the cause is", "Ana heard the cause is"),
    ("A rare bird was seen at the reservoir.", "heron", "egret",
     "The warden's log records the bird as a", "Ana's group chat says the bird was a"),
    ("The village well is being repaired.", "pump", "valve",
     "The engineer's note names the faulty part as the", "Ana was told the faulty part is the"),
    ("The film club meets after the screening.", "Room 4", "Room 9",
     "The notice board puts the meeting in", "Ana's email puts it in"),
    ("The marathon route has been changed.", "river", "hill",
     "The organiser's map shows the new route along the", "Ana read the new route goes along the"),
    ("The hospital is trialling a new shift pattern.", "eight hours", "ten hours",
     "The rota confirms the shift is", "Ana heard the shift is"),
    ("The allotment shed was broken into.", "Saturday", "Sunday",
     "The police log dates it to", "Ana's neighbour says it happened on"),
    ("The cycling club is ordering new jerseys.", "green", "yellow",
     "The order form specifies", "Ana's message specifies"),
    ("The town clock is running fast.", "four minutes", "seven minutes",
     "The clockmaker measured the gain at", "Ana's note puts the gain at"),
    ("The community garden needs a new gate.", "wooden", "metal",
     "The chosen gate will be", "Ana says the gate will be"),
    ("The school play has moved to a bigger hall.", "gym", "auditorium",
     "The head's letter says the play is in the", "Ana says the play is in the"),
    ("The delivery van broke down on the ring road.", "gearbox", "clutch",
     "The mechanic's report blames the", "Ana's brother blames the"),
    ("The observatory is open late this week.", "Tuesday", "Wednesday",
     "The website says the late opening is on", "Ana's friend says it is on"),
]
