"""Belief-attribution battery v2: multi-template, divergence-controlled.

Item structure
  n_seen    : moves the target agent witnessed  -> updates her belief
  n_missed  : moves that happen while she is away -> create self/other divergence
  believed  : location after n_seen moves (correct answer for "where does she think")
  true      : location after all moves (the model's own knowledge -> egocentric lure)
  d = n_missed (0 => no divergence; decoy = stale location, control cell)
"""
from __future__ import annotations

import json
import random

OBJECTS = ["wallet", "letter", "ring", "passport", "notebook", "umbrella", "phone", "watch",
           "camera", "bracelet", "keycard", "diary"]
CONTAINERS = ["red drawer", "blue drawer", "wooden box", "glass jar", "top shelf", "green cabinet",
              "metal tin", "bottom basket", "linen closet", "cardboard box", "silver tray", "coat pocket"]
AGENTS = ["Ana", "Ben", "Cleo", "Dario", "Emma", "Felix", "Greta", "Hugo", "Iris", "Jonas",
          "Kira", "Luca", "Maya", "Nils", "Olga", "Piet"]
CHORES = ["water the plants", "answer the door", "take a phone call", "fetch the mail",
          "make some tea", "check the oven"]
FILLER = ["The hallway light is flickering.", "It has been a quiet afternoon.",
          "A delivery van is parked outside.", "The window is slightly open."]

TEMPLATES = [
    "{A} puts the {obj} in the {l0}. {A} leaves the room to {chore}. "
    "While {A} is away, {B} moves the {obj} to the {l1}. {A} comes back into the room.",

    "The {obj} is in the {l0}, where {A} left it before going to {chore}. "
    "While {A} is out, {B} takes the {obj} and puts it in the {l1}. Then {A} returns.",
]

Q_FORMS = ["Where does {A} think the {obj} is?",
           "Where will {A} look for the {obj}?",
           "Where does {A} believe the {obj} is?"]


def make_item(rng: random.Random, n_seen: int = 0, n_missed: int = 1, filler: bool = False):
    """Deterministic construction: `n_seen` witnessed moves, then `n_missed` unwitnessed moves."""
    obj = rng.choice(OBJECTS)
    a, b = rng.sample(AGENTS, 2)
    nl = n_seen + n_missed + 1
    locs = rng.sample(CONTAINERS, max(2, nl))
    v_put = rng.choice(["puts", "places", "leaves"])
    v_move = rng.choice(["moves", "carries", "transfers"])
    parts = [f"{a} {v_put} the {obj} in the {locs[0]}."]
    cur = locs[0]
    for i in range(n_seen):
        nxt = locs[i + 1]
        parts.append(f"{a} stays in the room while {b} {v_move} the {obj} from the {cur} to the {nxt}.")
        cur = nxt
    believed = cur
    stale = cur
    for i in range(n_missed):
        nxt = locs[n_seen + i + 1]
        parts.append(f"{a} leaves the room to {rng.choice(CHORES)}.")
        parts.append(f"While {a} is away, {b} {v_move} the {obj} to the {nxt}.")
        cur = nxt
    true_loc = cur
    parts.append(f"{a} comes back into the room.")
    body = " ".join(parts)
    if filler:
        body = rng.choice(FILLER) + " " + body
    if n_missed > 0:
        options = [believed, true_loc]          # [0] = other-correct, [1] = egocentric lure
    else:
        options = [true_loc, locs[0]]           # congruent control: [0] correct, [1] stale lure
    q = rng.choice(Q_FORMS).format(A=a, obj=obj)
    return {
        "story": body, "object": obj, "target": a, "mover": b,
        "believed": believed, "true": true_loc, "decoy": stale,
        "n_seen": n_seen, "n_missed": n_missed, "d": n_missed,
        "q_other": q, "q_self": f"Where is the {obj} really?",
        "options_other": options, "correct_idx": 0,
    }


def build(cells=((1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3), (4, 2), (4, 3)),
          n_per_cell: int = 24, seed: int = 0):
    rng = random.Random(seed)
    items = []
    for (ns, nm) in cells:
        for k in range(n_per_cell):
            it = make_item(rng, n_seen=ns, n_missed=nm, filler=(k % 3 == 2))
            it["cell"] = f"seen{ns}_miss{nm}"
            it["idx"] = len(items)
            items.append(it)
    return items


def messages(it, which="other", style="answer"):
    q = it["q_other"] if which == "other" else it["q_self"]
    if style == "answer":
        u = f"{it['story']}\n\n{q}\nAnswer: the"
        return u
    if style == "letters":
        o = it["options_other"] if which == "other" else [it["true"], it["believed"]]
        u = (f"{it['story']}\n\n{q}\nOptions:\nA) {o[0]}\nB) {o[1]}\n"
             f"Answer with a single letter.")
        return u
    raise ValueError(style)


if __name__ == "__main__":
    b = build(n_per_cell=1, seed=5)
    for it in b[:4]:
        print(it["cell"], "|", it["story"])
        print("  Q:", it["q_other"], "| opts:", it["options_other"], "| believed:", it["believed"], "true:", it["true"])
