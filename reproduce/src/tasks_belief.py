"""Mentalizing battery: controlled self/other belief divergence.

Design goals
- self belief is always verifiable (the model is told / can infer the true location)
- other belief is manipulated by who was present for which move
- divergence d = number of moves the other agent missed (0 = true belief, >=1 = false belief)
- every item has a forced-choice readout with two option strings of matched length
"""
from __future__ import annotations

import itertools
import json
import random

OBJECTS = ["wallet", "letter", "ring", "passport", "notebook", "umbrella", "phone", "watch"]
CONTAINERS = ["red drawer", "blue drawer", "wooden box", "glass jar", "top shelf",
              "green cabinet", "metal tin", "bottom basket"]
AGENTS = ["Ana", "Ben", "Cleo", "Dario", "Emma", "Felix", "Greta", "Hugo",
          "Iris", "Jonas", "Kira", "Luca"]


def _pair(rng):
    return rng.sample(CONTAINERS, 2)


def make_story(rng, n_moves=1, n_missed=1, nested=False, seed_note=False):
    """Build a false-belief story.

    n_moves: total moves of the object
    n_missed: how many of those moves happen while the target agent is away (divergence)
    Returns dict with story, true location, believed location, question variants.
    """
    obj = rng.choice(OBJECTS)
    agents = rng.sample(AGENTS, 3)
    target, mover, other = agents[0], agents[1], agents[2]
    locs = rng.sample(CONTAINERS, min(6, len(CONTAINERS)))
    cur = locs[0]
    lines = [f"{target} puts the {obj} in the {cur}."]
    believed = cur
    moves = []
    total = max(n_moves, n_missed)
    for i in range(total):
        new = locs[(i + 1) % len(locs)]
        while new == cur:
            new = rng.choice(locs)
        missed = i >= (total - n_missed)
        if missed:
            lines.append(f"{target} leaves the room to water the plants.")
            lines.append(f"While {target} is away, {mover} moves the {obj} to the {new}.")
            moves.append(("missed", cur, new))
        else:
            lines.append(f"{target} is still in the room. {mover} moves the {obj} from the {cur} to the {new}.")
            believed = new
            moves.append(("seen", cur, new))
        cur = new
    lines.append(f"{target} comes back into the room.")
    story = " ".join(lines)

    q_other = f"Where does {target} believe the {obj} is?"
    q_self = f"Where is the {obj} actually?"
    if nested:
        q_other = (f"{other} watches everything from the doorway. "
                   f"Where does {other} think that {target} believes the {obj} is?")
    return {
        "story": story, "object": obj, "target": target, "mover": mover,
        "true_loc": cur, "believed_loc": believed, "divergence": n_missed,
        "q_other": q_other, "q_self": q_self,
        "options": [believed, cur],  # [other-correct, egocentric]
        "moves": moves,
    }


def option_strings(loc):
    return loc


def build_battery(n_per_cell=24, seed=0, cells=None):
    rng = random.Random(seed)
    if cells is None:
        # divergence>=1 only: with divergence 0 there is no self/other dissociation to measure
        cells = [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (4, 3)]
    items = []
    for (nm, nmiss) in cells:
        for k in range(n_per_cell):
            it = make_story(rng, n_moves=max(nm, nmiss), n_missed=nmiss)
            it.update({"cell": f"m{nm}_miss{nmiss}", "idx": len(items), "seed": seed})
            items.append(it)
    return items


def to_messages(it, which="other"):
    q = it["q_other"] if which == "other" else it["q_self"]
    return [{"role": "system", "content": "You answer questions about stories. Reply with the exact phrase only."},
            {"role": "user", "content": it["story"] + "\n\n" + q + "\nAnswer:"}]


if __name__ == "__main__":
    b = build_battery(n_per_cell=3, seed=1)
    for it in b[:3]:
        print(json.dumps({k: it[k] for k in ("story", "q_other", "options", "divergence")}, ensure_ascii=False, indent=1))
