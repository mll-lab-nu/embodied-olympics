"""The scripted athletes of the single format: seven robots of one level throwing through the same world (same robot,
wind and release scatter as the player). A level is a technique (sports/<event>/techniques.json, found on the way to the
best one by sports/_kit_offline/throwing/optimize.py), data in sport.toml [spec] field_levels: the technique and how far apart the seven
aim (their facings spread evenly over `spread` degrees). A level's bold technique (techniques.json <technique>_bold,
if there is one: farther, valid less often) is what its athletes throw from round BOLD_FROM on while they do not lead
the final (they react to the standings, the player's marks included). They do not read the wind. A boss level
({boss = true}) is the BOSS (ThrowEvent.boss: the sport's own, e.g. sports/javelin/boss.py): privileged, it knows
the true wind and its own timing error and picks each throw by them."""
from __future__ import annotations

import math

SIZE = 8                                  # a final: the player + 7 scripted athletes
BOLD_FROM = 4                             # the last three rounds: a scripted athlete behind the leader takes a risk


class Field:
    def __init__(self, ev, level: int):
        lv = ev.levels[str(level)]
        if (ev.boss is None) if lv.get("boss") else lv["technique"] not in ev.techniques:
            raise RuntimeError(f"level {level}'s data is not in this tree (the official sim's private files; a practice "
                               "tree holds no scripted field)")
        self.ev, self.boss = ev, None
        if lv.get("boss"):
            self.boss = ev.boss(ev)               # the sport's private module, imported only here (official sim)
        else:
            self.tech, self.spread = ev.techniques[lv["technique"]], lv["spread"]
            self.bold = ev.techniques.get(lv["technique"] + "_bold", self.tech)

    def throw(self, world, i: int, behind: bool, wind, jitter_s: float) -> tuple[dict, dict]:
        """Scripted athlete i's trial in `world` (theirs) under the round's wind and its own timing error: the world's
        result and what the trial record adds ({"bold": True} when it threw the bold technique; the BOSS's choice)."""
        if self.boss is not None:
            return self.boss.throw(world, i, SIZE - 1, wind, jitter_s)
        stance, plan = self.commands(i, behind)
        r = world.throw(plan["rows"], plan["release_s"], (stance["x"], stance["y"], math.radians(stance["facing"])),
                        wind, jitter_s, qd=plan["qd"])
        return r, {"bold": True} if behind else {}

    def commands(self, i: int, bold: bool = False) -> tuple[dict, dict]:
        """The low-level commands (stance, plan) of scripted athlete i (0..6): its level's technique, or the bold one."""
        stance, plan = (self.bold if bold else self.tech).commands(self.ev.robot)
        return {**stance, "facing": round(stance["facing"] + self.spread * (i / (SIZE - 2) - 0.5), 3)}, plan
