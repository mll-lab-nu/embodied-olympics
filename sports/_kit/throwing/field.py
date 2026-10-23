"""The scripted athletes of the single format: seven robots of one level throwing through the same world (same robot,
wind and release scatter as the player). A level is a technique (sports/<event>/techniques.json, found on the way to the
best one by sports/_kit_offline/throwing/optimize.py), data in sport.toml [spec] field_levels: the technique and how far apart the seven
aim (their facings spread evenly over `spread` degrees). A level's bold technique (techniques.json <technique>_bold,
if there is one: farther, valid less often) is what its athletes throw from round BOLD_FROM on while they do not lead
the final (they react to the standings, the player's marks included). They do not read the wind."""
from __future__ import annotations

SIZE = 8                                  # a final: the player + 7 scripted athletes
BOLD_FROM = 4                             # the last three rounds: a scripted athlete behind the leader takes a risk


class Field:
    def __init__(self, ev, level: int):
        lv = ev.levels[str(level)]
        self.ev, self.tech, self.spread = ev, ev.techniques[lv["technique"]], lv["spread"]
        self.bold = ev.techniques.get(lv["technique"] + "_bold", self.tech)

    def commands(self, i: int, bold: bool = False) -> tuple[dict, dict]:
        """The low-level commands (stance, plan) of scripted athlete i (0..6): its level's technique, or the bold one."""
        stance, plan = (self.bold if bold else self.tech).commands(self.ev.robot)
        return {**stance, "facing": round(stance["facing"] + self.spread * (i / (SIZE - 2) - 0.5), 3)}, plan
