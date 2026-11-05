"""The scripted athletes of the single format: seven robots of one level throwing through the same world (same robot,
wind and release scatter as the player). A level is a technique (sports/<event>/techniques.json, found on the way to the
best one by sports/_kit_offline/throwing/optimize.py), data in sport.toml [spec] field_levels: the technique and how far apart the seven
aim (their facings spread evenly over `spread` degrees). A level's bold technique (techniques.json <technique>_bold,
if there is one: farther, valid less often) is what its athletes throw from round BOLD_FROM on while they do not lead
the final (they react to the standings, the player's marks included). They do not read the wind. A boss level
({boss = true}) is the sport's own BOSS (ThrowEvent.boss, opt-in: None by default): it picks each throw itself
(boss.pick(world, boss.options(world, i, n, wind, jitter_s), i, n, wind, jitter_s, rival) -> the world's result and
what the trial record adds, whatever boss.extend(world, opts, wind, jitter_s) threw into the options in between;
rival: what a BOSS may read of the player, its best mark so far, its number of trials, the commands its robot took in
its last trial (World.sent, for World.replay) and its gripper timing error of the round). A BOSS's timing is measured
(Field.parity, core/parity.py): one decision per trial, on the truth (the true wind, the player's commands), and its
plan's parts, which take effect no sooner than the seat's D + L (World.react). A level whose data is not in the tree
(a practice tree without the sport's private files) is refused."""
from __future__ import annotations

import numpy as np

from core.parity import ParityStats

SIZE = 8                                  # a final: the player + 7 scripted athletes
BOLD_FROM = 4                             # the last three rounds: a scripted athlete behind the leader takes a risk


class Field:
    def __init__(self, ev, level: int):
        lv = ev.levels[str(level)]
        missing = ev.boss is None if lv.get("boss") else lv["technique"] not in ev.techniques
        if missing:
            raise RuntimeError(f"level {level}'s data is not in this tree (the official sim's private files; a "
                               "practice tree holds no scripted field)")
        self.ev, self.boss = ev, None
        self.parity = ParityStats()               # a BOSS's measured timing (core/parity.py; Match.platform_report)
        if lv.get("boss"):
            self.boss = ev.boss(ev)               # the sport's own (e.g. a private module), built only here
        else:
            self.tech, self.spread = ev.techniques[lv["technique"]], lv["spread"]
            self.bold = ev.techniques.get(lv["technique"] + "_bold", self.tech)

    def throw(self, world, i: int, behind: bool, wind, jitter_s: float, rival: dict | None = None) -> tuple[dict, dict]:
        """Scripted athlete i's trial in `world` (theirs) under the round's wind and its own timing error, `behind` the
        leader from round BOLD_FROM on: the world's result and what the trial record adds ({"bold": True} when it threw
        the bold technique; the BOSS's choice). Only a BOSS reads `rival` (the player: see above)."""
        if self.boss is not None:
            return self.pick(world, self.options(world, i, 0, wind, jitter_s), i, behind, wind, jitter_s, rival)
        stance, plan = self.commands(i, behind)
        start = stance["x"], stance["y"], float(np.radians(stance["facing"]))     # as sport.start(stance)
        r = world.throw(plan["rows"], plan["release_s"], start, wind, jitter_s, qd=plan["qd"])
        return r, {"bold": True} if behind else {}

    def options(self, world, i: int, rnd: int, wind, jitter_s: float) -> dict:
        """What scripted athlete i may throw in round rnd, thrown before the player's trial before it has ended
        (fieldproc): {behind: throw(...)} for each way it may go (both from BOLD_FROM on; one throw if its level has
        no bold technique), or the BOSS's own (boss.options(world, i, n, wind, jitter_s))."""
        if self.boss is not None:
            return self.boss.options(world, i, SIZE - 1, wind, jitter_s)
        out = {False: self.throw(world, i, False, wind, jitter_s)}
        if rnd >= BOLD_FROM:
            out[True] = (out[False][0], {"bold": True}) if self.bold is self.tech else \
                self.throw(world, i, True, wind, jitter_s)
        return out

    def extend(self, world, opts: dict, wind, jitter_s: float) -> bool:
        """Throw one more trial into these options that pick may use (fieldproc, when it has nothing else to do):
        a BOSS's (boss.extend(world, opts, wind, jitter_s)); False when there is none."""
        return self.boss is not None and self.boss.extend(world, opts, wind, jitter_s)

    def pick(self, world, opts: dict, i: int, behind: bool, wind, jitter_s: float, rival: dict | None) -> tuple:
        """The trial throw(world, i, behind, wind, jitter_s, rival) gives, from its options (a BOSS's own pick may
        throw more in `world`: boss.pick(world, opts, i, n, wind, jitter_s, rival))."""
        if self.boss is None:
            return opts[behind]
        r, how = self.boss.pick(world, opts, i, SIZE - 1, wind, jitter_s, rival)
        self.parity.decision(0, {"truth": 0})    # at its trial's start, on the true wind and the player's commands
        for sent, effect in r.get("parts", ()):
            self.parity.effect(sent, effect)
        return r, how

    def commands(self, i: int, bold: bool = False) -> tuple[dict, dict]:
        """The low-level commands (stance, plan) of scripted athlete i (0..6): its level's technique, or the bold one."""
        stance, plan = (self.bold if bold else self.tech).commands(self.ev.robot)
        return {**stance, "facing": round(stance["facing"] + self.spread * (i / (SIZE - 2) - 0.5), 3)}, plan
