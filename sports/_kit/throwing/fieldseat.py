"""The scripted athletes of a single final as a platform seat (core 0.5.6, core/platform_seat.py): their program, run
by the core in a process of its own on a player seat's CPUs. It sees what Throws.platform_observe gives (a scripted
athlete on turn standing ready, seen with a seat's latency) and answers once per trial with that athlete's stance and
plan, which reach the match's world through the act path (received at r, in effect at r + L) and are recorded as
command rows (a replay applies them and never runs this program).

    levels 1-3   the level's technique, or its bold one from round BOLD_FROM on while behind the leader (field.Field
                 .commands): a fixed open-loop plan; they read the public standings only
    a BOSS       its rehearsals (field.Field.options and pick: the sport's BOSS) in a world of its own here, under the
                 truth it may read (the round's wind, its own timing error, the player's last trial: D11, parity TP2);
                 it sends the farthest valid rehearsal's commands, its release moved against its timing error

The stance and the plan go in one reply and take effect at the same control step, as the offline searches and the
rehearsals throw them (World.throw with react 0): the robot is placed and starts its plan at once, so a rehearsal is
the trial it throws."""
from __future__ import annotations

from kit.throwing import field as fieldmod, scene, world as worldmod
from kit.throwing.world import GROUPS

ALL = ",".join(GROUPS)


class FieldProgram:
    def __init__(self, ev, cfg):
        self.ev = ev
        self.field = fieldmod.Field(ev, int(cfg.level or 1))
        self.F = None
        if self.field.boss is not None:               # its rehearsals' world (the match's own physics)
            self.F = worldmod.World(ev, scene.dressing(ev.venue, event=ev.name, default=ev.scene))
        self.done: set = set()                        # the units it has answered

    def decide(self, job: dict) -> dict:
        obs = job.get("obs")
        if not obs or obs["unit"] in self.done:
            return {"commands": []}
        self.done.add(obs["unit"])
        i, behind = int(obs["i"]), bool(obs["behind"])
        if self.field.boss is None:
            stance, plan = self.field.commands(i, behind)
            note = {"bold": True} if behind and self.field.bold is not self.field.tech else {}
            info = {"state": obs["k_seen"]}
        else:
            t = obs["truth"]
            wind, jitter = t["wind"], float(t["jitter_s"])
            opts = self.field.options(self.F, i, obs["round"], wind, jitter)
            _, note = self.field.boss.pick(self.F, opts, i, fieldmod.SIZE - 1, wind, jitter, t["rival"])
            b = note["boss"]
            stance, plan = next(c[2] for c in self.field.boss.cands if (c[0], c[1]) == (b["technique"],
                                                                                        b["shift_ms"]))
            plan = dict(plan, release_s=round(plan["release_s"] - jitter, 4))   # as boss.trial throws it
            info = {"state": obs["k_seen"], "truth": obs["k_seen"]}
        cmds = [{"type": "stance", "x": stance["x"], "y": stance["y"], "facing": stance["facing"]},
                {"type": "plan", "groups": ALL, "rows": plan["rows"], "qd": plan["qd"],
                 "release_s": plan["release_s"], **({"note": note} if note else {})}]
        return {"commands": cmds, "info_steps": info}
