"""amfootball's black-box practice player (sport.toml [devworld.practice_player]): the practice team a seat may play
against in a practice world (opponent "practice_player"), a program of the platform's in its own container, at the
high action level (walk / stand / throw / snap / handoff / tackle / block, the kick and try declarations; since
amfootball-2 one realtime batch per call, {"acts": [...]}: every robot whose command changed, as the platform seat's
program does). Declared non-official: none of the scripted levels (af_coach.py) and none of the sport's files (af_plays.py and
afrules.py are its own copies of the playbook and the rule constants: practice_player/sync.py).

    Practice(spec, seat, seed).act(view) -> {"type": ..., "entity": "N", ...} | None

The strongest program we have at this interface: the playbook's level 4 (level 3, the strongest scripted level, with
the quick passing game: af_plays.Playbook._pass4) on the true state its seat gets in a practice world (declared: sport.toml [devworld.practice_player] truth_state; the referee's
`practice_truth`: the ball and every robot in its team's frame, no latency) instead of a camera model. Without that
field it plays on its own robots and the referee's information only (the ball's spot; opponents unseen).
Deterministic.
"""
from __future__ import annotations

import numpy as np

import af_plays as PB

BATCH_TOL = 0.005                      # a walk / stand / block is resent unless it repeats the last one within this
LEVEL = 4                              # level 3 + the quick passing game (never an official level)


class _View:
    def __init__(self, k, seed, tr, ref):
        self.k, self.seed, self._tr, self._ref = k, seed, tr, ref

    def truth(self, team):
        return self._tr

    def referee(self, team):
        return self._ref


class Practice:
    def __init__(self, spec, seat, seed=0):
        self.team = seat[0]
        self.other = "B" if self.team == "A" else "A"
        self.seed = int(seed)
        self.robots = [str(r) for r in spec["your_robots"]]
        self.pb = PB.Playbook(self.team, LEVEL)
        w = (spec.get("robot") or {}).get("walk") or {}
        if w.get("range_max"):
            PB.FC.WALK_HI, PB.FC.WALK_LO = tuple(w["range_max"]), tuple(w["range_min"])
        self.rr, self.last = 0, {}
        self.stats = {"acts": 0, "truth": 0, "blind": 0}

    def _world(self, state):
        robots = {}
        for n, st in (state.get("robots") or {}).items():
            p, v = st["pose"], st.get("velocity") or {}
            robots[f"{self.team}{n}"] = dict(xy=np.array([p["x"], p["y"]]), yaw=float(p["yaw"]),
                                             v=np.array([v.get("vx", 0.0), v.get("vy", 0.0)]),
                                             fallen=bool(st.get("fallen")), injured=bool(st.get("injured")))
        ref = state.get("referee") or {}
        t = ref.get("practice_truth")
        holder, ball, bz, bv, bvz, bs = None, None, 0.0, np.zeros(2), 0.0, None
        for n, st in (state.get("robots") or {}).items():
            if st.get("has_ball"):
                holder = f"{self.team}{n}"
        if t is not None:
            self.stats["truth"] += 1
            for name, o in t["robots"].items():
                if name.startswith("them"):
                    robots[f"{self.other}{name[4:]}"] = dict(xy=np.array([o["x"], o["y"]]), yaw=float(o["yaw"]),
                                                             v=np.array(o.get("v") or [0.0, 0.0]),
                                                             fallen=o["fallen"], injured=o["injured"])
            h = t.get("holder")
            holder = None if h is None else (f"{self.team}{h[2:]}" if h.startswith("us") else f"{self.other}{h[4:]}")
            ball, bz = np.array(t["ball"][:2]), float(t["ball"][2])
            bv, bvz = np.array(t["ball_v"][:2]), float(t.get("ball_vz", 0.0))
            bs = t.get("ball_state")
        else:
            self.stats["blind"] += 1
            if ref.get("ball_spot") is not None:
                ball = np.asarray(ref["ball_spot"], float)
        return dict(robots=robots, ball=ball, ball_z=bz, ball_v=bv, ball_vz=bvz, holder=holder, ball_state=bs)

    def act(self, view):
        state = view["state"]
        k = int(state.get("step") or 0)
        tr = self._world(state)
        got = self.pb.decide(_View(k - k % self.pb.lv["every"], self.seed, tr, state.get("referee") or {}))
        if not got:
            return None
        # one batch per call (amfootball-2): every robot whose command changed (BATCH_TOL; a tackle when its target
        # moved), the ball's acts and the declarations always
        acts = []
        for n in self.robots:
            cmd = got.get(f"{self.team}{n}")
            if cmd is None:
                continue
            prev = self.last.get(n) or {}
            new_decl = (bool(cmd.get("try")) and prev.get("try") != cmd.get("try")) or \
                (bool(cmd.get("kick")) and prev.get("kick") != cmd.get("kick"))
            if cmd["type"] in ("walk", "stand", "block") and not new_decl and _same(cmd, prev, BATCH_TOL):
                continue                              # (only a repeat: a walk held back until it changed by 0.08
            if cmd["type"] == "tackle" and prev.get("type") == "tackle" and \
                    max(abs(float(a) - float(b)) for a, b in zip(cmd["to"], prev["to"])) < 0.05:
                continue                              # left the formation's small corrections unsent: 8.8 delay-of-
            self.last[n] = cmd                        # game fouls a match, 11-06)
            acts.append({**cmd, "entity": n})
        if not acts:
            return None
        self.stats["acts"] += len(acts)
        return acts[0] if len(acts) == 1 else {"acts": acts}


def _same(a, b, tol=0.08):
    """two walk / stand / block commands that differ by less than tol in every component"""
    if not b or a["type"] != b["type"]:
        return False
    if a["type"] == "stand":
        return True
    if a.get("stiff_arm") != b.get("stiff_arm"):
        return False
    return max(abs(float(x) - float(y)) for x, y in zip(a["v"], b["v"])) < tol
