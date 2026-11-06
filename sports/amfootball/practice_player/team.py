"""amfootball's black-box practice player (sport.toml [devworld.practice_player]): the practice team a seat may play
against in a practice world (opponent "practice_player"), a program of the platform's in its own container, at the
high action level (walk / stand / throw / snap / handoff / tackle / block, the kick and try declarations; one act per
call). Declared non-official: none of the scripted levels (af_coach.py) and none of the sport's files (af_plays.py and
afrules.py are its own copies of the playbook and the rule constants: practice_player/sync.py).

    Practice(spec, seat, seed).act(view) -> {"type": ..., "entity": "N", ...} | None

The strongest program we have at this interface: the playbook's level 3 (the strongest scripted level) on the true
state its seat gets in a practice world (declared: sport.toml [devworld.practice_player] truth_state; the referee's
`practice_truth`: the ball and every robot in its team's frame, no latency) instead of a camera model. Without that
field it plays on its own robots and the referee's information only (the ball's spot; opponents unseen).
Deterministic.
"""
from __future__ import annotations

import numpy as np

import af_plays as PB

LEVEL = 3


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
        # one act per call: the ball's acts and the declarations first (snap, hand-off, throw, a try's or a kick's
        # choice), then the ball carrier and the tacklers, then the others in turn (a walk only when it changed enough)
        order = self.robots[self.rr:] + self.robots[:self.rr]
        holder = tr["holder"]
        best, bkey = None, None
        for i, n in enumerate(order):
            cmd = got.get(f"{self.team}{n}")
            if cmd is None:
                continue
            prev = self.last.get(n) or {}
            new_decl = (bool(cmd.get("try")) and prev.get("try") != cmd.get("try")) or \
                (bool(cmd.get("kick")) and prev.get("kick") != cmd.get("kick"))
            if cmd["type"] in ("walk", "stand", "block") and not new_decl and _same(cmd, prev):
                continue
            if cmd["type"] == "tackle" and prev.get("type") == "tackle" and \
                    max(abs(float(a) - float(b)) for a, b in zip(cmd["to"], prev["to"])) < 0.15:
                continue
            key = (0 if cmd["type"] in ("snap", "handoff", "throw") or new_decl else
                   1 if holder == f"{self.team}{n}" or cmd["type"] == "tackle" else 2, i)
            if bkey is None or key < bkey:
                best, bkey = n, key
        if best is None:
            return None
        cmd = got[f"{self.team}{best}"]
        if bkey[0] == 2:
            self.rr = (self.robots.index(best) + 1) % len(self.robots)
        self.last[best] = cmd
        self.stats["acts"] += 1
        return {**cmd, "entity": best}


def _same(a, b, tol=0.08):
    """two walk / stand / block commands that differ by less than tol in every component"""
    if not b or a["type"] != b["type"]:
        return False
    if a["type"] == "stand":
        return True
    if a.get("stiff_arm") != b.get("stiff_arm"):
        return False
    return max(abs(float(x) - float(y)) for x, y in zip(a["v"], b["v"])) < tol
