"""The practice player's strength (sport.toml [devworld.practice_player] strength; C3 "how to check"): its default mode
(practice_player/strong.py Strong) on side A of a match world against the scripted pair at a level (1-3; 3 the privileged level), its
side's true ball and wind as the practice world gives them (plugin.with_truth), nothing rendered, in this process; the
first server by the match's coin toss (PP_PIN=1: the practice player first).

    python3 screen/pp_strength.py LEVEL SEED...     one JSON line per match (reference_check.py's fields)
    python3 reference_check.py sum FILE...          the table per level
(in the sport's directory, the repository and its framework on the path)"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE / "practice_player")]

import reference_check as RC  # noqa: E402
import strong  # noqa: E402
from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from plugin import PIN, with_truth  # noqa: E402

PINNED = bool(os.environ.get("PP_PIN"))        # PP_PIN=1: the practice player serves first in every match (pin_first);
                                               # else the match's coin toss (plugin.first_toss), as in a real match

PLUGIN = str(HERE / "plugin.py")

LATE = [(int(d), float(w)) for d, w in (x.split(":") for x in os.environ["PP_LATE"].split(","))] \
    if os.environ.get("PP_LATE") else None     # PP_LATE="0:0.889,1:0.097,...": each act of ours takes effect d control
                                                # steps after the state it was made on, d drawn per act (1x: measured)


class Late:
    """Our player with each act held d steps (LATE; one act in flight meanwhile, as live: no new act); an act still
    held when its point ends is dropped (as a unit's acts are)."""

    def __init__(self, player, seed):
        import random
        self.p, self.held, self.rng = player, None, random.Random(7919 * seed + 1)
        self.ds, self.ws = [d for d, _ in LATE], [w for _, w in LATE]
        self.counts = {}

    def __getattr__(self, k):
        return getattr(self.p, k)

    def act(self, view):
        st = view.get("state") or {}
        k = int(round(float(st.get("time_s", 0.0)) * 100))
        key = (st.get("situation") == "between_rallies", str(st.get("score")))
        if self.held is not None:
            due, body, key0 = self.held
            if key != key0:
                self.held = None
                self.counts["dropped"] = self.counts.get("dropped", 0) + 1
            elif k < due:
                return None
            else:
                self.held = None
                return body
        body = self.p.act(view)
        if body is None:
            return None
        d = self.rng.choices(self.ds, self.ws)[0]
        self.counts[d] = self.counts.get(d, 0) + 1
        if d == 0:
            return body
        self.held = (k + d, body, key)
        return None



class Late2(Late):
    """PP_LATE_MODE=2: our player called at its own cadence (local_every_s) as at x1, this wrapper at every step: each
    reply (its batch's acts together) takes effect d steps late (LATE: the world's own delay of our acts at x1, effect
    step - the step of the state it was made on); the next call at its own step, unless the reply is still held then
    (the practice loop waits for its effect); one held when its point ends is dropped."""

    local_every_s = 0.01

    def __init__(self, player, seed):
        super().__init__(player, seed)
        self.every = max(1, int(round(float(getattr(player, "local_every_s", 0.01)) * 100)))

    def act(self, view):
        st = view.get("state") or {}
        k = int(st.get("step", round(float(st.get("time_s", 0.0)) * 100)))
        key = (st.get("situation") == "between_rallies", str(st.get("score")))
        if self.held is not None:
            due, body, key0 = self.held
            if key != key0:
                self.held = None
                self.counts["dropped"] = self.counts.get("dropped", 0) + 1
            elif k < due:
                return None
            else:
                self.held = None
                return body
        if k % self.every:
            return None
        body = self.p.act(view)
        if body is None:
            return None
        d = self.rng.choices(self.ds, self.ws)[0]
        self.counts[d] = self.counts.get(d, 0) + 1
        if d == 0:
            return body
        self.held = (k + d, body, key)
        return None


def pp_match(level=3, seed=1, cls=None) -> dict:
    t0 = time.monotonic()
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="beachvolleyball", format="match", seats=("A",), seed=seed, first="A",
                      action_level="low", level=level, params=PIN if PINNED else None)
    built, build, count = [], sport.build, {"hits": 0, "returns": 0, "open": False}

    def counted(c):
        m = build(c)
        m.pp_touches, m.pp_incoming, m.pp_open, m.pp_pt = [], [], None, [-1, 0]   # (pp_pt: points played, crossings)
        with_truth(m, "A")
        step = m.step

        def stepped():
            v0 = [round(float(x), 2) for x in m.W.ball.v]
            events = step()
            for e in events or []:
                if e["kind"] == "cross":                    # (their ball crossing towards us: for the receive datasets)
                    if m.pp_pt[0] != len(m.points):
                        m.pp_pt = [len(m.points), 0]
                    m.pp_pt[1] += 1
                    ours_i = [i for i in range(len(m.team)) if m.team[i] == "A"]
                    side = m.side_of_robot(ours_i[0]) if ours_i else 0
                    v = [round(float(x), 3) for x in m.W.ball.v]
                    if side and v[0] * side > 0:
                        rs = [m.W.robot_state(i) for i in ours_i]
                        m.pp_open = {"t": round(m.k / 100.0, 2), "p": [round(x, 3) for x in e["point"]], "v": v,
                                     "ours": [[r["x"], r["y"], r["yaw"]] for r in rs], "touched": False,
                                     "crossing": m.pp_pt[1]}         # (1: their service; more: a rally ball)
                        m.pp_incoming.append(m.pp_open)
                elif e["kind"] == "land" and m.pp_open is not None:
                    m.pp_open.update(land=[round(x, 3) for x in e["point"]], t_land=round(m.k / 100.0, 2))
                    m.pp_open = None
                if e["kind"] == "touch" and m.pp_open is not None and m.team[e["robot"]] == "A":
                    m.pp_open["touched"], m.pp_open["t_touch"] = True, round(m.k / 100.0, 2)
                    m.pp_open = None
                if e["kind"] == "touch":
                    ours = m.team[e["robot"]] == "A"
                    if ours:                           # (our touches: the part, the ball's velocity before, after)
                        m.pp_touches.append([round(m.k / 100.0, 2), e["robot"], e["part"], v0,
                                          [round(float(x), 2) for x in m.W.ball.v]])
                    count["hits"] += ours and not count["open"]
                    count["open"] = ours
                elif e["kind"] == "cross" and count["open"]:
                    count["returns"] += bool(e.get("inside"))
                    count["open"] = False
            return events
        m.step = stepped
        RC.tallied(m)
        RC.received(m)
        RC.falls(m)
        m.fall_at, step2, down = [], m.step, set()

        def why(i):                                    # D11's three conditions at the fall: the pelvis's height, the
            W, d, f6 = m.W, m.W.data, np.zeros(6)      # trunk's tilt, the load's window mean; the parts' sand and net
            g, keys = W.contacts()
            parts = {}
            for c in np.flatnonzero(W._load_who[keys] == i):
                mujoco.mj_contactForce(W.model, d, int(c), f6)
                b = W.model.body(W.model.geom_bodyid[g[c][0] if W.not_feet[g[c][0]] == i else g[c][1]]).name
                parts[b] = round(parts.get(b, 0.0) + float(f6[0]), 1)   # (load now, N, by body)
            return {"z": round(float(d.xpos[W.pelvis[i]][2]), 3),
                    "tilt": round(math.degrees(math.acos(max(-1.0, min(1.0, float(d.xmat[W.torso[i]][8]))))), 1),
                    "load": round(float(W.load_peak[i]), 1), "parts": parts}

        def fell():                                    # (when our robots go down: the screening's trace)
            events = step2()
            for i in range(len(m.team)):
                if m.team[i] == "A" and m.W.fallen(i):
                    if i not in down:
                        m.fall_at.append([round(m.k / 100.0, 2), i, why(i)])
                        down.add(i)
                else:
                    down.discard(i)
            return events
        m.step = fell
        built.append(m)
        return m
    sport.build = counted
    player = (cls or strong.Strong)(local.seat_spec(sport, cfg, "A", plugin=PLUGIN), "A", seed)
    if os.environ.get("PP_TRACE"):
        player.log = []
    seat = (Late2 if os.environ.get("PP_LATE_MODE") == "2" else Late)(player, seed) if LATE else player
    r = local.play(sport, cfg, {"A": seat}, plugin=PLUGIN, render=False, every=1)
    m = built[-1]
    return {"level": level, "seed": seed, "won": r["winner"] == "A", "first": m.order[0], "pinned": PINNED, "scores": [m.score["A"], m.score["scripted"]],
            "falls": m.fall_count, "late": seat.counts if LATE else None, "game_s": round(m.k / 100.0, 1), "wall_s": round(time.monotonic() - t0, 1),
            "report": {"legal returns": [count["returns"], count["hits"]], **RC.services(m)}, "rallies": RC.rallies(m),
            "receives": RC.receives(m), "fall_at": m.fall_at, "incoming": m.pp_incoming, "touches": m.pp_touches, "points": [[m.team[p["server"]] if p.get("server") is not None else None,
                                                    p["winner"], p["rule"], str(p["why"])[:60], p["t"]] for p in m.points],
            **({"trace": player.log} if player.log is not None else {})}


if __name__ == "__main__":
    lv = int(sys.argv[1])
    for s in sys.argv[2:]:
        print(json.dumps(pp_match(lv, int(s))), flush=True)
