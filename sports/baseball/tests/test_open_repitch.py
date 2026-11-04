"""The open reference (builtin_players.OpenReference, the low tasks' oracle) pitches again when the world refused its
pitch's plan. In real time (play) a part that reaches the world after its k0 has the rows of passed steps skipped and
the jump refused (11-02, ro-bb-x1 at x1: six parts 127-603 steps late, two pitches lost to the pitch timer with the
bases loaded). Here its camera thread's steps (decide, acts_of, send) in a practice world at the low level, seat A
fielding first, the first pitch's first part held back until LATE steps past its k0: refused, its later parts not
sent, the next view's pitch taken, the ball released before the pitch clock runs out.
Run alone: PYTHONPATH=framework:. python -m pytest sports/baseball/tests/test_open_repitch.py (a minute)."""
import os
import sys
from pathlib import Path

from core import local, practice, taskspec
from core.episode import load_plugin
from core.sport import MatchConfig

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)

import builtin_players as BP  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
from world import DT  # noqa: E402

LATE = round(0.6 / DT)           # control steps past its k0: the first pitch's first part reaches the world then (0.4 s: at 20 ms its jump is within one step's move, taken)
STEPS = round(20.0 / DT)
PARTS = {0.01: 3, 0.02: 2}[DT]    # one pitch's parts (split_plan, REQUEST_BYTES each): half the rows at 20 ms


def test_a_refused_pitch_is_pitched_again():
    saved_env, saved_path = os.environ.get("PRACTICE_PLAYER_LOCAL"), list(sys.path)
    os.environ["PRACTICE_PLAYER_LOCAL"] = "partner:Partner"
    sys.path.insert(0, str(HERE / "practice_player"))
    try:
        refused_pitch_is_pitched_again()
    finally:
        sys.path[:] = saved_path
        if saved_env is None:
            os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        else:
            os.environ["PRACTICE_PLAYER_LOCAL"] = saved_env


def refused_pitch_is_pitched_again():
    taskspec.reset()
    cfg = MatchConfig(sport=SPORT.name, format="single", seats=("A",), seed=1, level=1, action_level="low")
    w = practice.PracticeWorld(PLUGIN, cfg, "A", "practice_player", 1, {"first": "opponent"})
    try:
        p = BP.OpenReference(local.seat_spec(SPORT, w.cfg, "A", plugin=PLUGIN), "A", 1)
        p.ahead = BP.PITCH_AHEAD                        # as play() sets it
        sent = []                                       # (step it took effect, its k0, why refused)

        def call(ep, body):
            assert ep == "act" and body.get("entity") == "pitcher", body
            if not sent:                                # the first pitch's first part: LATE steps past its k0
                while w.m.k < body["k0"] + LATE:
                    w.step({"acts": [], "n": 1})
            r = w.step({"acts": [body], "n": 1})
            res = r["results"][0]
            sent.append((w.m.k, body["k0"], (res.get("took_effect") or {}).get("rejected")))
            return {**res, "now": r["now"]}

        clock, released = None, None
        while w.m.k < STEPS and released is None:
            now = w.state("A")
            g = now.get("game") or {}
            if g.get("batting") != "you" and g.get("stage") == "ready":
                clock = g.get("pitch_clock_s")
                acts = BP.acts_of(p.decide({"state": now, "observation": {}}))
                if acts:
                    p.send(call, acts)
                    continue
            elif g.get("stage") == "pitch":
                released = (w.m.k, clock)
            w.step({"acts": [], "n": 1})
    finally:
        w.close()
    first, *again = sent
    assert first[0] >= first[1] + LATE and first[2], sent              # late: refused
    assert len(again) == PARTS and not any(x[2] for x in again), sent   # its other parts not sent; pitched again: taken
    assert again[0][1] > first[0], sent
    assert released is not None and released[1] > 0, (released, sent)  # released before the pitch clock ran out
