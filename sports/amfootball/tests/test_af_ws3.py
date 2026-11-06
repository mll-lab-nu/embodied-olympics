"""WS3 (the scripted levels, the practice player): the playbook's logic end to end in the kinematic arena
(tests/af_kinesim.py: no MuJoCo, seconds per game), its declarations, its assignment helper, and the practice player's
copies. The physical ladder (L2 > L1, L3 > L2 in the world) is a batch, not a test: handoff amfb_build/ws3.md."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
for p in (SPORT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import af_playbook as PB  # noqa: E402
import af_kinesim as K  # noqa: E402


def _game(la, lb, seed, half_s=110.0):
    g = K.Arena(seed, {"A": PB.Playbook("A", la), "B": PB.Playbook("B", lb)}, half_s=half_s)
    return g.run(max_steps=int(2 * half_s / K.DT * 1.5))


def test_levels_play_a_game():
    """every level plays: formations set, snaps, hand-offs or passes, tackles; no exception"""
    for la, lb in ((1, 2), (2, 3), (3, 1), (3, 3)):
        g = _game(la, lb, seed=3)
        ev = [e["ev"] for e in g.events]
        assert g.done, (la, lb)
        assert ev.count("snap") >= 3, (la, lb, ev.count("snap"))
        assert any(e in ev for e in ("handoff", "pass", "tackle")), (la, lb)
        assert any(e in ev for e in ("tackle", "touchdown", "dead")), (la, lb)


def test_commands_are_well_formed():
    """the commands of every level in every phase are INTERFACES §3 dicts"""
    seen = set()

    class Check(PB.Playbook):
        def decide(self, w):
            out = super().decide(w)
            for r, c in out.items():
                assert r[0] == self.team and 1 <= int(r[1:]) <= PB.TEAM_SIZE
                t = c["type"]
                seen.add(t)
                assert t in ("walk", "stand", "throw", "snap", "handoff", "tackle", "block"), c
                if t in ("walk", "block"):
                    assert len(c["v"]) == 3 and all(abs(x) <= 1.0 + 1e-9 for x in c["v"]), c
                    assert c.get("stiff_arm") in (None, "left", "right")
                if t == "tackle":
                    assert len(c["to"]) == 2 and len(c["tv"]) == 2
                if t == "throw":
                    assert len(c["to"]) == 2 and 0 < c["speed"] <= PB.THROW_VMAX + 1e-9
                if t in ("snap", "handoff"):
                    assert 1 <= c["to"] <= PB.TEAM_SIZE
                assert c.get("kick") in (None, "punt", "field_goal")
                assert c.get("try") in (None, 1, 2)
                assert c.get("grip") in (None, "close", "open")
                assert all(np.isfinite(x) for v in c.values() if isinstance(v, list) for x in v)
            return out
    for lv in (1, 2, 3):
        g = K.Arena(5 + lv, {"A": Check("A", lv), "B": Check("B", 4 - lv if lv != 2 else 3)}, half_s=80.0)
        g.run(max_steps=8000)
    assert {"walk", "stand", "snap", "tackle", "block"} <= seen, seen


def test_fourth_down_declarations():
    """4th down: L1 kicks (a field goal in range, else a punt); L3 goes for it on 4th and inches, kicks otherwise"""
    def ref(los, dist, down=4, diff=0, left=500.0):
        return dict(score={"us": 10 + diff, "them": 10}, period=1, clock_left_s=left, state="ready", possession="us",
                    down=down, scrimmage_x=los, distance_m=dist, to_gain_x=los + dist, goal_to_go=False,
                    play_clock_s=20.0, ball_spot=[los, 0.0], try_points=None, try_options=[],
                    kick_options=["punt"] + (["field_goal"] if los >= PB.FG_RANGE else []), overtime=None)
    l1, l3 = PB.Playbook("A", 1), PB.Playbook("A", 3)
    fg_x = PB.FG_RANGE + 1.0
    assert l1._fourth(ref(-5.0, 0.2), -5.0, 4, 0.2, None, 0) == "punt"
    assert l1._fourth(ref(fg_x, 2.0), fg_x, 4, 2.0, None, 0) == "field_goal"
    assert l3._fourth(ref(-5.0, 2.5), -5.0, 4, 2.5, None, 0) == "punt"
    gx = PB.FG_RANGE - 3.0                                                     # just outside the range
    assert l3._fourth(ref(gx, 0.2), gx, 4, 0.2, None, 0) is None
    assert l3._fourth(ref(fg_x, 2.0), fg_x, 4, 2.0, None, 0) == "field_goal"
    assert l3._fourth(ref(-2.0, 3.0), -2.0, 4, 3.0, 60.0, -7) is None          # behind late: go


def test_declarations_reach_the_referee():
    """the arena sees punts / field goals and tries: the declarations are sent while ready"""
    evs = []
    for s in (1, 2):
        evs += [e["ev"] for e in _game(1, 3, seed=s, half_s=150.0).events]
    assert "punt" in evs or "field_goal" in evs
    assert "try_kick" in evs or "try_choice" in evs or "touchdown" not in evs


def test_hungarian_is_optimal():
    rng = np.random.default_rng(0)
    for n, m in ((3, 3), (4, 6), (5, 5), (2, 7)):
        for _ in range(20):
            c = rng.random((n, m))
            cols = PB.hungarian(c)
            got = sum(c[i, j] for i, j in enumerate(cols))
            best = min(sum(c[i, j] for i, j in enumerate(p)) for p in itertools.permutations(range(m), n))
            assert len(set(cols)) == n and abs(got - best) < 1e-9


def test_practice_player_copies_in_step():
    sys.path.insert(0, str(SPORT / "practice_player"))
    import sync
    assert (SPORT / "practice_player" / "af_plays.py").read_text() == sync.plays_text()
    assert (SPORT / "practice_player" / "afrules.py").read_text() == sync.rules_text()


def test_practice_player_acts():
    """the practice player (level 3 on practice_truth) answers one act per call for its own robots"""
    sys.path.insert(0, str(SPORT / "practice_player"))
    import team as T
    p = T.Practice({"your_robots": list(range(1, PB.TEAM_SIZE + 1))}, "A", 7)
    robots = {str(i): {"pose": {"x": -9.0, "y": (i - 4) * 1.0, "yaw": 0.0}, "velocity": {"vx": 0.0, "vy": 0.0},
                       "fallen": False, "injured": False, "has_ball": False} for i in range(1, PB.TEAM_SIZE + 1)}
    truth = {"ball": [-7.6, 0.0, 0.1], "ball_v": [0.0, 0.0], "ball_vz": 0.0, "ball_state": "dead", "holder": None,
             "robots": {f"them{i}": {"x": -5.0, "y": (i - 4) * 1.0, "yaw": 3.14, "v": [0.0, 0.0], "fallen": False,
                                     "injured": False} for i in range(1, PB.TEAM_SIZE + 1)}}
    ref = dict(score={"us": 0, "them": 0}, period=1, clock_left_s=600.0, state="ready", possession="us", down=1,
               scrimmage_x=-7.62, distance_m=3.05, to_gain_x=-4.57, play_clock_s=24.0, ball_spot=[-7.62, 0.0],
               try_points=None, try_options=[], kick_options=["punt"], practice_truth=truth)
    acts = [p.act({"state": {"step": k, "robots": robots, "referee": ref}}) for k in range(0, 40)]
    acts = [a for a in acts if a]
    assert acts and all(a["entity"] in robots for a in acts)
    assert len({a["entity"] for a in acts}) >= min(PB.TEAM_SIZE, 5)
    assert p.stats["truth"] == 40


def test_stillness_history_one_call_per_step():
    """the practice player decides at every call on the step rounded to the decision period: the stillness history
    keeps one entry per step, so a robot standing still for over a second is still (else it never snaps)"""
    pb = PB.Playbook("A", 3)
    me = f"A{1}"
    tr = {"robots": {me: dict(xy=np.array([-8.0, 0.0]), yaw=0.0, v=np.zeros(2), fallen=False, injured=False)}}
    for k in range(0, 120):                         # one call per control step, k rounded as practice_player/team.py
        pb._track(k - k % pb.lv["every"], tr)
    assert len({kk for kk, _ in pb.hist}) == len(pb.hist)
    assert pb._still(me, 115)
    tr["robots"][me]["xy"] = np.array([-7.8, 0.0])  # 0.2 m in 0.1 s: moving
    pb._track(120, tr)
    assert not pb._still(me, 120)


def test_untracked_holder_is_unknown():
    """an opponent runner the camera model lost (holder not among the robots it shows) is treated as unknown"""
    pb = PB.Playbook("B", 3)
    tr = {"robots": {f"B{i}": dict(xy=np.array([-3.0, i - 4.0]), yaw=0.0, v=np.zeros(2), fallen=False,
                                   injured=False) for i in range(1, PB.TEAM_SIZE + 1)},
          "holder": "A2", "ball": np.array([1.0, 0.0]), "ball_z": 0.6, "ball_v": np.zeros(2), "ball_vz": 0.0,
          "ball_state": "held"}
    ref = dict(score={"us": 0, "them": 0}, period=1, clock_left_s=500.0, state="play", possession="them", down=1,
               scrimmage_x=-2.0, distance_m=3.0, play_clock_s=None, ball_spot=None, try_options=[], kick_options=[])
    pb.play = dict(kind="defence", side=1.0, concept=None, blitz=False)
    pb.k0, pb.t = 0, 1.0
    out = pb._in_play(10, tr, ref)
    assert out and all(c["type"] in ("walk", "stand", "tackle", "block") for c in out.values())
