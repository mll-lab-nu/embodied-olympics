"""SSLS14 (Chi 11-04): the own robots' state (sport.toml [own_state]; plugin.own_state_mode; S14).

  exact   (soccer_ssl-11d and before; since soccer_ssl-12 a match option for experiments): the observation's robots
          carry pose and velocity, exact and without delay; /spec serves [own_state.exact]'s texts
  vision  (the default since soccer_ssl-12) only what a real SSL team gets: no pose, no velocity (sim/world.py OWN_STATE_VISION_DROP), the robots'
          radio feedback (break beam, capacitor, dribbler, armed kick, the command in force); /spec says so; nothing a
          seat reads outside SSL-Vision's detections and the tracker follows its OWN robots' true positions; the
          scripted levels and the built-in reference track their robots from the detections (builtin_players.OwnTracker)
          to within a few centimetres

Run: python3 sports/soccer_ssl/tests/test_ownstate.py [name ...]   (in the sport's image: mujoco, numpy)"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_plugin as T  # noqa: E402

P, DECL = T.P, T.DECL
import builtin_players as BP  # noqa: E402
from core import testkit  # noqa: E402
from core.sport import UNIT_OVER, MatchConfig  # noqa: E402
from sim import world as W  # noqa: E402
from sim.frames import to_team  # noqa: E402

PLUGIN = os.path.join(os.path.dirname(HERE), "plugin.py")


def cfg_of(fmt="match", own_state=None, seed=2, level=2, action_level="low"):
    f = DECL["formats"][fmt]
    params = {} if own_state is None else {"own_state": own_state}
    return MatchConfig(sport="soccer_ssl", format=fmt, seats=tuple(f["seats"]), seed=seed, first="A",
                       level=level if fmt == "match" else None, action_level=action_level, sides=f.get("sides"),
                       params=params)


def play(m, n_steps):
    for _ in range(n_steps):
        if m.phase().state == UNIT_OVER:
            m.resume()
        m.step()


def test_default_is_vision():
    """soccer_ssl-12: no option = "vision"; [spec], [spec_low] and lowlevel_api.describe() carry its texts, which /spec
    serves unchanged, with own_state = "vision" and its note."""
    assert DECL["own_state"]["default"] == "vision"
    import lowlevel_api as LL

    for lvl in ("high", "low"):
        cfg = cfg_of(action_level=lvl)
        m = P.SPORT.build(cfg)
        assert m.own_state == "vision"
        play(m, 30)
        r = m.observe("A")["robots"]["1"]
        assert "pose" not in r and "vel" not in r, r
        sp = P.SPORT.spec(cfg, "A", m)
        assert sp["own_state"] == "vision" and sp["own_state_note"] == DECL["own_state"]["vision"]["note"]
        base = DECL["spec_low" if lvl == "low" else "spec"]["observation"]
        assert sp.get("observation", base) == base and "NO pose" in base
        if lvl == "low":
            assert sp["control_contract"]["feedback"] == LL.describe()["feedback"]
            assert "no pose" in LL.describe()["feedback"]
            assert sp["actions"] == DECL["spec_low"]["actions"]
            assert DECL["own_state"]["exact"]["actions_low"][1] not in sp["actions"]
        ov = m.opponent_view()
        assert ov["own_state"] == "vision" and not any("pose" in u for u in ov["us"].values())


def test_exact_option():
    """own_state = "exact" (soccer_ssl-11d and before; an option for experiments): pose and velocity in the observation
    and the opponent's view; /spec serves [own_state.exact]'s texts."""
    E = DECL["own_state"]["exact"]
    for lvl in ("high", "low"):
        cfg = cfg_of(own_state="exact", action_level=lvl)
        m = P.SPORT.build(cfg)
        assert m.own_state == "exact"
        play(m, 30)
        r = m.observe("A")["robots"]["1"]
        assert "pose" in r and "vel" in r, r
        sp = P.SPORT.spec(cfg, "A", m)
        assert sp["own_state"] == "exact" and sp["own_state_note"] == E["note"]
        assert sp["observation"] == E["observation_low" if lvl == "low" else "observation"]
        if lvl == "low":
            assert sp["control_contract"]["feedback"] == E["feedback_low"]
            assert E["actions_low"][1] in sp["actions"] and E["actions_low"][0] not in sp["actions"]
        ov = m.opponent_view()
        assert all("pose" in u for u in ov["us"].values() if u["on_field"]) and "own_state" not in ov


def test_bad_option_refused():
    try:
        P.SPORT.build(cfg_of(own_state="odometry"))
    except ValueError as e:
        assert "own_state" in str(e)
    else:
        raise AssertionError("own_state = odometry was accepted")


def test_vision_observation_has_no_own_pose():
    """own_state = vision: no pose, vel, vel_body, eta, avoiding for any robot of either level; the radio feedback
    stays; the scripted team's view has none either; /spec carries the option's texts."""
    for lvl in ("high", "low"):
        cfg = cfg_of(own_state="vision", action_level=lvl)
        m = P.SPORT.build(cfg)
        assert m.own_state == "vision"
        play(m, 60)
        obs = m.observe("A")
        for k, r in obs["robots"].items():
            assert not (set(r) & W.OWN_STATE_VISION_DROP), (k, r)
            if r["on_field"]:
                assert {"ball_in_beam", "kicker_charge", "dribbler_rpm"} <= set(r), r
        ov = m.opponent_view()
        assert ov["own_state"] == "vision"
        assert all(set(u) <= {"on_field", "ball_in_beam"} for u in ov["us"].values()), ov["us"]
        sp = P.SPORT.spec(cfg, "A", m)
        obs_text = sp.get("observation", DECL["spec_low" if lvl == "low" else "spec"]["observation"])   # core adds [spec]
        assert sp["own_state"] == "vision" and "NO pose" in obs_text


def own_truth(m):
    """seat A's (blue) OWN robots, world frame (following() also tries the mirrored team frame)."""
    w, mine = m.w, m.team_of_seat("A")
    out = {}
    for rid in w.ids:
        if rid[0] == mine and w.on_field.get(rid):
            p, _ = w.robot_pose(rid)
            out[f"{rid[0]}{rid[1]}.x"], out[f"{rid[0]}{rid[1]}.y"] = p[0], p[1]
    return out


def test_vision_no_own_pose_beyond_vision():
    """SPECLEAK for the own robots under the option: nothing seat A reads (its /spec, its observation) outside
    SSL-Vision's detections and the tracker follows its own robots' true positions (the reference plays the duel on the
    low level, so the robots move)."""
    f = DECL["formats"]["duel"]
    cfg = MatchConfig(sport="soccer_ssl", format="duel", seats=tuple(f["seats"]), seed=3, first="A",
                      action_level="low", params={"own_state": "vision"})
    reads, truths = testkit.seat_reads(P.SPORT, cfg, own_truth, plugin=PLUGIN, names={"A": "reference", "B": "reference"},
                                       steps=600, every=10)
    assert len(reads) >= 5 and testkit.moved(truths, 0.5), (len(reads), testkit.moved(truths, 0.2))
    leaks = testkit.following(reads, truths, tol=0.2, min_range=0.5, skip=("observe.vision.", "observe.tracked."),
                              scales=(1.0, 1000.0))
    assert not leaks, leaks


def test_own_tracker_follows_the_robots():
    """the scripted level (in-world) and the Engineer reference (seat A, the low level) track their robots from the
    detections: after a few seconds of play every on-field robot's estimate is within 5 cm of the truth (the mean
    within 2 cm; velocity: mean within 0.25 m/s), and the reference's commands keep coming."""
    cfg = cfg_of(own_state="vision", level=3, action_level="low")
    m = P.SPORT.build(cfg)
    spec = P.SPORT.spec(cfg, "A", m)
    player = BP.TeamPlayer("reference", spec=spec, seat="A", seed=1)
    layer = P.SPORT.action_layer("low")
    errs, acts = [], 0
    for k in range(1500):
        if m.phase().state == UNIT_OVER:
            m.resume()
        if k % 3 == 0:
            obs = m.observe("A")
            body = player.act({"state": {"seat": "A", "t_sim": float(m.w.data.time), "step": m.k, **obs},
                               "observation": {}})
            if body is not None:
                T.act(m, layer, "A", body)
                acts += 1
        if k >= 500 and k % 50 == 0:
            t = float(m.w.data.time)
            for team, trk in (("blue", player.own_trk), ("yellow", m.opp.own_trk)):
                s = m.w.sign(team)
                for n in range(P.N):
                    if not m.w.on_field.get((team, n)):
                        continue
                    e = trk.estimate(n, t)
                    assert e is not None, (team, n)
                    p, v = m.w.robot_pose((team, n))
                    x, y, _ = to_team(s, p[0], p[1], p[2])
                    vx, vy = s * v[0], s * v[1]
                    errs.append((math.hypot(e[0] - x, e[1] - y), math.hypot(e[3] - vx, e[4] - vy)))
        m.step()
    assert acts > 300, acts
    assert errs and max(e[0] for e in errs) < 0.05, max(errs)
    assert sum(e[0] for e in errs) / len(errs) < 0.02
    # velocity: a contact (a push, a tackle) is outside the command model for a few frames
    assert sum(e[1] for e in errs) / len(errs) < 0.25 and max(e[1] for e in errs) < 1.5, max(e[1] for e in errs)


def test_own_tracker_rolls_forward_through_commands():
    """OwnTracker alone: a robot driven at 3 m/s seen 40 ms late is estimated where it is now (the command history),
    within 1 cm; with no command it brakes in the model."""
    trk = BP.OwnTracker(effect_s=0.02)
    v, dt = 3.0, 0.01
    trk.command(4, -1.0, "vel", (v, 0.0, 0.0))
    for i in range(0, 60, 3):          # captures every 30 ms of a robot already at 3 m/s along +x
        t = i * dt
        trk.observe([(t, [{"team": "blue", "id": 4, "x": v * t, "y": 0.0, "yaw": 0.0}], [])], 1, "blue")
        trk.command(4, t, "vel", (v, 0.0, 0.0))
    t_now = 0.57 + 0.04
    e = trk.estimate(4, t_now)
    assert abs(e[0] - v * t_now) < 0.01 and abs(e[3] - v) < 0.05, e


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith("test_")]
    for n in names:
        globals()[n]()
        print("ok", n)
