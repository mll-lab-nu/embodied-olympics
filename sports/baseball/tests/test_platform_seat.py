"""baseball's official opponent as a platform seat (core 0.5.6, core/platform_seat.py; sport.toml [platform_seat];
scripted.py Feed, Mirror, Program; match.py platform_seats, platform_observe, platform_apply):

  - format match: the opponent side (every level, the top level too) plays as a player seat: its program runs in a process
    of its own, its commands are recorded as command rows of the side and replayed without it (same digest);
  - its observation is as old as a seat's: the referee's state at the state latency (0), the ball and your robots at
    the camera latency (2 steps); the top level reads your commands at the camera latency too;
  - at camera latency 0 (RO_BASEBALL_PSEAT_LAT=0) the match is the one the team played inside the world (same
    digest), so the seat changes what the team sees, never how it decides;
  - format duel: no platform seat.
Run alone: PYTHONPATH=framework:. python -m pytest sports/baseball/tests/test_platform_seat.py (a few minutes)."""
import os
import tempfile
from pathlib import Path

import numpy as np

from core import local
from core.episode import load_plugin, read_rows, replay
from core.sport import MatchConfig

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)

import scripted  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)

STEPS = 1500                                  # about three pitches


class Swinger:
    """A check player: when it bats and a pitch is ready, a waist turn for the batter (the top level reads it)."""

    def __init__(self):
        self.last = None

    def act(self, view):
        st = view.get("state") or {}
        g = st.get("game") or {}
        if st.get("world") != "running" or g.get("batting") != "you" or g.get("stage") != "ready":
            return None
        key = (g.get("inning"), g.get("half"), g.get("outs"), g.get("balls"), g.get("strikes"), g.get("batter"))
        r = (st.get("robots") or {}).get(g.get("batter"))
        if key == self.last or not r:
            return None
        self.last = key
        rows = np.repeat(np.asarray(r["targets"])[12:29][None], 60, axis=0)
        rows[30:, 0] += np.linspace(0.0, 0.9, 30)
        return {"type": "plan", "entity": g["batter"], "groups": ["waist", "arms"], "q": rows.tolist(),
                "k0": int(st["step"]) + 10}

    def review(self, reply):
        return "w", "p"


def cfg(level, **kw):
    return MatchConfig(sport="baseball", format="match", seats=("A",), seed=1, level=level, action_level="low", **kw)


def play(level, data=None, **kw):
    return local.play(SPORT, cfg(level, **kw), {"A": Swinger()}, data=data, render=False, plugin=PLUGIN,
                      max_steps=STEPS)


def test_opponent_plays_as_a_platform_seat_and_replays():
    """The top level's program in its own process: every observation answered, its commands recorded as the opponent
    side's rows, your commands read; the replay without it is the same match."""
    data = Path(tempfile.mkdtemp(prefix="bb-pseat-"))
    r = play(scripted.TOP, data)
    rows = read_rows(data / "episode.jsonl")
    assert rows[0]["cfg"]["platform_seat"]["mode"] == "process", rows[0]["cfg"]
    import tomllib                    # the measured size (sport.toml [platform_seat] cpus: 2), not the track's 16
    decl = tomllib.loads((HERE / "sport.toml").read_text())
    assert rows[0]["cfg"]["platform_seat"]["cpus"] == decl["platform_seat"]["cpus"] == 2, rows[0]["cfg"]
    assert decl["platform_seat"]["measured"].strip() and "level_cpus" not in decl["platform_seat"]
    side = "opponent"
    assert [x for x in rows if x["ev"] == "cmd" and x["seat"] == side], "no platform rows"
    rep = r["platform_seat"][side]
    assert rep["mode"] == "process" and rep["replies"] == rep["observations"] > 0 and not rep["failed"], rep
    assert rep["dropped_replies"] == 0 and rep["receipt_steps"]["max"] == 0, rep
    rec = r["final_fields"]["opponent"]
    assert rec["seat"] == "platform" and rec["kind"] == "privileged" and rec["reads"]["commands"] >= 1, rec
    rp = replay(SPORT, rows)
    assert rp["state_sha"] == r["digest"] and rp["k"] == r["k"], (rp["state_sha"], r["digest"])


def test_at_camera_latency_zero_the_seat_is_the_in_world_team():
    """With nothing late the platform seat's match is the in-world team's (platform_seat {}), for a peer and the
    top level: the seat moves the team out of the world without changing its decisions."""
    os.environ[scripted.PSEAT_LAT_ENV] = "0"
    try:
        for level in (2, scripted.TOP):
            seat, world = play(level), play(level, platform_seat={})
            assert "platform_seat" in seat and "platform_seat" not in world
            assert seat["digest"] == world["digest"], (level, seat["digest"], world["digest"])
    finally:
        os.environ.pop(scripted.PSEAT_LAT_ENV)


def test_observation_is_as_old_as_a_seats():
    """The referee's state now (state latency 0), the ball and your robots 2 steps old (camera latency), from the
    unit's first step on; your commands reach the top level 2 steps after they take effect."""
    m = SPORT.build(cfg(scripted.TOP, platform_seat={"cpus": 1, "mode": "process"}))
    side = m.opponent_side()
    assert m.platform_seats() == [side] and scripted.seat_latencies(m.cfg) == {"state": 0, "camera": 2}
    ball, mine, start, k0, heard = {}, {}, {}, None, {}
    for _ in range(400):
        if m.review:
            m.resume()
        k, W = m.k, m.W
        start.setdefault(m.n_unit, k)
        ball[k] = W.data.qpos[W.bq:W.bq + 3].copy()
        mine[k] = {i: W.data.qpos[scripted.robot_index(W.team, i)[0]].copy() for i in m.on_field("A").values()}
        obs = m.platform_observe(side, k)
        assert m.platform_observe(side, k) is None                  # one observation a step
        assert obs["state"]["k"] == k and obs["state"]["stage"] == m.stage
        ck = obs["camera"]["k"]
        assert ck == max(k - 2, start[m.n_unit]), (k, ck, start)
        assert np.allclose(obs["camera"]["ball"][0][:3], ball[ck])
        for i, (q, _) in obs["camera"]["robots"].items():
            assert np.allclose(q, mine[ck][i])
        for hk, _, _ in obs["heard"]:
            heard[hk] = k
        if k0 is None and m.stage == "ready" and m.batter_slot() is not None:
            bs = m.batter_slot()
            rows = np.repeat(m.W.team.arbs[bs].target()[12:29][None], 60, axis=0)
            rows[30:, 0] += np.linspace(0.0, 0.9, 30)
            assert "rejected" not in m.apply("A", {"type": "plan", "entity": m.entity_of(bs),
                                                   "groups": ["waist", "arms"], "q": rows.tolist(), "k0": k + 1})
            k0 = k
        m.step()
    assert k0 is not None and heard.get(k0) == k0 + 2, (k0, heard)


def test_duel_has_no_platform_seat():
    m = SPORT.build(MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, action_level="low",
                                platform_seat={"cpus": 1, "mode": "process"}))
    assert m.platform_seats() == [] and m.platform_observe("A", 0) is None


def test_plan_rows_go_to_the_program_once():
    """Speed-up item 7: an arbiter plan's rows go to the program the first time only (scripted.plans_out); the Mirror
    completes the later observations from the rows it kept (plans_in): the same keys in the same order, the same
    values; a new plan (new rows) goes whole again."""
    import pickle
    Q = np.arange(60.0).reshape(20, 3)
    P = {"Q": Q, "QD": None, "TAU": None, "i": 0, "kp": np.ones(3), "kd": np.ones(3) * 2}
    sent, got = {}, {}
    for step in range(3):
        P["i"] = step
        blob = pickle.dumps(scripted.plans_out(sent, 1, {"arms": P}))
        back = scripted.plans_in(got, 1, pickle.loads(blob))["arms"]
        assert list(back) == list(P) and back["i"] == step
        assert all(np.array_equal(back[f], P[f]) if isinstance(P[f], np.ndarray) else back[f] == P[f] for f in P)
        if step:
            assert len(blob) < Q.nbytes, len(blob)                      # the rows went once
    P2 = dict(P, Q=Q + 1.0)                                             # a new plan: its rows again
    back = scripted.plans_in(got, 1, pickle.loads(pickle.dumps(scripted.plans_out(sent, 1, {"arms": P2}))))["arms"]
    assert np.array_equal(back["Q"], Q + 1.0)


def test_observation_built_once_per_step_in_real_time():
    """Speed-up item 7 (as soccer_ssl 14e663637): in a real-time world observe() is built once per seat and world
    state (the same answer twice, a copy each time); a step or a command rebuilds it; without a clock nothing is
    kept."""
    m = SPORT.build(cfg(2, slowdown=1))
    a, b = m.observe("A"), m.observe("A")
    assert a == b and a is not b and m._obs_cache
    calls = []
    real = m._observe
    m._observe = lambda seat, query=None: calls.append(seat) or real(seat, query)
    m.observe("A")
    assert calls == []
    m.step()
    m.observe("A")
    assert calls == ["A"]
    m.apply("A", {"type": "noop"})
    m.observe("A")
    assert calls == ["A", "A"]
    assert SPORT.build(cfg(2))._obs_cache is None


def test_plain_is_the_element_wise_conversion():
    """Speed-up item 10: scripted.plain's fast paths (Python numbers inline, a numeric array in one tolist) give what
    the element-wise conversion gave: the same values of the same Python types."""
    def old(x):
        if isinstance(x, dict):
            return {str(k): old(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [old(v) for v in x]
        if isinstance(x, np.ndarray):
            return old(x.tolist())
        if isinstance(x, np.bool_):
            return bool(x)
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return float(x)
        return x

    def typed(x):
        if isinstance(x, dict):
            return ("d", [(typed(k), typed(v)) for k, v in x.items()])
        if isinstance(x, list):
            return ("l", [typed(v) for v in x])
        return type(x).__name__, repr(x)
    x = {"type": "joints", 3: (np.float64(0.1), 2, True, None, "s"), "q": np.linspace(0, 1, 34).reshape(2, 17),
         "rows": [np.arange(3), [np.float32(1.5), np.int64(7), np.bool_(False)]], "on": np.arange(4) > 1,
         "nest": {"a": [1.0, {"b": (np.uint8(3),)}]}, "obj": np.array([np.float64(2.0), "x"], dtype=object)}
    assert typed(scripted.plain(x)) == typed(old(x))
