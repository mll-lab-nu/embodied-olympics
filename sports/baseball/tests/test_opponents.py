"""baseball's official opponent (format match, sport.toml D13, D14; scripted.py): levels 1-2 the peers (PeerTeam),
level 3 the top level (Privileged). Each level plays a short match; the peers get no truth (their only read of the ball's true state is their
sight's; never your robots) and send every command through the players' interface on the open-control arbiter; the
top level's privileges are wired (its scatter cancelled, your commands read) and declared. Run alone: PYTHONPATH=framework
python -m pytest sports/baseball/tests/test_opponents.py."""
import sys
import tomllib
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))
DECL = tomllib.loads((HERE / "sport.toml").read_text())

import robots as R  # noqa: E402
import scripted  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
from world import World  # noqa: E402

TEAM_FILES = ("scripted.py", "catching.py", "tactics.py", "fielding.py", "skills.py", "batting.py",
              "throwing.py")                         # what the opponent's decisions run


def single(level, seed=1, first=None):
    return SPORT.build(MatchConfig(sport="baseball", format="match", seats=("A",), seed=seed, level=level,
                                   action_level="low", **({"first": first} if first else {})))


def play(m, steps, until=None):
    for _ in range(steps):
        if m.review:
            m.resume()
        m.step()
        if until is not None and until(m):
            return


def opponents(m) -> list:
    """The opponent's robots on the field now."""
    return list(m.on_field(m.scripted.side).values())


def test_peer_level_plays_a_short_match():
    """A peer level pitches to your idle batter (you bat first) and its catcher catches: its robots on the players'
    open-control arbiter with the runner on the legs (every level's caps), every command through the players' interface (none
    refused but a fallen robot's), no umpire error."""
    for level in (1, 2):
        m = single(level)
        assert isinstance(m.scripted, scripted.PeerTeam) and m.fielding() == "opponent"
        for i in opponents(m):
            a = m.W.team.arbs[i]
            assert m.W.is_open(i) and type(a).__name__ == "OpenArbiter" and type(a.rig.policy).__name__ == "Runner"
            c = scripted.runner_caps()                       # every level's runner (RUNNER_LEGS within its envelope)
            assert np.allclose(a.cmd_max, (c[0], c[2], c[3]))
        play(m, 4000, until=lambda m: len(m.pitches) >= 2)
        assert len(m.pitches) >= 2 and not m.errors
        rec = m.final_fields()["opponent"]
        assert rec["kind"] == "peer" and rec["level"] == level
        assert not {k: n for k, n in rec["refused"].items() if "down" not in k}


def test_peers_get_no_truth():
    """While a peer level pitches and fields, the ball's true state is read only by its sight (Sight.record, from its
    act), never by its decisions (Team's, PeerTeam's, catching.py, ...); its decisions never read your robots."""
    m = single(2)
    callers, theirs = [], []
    W = m.W
    mine = set(R.DEFENCE)                              # the opponent fields first (you bat first)

    def guard(fn):
        def wrapped(*a, **kw):
            f = sys._getframe(1)
            callers.append((Path(f.f_code.co_filename).name, f.f_code.co_qualname))
            return fn(*a, **kw)
        return wrapped
    for name in ("ball_pos", "ball_vel", "ball_spin"):
        setattr(W, name, guard(getattr(W, name)))
    pos = W.team.pos

    def pos_guard(i):
        f = sys._getframe(1)
        if Path(f.f_code.co_filename).name in TEAM_FILES and i not in mine:
            theirs.append((f.f_code.co_name, i))
        return pos(i)
    W.team.pos = pos_guard
    play(m, 3000, until=lambda m: len(m.pitches) >= 2)
    assert len(m.pitches) >= 2
    team = [c for c in callers if c[0] in TEAM_FILES]
    assert team and set(team) == {("scripted.py", "PeerTeam.act")}, sorted(set(team))
    assert not theirs, theirs
    # the sight is the cameras': a pitch's look near the truth, none behind the broadcast camera
    S = scripted.Sight("reference", np.random.default_rng(0))   # the camera reference's noise
    S.record(np.array([3.0, 0.0, 1.0]))
    got = [S.look(True) for _ in range(200)]
    seen = [g for g in got if g is not None]
    err = [np.linalg.norm(g - (3.0, 0.0, 1.0 + scripted.Z_BIAS)) for g in seen]
    assert 0.6 < len(seen) / 200 < 0.95 and np.median(err) < 0.03 and np.mean(np.array(err) < 0.1) > 0.9
    S.ring = [np.array([-6.0, 0.0, 1.0])]
    assert all(S.look(False) is None for _ in range(20))


def test_ray_track_follows_a_throw_seen_by_one_camera():
    """A throw to first seen by the broadcast camera alone (Sight's rays, L2): the ray track on the planned release
    (0.2 m/s, 0.05 m off per axis) ends nearer the true flight than the plan (across the camera's line of sight
    within 4 cm), a gross outlier dropped; and a batted ball's from a paired look, no velocity known."""
    import receiving
    import world as WD
    p0, v0, w0 = np.array([14.0, 6.0, 1.3]), np.array([-1.0, -11.0, 2.5]), np.array([-15.0, 5.0, -12.0])
    true = receiving.predict(p0 + (0.03, -0.05, 0.02), v0 + (0.2, 0.15, -0.2), w0, t_max=1.2, h=0.005)
    true = true[true[:, 4] == 0]
    S = scripted.Sight(2, np.random.default_rng(3))
    rt = scripted.RayTrack(0.0, p0, v0, w0, scripted.THROW_PRIOR)
    plan = scripted.RayTrack(0.0, p0, v0, w0, scripted.THROW_PRIOR, rays=False)
    t_end = float(true[-1, 0]) - 0.05
    looks = np.arange(0.05, t_end, scripted.LOOK * WD.DT)
    for j, t in enumerate(looks):
        S.ring = [np.array([np.interp(t, true[:, 0], true[:, c]) for c in (1, 2, 3)])]
        S.look(False, ground=False)
        rays = [r for r in S.rays if r[0][0] < 0.0]      # the broadcast camera's alone (behind the backstop)
        if j == len(looks) // 2 and rays:                # another white spot, 0.6 m off
            c, d, sg = rays[0]
            rays = [(c, scripted.BP.unit(S.ring[0] + (0.0, 0.6, 0.3) - c), sg)]
        rt.add(t, rays)
    at = np.array([np.interp(t_end, true[:, 0], true[:, c]) for c in (1, 2, 3)])
    e_ray, e_plan = rt.pos(t_end) - at, plan.pos(t_end) - at
    los = scripted.BP.unit(at - S.cams[0][0].pos)       # one camera: its depth the prior's (and gravity's) only
    across = lambda e: float(np.linalg.norm(e - (e @ los) * los))    # noqa: E731
    assert rt.trusted() and not rt.lost and len(rt.rays) < len(looks), len(rt.rays)
    assert across(e_ray) < 0.04 < across(e_plan) and np.linalg.norm(e_ray) < 0.8 * np.linalg.norm(e_plan), \
        (e_ray, e_plan)
    rows = rt.rows(0.5)
    assert rows[0, 0] == 0.0 and np.allclose(rows[0, 1:4], rt.pos(0.5))
    # a batted ball: two cameras near the plate, a paired look its start, no velocity known
    bat = receiving.predict((0.3, 0.1, 0.9), (14.0, 5.0, 9.0), (0.0, 0.0, 0.0), t_max=2.0, h=0.005)
    bat = bat[bat[:, 4] == 0]
    S = scripted.Sight(2, np.random.default_rng(4))
    bt = None
    for t in np.arange(0.05, float(bat[-1, 0]) - 0.1, scripted.LOOK * WD.DT):
        S.ring = [np.array([np.interp(t, bat[:, 0], bat[:, c]) for c in (1, 2, 3)])]
        S.look(False, ground=False)
        if bt is None and S.paired is not None:
            bt = scripted.RayTrack(t, S.paired, np.zeros(3), np.zeros(3), scripted.BAT_PRIOR)
        if bt is not None:
            bt.add(t, S.rays)
    t1 = float(bat[-1, 0]) - 0.1
    at = np.array([np.interp(t1, bat[:, 0], bat[:, c]) for c in (1, 2, 3)])
    assert bt is not None and bt.trusted() and np.linalg.norm(bt.pos(t1) - at) < 0.6   # (23 m out: one ray put it
    #                                                                       on the ground 5-30 m off)


def test_peer_commands_go_through_the_players_interface():
    """The peer's commands are the players' (SideLayer refuses a platform reach or an unknown field); its reach is
    its own plans."""
    m = single(2)
    t = m.scripted
    info = t.do({"type": "plan", "entity": "first", "groups": ["arms"], "q": [[0.0] * 14], "bogus": 1})
    assert "rejected" in info
    t.do({"type": "reach", "entity": "first", "x": 12.0, "y": -2.0, "z": 1.0, "s": 0.3})
    assert m.robot_of(t.side, "first") in t.reach.jobs and not m.W.reacher.jobs
    assert m.W.command(m.robot_of(t.side, "first"), {"type": "reach", "x": 1, "y": 1, "z": 1, "s": 0.3}, m.k)


def test_top_level_plays_and_its_privileges_are_wired():
    """Level 3 is the top level (the open-control arbiter, its own reach, the runner at its caps): it pitches; its release
    scatter is drawn and cancelled; it reads your commands as they take effect (a committed swing gets the chase
    pitch, except at three balls; after FALSE_READS reads whose pitch was not swung at, no more: the exploit of
    turning the waist and never swinging)."""
    m = single(3)
    b = m.scripted
    assert scripted.TOP == 3 and isinstance(b, scripted.Privileged) and b.OPEN and scripted.RUNNER[3] == (2.5, 1.0, 2.3)
    i = opponents(m)[0]
    c = scripted.runner_caps()
    assert m.W.is_open(i) and np.allclose(m.W.team.arbs[i].cmd_max, (c[0], c[2], c[3]))
    errs = []
    orig = m.W.command

    def command(i, cmd, k, error=lambda: (0.0, 0.0)):
        if "open" in cmd:
            errs.append(error())
        return orig(i, cmd, k, error)
    m.W.command = command
    play(m, 3000, until=lambda m: len(m.pitches) >= 1)
    assert m.pitches and errs and all(np.allclose(e, 0.0) for e in errs)     # (D9: a timing draw, cancelled)
    m2 = single(3, seed=2)
    play(m2, 3, until=lambda m: m.stage == "ready")
    bs = m2.batter_slot()
    assert bs is not None and not m2.scripted.committed_swing()
    q = m2.W.team.arbs[bs].target()[12:29]
    rows = np.repeat(q[None], 60, axis=0)
    rows[30:, 0] += np.linspace(0.0, 0.9, 30)              # the waist turns 0.9 rad: a swing
    assert "rejected" not in m2.apply("A", {"type": "plan", "entity": m2.entity_of(bs), "groups": ["waist", "arms"],
                                            "q": rows.tolist(), "k0": m2.k + 1})
    assert m2.scripted.committed_swing() and m2.scripted.spot(m2.game) == scripted.CHASE
    assert m2.scripted.record()["reads"]["commands"] >= 1
    b = m2.scripted
    m2.game.balls = 3
    assert b.spot(m2.game) != scripted.CHASE                 # three balls: a strike
    m2.game.balls = 0
    for n in range(1, scripted.FALSE_READS + 1):
        m2.pitches.append({"result": "ball", "swung": False})   # the read's pitch: no swing came
        chase = b.spot(m2.game) == scripted.CHASE
        assert b.reads["false"] == n and chase == (n < scripted.FALSE_READS), (n, b.reads)


def test_levels_and_top_level_declared():
    """sport.toml: official levels 1-3 offered by the match format (the unified level rule, 11-06: three official
    levels, no level named apart), D13 (the peers) and D14 (the top level: every privilege Privileged has); the
    parameter table (README.md, not in the seats' files: BLACKBOX) matches the code."""
    f = DECL["formats"]["match"]
    assert f["levels"] == [1, 2, 3] == DECL["official"]["levels"] and "boss" not in f and scripted.TOP == 3
    assert sorted(scripted.LEVELS) == sorted(scripted.RUNNER) == [1, 2, 3] and sorted(scripted.SIGHT) == [1, 2]
    devs = {d["id"]: d["text"] for d in DECL["deviations"]}
    for word in ("true state", "your commands", "scatter", "2.5 m/s", "open-control arbiter"):
        assert word in devs["D14"], word
    for word in ("camera reference", "open-control arbiter", "runner", "never your robots"):
        assert word in devs["D13"], word
    md = (HERE / "README.md").read_text()
    P = tomllib.loads(md.split("### The levels' parameters", 1)[1].split("```toml", 1)[1].split("```", 1)[0])["formats"]["match"]["level_params"]
    for lv in (1, 2):
        p, L = P[f"L{lv}"], scripted.LEVELS[lv]
        assert abs(p["sight_noise_px"] - scripted.SIGHT[lv] * scripted.SIGMA_PX) < 1e-9 and p["pitch_looks"] == scripted.NEED[lv]
    assert sorted(P) == ["L1", "L2", "L3"]
    for lv in (1, 2, 3):
        p, L = P[f"L{lv}"], scripted.LEVELS[lv]
        assert tuple(p["pitch_speeds_m_s"]) == L["speeds"] and p["aim_spread_m"] == L["spread"]
        assert tuple(p["swings_at"]) == L["swing"] and p["run_speed_m_s"] == scripted.RUNNER[lv][0]
        assert p["swing_time_err_s"] == L["dt"] and p["swing_height_err_m"] == L["dh"]


def test_world_plain_hold_for_peer_robots():
    """A peer's held stances are the platform's (the legs at their angles at the caps), on the open arbiter."""
    w = World(2, looks=False)
    w.set_control(R.PITCHER, True, scripted.runner_legs(2), plain_hold=True)
    w.place(R.BATTER, -8.0, 8.0, 0.0)
    w.place(R.PITCHER, 0.0, 0.0, 0.0)
    w.settle()
    w.stand_ready()
    a = w.team.arbs[R.PITCHER]
    assert w.settled_key(R.PITCHER, "pitcher") == "pitcher/plain" and type(a).__name__ == "OpenArbiter"
    assert np.allclose(a.ff[:12], 0.0)


def test_time_with_a_runner_swaying_on_its_base():
    """D8 (time) after a pitch not put in play: a runner standing on its base on the walker (it sways and drifts
    0.15-0.27 m/s, FALCON) is not moving (referee.MOVING over TIME_S): time within a few seconds, not at PLAY_S."""
    import referee
    import rules
    from world import DT
    m = SPORT.build(MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first="A",
                                action_level="high"))
    t = lambda: round(m.k * DT, 3)                       # noqa: E731
    for _ in range(4):                                   # a walk: the batter on first (the rules engine)
        m.report(t(), "pitch_released")
        m.report(t(), "pitch_result", "ball")
        m.report(t(), "time")
    m.end_pitch()
    m.reset()
    assert m.game.bases()[0] is not None
    s = m.slots[m.game.bases()[0]]
    m.report(t(), "pitch_released")
    u = m.ump
    u.released, u.reached, m.stage = m.k, True, "pitch"
    u._result(m.k, "ball")
    m.stage = "play"
    unit, swayed = m.n_unit, 0.0
    for _ in range(int(3 * referee.TIME_S / DT)):
        m.step()
        swayed = max(swayed, float(np.hypot(*m.W.team.vel(s))))
        if m.n_unit != unit:
            break
    assert m.n_unit == unit + 1 and m.game.phase == rules.PITCH, (swayed, m.stage)
