"""soccer_ssl's GPU training twin (seat/ssltwin, the Engineer seat's toolkit): its parameters are the official
world's (no copies), its setpoint generator is the official firmware's, its RobotCommand semantics (timeout, armed
kick, clipping) are the Engineer track's, it is deterministic, and the official-world adapter it is validated with runs.

Run: python3 sports/soccer_ssl/tests/test_gpu_twin.py [name ...]
     (the torch tests need torch: /opt/train/bin/python in the GPU kit image; without torch they are skipped)."""

from __future__ import annotations

import math
import os
import sys
import time
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT))
sys.path.insert(0, os.path.join(SPORT, "seat"))

from ssltwin import params as P  # noqa: E402

BODY = tomllib.loads(open(os.path.join(ROOT, "bodies", "ssl_robot", "body.toml"), "rb").read().decode())
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _skip_without_torch():
    if not HAVE_TORCH:
        print("  (skipped: no torch)")
        return True
    return False


# ------------------------------------------------------------------------------------------------ no torch
def test_params_are_the_official_config():
    p = P.load(use_calibration=False)
    L = BODY["limits"]
    assert (p.speed, p.accel, p.brake, p.jerk) == (L["base"]["speed_m_s"], L["base"]["accel_m_s2"],
                                                   L["base"]["brake_m_s2"], L["base"]["jerk_m_s3"])
    assert (p.yaw_rate, p.yaw_accel, p.yaw_jerk) == (L["base"]["yaw_rate_rad_s"], L["base"]["yaw_accel_rad_s2"],
                                                     L["base"]["yaw_jerk_rad_s3"])
    assert (p.flat_max, p.chip_max) == (L["kicker"]["flat_speed_max_m_s"], L["kicker"]["chip_speed_max_m_s"])
    assert abs(math.degrees(p.chip_angle) - L["kicker"]["chip_angle_deg"]) < 1e-12
    assert p.rpm_max == L["dribbler"]["speed_max_rpm"] and p.cmd_timeout == BODY["drive"]["command_timeout_s"]
    assert p.grip_force == BODY["dribbler_assist"]["hold_force_n"]
    M = P.official_modules()
    assert (p.ball_r, p.slide_decel, p.roll_decel) == (M["ball"].RADIUS, M["ball"].SLIDE_DECEL, M["ball"].ROLL_DECEL)
    d = M["division"].DIVISIONS["A"]
    assert (2 * p.half_l, 2 * p.half_w, p.goal_w) == (d["field_length"], d["field_width"], d["goal_width"])
    assert p.ball_speed_max == M["referee"].BALL_SPEED_MAX


def test_foam_literal_guard():
    """the goals' foam solref is an inline literal in sim/field.py (no constant to import): fail when it changes"""
    src = open(os.path.join(SPORT, "sim", "field.py")).read()
    assert src.count("solref=(-5000.0, -300.0)") == 2


def test_calibration_file():
    cal = P.calibration()
    assert cal is not None and {"e_ground", "e_wall", "e_hull", "mu_bounce", "chip_spin", "spin_keep"} <= \
        set(cal["values"]) <= {"e_ground", "e_wall", "e_hull", "hull_stick", "mu_bounce", "chip_spin", "spin_keep"}
    assert set(cal["model"]) >= {"base_mass", "base_com_x", "base_com_y", "base_inertia", "hull_friction", "hull_solref",
                                 "hull_solimp"}
    assert cal["official"]["body_revision"] == BODY["body"]["revision"], "re-run ssltwin.calib: the robot changed"
    assert all(0.0 <= v <= 1.0 for v in cal["values"].values())
    assert abs(cal["model"]["base_mass"] - BODY["body"]["mass_kg"]) < 1e-9


def test_official_adapter():
    """the official world moves a robot through the RobotControl path"""
    try:
        import mujoco
    except ImportError:
        print("  (skipped: no mujoco)")
        return
    if not mujoco.__version__.startswith("3.3."):
        print(f"  (skipped: MuJoCo {mujoco.__version__}; the official world runs on the match's 3.3.x: python3)")
        return
    from ssltwin.official import OfficialWorld
    ow = OfficialWorld(1, 0, kick_noise=False)
    ow.set_robots([(0.0, 0.0, 0.0)])
    ow.set_ball(1.0, 0.0)
    for _ in range(100):
        ow.command([(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)])
        ow.step()
    x = ow.state()["robots"][0][0]
    assert 0.7 < x < 0.95, x


def test_environment_only():
    """NOMETHOD / TWINRULE (Chi 11-03, STANDARDS C4): the seat's twin holds what exists in the match and none of a
    competitor's decisions: no training example, policy runner, drill, reward, episode wrapper, action or observation
    encoding, scripted opponent"""
    pkg = os.path.join(SPORT, "seat", "ssltwin")
    for f in ("ppo_example.py", "policy.py", "drills.py", "env.py", "scripted.py"):
        assert not os.path.exists(os.path.join(pkg, f)), f
    src = "".join(open(os.path.join(pkg, f)).read() for f in os.listdir(pkg) if f.endswith(".py"))
    for word in ("reward", "shaping", "episode_s", "obs_dim", "numpy_obs", "action_to_command", "keeper(", "chaser(",
                 "self-play", "curriculum"):
        assert word not in src, word


def test_defaults_are_the_match():
    """TWINDEFAULT (Chi 11-03, STANDARDS C4): SSLTwin, TwinWorld and OfficialWorld default to the match's team sizes
    (the division's: 11 v 11 in Division A); fewer robots stay a parameter"""
    import ast  # noqa: PLC0415
    pkg = os.path.join(SPORT, "seat", "ssltwin")
    for f, cls in (("twin.py", "SSLTwin"), ("world.py", "TwinWorld"), ("official.py", "OfficialWorld")):
        tree = ast.parse(open(os.path.join(pkg, f)).read())
        init = next(n for c in ast.walk(tree) if isinstance(c, ast.ClassDef) and c.name == cls
                    for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        names = [a.arg for a in init.args.args]
        defaults = dict(zip(names[len(names) - len(init.args.defaults):], init.args.defaults))
        for k in ("n_blue", "n_yellow"):
            assert isinstance(defaults[k], ast.Constant) and defaults[k].value is None, (cls, k)   # None = the match
    if _skip_without_torch():
        return
    from ssltwin.twin import SSLTwin  # noqa: PLC0415
    tw = SSLTwin(2, vision=False, graph=False)
    assert (tw.nb, tw.ny) == (P.load("A").max_robots, P.load("A").max_robots) == (11, 11)
    assert SSLTwin(2, n_blue=1, n_yellow=0, vision=False, graph=False).R == 1


# ------------------------------------------------------------------------------------------------ torch
def test_generator_is_the_firmware():
    """600 steps of random velocity commands: the twin's base = bodies/servo.py PlanarBase (RatePlanarBase.step_vel)"""
    if _skip_without_torch():
        return
    import numpy as np
    import torch
    from ssltwin.world import TwinWorld
    M = P.official_modules()
    sys.path.insert(0, str(M["root_dir"]))
    from bodies import servo as SV
    pb = M["body"].RatePlanarBase(SV.BaseLimits.of(BODY["limits"]["base"]), BODY["controller"]["setpoint_dt_s"])
    pb.reset(np.zeros(3))
    w = TwinWorld(1, 1, 0, dtype=torch.float64)
    w.set_robots(torch.tensor([0]), torch.zeros(1, 1, 3, dtype=torch.float64))
    rng = np.random.default_rng(3)
    err = 0.0
    for k in range(600):
        if k % 40 == 0:
            v, om = rng.uniform(-3.5, 3.5, 2), rng.uniform(-25, 25)
        vv, oo = v * min(1.0, 3.0 / np.linalg.norm(v)), float(np.clip(om, -20, 20))
        q = pb.step_vel(vv, oo)[0]
        w._generator(torch.tensor(vv).view(1, 1, 2), torch.tensor([[oo]]))
        err = max(err, abs(q[0] - float(w.gp[0, 0, 0])), abs(q[1] - float(w.gp[0, 0, 1])), abs(q[2] - float(w.gyaw[0, 0])))
    assert err < 1e-5, err            # float rounding of the sqrt laws' branches (measured 6e-14 to 5e-7 m)


def _world(n=1, **kw):
    import torch
    from ssltwin.world import TwinWorld
    w = TwinWorld(n, 1, 0, dtype=torch.float64, **kw)
    e = torch.arange(n)
    w.set_robots(e, torch.zeros(n, 1, 3, dtype=torch.float64))
    return w, e


def _cmd(w, f=0.0, left=0.0, ang=0.0, ks=0.0, ka=0.0, rpm=0.0, send=True):
    import torch
    t = lambda v: torch.full((w.B, w.R), float(v), dtype=torch.float64)  # noqa: E731
    return w.command(torch.full((w.B, w.R), bool(send)), t(f), t(left), t(ang), t(ks), t(ka), t(rpm))


def test_timeout_and_clipping():
    if _skip_without_torch():
        return
    w, _ = _world()
    clipped = _cmd(w, f=5.0, ang=30.0)
    assert bool(clipped.all())
    for _ in range(100):
        _cmd(w, f=5.0)
        w.step()
    assert 2.9 < float(w.vel_body()[0, 0, 0]) <= 3.01      # the generator's guarded top speed (2.93)
    for _ in range(150):           # silence: the 0.1 s timeout, then braking at 5.9 m/s^2 to rest
        w.step()
    assert float(w.avel[0, 0].norm()) < 1e-3 and float(w.cmd_age[0, 0]) > 0.1


def test_kick_and_goal():
    """a flat kick at 6 m/s from the bar of a robot facing the goal at +x: the ball leaves at the commanded speed and
    the referee counts a goal for blue"""
    if _skip_without_torch():
        return
    import torch
    w, e = _world(kick_noise=False)
    p = w.p
    w.set_robots(e, torch.tensor([[[3.0, 0.0, 0.0]]], dtype=torch.float64))
    w.set_ball(e, torch.tensor([[3.0 + p.x_ball_rest, 0.0]], dtype=torch.float64))
    goal = 0
    vmax = 0.0
    for k in range(200):
        _cmd(w, ks=6.0)
        f = w.step()
        vmax = max(vmax, float(w.bv[0, :2].norm()))
        goal = goal or int(f["goal"][0])
    assert 5.8 < vmax < 6.05 and goal == 1 and int(w.score[0, 0]) == 1


def test_kick_off_the_line():
    """the opening: a ball off the line meets a corner (pushed towards the middle), beyond the plunger its edge (outwards)"""
    if _skip_without_torch():
        return
    from ssltwin.world import TwinWorld
    w = TwinWorld(3, 1, 0, dtype=torch.float64, kick_noise=False)
    e = torch.arange(3)
    w.set_robots(e, torch.tensor([[[-3.0, 0.0, 0.0]]] * 3, dtype=torch.float64))
    w.set_ball(e, torch.tensor([[-1.7355, 0.025], [-1.7355, 0.025], [-1.7355, 0.035]], dtype=torch.float64))
    z = torch.zeros(3, 1, dtype=torch.float64)
    fw, kick = torch.full_like(z, 2.0), torch.tensor([[0.0], [5.0], [5.0]], dtype=torch.float64)
    for _ in range(95):
        w.command(torch.ones(3, 1, dtype=torch.bool), fw, z, z, kick, z, z)
        w.step()
    vy = w.bv[:, 1]
    assert vy[0] < -0.3, vy                # the corner bats it towards the middle
    assert -0.6 < vy[1] < 0.0, vy          # the corner, then the plunger along its motion
    assert vy[2] > 0.5 and w.bv[2, 0] > 5.0, w.bv[2]    # the plunger's edge


def _rc(B, R, **kw):
    import torch
    c = {f: torch.zeros(B, R) for f in ("forward", "left", "angular", "kick_speed", "kick_angle", "dribbler_speed")}
    c.update(kw)
    return c


def test_deterministic():
    if _skip_without_torch():
        return
    import torch
    from ssltwin.twin import SSLTwin

    def run():
        tw = SSLTwin(64, 1, 1, seed=5, graph=False)
        tw.reset()
        g = torch.Generator().manual_seed(1)
        goals = 0
        for _ in range(60):
            r = torch.rand(64, 2, 3, generator=g) * 2 - 1
            ev = tw.step(_rc(64, 2, forward=r[..., 0] * 2.0, left=r[..., 1] * 2.0, angular=r[..., 2] * 5.0,
                              kick_speed=torch.full((64, 2), 4.0)), n=5)
            goals += int(ev["goal"].abs().sum())
        return tw.state(), tw.seen(), goals
    (a, sa, ga), (b, sb, gb) = run(), run()
    assert all(torch.equal(a[k], b[k]) for k in a) and all(torch.equal(sa[k], sb[k]) for k in sa) and ga == gb


def test_place_score_and_restart():
    """placement; a goal is an event (+1, the score) and the conceding team kicks off; restarts=False moves nothing"""
    if _skip_without_torch():
        return
    import torch
    from ssltwin.twin import SSLTwin
    for restarts in (True, False):
        tw = SSLTwin(4, 1, 1, vision=False, seed=3, graph=False)
        tw.reset()
        hl = tw.w.p.half_l
        pose = torch.zeros(4, 2, 3)
        pose[:, 0, 0] = hl - 0.6
        pose[:, 1, 0], pose[:, 1, 1] = -3.0, 2.0
        tw.place(None, pose=pose, ball=torch.tensor([[hl - 0.45, 0.0]]).expand(4, 2))
        assert abs(float(tw.state()["ball_pos"][0, 0]) - (hl - 0.45)) < 1e-6
        total = torch.zeros(4, dtype=torch.long)
        for _ in range(8):
            ev = tw.step(_rc(4, 2, forward=torch.tensor([[0.5, 0.0]]).expand(4, 2),
                              kick_speed=torch.tensor([[4.0, 0.0]]).expand(4, 2)), n=5, restarts=restarts)
            total += ev["goal"]
            if restarts is False and bool((total > 0).all()):
                break
        assert torch.equal(total, torch.ones(4, dtype=torch.long)), total
        assert torch.equal(ev["score"][:, 0], torch.ones(4, dtype=ev["score"].dtype)), ev["score"]
        bx = tw.state()["ball_pos"][:, 0]
        if restarts:
            assert float(bx.abs().max()) < 0.5, bx                          # back on the centre spot
            ypose = tw.state()["robot_pose"][:, 1]
            assert float(ypose[:, 0].min()) > 0.0                            # yellow in its own half to kick off
        else:
            assert float(bx.min()) > hl, bx                                  # left in the goal


def test_both_teams_commanded():
    """both teams are the caller's: yellow commands drive yellow; a robot sent nothing stands; unknown fields fail"""
    if _skip_without_torch():
        return
    import torch
    from ssltwin.twin import SSLTwin, mirror_pose
    tw = SSLTwin(8, 1, 1, seed=2, graph=False)
    tw.reset()
    p0 = tw.state()["robot_pose"].clone()
    send = torch.tensor([[False, True]]).expand(8, 2)
    for _ in range(20):
        tw.step(_rc(8, 2, forward=torch.tensor([[0.0, 1.0]]).expand(8, 2), send=send), n=5)
    p1 = tw.state()["robot_pose"]
    assert float((p1[:, 1, :2] - p0[:, 1, :2]).norm(dim=-1).min()) > 0.5      # yellow drove
    assert float((p1[:, 0, :2] - p0[:, 0, :2]).norm(dim=-1).max()) < 1e-6     # blue was sent nothing: it stands
    for _ in range(5):
        tw.step(None, n=10)                                                    # nothing sent: yellow's command lapses
    v = tw.state()["robot_vel"][:, 1, :2].norm(dim=-1)
    assert float(v.max()) < 0.05, v
    sv = tw.seen()
    assert sv["ball"].shape == (8, 4) and sv["robots"].shape == (8, 2, 6)
    mp = mirror_pose(p1)
    assert torch.allclose(mp[..., :2], -p1[..., :2]) and float(mp[..., 2].abs().max()) <= math.pi + 1e-5
    try:
        tw.step({"throttle": torch.zeros(8, 2)})
    except ValueError as e:
        assert "unknown command fields" in str(e)
    else:
        raise AssertionError("an unknown command field was accepted")


def test_graph_equals_eager():
    if _skip_without_torch():
        return
    import torch
    if not torch.cuda.is_available():
        print("  (skipped: no CUDA)")
        return
    from ssltwin.world import TwinWorld
    ws = []
    for graph in (False, True):
        w = TwinWorld(256, 1, 1, device="cuda", seed=2, kick_noise=False)
        e = torch.arange(256, device="cuda")
        g = torch.Generator(device="cuda").manual_seed(0)
        pose = torch.rand(256, 2, 3, device="cuda", generator=g) * 4 - 2
        w.set_robots(e, pose)
        w.set_ball(e, torch.rand(256, 2, device="cuda", generator=g) - 0.5)
        if graph:
            w.capture(5)
        for _ in range(20):
            c = dict(send=torch.ones(256, 2, dtype=torch.bool, device="cuda"),
                     forward=torch.rand(256, 2, device="cuda", generator=g) * 4 - 2,
                     left=torch.rand(256, 2, device="cuda", generator=g) - 0.5,
                     angular=torch.rand(256, 2, device="cuda", generator=g) * 6 - 3,
                     kick_speed=torch.full((256, 2), 4.0, device="cuda"), kick_angle=torch.zeros(256, 2, device="cuda"),
                     dribbler_speed=torch.full((256, 2), 3000.0, device="cuda"))
            if graph:
                w.replay(**c)
            else:
                w.command(**c)
                for _ in range(5):
                    w.step()
        ws.append(w)
    assert torch.allclose(ws[0].rp, ws[1].rp, atol=1e-4) and torch.allclose(ws[0].bp, ws[1].bp, atol=1e-3)


if __name__ == "__main__":
    names = [n for n in sorted(globals()) if n.startswith("test_") and callable(globals()[n])]
    pick = sys.argv[1:] or names
    bad = 0
    for n in pick:
        t = time.time()
        try:
            globals()[n]()
            print(f"PASS {n} ({time.time() - t:.1f} s)")
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"FAIL {n}: {e}")
            bad += 1
    sys.exit(1 if bad else 0)
