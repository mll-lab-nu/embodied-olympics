"""bodies/ssl_robot: the SSL robot's admission tests (bodies/README.md "admission"; the planar robot's equivalents of
bodies/conformance.py, which is written for the arm robots' interface: see bodies/ssl_robot/README.md "Admission").

Run: python bodies/tests/test_ssl_robot.py   (or pytest; needs mujoco + numpy)
"""
import hashlib
import math
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bodies import load_body, sources  # noqa: E402
from bodies.ssl_robot import body as SSL  # noqa: E402
from bodies.ssl_robot.tools.lab import Lab  # noqa: E402

DECL = tomllib.loads((ROOT / "bodies" / "ssl_robot" / "body.toml").read_text())


# ------------------------------------------------------------------ 1 declared (conformance 1)
def test_limits_declared_with_sources():
    assert sources.source_problems(DECL) == []
    groups = [DECL["limits"]["kicker"], DECL["limits"]["dribbler"], DECL["dribbler_model"], DECL["dribbler_assist"],
              DECL["kicker_model"]]
    for g, L in enumerate(groups):                          # groups sources.py does not know: the same rule here
        for k, v in L.items():
            if k in ("source", "enabled"):
                continue
            s = str(L["source"].get(k, ""))
            assert sources.SOURCE_RE.match(s), (g, k, s)
            for ref in __import__("re").findall(r"\bS\d+\b", s):
                assert ref in DECL["sources"], (g, k, ref)
    d = ROOT / "bodies" / "ssl_robot"
    assert (d / "LICENSE").exists() and (d / "tools" / "make_model.py").exists() and (d / "model.xml").exists()
    assert load_body("ssl_robot").revision == DECL["body"]["revision"]


# ------------------------------------------------------------------ 2 scene (conformance 2)
def test_ten_robots_one_scene_poses_and_patterns():
    robots = [(f"{t}_{k}", t, k, ((-1 if t == "blue" else 1) * (0.5 + 0.6 * k), 0.4 * k - 1.0, 0.3 * k))
              for t in ("blue", "yellow") for k in range(5)]
    lab = Lab(robots, ball=(0.0, 2.0))
    for (n, t, k, pose), r in zip(robots, lab.rigs):
        assert np.allclose(r.pose(lab.d), pose)           # qpos = the world pose, qpos0 = the mount pose
        xb = lab.d.xpos[r.body_id]
        assert np.allclose(xb[:2], pose[:2])
    codes = {(h.team, h.pattern) for h in lab.handles}
    assert len(codes) == 10                                # 16 distinct SSL patterns (S7 figure 6)
    assert SSL.PATTERN[0] == "PPGP" and SSL.PATTERN[8] == "GGGG" and SSL.PATTERN[9] == "PPPP"


def test_shape_fits_the_rules():
    import mujoco as mj
    lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=None)
    m, d = lab.m, lab.d
    r = lab.rigs[0]
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in (r.body_id, r.body_id + 1, r.body_id + 2):
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
                a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
                v = m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                pts.append(v)
    P = np.vstack(pts)
    assert np.max(np.hypot(P[:, 0], P[:, 1])) <= 0.09 + 1e-9   # S7 3.2.2: inside 0.18 m diameter
    assert P[:, 2].max() <= 0.15 + 1e-9                        # and 0.15 m height
    Lg = lab.handles[0].extra["layout"]
    cov = SSL.coverage(Lg["x_ball_min"] - DECL["geometry"]["front"])
    assert cov <= 0.20 and abs(cov - 0.198) < 1e-3           # the shovel stops the ball at 19.8 % (S1), <= 20 % (S7)
    assert SSL.coverage(Lg["x_ball_rest"] - DECL["geometry"]["front"]) < cov


def test_side_band_rules_3_2_3_visual_only():
    """the team colour on the sides (rules 3.2.3, S12): >= 20 % of the side area, visible all round but the camera
    window, visual only (no contact, no mass), inside the 0.18 m cylinder, and not the vision pattern's colours"""
    import colorsys
    import mujoco as mj
    lab = Lab([("b", "blue", 0, (0, 0, 0)), ("y", "yellow", 1, (1.0, 0.0, 0.0))], ball=None)
    m, d = lab.m, lab.d
    for h, r in zip(lab.handles, lab.rigs):
        assert h.extra["side_band_share"] >= DECL["appearance"]["side_band_min_share"], h.extra["side_band_share"]
        ids = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, g) for g in h.geoms["side_band"]]
        assert len(ids) >= 30
        angles = []
        for g in ids:
            assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
            c = d.geom_xpos[g] - d.xpos[r.body_id]
            R_ = d.geom_xmat[g].reshape(3, 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    corner = c + R_ @ (m.geom_size[g] * np.array([sx, sy, 1]))
                    assert math.hypot(corner[0], corner[1]) <= 0.09 + 1e-9
            angles.append(math.degrees(math.atan2(c[1], c[0])))
        a = np.sort(np.mod(angles, 360))
        gaps = np.diff(np.r_[a, a[0] + 360])
        assert gaps.max() < 60          # panel centres: the widest gap is across the front window (+-15 deg + panels)
        assert DECL["appearance"]["side_band_front_gap_deg"] <= 15
        rgba = m.mat_rgba[m.geom_matid[ids[0]]]
        hh, ss, vv = colorsys.rgb_to_hsv(*rgba[:3])
        assert vv < 0.45 or ss < 0.5                            # not the pattern's saturated blue / yellow
    assert np.isclose(m.body_subtreemass[lab.rigs[0].body_id], 2.62)
    bright = colorsys.rgb_to_hsv(*DECL["appearance"]["side_band_rgba"]["yellow"][:3])[2]
    dark = colorsys.rgb_to_hsv(*DECL["appearance"]["side_band_rgba"]["blue"][:3])[2]
    assert bright > 0.8 and dark < 0.4                          # one bright, one dark


# ------------------------------------------------------------------ 3 + 4 base (conformance 3, 4)
def test_base_reaches_goals_within_limits():
    """the setpoint generator's knots (100 Hz) and the interpolated 1 kHz setpoints the PD follows stay within the
    declared speed / acceleration / jerk (robot frame, on the norm; yaw on its own)"""
    lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=None)
    r = lab.rigs[0]
    L = DECL["limits"]["base"]
    worst = dict(v=0.0, a=0.0, w=0.0, wd=0.0, sv=0.0, sa=0.0, sw=0.0, j=0.0)
    prev_a = None
    for goal in ((1.5, 0.8, 2.5), (-1.0, 1.2, -1.0), (0.2, -0.3, 3.0), (0.0, 0.0, 0.0), (3.0, 0.0, 0.0)):
        r.set_base_target(*goal)
        for _ in range(300):
            r.step(lab.m, lab.d)
            b = r.pb
            worst["v"] = max(worst["v"], float(np.linalg.norm(b.v)) / L["speed_m_s"])
            worst["a"] = max(worst["a"], float(np.linalg.norm(b.a)) / max(L["accel_m_s2"], L.get("brake_m_s2", 0.0)))
            worst["w"] = max(worst["w"], abs(b.w) / L["yaw_rate_rad_s"])
            worst["wd"] = max(worst["wd"], abs(b.wd) / L["yaw_accel_rad_s2"])
            if prev_a is not None:
                worst["j"] = max(worst["j"], float(np.linalg.norm(b.a - prev_a)) / r.sp_dt / L["jerk_m_s3"])
            prev_a = b.a.copy()
            for _ in range(r.substeps):
                r.substep(lab.m, lab.d)
                j = r._substeps_seen - 1
                q, qd, qdd = (x[j] for x in r.sp_table)
                worst["sv"] = max(worst["sv"], float(np.hypot(qd[0], qd[1])) / L["speed_m_s"])
                ka = "sa" if abs(qd[2]) < 0.05 else "sa_turning"    # see below
                worst[ka] = max(worst.get(ka, 0.0), float(np.hypot(qdd[0], qdd[1])) / max(L["accel_m_s2"], L.get("brake_m_s2", 0.0)))
                worst["sw"] = max(worst["sw"], abs(qd[2]) / L["yaw_rate_rad_s"])
                lab.mj.mj_step(lab.m, lab.d)
        q = r.pose(lab.d)
        assert np.linalg.norm(q[:2] - goal[:2]) < 0.01, (goal, q)
        assert abs(SSL._wrap(q[2] - goal[2])) < 0.01
    for k in ("v", "a", "w", "wd", "j", "sv", "sw"):
        assert worst[k] <= 1 + 1e-3, worst
    assert worst["sa"] <= 1.03, worst
    # turning while translating, PlanarBase keeps the velocity in the robot's frame, so the world-frame velocity
    # turns with the robot: an extra v x w the generator does not limit (bodies/servo.py, README "Known gaps")
    assert worst["sa_turning"] < 2.0, worst


def test_velocity_mode_within_limits_and_command_timeout():
    """set_base_velocity (the firmware's velocity interface, RatePlanarBase.step_vel): the knots stay within the declared
    speed / acceleration / jerk and yaw limits under reversals; the robot reaches the commanded body velocity; a
    command not renewed within its hold brakes the robot to rest (event base_timeout), which then holds its pose; a
    pose target ends the velocity mode; set_wheel_speeds maps through body.toml [drive]"""
    lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=None)
    r = lab.rigs[0]
    L = DECL["limits"]["base"]
    worst = dict(v=0.0, a=0.0, w=0.0, wd=0.0, j=0.0)
    prev_a = None

    def run(n):
        nonlocal prev_a
        for _ in range(n):
            n_ev = len(r.events)
            r.step(lab.m, lab.d)
            if any(e["event"] == "base_resync" for e in r.events[n_ev:]):
                prev_a = None              # spinning at full speed the robot lags (S13): the setpoint restarts
            b = r.pb
            worst["v"] = max(worst["v"], float(np.linalg.norm(b.v)) / L["speed_m_s"])
            worst["a"] = max(worst["a"], float(np.linalg.norm(b.a)) / max(L["accel_m_s2"], L.get("brake_m_s2", 0.0)))
            worst["w"] = max(worst["w"], abs(b.w) / L["yaw_rate_rad_s"])
            worst["wd"] = max(worst["wd"], abs(b.wd) / L["yaw_accel_rad_s2"])
            if prev_a is not None:
                worst["j"] = max(worst["j"], float(np.linalg.norm(b.a - prev_a)) / r.sp_dt / L["jerk_m_s3"])
            prev_a = b.a.copy()
            for _ in range(r.substeps):
                r.substep(lab.m, lab.d)
                lab.mj.mj_step(lab.m, lab.d)

    assert r.set_base_velocity(2.0, 0.0, 0.0, hold_s=1.0)["status"] == "ok"
    run(90)
    assert abs(float(r.vel(lab.d)[0]) - 2.0) < 0.02                      # at yaw 0: body x = world x
    for k in range(6):                                                    # full reversals and spins
        st = r.set_base_velocity(-3.0 if k % 2 == 0 else 3.0, 1.0, 20.0 * (-1) ** k, hold_s=0.3)["status"]
        assert st == "clipped"                                            # |(3, 1)| > 3: held at the limit
        run(15)
    r.take_events()
    r.set_base_velocity(1.0, 0.0, 0.0, hold_s=0.2)
    run(150)
    assert any(e["event"] == "base_timeout" for e in r.take_events())
    assert r.vel_cmd is None and np.all(np.abs(r.vel(lab.d)) < 1e-3)      # at rest, the velocity mode over
    q0 = r.pose(lab.d)
    run(50)
    assert np.allclose(r.pose(lab.d), q0, atol=1e-4)
    for k in ("v", "a", "w", "wd", "j"):
        assert worst[k] <= 1 + 1e-6, worst
    r.set_base_velocity(1.0, 0.0, 0.0, hold_s=1.0)
    r.set_base_target(0.0, 0.0, 0.0)
    assert r.vel_cmd is None and r.target is not None
    D = DECL["drive"]
    vb = (0.4, -0.2, 3.0)
    w = r.wheel_speeds(vb)
    a = np.radians(D["wheel_angles_deg"][0])
    want = (-math.sin(a) * vb[0] + math.cos(a) * vb[1] + D["wheel_distance_m"] * vb[2]) / D["wheel_radius_m"]
    assert abs(w[0] - want) < 1e-9
    res = r.set_wheel_speeds(list(w), hold_s=0.5)
    assert np.allclose(res["vel_body"], vb, atol=1e-4) and max(map(abs, res["slip_rad_s"])) < 1e-3


def test_group_path_equals_rig_path():
    """step_world (Group: vectorised) and the per-rig step / substep give the same motion"""
    import mujoco as mj
    out = []
    for fast in (True, False):
        lab = Lab([("b", "blue", 0, (0, 0, 0)), ("y", "yellow", 2, (1.0, 0.5, 1.0))], ball=(0.3, 0.0))
        a, b = lab.rigs
        a.set_base_target(0.8, 0.4, 1.0)
        b.set_base_target(-0.5, 0.0, -2.0, t=1.5)
        a.dribble(2000)
        for _ in range(150):
            if fast:
                SSL.step_world(lab.m, lab.d, lab.rigs)
            else:
                for r in lab.rigs:
                    r.step(lab.m, lab.d)
                for _ in range(10):
                    for r in lab.rigs:
                        r.substep(lab.m, lab.d)
                    mj.mj_step(lab.m, lab.d)
        out.append(lab.d.qpos.copy())
    assert np.allclose(out[0], out[1], atol=1e-9), np.abs(out[0] - out[1]).max()


def test_timed_arrival_and_moving_arrival():
    lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=None)
    r = lab.rigs[0]
    rep = r.set_base_target(1.0, 0.0, 0.0, t=2.0)
    assert rep["status"] == "ok" and abs(rep["eta"] - 2.0) < 0.05
    lab.run(1.0)
    assert r.pose(lab.d)[0] < 0.75                             # slowed down to arrive at t
    lab.run(1.0)
    assert abs(r.pose(lab.d)[0] - 1.0) < 0.05
    rep = r.set_base_target(2.0, 0.0, 0.0, t=lab.d.time + 0.2)
    assert rep["status"] == "late"                             # too early for the limits: as fast as possible
    lab2 = Lab([("b", "blue", 0, (0, 0, 0))], ball=None)
    r2 = lab2.rigs[0]
    rep = r2.set_base_target(1.0, 0.0, 0.0, v_end=(1.0, 0.0))
    lab2.run(rep["eta"] + 0.05)
    q, v = r2.pose(lab2.d), r2.vel(lab2.d)
    assert abs(q[0] - 1.0) < 0.12 and abs(v[0] - 1.0) < 0.15, (q, v)


def test_sport_may_only_tighten():
    lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=None)
    r = SSL.rig(lab.m, lab.d, lab.handles[0], {"base": {"speed_m_s": 1.5}})
    assert r.base_lim.speed == 1.5
    try:
        SSL.rig(lab.m, lab.d, lab.handles[0], {"base": {"accel_m_s2": 5.0}})
    except ValueError:
        pass
    else:
        raise AssertionError("a looser limit was accepted")


# ------------------------------------------------------------------ kicker (README "Kicker")
def _KC():
    from bodies.ssl_robot.tools import kick_calib
    return kick_calib


def _held_ball_lab(seed=0):
    lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=(0.090, 0.0), seed=seed)
    lab.rigs[0].dribble(1000)
    lab.run(0.3)
    return lab


def _kicked(lab, steps=10):
    for _ in range(steps):
        lab.step()
        ev = [e for e in lab.events if e["event"] == "kicked"]
        if ev:
            return ev[-1]
    raise AssertionError("no kicked event")


def test_flat_kick_speed_and_error():
    """a held ball (dribbler on) kicked at 6 m/s: the speed's scatter is the declared 3 % (S6), the mean on target"""
    speeds = []
    for seed in range(12):
        lab = _held_ball_lab(seed)
        r = lab.rigs[0]
        assert r.state()["ball_in_beam"]
        assert r.kick(6.0, "flat") == "ok"
        ev = _kicked(lab)
        assert ev["ball"] and ev["touched"] and ev["speed_cmd"] == 6.0
        speeds.append(ev["speed"])
        v = lab.ball_vel()
        assert v[0] > 5.0 and abs(v[1]) < 0.4
    s = np.array(speeds)
    assert abs(s.mean() - 6.0) < 0.15 and 0.05 < s.std() < 0.4, s     # sigma 0.18 m/s at 6 m/s (S6)


def test_kick_speed_calibrated_over_the_range():
    """the calibration case (robot at rest, ball resting at the bar, dribbler off, no scatter): the measured exit
    speed within 2 % of the command from 1 to 8.5 m/s; a flat kick stays flat (elevation, hop)"""
    KC = _KC()
    for v in (1.0, 2.0, 4.0, 6.5, 8.5):
        ev, hop, _ = KC.kick("flat", v, noise=False, run_s=0.3)
        u = np.array(ev["v_ball"])
        assert abs(ev["speed"] / v - 1) < 0.02, (v, ev)
        if v >= 2.0:
            assert abs(math.degrees(math.atan2(u[2], math.hypot(u[0], u[1])))) < 3.0, (v, u)
        assert hop < 0.005, (v, hop)
    for v in (1.5, 3.0, 5.5):
        ev, _, _ = KC.kick("chip", v, noise=False)
        assert abs(ev["speed"] / v - 1) < 0.02, (v, ev)
    ev, hop, _ = KC.kick("flat", 6.0, dribble=1000.0, noise=False, run_s=0.3)
    assert abs(ev["speed"] / 6.0 - 1) < 0.02 and hop < 0.005, (ev, hop)          # a held ball, the bar turning


def test_chip_angle_and_trajectory():
    """chip 5.5 m/s from the shovel at 45 deg (S5): apex about 0.8 m, first landing about 3.2 m (README; the old
    impulse model: 0.8 m, 3.3 m)"""
    ev, apex, land = _KC().kick("chip", 5.5, noise=False, run_s=1.6)
    u = np.array(ev["v_ball"])
    el = math.degrees(math.atan2(u[2], math.hypot(u[0], u[1])))
    assert abs(el - 45.0) < 2.0, el
    assert 0.7 < apex < 0.9 and land is not None and 2.9 < land < 3.6, (apex, land)


def test_kick_scatter():
    """30 seeds at 6 m/s: speed sigma about 3 % (S6), direction sigma about 1 deg (ESTIMATE) from the guide's play"""
    KC = _KC()
    sp, dirs = [], []
    for seed in range(30):
        ev, _, _ = KC.kick("flat", 6.0, seed=seed)
        u = np.array(ev["v_ball"])
        sp.append(ev["speed"])
        dirs.append(math.degrees(math.atan2(u[1], u[0])))
        assert abs(math.degrees(math.radians(ev["dir_err_deg"])) * 0.30 - dirs[-1]) < 0.15, ev
    assert abs(np.mean(sp) - 6.0) < 0.12 and 0.02 < np.std(sp) / 6.0 < 0.04, (np.mean(sp), np.std(sp))
    assert 0.6 < np.std(dirs) < 1.6, np.std(dirs)


def test_kick_is_a_contact_push():
    """the ball is pushed by the plunger through contact over several physics steps (no velocity is written): its
    speed grows step by step while it touches the plunger's face, the plunger moves, the face does not tunnel"""
    import mujoco as mj
    lab = _KC().setup()
    r = lab.rigs[0]
    m, d = lab.m, lab.d
    P = r.kicker.parts["flat"]
    bg = r.kicker.balls[0][0]
    r.kicker.sigma_rel = 0.0
    assert r.kick(8.5, "flat") == "ok"
    r.step(m, d)
    trace = []
    for _ in range(30):
        r.substep(m, d)
        mj.mj_step(m, d)
        pen = [-d.contact[i].dist for i in range(d.ncon) if {d.contact[i].geom1, d.contact[i].geom2} == {bg, P.geom}]
        face_x = d.geom_xpos[P.geom][0] + m.geom_size[P.geom][0]
        trace.append((float(lab.ball_vel()[0]), max(pen) if pen else None, float(d.qpos[P.qadr]),
                      float(lab.ball_pos()[0] - face_x)))
    v = [t[0] for t in trace]
    pushing = [i for i in range(1, len(v)) if v[i] - v[i - 1] > 0.05]
    assert len(pushing) >= 3, v                                  # accelerated over >= 3 physics steps
    assert all(trace[i][1] is not None for i in pushing), trace   # each while touching the face
    assert max(v) > 8.0 and max(t[2] for t in trace) > 0.009      # the plunger travelled past the ball's rest
    assert max(t[1] or 0.0 for t in trace) < 0.005                 # penetration (face timeconst 4 ms) below 5 mm
    assert min(t[3] for t in trace) > 0.0                          # the ball's centre always ahead of the face


def test_kick_recoil_and_moving_robot():
    """the robot feels the push (equal and opposite through the plunger's joint); a moving robot adds its speed"""
    lab = _KC().setup()
    r = lab.rigs[0]
    r.kicker.sigma_rel = 0.0
    r.kick(8.5, "flat")
    vx = []
    r.step(lab.m, lab.d)
    for _ in range(30):                                        # per physics step
        r.substep(lab.m, lab.d)
        lab.mj.mj_step(lab.m, lab.d)
        vx.append(r.vel(lab.d)[0])
    # the coil pushes plunger and ball (0.106 kg to 8.5 m/s: 0.9 N s) off the robot (2.62 kg): about -0.34 m/s
    # until the plunger's end stop hands its own momentum back; the base's PD then restores the pose
    assert -0.45 < min(vx) < -0.15, vx
    lab = _held_ball_lab()
    r = lab.rigs[0]
    r.kicker.sigma_rel = 0.0
    rep = r.set_base_target(3.0, 0.0, 0.0, v_end=(1.5, 0.0))
    lab.run(rep["eta"])
    v_robot = r.vel(lab.d)[0]
    assert v_robot > 1.2 and r.state()["ball_in_beam"]
    r.kick(4.0, "flat")
    ev = _kicked(lab)
    assert abs(ev["v_ball"][0] - (4.0 + v_robot)) < 0.4, (ev, v_robot)


def test_chip_and_capacitor():
    lab = _held_ball_lab()
    r = lab.rigs[0]
    assert r.kick(9.0, "flat") == "clipped"                   # beyond 8.5 m/s (S1)
    assert [e for e in r.events if e["event"] == "kick_clipped"]
    lab.step()
    assert abs(r.state()["kicker_charge"] - 0.75) < 0.02      # a maximum kick uses 25 %
    assert r.kick(6.0, "flat", armed_for=0.5) == "ok"         # a slower kick needs less voltage: ready
    assert r.kick(0.0, "flat") == "disarmed"
    assert r.kick(8.5, "flat") == "kicker_not_ready"
    ev = [e for e in r.events if e["event"] == "kicker_not_ready"][-1] if r.events else \
        [e for e in lab.events if e["event"] == "kicker_not_ready"][-1]
    assert 0.4 < ev["wait_s"] < 0.55                           # refilled in 0.5 s (S1 3.2)
    lab.run(0.6)
    lab.set_ball((0.090, 0.0, SSL.BALL_R))
    lab.run(0.3)
    assert r.kick(5.5, "chip") == "ok"
    zmax, land = 0.0, None
    for _ in range(170):
        lab.step()
        b = lab.ball_pos()
        zmax = max(zmax, b[2])
        if land is None and zmax > 0.1 and b[2] < SSL.BALL_R + 0.003:
            land = b[0]
    # 5.5 m/s at 45 deg: apex 0.77 m, first landing about 3.1 m (proposal 4.2; no drag)
    assert 0.6 < zmax < 1.0 and land is not None and 2.6 < land < 3.7, (zmax, land)


def test_discharge_without_ball_uses_the_energy():
    """an immediate kick with nothing in front: the plunger moves, the energy is used, the ball elsewhere stays"""
    lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=(1.0, 0.5))
    r = lab.rigs[0]
    P = r.kicker.parts["flat"]
    assert not r.state()["ball_in_beam"]
    assert r.kick(6.0, "flat") == "ok"
    lab.step()
    assert abs(r.state()["kicker_charge"] - (1 - 0.25 * (6.0 / 8.5) ** 2)) < 0.01   # used at the discharge
    qmax = 0.0
    for _ in range(5):
        lab.step()
        qmax = max(qmax, float(lab.d.qpos[P.qadr]))
    ev = [e for e in lab.events if e["event"] == "kicked"]
    assert ev and not ev[0]["ball"] and not ev[0]["touched"] and "speed" not in ev[0]
    assert qmax > 0.015, qmax                                   # the plunger fired
    assert np.linalg.norm(lab.ball_vel()[:2]) < 1e-3


def test_armed_kick_fires_on_the_beam_and_expires():
    """a ball rolling in at 3 m/s: the beam fires the armed kick; the plunger meets the incoming ball, which leaves
    faster than the commanded speed would give a ball at rest (its own momentum bounces off the face)"""
    lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=(1.5, 0.0))
    r = lab.rigs[0]
    lab.set_ball((1.5, 0.0, SSL.BALL_R), vel=(-3.0, 0, 0), spin=(0, -3.0 / SSL.BALL_R, 0))
    assert r.kick(4.0, "flat", armed_for=1.5) == "ok"
    zmax = 0.0
    for _ in range(100):
        lab.step()
        zmax = max(zmax, lab.ball_pos()[2] - SSL.BALL_R)
    ev = [e for e in lab.events if e["event"] == "kicked"]
    assert ev and ev[0]["ball"] and ev[0]["touched"] and ev[0]["speed"] > 4.0, ev
    assert lab.ball_vel()[0] > 2.5 and zmax < 0.03, (lab.ball_vel(), zmax)
    assert r.kick(4.0, "flat", armed_for=0.2) == "ok"
    lab.run(0.4)
    assert [e for e in lab.events if e["event"] == "kick_expired"]


# ------------------------------------------------------------------ dribbler (README "Dribbler")
def _DL():
    sys.path.insert(0, str(ROOT / "bodies" / "ssl_robot" / "tools"))
    import dribble_lab
    return dribble_lab


def test_dribbler_with_ball_limits_match_the_published_ones():
    """ZJUNlict's TestDribble (S6) replayed: the ball is lost at about, never far beyond, 2.3 m/s backwards,
    2.6 m/s sideways, 9.3 rad/s turning (3000 rpm, the default grip)"""
    DL = _DL()
    cfg = {"model": {}}
    back = DL.translate(cfg, 3000, (-1, 0))["lost_at_speed"]
    side = DL.translate(cfg, 3000, (0, 1))["lost_at_speed"]
    turn = DL.rotate(cfg, 3000)["lost_at_rate"]
    assert back is not None and 1.9 <= back <= 2.4, back
    assert side is not None and 2.3 <= side <= 2.7, side
    assert turn is not None and 8.6 <= turn <= 9.5, turn
    assert DL.translate(cfg, 3000, (1, 0))["lost_at_speed"] is None       # forwards: carried to 3 m/s


def test_dribbler_contact_alone_loses_the_ball_sideways():
    """why the grip exists: the rigid contact alone loses the ball sideways below 1 m/s"""
    DL = _DL()
    side = DL.translate({"model": {}, "assist": 0}, 3000, (0, 1))["lost_at_speed"]
    assert side is not None and side < 1.0, side


def test_dribbler_receives_up_to_5_m_s_and_lets_others_take_the_ball():
    DL = _DL()
    cfg = {"model": {}}
    for v in (1.0, 3.0, 5.0):
        assert DL.receive(cfg, 3000, v)["caught"], v
    assert not DL.receive(cfg, 3000, 7.0)["caught"]
    f = DL.steal(cfg, 3000)["steal_force_n"]
    assert f is not None and f < 1.5, f                      # a robot pushes with up to 15.7 N


def test_grip_force_released_at_kick():
    lab = _held_ball_lab()
    r = lab.rigs[0]
    assert r.state()["dribbler_engaged"]
    assert np.any(lab.d.qfrc_applied != 0)
    r.kick(4.0, "flat")
    lab.step()
    assert not r.state()["dribbler_engaged"]
    assert np.allclose(lab.d.qfrc_applied, 0.0)


# ------------------------------------------------------------------ 6 replay (conformance 6)
def _run_hash():
    lab = Lab([("b", "blue", 0, (0, 0, 0)), ("y", "yellow", 1, (0.6, 0.0, math.pi))], ball=(0.3, 0.0))
    a, b = lab.rigs
    a.dribble(2000)
    a.set_base_target(0.4, 0.2, 0.5)
    b.set_base_target(0.2, -0.2, 2.0)
    h = hashlib.sha256()
    for i in range(200):
        if i == 100:
            a.kick(5.0, "flat", armed_for=1.0)
        lab.step()
        h.update(lab.d.qpos.tobytes()); h.update(lab.d.qvel.tobytes())
    return h.hexdigest()


def test_deterministic_replay():
    assert _run_hash() == _run_hash()


def test_kick_deterministic_and_group_equals_rig_path():
    """same seed and commands: bit-identical states and kick events, on the fast and the per-rig path"""
    import mujoco as mj
    out = []
    for fast in (True, True, False):
        lab = _held_ball_lab(seed=7)
        r = lab.rigs[0]
        r.kick(7.0, "flat")
        evs = []
        for i in range(60):
            if i == 30:
                lab.set_ball((0.090, 0.0, SSL.BALL_R))
                r.kick(4.0, "chip", armed_for=0.5)
            if fast:
                SSL.step_world(lab.m, lab.d, lab.rigs)
            else:
                r.step(lab.m, lab.d)
                for _ in range(10):
                    r.substep(lab.m, lab.d)
                    mj.mj_step(lab.m, lab.d)
            evs += [e for e in r.take_events() if e["event"] == "kicked"]
        out.append((lab.d.qpos.copy(), evs))
    assert len(out[0][1]) == 2
    assert out[0][0].tobytes() == out[1][0].tobytes() and out[0][1] == out[1][1]
    assert np.allclose(out[0][0], out[2][0], atol=1e-9) and out[0][1] == out[2][1]


def test_rising_ball_does_not_lodge_in_the_dribbler_cover():
    """A ball arriving at the front at 6.5-8 m/s and 15-22 deg (a low chip or a kick that rose off a robot) passed the
    middle of the thin cover over the dribbler opening and stayed inside the chassis at about 0.1 m height, carried for
    seconds (recorded matches: up to 5.9 s and 3 m). The ball-only core behind the cover pushes it back out (ssl-5)."""
    for speed, ang in ((6.5, 15), (6.5, 18), (7.0, 15), (8.0, 18)):
        lab = Lab([("blue_0", "blue", 0, (0.0, 0.0, math.pi))], ball=(-0.3, 0.0, None))
        a = math.radians(ang)
        lab.set_ball((-0.3, 0.0, SSL.BALL_R), vel=(speed * math.cos(a), 0.0, speed * math.sin(a)))
        lab.run(1.5)
        b = lab.ball_pos()
        x, y = lab.d.qpos[lab.rigs[0].qadr[0]], lab.d.qpos[lab.rigs[0].qadr[1]]
        inside = math.hypot(b[0] - x, b[1] - y) < 0.07 and b[2] > 0.05  # the hull radius is 0.09 m
        assert not inside, (speed, ang, b.tolist())


def test_ball_only_core_untouched_in_carpet_level_play():
    """the ball-only core (ssl-5) touches no ball in carpet-level play, checked at every physics step (not only where
    the ball ends): balls rolled into the front at 1-8 m/s, straight and off-centre, dribbler off and on; a robot
    driving onto a resting ball at 3 m/s; a held ball carried and turned, then kicked flat at 8.5 m/s or chipped at
    5.5 m/s. Only a ball that comes in from above (a chip landing on the robot, the lodging case) reaches it."""
    import mujoco as mj

    def run(lab, seconds):
        core = {i for i in range(lab.m.ngeom)
                if (mj.mj_id2name(lab.m, mj.mjtObj.mjOBJ_GEOM, i) or "").endswith("_hull_core")}
        ball = mj.mj_name2id(lab.m, mj.mjtObj.mjOBJ_GEOM, "ball")
        assert core and ball >= 0
        g, n = SSL.Group(lab.m, lab.rigs), 0
        for _ in range(int(round(seconds / 0.01))):
            g.step(lab.d)
            for _ in range(g.n):
                g.substep(lab.d)
                mj.mj_step(lab.m, lab.d)
                n += sum(1 for k in range(lab.d.ncon)
                         if ball in (lab.d.contact[k].geom1, lab.d.contact[k].geom2)
                         and {lab.d.contact[k].geom1, lab.d.contact[k].geom2} & core)
        return n

    for rpm in (0, 3000):
        for v in (1.0, 5.0, 8.0):
            for off in (0.0, 0.03):
                lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=(1.0, 0.0))
                lab.rigs[0].dribble(rpm)
                lab.run(0.2)
                lab.set_ball((0.6, off, SSL.BALL_R), vel=(-v, 0, 0), spin=(0, -v / SSL.BALL_R, 0))
                assert run(lab, 1.0) == 0, ("rolled in", rpm, v, off)
    lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=(1.0, 0.0))
    lab.rigs[0].dribble(3000)
    lab.rigs[0].set_base_target(2.0, 0.0, 0.0, v_end=(3.0, 0.0))
    assert run(lab, 1.5) == 0, "driving onto the ball"
    for mode, speed in (("flat", 8.5), ("chip", 5.5)):
        lab = Lab([("b", "blue", 0, (0, 0, 0))], ball=(0.090, 0.0))
        r = lab.rigs[0]
        r.dribble(3000)
        n = run(lab, 0.3)
        r.set_base_target(0.8, 0.3, 1.0)
        n += run(lab, 1.5)
        assert r.state()["ball_in_beam"], mode
        r.kick(speed, mode)
        n += run(lab, 1.0)
        assert n == 0 and np.linalg.norm(lab.ball_vel()) > 1.0, (mode, n)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name, flush=True)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, type(e).__name__, e, flush=True)
    sys.exit(1 if fails else 0)
