"""bodies/control/opencontrol.py (open full-body joint control, 2026-10-18): the walker-only path is the arbiter's
walking bit for bit; the ownership rule (legs from the walker or the agent each step, waist / arms never the
walker's); the limits (targets saturated at ranges and speed limits, torques within the motor envelope); an
agent-driven standing controller with a squat keeps the G1 and the H1-2 up, an agent stepping on the walker's shadow
targets does not explode, walker -> agent -> walker switching stays up; deterministic replay.

    python bodies/tests/test_opencontrol.py              the tests (about 20 s; or pytest)
    python bodies/tests/test_opencontrol.py --report     the feasibility numbers (20 s runs, walking, switching)

StandingController below is a scripted "agent program" for the tests and the feasibility report (an ankle strategy on
the centre of mass from the kinematics library, plus a squat): it is not a platform tool and not in any toolkit.
"""
import hashlib
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402

from bodies import load_body  # noqa: E402
from bodies.conformance import WORLD  # noqa: E402
from bodies.control import kinematics as KIN  # noqa: E402
from bodies.control.arbiter import CODE, Arbiter  # noqa: E402
from bodies.control.opencontrol import OpenArbiter, walker_usage  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="opencontrol_"))
ROBOTS = ("unitree_g1", "unitree_h1")


def make(robot="unitree_g1", walker=None, cls=OpenArbiter, hand=None, **kw):
    B = load_body(robot)
    root = ET.fromstring(WORLD)
    B.mount(root, "", (0.0, 0.0, 0.0), 0.0, hand=hand)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    r = B.rig(m, "", hand=hand, **({"walker": walker} if walker else {}))
    r.place(d, r.rest)
    mj.mj_forward(m, d)
    return m, d, r, cls(r, **kw)


def run(m, d, arb, n=1, probe=None):
    for _ in range(n):
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            if probe is not None:
                probe(d)
            mj.mj_step(m, d)


def tilt(d, arb):
    R = d.xmat[arb.rig.base_body].reshape(3, 3)
    return math.acos(max(-1.0, min(1.0, R[2, 2])))


def robot_xml(robot):
    p = TMP / f"{robot}_robot_only.xml"
    if not p.exists():
        meshes = Path(__file__).resolve().parents[1] / robot / load_body(robot).decl["body"]["meshes"]["standard"]
        KIN.export_robot_only(p, meshdir=str(meshes), robot=robot)
    return p


class StandingController:
    """The test's agent program: every control step it reads the joints and the pelvis IMU (observe), computes the
    centre of mass against the middle of the feet with the kinematics library (robot-only model, the base at the
    origin, the IMU's orientation), and sends all n joint targets: the stance (the arms where they are) with a squat
    (hip pitch -s, knee +2s, ankle pitch -s), an ankle strategy forward (ankle pitch +kx e_x + kd de_x) and a hip
    strategy sideways (hip roll +u, ankle roll -u, u = ky e_y + kdy de_y)."""

    def __init__(self, arb, robot, kx=20.0, kd=3.0, squat=0.2, period=4.0, start=2.0, base=None):
        self.arb, self.K = arb, KIN.Kinematics(robot_xml(robot), robot=robot)
        self.ix = {n: i for i, n in enumerate(arb.JOINTS)}
        self.kx, self.kd, self.ky, self.kdy = kx, kd, 10.0, 1.5
        self.squat, self.period, self.start = squat, period, start
        self.base = arb.target().copy() if base is None else np.asarray(base, float).copy()
        self.prev, self.de = None, np.zeros(2)

    def error(self, o):
        K = self.K
        K.set_state(np.zeros(3), o["imu"]["quat"], o["q"])
        c, mid = K.com(), 0.5 * (K.site_pose("left_foot")[0] + K.site_pose("right_foot")[0])
        w, x, y, z = o["imu"]["quat"]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        cy, sy = math.cos(yaw), math.sin(yaw)
        dx, dy = c[0] - mid[0], c[1] - mid[1]
        e = np.array([cy * dx + sy * dy, -sy * dx + cy * dy])
        if self.prev is not None:
            self.de = 0.7 * self.de + 0.3 * (e - self.prev) / self.arb.dt
        self.prev = e
        return e

    def targets(self, o, t):
        e, de = self.error(o), self.de
        s = 0.0 if t < self.start else self.squat * 0.5 * (1 - math.cos(2 * math.pi * (t - self.start) / self.period))
        q = self.base.copy()
        for side in ("left", "right"):
            q[self.ix[f"{side}_hip_pitch_joint"]] -= s
            q[self.ix[f"{side}_knee_joint"]] += 2 * s
            q[self.ix[f"{side}_ankle_pitch_joint"]] += -s + self.kx * e[0] + self.kd * de[0]
            u = self.ky * e[1] + self.kdy * de[1]               # lateral: the legs as a parallelogram (the hips
            q[self.ix[f"{side}_hip_roll_joint"]] += u            # shift the pelvis, the feet stay flat)
            q[self.ix[f"{side}_ankle_roll_joint"]] -= u
        return q


def stand(robot, seconds, squat=0.2, walker=None, probe=None):
    """The agent stands the robot (legs taken at reset) for `seconds`: (min pelvis z, max pelvis z, max tilt after
    the first second, drift m, arbiter, data)."""
    m, d, r, arb = make(robot, walker)
    arb.reset(d, legs="agent")
    ctl = StandingController(arb, robot, squat=squat)
    zs, ts = [], []
    for k in range(int(round(seconds / arb.dt))):
        why = arb.command(d, q=ctl.targets(arb.observe(d), k * arb.dt))
        assert why is None, why
        run(m, d, arb, 1, probe)
        zs.append(float(d.xpos[r.base_body][2]))
        ts.append(tilt(d, arb))
    return min(zs), max(zs), max(ts[int(1.0 / arb.dt):]), float(np.linalg.norm(d.xpos[r.base_body][:2])), arb, d


# ------------------------------------------------------------------------------------------------ tests
def test_walker_path_is_the_arbiters_walking():
    """Only walk commands: OpenArbiter = Arbiter bit for bit (every walker; waist / arms held by the body)."""
    sched = [((0.0, 0.0, 0.0), 100), ((0.5, 0.0, 0.0), 150), ((0.0, 0.3, 0.0), 100), ((0.0, 0.0, 0.8), 100)]
    for robot, walker in (("unitree_g1", None), ("unitree_g1", "falcon"), ("unitree_g1", "agile"),
                          ("unitree_h1", None)):
        out = []
        for cls in (Arbiter, OpenArbiter):
            m, d, r, arb = make(robot, walker, cls)
            arb.reset(d)
            for cmd, n in sched:
                assert arb.walk(d, cmd) is None
                run(m, d, arb, n)
            out.append(np.r_[d.qpos, d.qvel])
        assert np.array_equal(out[0], out[1]), (robot, walker)
        u = walker_usage(arb)                                  # the same record for a plain Arbiter
        assert u["used"] and u["walker_steps"] == u["steps"] == len(arb.owner_log) and u["switches"] == 0


def test_ownership():
    m, d, r, arb = make("unitree_g1")
    arb.reset(d)
    G, n = arb.GROUPS, arb.n
    L, U = G["legs"], np.r_[G["waist"], G["arms"]]
    assert arb.owner == {"legs": "walk", "waist": "hold", "arms": "hold"}
    run(m, d, arb, 20)
    q = arb.target().copy()
    assert arb.command(d, q=q[U]) is None                    # upper body only: the legs stay the walker's
    run(m, d, arb, 2)
    assert arb.owner == {"legs": "walk", "waist": "plan", "arms": "plan"}
    w0 = arb.observe(d)["walker"]["targets"].copy()
    hold = d.qpos[arb.qadr].copy()
    assert arb.command(d, q=hold) is None                    # all n: the legs are the agent's from the next step
    run(m, d, arb, 1)
    assert arb.owner["legs"] == "plan" and np.allclose(arb.target()[L], hold[L])
    assert np.allclose(arb.kp[L], arb.open_kp[L]) and not arb.bias_mask[L].any()
    run(m, d, arb, 9)
    o = arb.observe(d)
    assert not o["walker"]["active"] and not np.array_equal(o["walker"]["targets"], w0)   # the shadow walker runs
    assert np.allclose(arb.target()[L], hold[L])              # ... and its targets are not applied
    assert arb.command(d, q=hold, walk=(0.3, 0.0, 0.0)) is None   # walk: legs to the walker at once (q's legs ignored)
    run(m, d, arb, 1)
    assert arb.owner["legs"] == "walk" and np.array_equal(arb.target()[L], arb.walker_q)
    assert np.allclose(arb.kp[L], arb.walk_kp)
    assert arb.kick(d) is not None                            # no skills
    assert arb.release(d, "legs") is None and arb.owner["legs"] == "walk" and not arb.cmd_req.any()
    assert arb.release(d, "arms") is None and arb.owner["arms"] == "hold"
    codes = np.array(arb.owner_log)
    assert set(codes[:, 1]) <= {CODE["hold"], CODE["plan"]} and set(codes[:, 2]) <= {CODE["hold"], CODE["plan"]}
    assert set(codes[:, 0]) == {CODE["walk"], CODE["plan"]}
    # refusals change nothing
    for kw, frag in [(dict(q=hold, kp=100.0), "platform"), (dict(q=hold, tau=np.zeros(n)), "feed-forward"),
                     (dict(q=hold[:5]), "joint targets"), (dict(q=np.r_[hold[:-1], np.nan]), "finite"),
                     (dict(walk=(1, 2)), "walk"), (dict(), "a command"), (dict(qd=np.zeros(n)), "go with q")]:
        before = (dict(arb.owner), {g: id(p) for g, p in arb.plans.items()})
        why = arb.command(d, **kw)
        assert why and frag in why, (kw, why)
        assert (dict(arb.owner), {g: id(p) for g, p in arb.plans.items()}) == before
    # the sport's options: capped gains and feed-forward
    m, d, r, arb = make("unitree_g1", None, gains="capped", feedforward=True)
    arb.reset(d, legs="agent")
    assert arb.owner["legs"] == "plan"
    assert "kp" in arb.command(d, q=d.qpos[arb.qadr], kp=-1.0)          # negative: refused
    assert arb.command(d, q=d.qpos[arb.qadr], kp=2000.0, kd=1.0) is None  # any gain >= 0 (#417 option 4')
    run(m, d, arb, 1)
    assert np.allclose(arb.kp, 2000.0) and not arb.gain_clipping()["kp"]
    assert arb.command(d, q=d.qpos[arb.qadr], kp=2 * arb.kp_max, kd=1.0, tau=np.zeros(n)) is None
    run(m, d, arb, 1)                                                   # above the stability bound: clipped
    assert np.allclose(arb.kp, arb.kp_max) and np.allclose(arb.kd, 1.0)
    assert len(arb.gain_clipping()["kp"]) == n and any(e[2] == "gain_clipped" for e in arb.events)


def test_limits():
    m, d, r, arb = make("unitree_h1", None, feedforward=True)
    arb.reset(d, legs="agent")
    n, G = arb.n, arb.GROUPS
    worst = [0.0]
    env_lo = []

    def probe(dd):                                            # every physics step: |torque| within the motor envelope
        qd = dd.qvel[arb.vadr]                                # (the stage's torque: with implicit damping d.ctrl
        along, against = arb.act.limit(qd)                    # also carries kd qd, the actuator's bias)
        lim = np.maximum(along, against)
        tau = arb.act.tau
        worst[0] = max(worst[0], float(np.max(np.abs(tau) - np.minimum(lim, arb.tau_max))))
        env_lo.append(np.all(np.abs(tau) <= arb.tau_max + 1e-9))

    q0 = arb.target().copy()
    far = q0.copy()
    far[G["arms"]] = arb.hi[G["arms"]] + 1.0                  # beyond the range: saturated, never refused
    assert arb.command(d, q=far, tau=np.full(n, 1e4)) is None
    prev = arb.target().copy()
    run(m, d, arb, 1, probe)
    t = arb.target()
    A = G["arms"]
    assert np.all(np.abs(t[A] - prev[A]) <= arb.speed[A] * arb.dt * (1 + 1e-9))   # one step: at most speed x dt
    assert np.all(np.abs(arb.ff) <= arb.tau_max + 1e-9)
    run(m, d, arb, 60, probe)
    assert np.all(arb.target()[A] <= arb.hi[A] + 1e-12) and np.allclose(arb.target()[A], arb.hi[A])
    s = arb.saturation()
    assert s["range"] and s["speed"] and s["tau"], s
    assert any(e[2] == "saturated" for e in arb.events)
    assert worst[0] <= 1e-9 and all(env_lo)


def test_agent_stands_and_squats():
    for robot in ROBOTS:
        zmin, zmax, tmax, drift, arb, d = stand(robot, 6.0)
        h = load_body(robot).decl["body"]["height_m"]
        assert zmin > 0.5 * h and tmax < 0.35 and drift < 0.3, (robot, zmin, tmax, drift)
        assert zmax - zmin > 0.02, (robot, zmin, zmax)        # it did squat
        assert all(o[0] == CODE["plan"] for o in arb.owner_log) and not arb.walker_usage()["used"]


def test_agent_stepping_does_not_explode():
    """The agent drives the legs with the walker's shadow targets (plus an offset on the hip roll), walking forward;
    whatever happens the simulation stays finite and the torques bounded."""
    for robot in ROBOTS:
        m, d, r, arb = make(robot)
        arb.reset(d)
        assert arb.walk(d, (0.4, 0.0, 0.0)) is None
        run(m, d, arb, 100)
        L = arb.GROUPS["legs"]
        for k in range(300):
            o = arb.observe(d)
            q = o["target"].copy()
            q[L] = o["walker"]["targets"]
            q[L[[1, 7] if robot == "unitree_g1" else [2, 8]]] += 0.03 * math.sin(k * 0.1)
            assert arb.command(d, q=q) is None
            arb.cmd_req = np.array([0.4, 0.0, 0.0])          # the shadow walker keeps walking (a test shortcut)
            run(m, d, arb, 1)
            assert np.isfinite(d.qpos).all() and np.abs(d.qvel).max() < 200.0
            assert np.all(np.abs(arb.act.tau) <= arb.tau_max + 1e-9)       # the stage's torque (not d.ctrl)


def test_switching_walker_agent_walker():
    """The walker walks, the agent copies its shadow targets (walking, stopping), stands on its own controller, the
    walker walks again and stops: the robot stays up throughout (G1 with Unitree's policy and AGILE, H1-2)."""
    for robot, walker in (("unitree_g1", None), ("unitree_g1", "agile"), ("unitree_h1", None)):
        out, arb = switching(robot, walker)
        h = load_body(robot).decl["body"]["height_m"]
        assert min(z for _, z in out) > 0.5 * h and out[0][0] > 0.5 and out[4][0] > 0.3, (robot, walker, out)
        assert arb.switches() == 2
        u = arb.walker_usage()
        assert u["used"] and u["switches"] == 2
        assert u["walker_steps"] + u["agent_steps"] == u["steps"] == len(arb.owner_log)


def _replay():
    m, d, r, arb = make("unitree_g1", "falcon_legs")
    arb.reset(d)
    h = hashlib.sha256()
    arb.walk(d, (0.3, 0.1, 0.2))
    run(m, d, arb, 100)
    ctl = StandingController(arb, "unitree_g1")
    for k in range(200):
        arb.command(d, q=ctl.targets(arb.observe(d), k * arb.dt))
        run(m, d, arb, 1)
    arb.command(d, walk=(0.0, 0.0, 0.0))
    run(m, d, arb, 100)
    for a in (d.qpos, d.qvel, arb.memory()):
        h.update(a.tobytes())
    h.update(repr(arb.events).encode())
    return h.hexdigest()


def test_deterministic():
    assert _replay() == _replay()


# ------------------------------------------------------------------------------------------------ the report
def speeds(robot, walker, cls, cmd, seconds=4.0):
    m, d, r, arb = make(robot, walker, cls)
    arb.reset(d)
    arb.walk(d, cmd)
    run(m, d, arb, 100)
    p0, y0 = d.xpos[r.base_body].copy(), [r.base_pose(d)[2]]
    zmin = 9.0
    for _ in range(int(seconds / arb.dt)):
        run(m, d, arb, 1)
        y0.append(r.base_pose(d)[2])
        zmin = min(zmin, float(d.xpos[r.base_body][2]))
    v = (d.xpos[r.base_body] - p0)[:2] / seconds
    return np.r_[v, (np.unwrap(y0)[-1] - y0[0]) / seconds], zmin, np.r_[d.qpos, d.qvel]


def switching(robot, walker=None):
    """walker 3 s at 0.4 m/s -> the agent copies the walker's shadow targets 2 s (walking on) and 1 s more while the
    shadow walker stops -> the agent's standing controller (blended in over 0.5 s to the walker's stance) 4 s -> the
    walker again 3 s at 0.3 m/s -> stop 2 s; the agent takes over standing once both feet are level. Returns per
    phase (dx m, min pelvis z m) and the arbiter. The agent sends its own gains on the waist
    (gains "capped", sensing off: the hold servo's 400 / 10 on the G1, 600 / 15 on the H1-2): at the default, Unitree's
    walking deployment's 300 / 3, the torso sways and this simple controller tips the G1 over (#417 option 4')."""
    m, d, r, arb = make(robot, walker, gains="capped", sensing=None)
    arb.reset(d)
    L, W = arb.GROUPS["legs"], arb.GROUPS["waist"]
    kp, kd = arb.open_kp.copy(), arb.open_kd.copy()
    kp[W], kd[W] = arb.servo_kp[W], arb.servo_kd[W]
    out = []

    def go(n, fn=None):
        x0 = d.xpos[r.base_body].copy()
        z = 9.0
        for k in range(n):
            if fn:
                why = fn(k)
                assert why is None, why
            run(m, d, arb, 1)
            z = min(z, float(d.xpos[r.base_body][2]))
        out.append((round(float((d.xpos[r.base_body] - x0)[0]), 2), round(z, 3)))

    arb.walk(d, (0.4, 0.0, 0.0))
    go(300)
    shadow_cmd = [np.array([0.4, 0.0, 0.0])]

    def copy(k):
        o = arb.observe(d)
        q = o["target"].copy()
        q[L] = o["walker"]["targets"]
        why = arb.command(d, q=q, kp=kp, kd=kd)
        arb.cmd_req = shadow_cmd[0]                          # the shadow walker's command (a test shortcut)
        return why
    go(200, copy)
    shadow_cmd[0] = np.zeros(3)
    go(100, copy)
    K = KIN.Kinematics(robot_xml(robot), robot=robot)

    def double_support():                                    # the agent waits for both feet level (its kinematics)
        o = arb.observe(d)
        K.set_state(np.zeros(3), o["imu"]["quat"], o["q"])
        return abs(K.site_pose("left_foot")[0][2] - K.site_pose("right_foot")[0][2]) < 0.004
    for _ in range(100):
        if double_support():
            break
        assert copy(0) is None
        run(m, d, arb, 1)
    stance = arb.target().copy()
    stance[L] = arb.rig.policy.default
    ctl = StandingController(arb, robot, squat=0.0, base=stance)
    q_from = arb.target().copy()

    def standing(k):
        q = ctl.targets(arb.observe(d), 0.0)
        a = min(1.0, (k + 1) / 50)
        return arb.command(d, q=q_from + (q - q_from) * a, kp=kp, kd=kd)
    go(400, standing)
    arb.walk(d, (0.3, 0.0, 0.0))
    go(300)
    arb.walk(d, (0.0, 0.0, 0.0))
    go(200)
    return out, arb


def report():
    print("(a) the walker path = today's walking (mean speed over 4 s after 1 s; vx, vy, wz):")
    for robot, walker in [("unitree_g1", None), ("unitree_g1", "falcon"), ("unitree_g1", "falcon_legs"),
                          ("unitree_g1", "agile"), ("unitree_h1", None)]:
        for cmd in ((0.5, 0.0, 0.0), (0.0, 0.3, 0.0), (0.0, 0.0, 1.0)):
            a, za, ha = speeds(robot, walker, Arbiter, cmd)
            b, zb, hb = speeds(robot, walker, OpenArbiter, cmd)
            print(f"  {robot:10s} {str(walker or 'unitree'):11s} cmd {cmd}: arbiter {np.round(a, 3).tolist()} "
                  f"open {np.round(b, 3).tolist()} identical {np.array_equal(ha, hb)} pelvis >= {zb:.3f}")
    print("(b) the agent's standing controller with a squat (0.2 rad hip / 0.4 knee, 4 s period), 20 s:")
    for robot in ROBOTS:
        for walker in ([None, "falcon_legs"] if robot == "unitree_g1" else [None]):
            zmin, zmax, tmax, drift, arb, d = stand(robot, 20.0, walker=walker)
            frac = np.abs(arb.act.tau) / arb.tau_max
            print(f"  {robot} ({walker or 'unitree'} walker in the shadow): pelvis {zmin:.3f}..{zmax:.3f} m, "
                  f"tilt <= {tmax:.3f} rad after 1 s, drift {drift * 100:.1f} cm, saturations "
                  f"{ {k: sum(v.values()) for k, v in arb.saturation().items()} }, motor-curve clips "
                  f"{arb.act.stats['envelope_clipped']}/{arb.act.stats['steps']}")
    print("(c) switching walker -> agent copies the walker (walking, stopping) -> agent stands -> walker -> stop: "
          "(dx m, min pelvis z m) per phase")
    for robot in ROBOTS:
        out, arb = switching(robot)
        print(f"  {robot}: {out}; owner switches {arb.switches()}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        for name, fn in list(globals().items()):
            if name.startswith("test_"):
                fn()
                print("ok", name, flush=True)
