"""Robot-only physics (toolkit: /opt/ro/lib/robot_sim.py): one G1 as this sport mounts it (robot.py: its palms, its
head camera's tilt, its self-collision) alone on flat ground, driven by the robot library code the match runs (bodies:
the rig, OpenArbiter as the match's: your gains (clipped at the simulator's stability bound) and feed-forward torques,
the servo's motor curves and torque limits, the joint sensors: bodies/sensing.py, on a seed of your choice; the match's
is the match seed) at the match's steps (10 ms control steps of five 2 ms physics steps, MuJoCo's implicitfast,
elliptic friction cones). No court, net, ball or other robot: the ball, the opponents and the referee are in the
practice service (practice.py), not in your container. No walking policy ([seat.low] policies = []): the legs are yours from the
start, held where they stand at the platform gains until you command them, as in the match after every placement.

    from robot_sim import RobotSim
    sim = RobotSim(x=0.0, y=0.0, yaw=0.0, sensing_seed=0)   # standing (the legs at body.toml [legs] stance, yours)
    sim.command(q=Q, qd=None, tau=None, kp=None, kd=None)   # as the match's joints action: None or why it was refused
    sim.step(n)                                     # n control steps
    sim.observe()                                   # OpenArbiter.observe: q, qd, tau, target, owners, imu, base
    sim.model, sim.data, sim.arb                    # MuJoCo's model and data, the arbiter

numpy + mujoco only (the simulator's versions: [seat.low] pip).
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEAT = (HERE.parent / "sim").is_dir()                # the seat (/opt/ro/sim, /opt/ro) or the repository (the sport,
for d in (HERE.parent / "sim", HERE.parent) if SEAT else (HERE.parents[1], HERE.parents[3]):          # its root)
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import robot as RB  # noqa: E402
from bodies.control.opencontrol import OpenArbiter  # noqa: E402

SCENE = f"""<mujoco model="g1_alone">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{RB.PHYSICS_DT}" integrator="implicitfast" cone="elliptic"/>
  <default/>
  <asset/>
  <worldbody>
    <geom name="floor" type="plane" size="40 40 0.1" rgba="0.8 0.75 0.6 1" contype="15" conaffinity="15"/>
  </worldbody>
</mujoco>"""


class Stand:
    """The legs' stand-in walker: the robot library's rig always takes a walking policy (body.py G1Rig) and OpenArbiter
    reads its stance, but the seat has none. No learned policy: it holds body.toml [legs] stance (a placed robot's) at
    [legs] kp / kd and never walks; the legs are your program's (OpenArbiter.reset(d, legs="agent"))."""

    def __init__(self, decl, **_):
        self.default = np.array(decl["legs"]["stance"], float)
        self.kp, self.kd = np.array(decl["legs"]["kp"], float), np.array(decl["legs"]["kd"], float)

    def reset(self):
        pass

    def step(self, *args, **kwargs):
        return self.default.copy()

    def wrist_torque(self, kp):
        return np.zeros(14)

    def state(self):
        return np.zeros(0)


def _register_stand():
    """Make Stand a walker the rig can take ("stand"): the body module imports a walker's module by name (WALKERS)."""
    G1 = sys.modules[type(RB.B).__module__]
    name = f"{G1.__package__}._robot_sim_stand" if G1.__package__ else "_robot_sim_stand"
    mod = sys.modules.setdefault(name, type(sys)(name))
    mod.Stand = Stand
    G1.WALKERS["stand"] = (name.rsplit(".", 1)[-1], "Stand")
    if "stand" not in RB.B.walkers:
        RB.B.walkers = (*RB.B.walkers, "stand")


class RobotSim:
    def __init__(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0, sensing_seed: int = 0):
        _register_stand()
        root = ET.fromstring(SCENE)
        RB.mount(root, 0, (0.85, 0.25, 0.2, 1.0))
        self.model = m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        RB.contact_bits(m, 1)
        self.data = mujoco.MjData(m)
        self.rig = RB.B.rig(m, RB.prefix(0), hand=None, walker="stand")
        self.arb = OpenArbiter(self.rig, gains="capped", feedforward=True,    # (the match's: world.py OPEN_ARB, the
                               sensing=(int(sensing_seed), 0))               # joint sensors on its seed's stream 0)
        self.rig.place(self.data, self.rig.rest, pos=(x, y, RB.STAND_Z), yaw=yaw)
        self.data.qpos[self.arb.qadr[15:29]] = RB.ARM_REST
        self.arb.reset(self.data, legs="agent")
        mujoco.mj_forward(m, self.data)

    def command(self, q=None, qd=None, tau=None, kp=None, kd=None) -> str | None:
        return self.arb.command(self.data, q=q, qd=qd, tau=tau, kp=kp, kd=kd)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.arb.begin_step(self.data)
            for sub in range(1, RB.B.substeps + 1):
                self.arb.apply(self.data, sub)
                mujoco.mj_step(self.model, self.data)

    def observe(self) -> dict:
        return self.arb.observe(self.data)
