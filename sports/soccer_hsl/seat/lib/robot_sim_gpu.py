"""robot_sim_gpu: many robots of the match under the joint interface, each alone on the turf, on the GPU: robot_sim's
batched twin, built on the GPU training kit's official twin (bodies/gpu/twin.py GpuTwin) with this sport's robot
models and chains (/opt/robot/<body>_robot_only.xml, /opt/robot/<body>_chain.json). An optional Engineer tool.

Run it with the kit's Python, /opt/train/bin/python (the match and robot_sim run MuJoCo 3.3.7 under python3):

    import sys; sys.path.insert(0, "/opt/robot/lib")
    import robot_sim_gpu                            # imports torch first (the kit's import-order rule)
    b = robot_sim_gpu.RobotBatch("booster_t1_23dof", num_envs=4096)   # cuda:0
    st = b.reset()                                  # every robot at the entry's rest pose, held 1 s like a placement
    st = b.step(rows)                               # rows (num_envs, n_joints): one 20 ms control step -> the state
    b.reset(env_ids=torch.tensor([3, 7]), x=..., y=..., yaw=..., q=...)
    b.twin                                          # the GpuTwin underneath (bodies.gpu.rl / mjlab_compat take it)

The execution chain is the match's (the chain JSON, read from bodies/vendor_body.py JointPD by
seat/make_robot_only.py): each row clipped to the joint ranges (a non-finite value keeps the previous row's; no rate
limit), every 5 ms the platform's PD with the entry's gains from the armature on the row of 20 ms before (the action
latency), through the vendor's torque-speed curves and torque limits.

state(): joint_pos, joint_vel, trunk_quat (wxyz), gyro, accelerometer, trunk_pos, trunk_vel (world), trunk_ang_vel
(trunk frame), row, held, trunk_height (the imu site), fallen (the match's fall rule), step: torch tensors.

Parity with robot_sim (the match's MuJoCo C 3.3.7, float64), sports/soccer_hsl/tests/test_gpu_kit.py: open loop until
the first landing (1.7-2 s), the trunk within micrometres; the referee's hold, joints within 2e-4 rad over 4 s; closed
loop until the first impact within 1e-3 rad. After impacts single trajectories drift apart (contact is chaotic);
statistics agree.
One robot per world: no ball, no other robots, no goals, no referee, no camera images; a fallen robot is never stood
up for you (HSL 2026): reset() it. Check what you train with robot_sim and in the practice worlds.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))):   # the seat; a repository checkout
    if os.path.isdir(os.path.join(_p, "bodies", "gpu")) and _p not in sys.path:
        sys.path.insert(0, _p)
from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp)

import torch  # noqa: E402

BODIES = ("booster_t1_23dof", "booster_t2")
CONTROL_DT = 0.02
HOLD_S = 1.0
FALL_FRAC, FALL_TILT_DEG = 0.59, 60.0           # robot_sim's (the match's) fall rule


def robot_file(body, kind):
    """/opt/robot/<body>_robot_only.xml or _chain.json (or the sport's seat/ directory in a repository)."""
    name = f"{body}_robot_only.xml" if kind == "model" else f"{body}_chain.json"
    for p in (os.path.join(os.path.dirname(HERE), name), f"/opt/robot/{name}"):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(name)


class RobotBatch:
    def __init__(self, body: str = "booster_t1_23dof", num_envs: int = 1024, device: str = "cuda:0",
                 xml: str | None = None, nconmax: int | None = None, njmax: int | None = None, seed: int = 0):
        if body not in BODIES:
            raise ValueError(f"body must be one of {BODIES}")
        self.body = body
        self.twin = T.GpuTwin(xml or robot_file(body, "model"), robot_file(body, "chain"), num_envs=num_envs,
                              device=device, nconmax=nconmax, njmax=njmax, seed=seed)
        tw = self.twin
        self.n, self.device, self.joints = tw.n_envs, tw.dev, list(tw.c.joints)
        self.base_z = float(tw.c.base_z)
        self.gyro, self.acc = tw.sensor("torso_gyro"), tw.sensor("accelerometer")
        self.reset()

    def reset(self, env_ids=None, x=0.0, y=0.0, yaw=0.0, q=None, hold_s: float = HOLD_S):
        """Place robots env_ids (default all) upright at (x, y, yaw) (scalars or tensors) at the rest pose or joints q
        and the stand height, at rest; their trunks held hold_s seconds. Returns the state of every world."""
        dev = self.device
        k = self.n if env_ids is None else len(torch.as_tensor(env_ids).reshape(-1))
        f = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev).expand(k)  # noqa: E731
        pos = torch.stack([f(x), f(y), torch.full((k,), self.base_z, device=dev)], -1)
        self.twin.reset(env_ids=env_ids, q=q, pos=pos, yaw=f(yaw), hold_root_s=hold_s)
        return self.state()

    def step(self, rows, n: int = 1):
        """n control steps with the same rows (num_envs, n_joints); returns the state after them."""
        self.twin.step(rows, n=n)
        return self.state()

    def state(self) -> dict:
        tw = self.twin
        st = tw.state()
        th = tw.site_pos("imu")[:, 2]
        return dict(joint_pos=st["joint_pos"], joint_vel=st["joint_vel"], trunk_quat=st["root_quat"],
                    gyro=self.gyro, accelerometer=self.acc, trunk_pos=st["root_pos"], trunk_vel=st["root_lin_vel"],
                    trunk_ang_vel=st["root_ang_vel"], row=st["row"], held=st["held"], trunk_height=th,
                    fallen=(th < FALL_FRAC * self.base_z) | (tw.tilt_deg() > FALL_TILT_DEG), step=st["step"])


def fidelity(body: str = "booster_t1_23dof", seconds: float = 4.0, device: str = "cuda:0") -> dict:
    """The kit's parity test of this robot against robot_sim (the match's MuJoCo under python3, a subprocess):
    bodies/gpu/parity.py run with robot_sim as the CPU reference."""
    from bodies.gpu import parity as P
    os.environ.setdefault("PYTHONPATH", HERE)
    os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ["PYTHONPATH"]
    return P.run(robot_file(body, "model"), robot_file(body, "chain"), cpu="robot_sim:parity_reference",
                 seconds=seconds, device=device)


if __name__ == "__main__":
    import json
    for bd in BODIES:
        r = fidelity(bd)
        print(json.dumps({"body": bd, "failures": r["failures"],
                          **{t: {k: v for k, v in x.items() if "strict" in k} for t, x in r["trials"].items()}}))
