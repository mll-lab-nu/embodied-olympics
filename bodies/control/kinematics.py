"""Kinematics library for low-level players of the library's legged robots (optional control library,
bodies/README.md; the "IK library" of the low-level toolkit, agent side): the Unitree G1 (29 joints) and H1-2 (27).

It is self-contained (copied as one file into a player's toolkit): it needs only numpy and mujoco (pip-installable, CPU, deterministic: no random restarts, no threads, a fixed number of
iterations) and the robot-only model (`g1_robot_only.xml`: the floating-base G1, no world, no ball; exported by
pilots/g1_modes/export_model.py from body.robot_only_xml(fixed_base=False)). It knows nothing about any sport or skill.

    from kinematics import Kinematics, layout
    K = Kinematics("g1_robot_only.xml", robot="unitree_g1")      # or "unitree_h1" (layout(robot): joints, groups)
    K.set_state(base_pos, base_quat, q, base_linvel, base_angvel, dq)     # q, dq: the robot's joints in order
    p, R = K.site_pose("right_foot"); c, v = K.com(), K.com_velocity(); Jp, Jr = K.site_jacobian("left_foot")
    tau_g = K.bias()                     # gravity + Coriolis torques at the joints (qfrc_bias), for feed-forward
    q_new, err = K.solve([{"site": "left_foot", "pos": p_l, "R": R_l}, {"site": "right_foot", "pos": p_r, "R": R_r}],
                         base_pos, base_quat, q0, joints=K.groups["legs"])  # damped least squares, base held fixed

Why our own numpy IK and not mink / pinocchio / ikpy: the simulator image already has mujoco and numpy and nothing
else; mink needs a QP solver stack (qpsolvers + daqp / osqp), pinocchio a large compiled package and a URDF that would
have to match the MJCF; a damped-least-squares solver on MuJoCo's own Jacobians is ~60 lines, uses exactly the
simulated model, and is bit-for-bit reproducible. The same algorithm runs inside the platform's kick skill (kick.py),
so the low-level player gets the same quality of IK as the high-level skill, not a better one.
"""
from __future__ import annotations

import numpy as np

LAYOUTS = {   # legs (left 6, right 6), waist / torso, left arm, right arm: the order of bodies/control/arbiter.py
    "unitree_g1": (("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"),
                   ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"),
                   ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch",
                    "wrist_yaw")),
    "unitree_h1": (("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll"),
                   ("torso_joint",),
                   ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll", "wrist_pitch",
                    "wrist_yaw")),
}


def layout(robot="unitree_g1"):
    """(joint names, groups {legs, waist, arms: index arrays}) of a legged robot."""
    leg, torso, arm = LAYOUTS[robot]
    joints = [f"{s}_{j}_joint" for s in ("left", "right") for j in leg] + list(torso) + \
        [f"left_{j}_joint" for j in arm] + [f"right_{j}_joint" for j in arm]
    nt = len(torso)
    return joints, {"legs": np.arange(0, 12), "waist": np.arange(12, 12 + nt), "arms": np.arange(12 + nt, len(joints))}


JOINTS, GROUPS = layout("unitree_g1")          # the G1's (the pilot's names)


class Kinematics:
    def __init__(self, xml_path, prefix="", robot="unitree_g1"):
        import mujoco as mj
        self.mj = mj
        self.m = mj.MjModel.from_xml_path(str(xml_path))
        self.d = mj.MjData(self.m)
        m = self.m
        self.joints, self.groups = layout(robot)
        self.nj = len(self.joints)
        jid = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, prefix + j) for j in self.joints]
        if min(jid) < 0:
            raise ValueError(f"not a {robot} model ({self.nj} joints)")
        self.qadr = np.array([m.jnt_qposadr[i] for i in jid])
        self.vadr = np.array([m.jnt_dofadr[i] for i in jid])
        self.lo, self.hi = m.jnt_range[jid, 0].copy(), m.jnt_range[jid, 1].copy()
        self.base = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, prefix + "pelvis")
        fj = next(j for j in range(m.njnt) if m.jnt_bodyid[j] == self.base)
        self.fq, self.fv = int(m.jnt_qposadr[fj]), int(m.jnt_dofadr[fj])
        self.prefix = prefix
        self.mass = float(m.body_subtreemass[self.base])

    # ------------------------------------------------------------------ state
    def set_state(self, base_pos, base_quat, q, base_linvel=None, base_angvel=None, dq=None):
        """The robot's state (world frame base, joints in SDK order); computes positions, CoM and bias forces.
        base_linvel / base_angvel: the free joint's velocity (world linear, body-frame angular, as MuJoCo's qvel)."""
        d, mj = self.d, self.mj
        d.qpos[self.fq:self.fq + 3] = base_pos
        d.qpos[self.fq + 3:self.fq + 7] = base_quat
        d.qpos[self.qadr] = q
        d.qvel[:] = 0.0
        if base_linvel is not None:
            d.qvel[self.fv:self.fv + 3] = base_linvel
        if base_angvel is not None:
            d.qvel[self.fv + 3:self.fv + 6] = base_angvel
        if dq is not None:
            d.qvel[self.vadr] = dq
        mj.mj_forward(self.m, d)

    def _sid(self, site):
        i = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_SITE, self.prefix + site)
        if i < 0:
            raise ValueError(f"no site {site!r}")
        return i

    def site_pose(self, site):
        i = self._sid(site)
        return self.d.site_xpos[i].copy(), self.d.site_xmat[i].reshape(3, 3).copy()

    def body_pose(self, body):
        i = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_BODY, self.prefix + body)
        return self.d.xpos[i].copy(), self.d.xmat[i].reshape(3, 3).copy()

    def com(self):
        return self.d.subtree_com[self.base].copy()

    def com_velocity(self):
        """The centre of mass's world velocity at the set state."""
        self.mj.mj_subtreeVel(self.m, self.d)
        return self.d.subtree_linvel[self.base].copy()

    def site_velocity(self, site):
        """(linear, angular) world velocity of a site at the set state."""
        v = np.zeros(6)
        self.mj.mj_objectVelocity(self.m, self.d, self.mj.mjtObj.mjOBJ_SITE, self._sid(site), v, 0)
        return v[3:].copy(), v[:3].copy()

    def site_jacobian(self, site, joints=None, base=False):
        """(Jp, Jr) of a site: columns for the given joints (indices into the robot's joints; default all), the 6 base dofs first if
        base=True."""
        m = self.m
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.mj.mj_jacSite(m, self.d, jp, jr, self._sid(site))
        cols = self.vadr[np.arange(self.nj) if joints is None else np.asarray(joints)]
        if base:
            cols = np.r_[np.arange(self.fv, self.fv + 6), cols]
        return jp[:, cols], jr[:, cols]

    def bias(self, joints=None):
        """Gravity + Coriolis generalized forces at the joints (MuJoCo qfrc_bias) at the set state."""
        return self.d.qfrc_bias[self.vadr[np.arange(self.nj) if joints is None else np.asarray(joints)]].copy()

    # ------------------------------------------------------------------ inverse kinematics
    def solve(self, targets, base_pos, base_quat, q0, joints=None, iters=10, damping=1e-3, max_step=0.15,
              lo=None, hi=None):
        """Damped-least-squares IK with the base held at (base_pos, base_quat). targets: dicts {site, pos, R (3x3 or
        None: position only), rot_w (1.0)}. Each target moves only the joints of its own chain among `joints`
        (columns where its Jacobian is non-zero), with its step scaled to at most max_step rad per iteration;
        joints stay within [lo, hi] (default the model's ranges). Returns (q, position errors per target)."""
        mj, m, d = self.mj, self.m, self.d
        joints = np.arange(self.nj) if joints is None else np.asarray(joints)
        lo = self.lo if lo is None else np.asarray(lo, float)
        hi = self.hi if hi is None else np.asarray(hi, float)
        q = np.asarray(q0, float).copy()
        d.qpos[self.fq:self.fq + 3] = base_pos
        d.qpos[self.fq + 3:self.fq + 7] = base_quat
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        errs = [0.0] * len(targets)
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            dq_all = np.zeros(self.nj)
            for k, t in enumerate(targets):
                sid = self._sid(t["site"])
                p = d.site_xpos[sid]
                R = d.site_xmat[sid].reshape(3, 3)
                ep = np.asarray(t["pos"], float) - p
                mj.mj_jacSite(m, d, jp, jr, sid)
                Jp, Jr = jp[:, self.vadr[joints]], jr[:, self.vadr[joints]]
                chain = np.nonzero(np.abs(np.vstack([Jp, Jr])).sum(0) > 0)[0]
                if t.get("R") is not None:
                    Rt = np.asarray(t["R"], float)
                    er = 0.5 * (np.cross(R[:, 0], Rt[:, 0]) + np.cross(R[:, 1], Rt[:, 1]) + np.cross(R[:, 2], Rt[:, 2]))
                    e = np.r_[ep, er * t.get("rot_w", 1.0)]
                    J = np.vstack([Jp[:, chain], Jr[:, chain] * t.get("rot_w", 1.0)])
                else:
                    e, J = ep, Jp[:, chain]
                dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(len(e)), e)
                n = np.abs(dq).max() if dq.size else 0.0
                if n > max_step:
                    dq *= max_step / n
                dq_all[joints[chain]] += dq
                errs[k] = float(np.linalg.norm(ep))
            q = np.clip(q + dq_all, lo, hi)
        return q, errs


G1Kinematics = Kinematics                      # the pilot's name


def export_robot_only(path, meshdir=None, robot="unitree_g1"):
    """Write the robot-only model (floating base, no hand) for this library: the low-level toolkit's model file
    (a developer step in a checkout of the repository: it reads bodies/)."""
    import sys
    from pathlib import Path
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1]))
    from bodies import load_body
    B = load_body(robot)
    xml = B.robot_only_xml(hand=None, fixed_base=False, meshdir=meshdir,
                           header=f" {B.decl['body']['title']} alone (floating base, no hand): the low-level toolkit's "
                                  "robot model (bodies/control/kinematics.py export_robot_only). ")
    xml = xml.replace(f'model="{robot}_None_robot_only"', f'model="{robot}_robot_only"')
    Path(path).write_text(xml)
    return path
