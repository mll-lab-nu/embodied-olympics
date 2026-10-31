"""A practice simulator of your robot alone (the low level's toolkit, /opt/ro/lib/g1_practice.py): the G1 of the
match (/opt/ro/g1_robot_only.xml) standing on a floor, with the ball, driven by the same low-level commands as in the
match and executed by the same rules (the numbers: /opt/ro/lib/g1_spec.json, also in the game's /spec). It is built
only from the toolkit's files (the robot model, falcon_policy.py with its weights, g1_spec.json) and numpy + mujoco;
it is not the match's simulator: no court, no hoop, no other robot, no referee. Deterministic.

    from g1_practice import Practice
    P = Practice()                         # standing at the origin facing +x, the ball in the closed right hand
    P.act({"type": "plan", "groups": ["arms"], "q": rows, "kp": 300, "kd": 6, "grip": [[0.42, "right", "open"]]})
    P.step(50)                             # 50 world steps of 20 ms (commands take effect at the next step)
    P.state()                              # the robot's own state, as in the match's observation
    P.ball()                               # (position, velocity) of the ball: practice only (the match has cameras)
    P.release                              # the last release: time, ball position and velocity, how
    P.sync(state)                          # the robot set to an observed state (rehearse a plan from the match)

Commands (as in the match; a refused command returns {"refused": reason} and changes nothing):
    walk     {"v": [vx, vy, wz], "waist": [yaw, roll, pitch] (optional)}: FALCON drives the legs and the waist
    plan     {"groups": [...], "q": rows, "qd": rows, "tau": rows, "kp": .., "kd": .., "grip": [[t_s, hand, state]]}
    release  {"group": "legs" | "waist" | "arms"}: the legs and the waist back to FALCON, the arms held
    grip     {"left": "open" | "close", "right": "open" | "close"}
An opening hand (a grip command or a plan's grip event) lets the ball go hand.open_latency_s later (the match's
hand); Practice(jitter_seed=...) adds a game's opening jitter.

Differences from the match (documented, small): the robot's links touch only the robot itself here (its self-collision
pairs, as in the match: an arm is stopped by the torso, the hip or the other arm); with the floor and the ball only the
feet and the hands' boxes touch (in the match the links also touch the ball, other robots and, in a fall, the floor: a
fall here is only the pelvis below fall_pelvis_z_m); the ball's flight here has the match's drag, Magnus and rolling
forces but no hoop. The joint-level execution (the PD law, the motor curves, the plan checks, FALCON, the handover of
the legs back to FALCON, the hand) follows g1_spec.json, the same numbers the match uses.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "g1_spec.json").read_text())
MODEL = HERE.parent / "g1_robot_only.xml"

import falcon_policy as FP  # noqa: E402

GROUP_ORDER = ("legs", "waist", "arms")


def _minjerk(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class Practice:
    def __init__(self, model=MODEL, ball="right", spec=SPEC, jitter_seed=None):
        """jitter_seed: None (default) opens the hand exactly open_latency_s after its command, as in the skill test;
        a seed adds a game's opening jitter (N(0, open_jitter_s_in_a_game), drawn from this seed)."""
        self.S = S = spec
        self.jitter = None if jitter_seed is None else np.random.default_rng(int(jitter_seed))
        root = ET.parse(str(model)).getroot()
        comp = root.find("compiler")
        if comp is not None and comp.get("meshdir") and not Path(comp.get("meshdir")).is_absolute():
            comp.set("meshdir", str(Path(model).resolve().parent / comp.get("meshdir")))  # the collision meshes
        wb = root.find("worldbody")
        ET.SubElement(wb, "geom", name="floor", type="plane", size="20 20 0.1", contype="1", conaffinity="1")
        b = S["ball"]
        r = b["radius_m"]
        inertia = 2.0 / 3.0 * b["mass_kg"] * r * r
        body = ET.SubElement(wb, "body", name="ball", pos=f"3 0 {r}")
        ET.SubElement(body, "freejoint", name="ball")
        ET.SubElement(
            body, "inertial", pos="0 0 0", mass=str(b["mass_kg"]), diaginertia=f"{inertia} {inertia} {inertia}"
        )
        ET.SubElement(
            body,
            "geom",
            name="ball",
            type="sphere",
            size=str(r),
            contype="0",
            conaffinity="2",
            condim=str(b["condim"]),
            friction=" ".join(map(str, b["geom_friction"])),
            mass="0",
        )
        con = root.find("contact") or ET.SubElement(root, "contact")
        ET.SubElement(
            con,
            "pair",
            geom1="ball",
            geom2="floor",
            solref=b["floor_solref"],
            friction=" ".join(map(str, b["floor_friction"])),
            condim=str(b["condim"]),
        )
        eq = ET.SubElement(root, "equality")
        for side in ("left", "right"):
            ET.SubElement(
                eq,
                "connect",
                name=f"grip_{side}",
                body1=f"{side}_wrist_yaw_link",
                body2="ball",
                anchor="0 0 0",
                active="false",
                solref="0.01 1",
            )
        act = root.find("actuator")
        root.remove(act)
        root.append(act)
        self.m = m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mujoco.MjData(m)
        self.joints = S["joints"]
        self.G = {g: np.array(ix) for g, ix in S["groups"].items()}
        jid = [m.joint(j).id for j in self.joints]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.aid = np.array([m.actuator(f"m_{j}").id for j in self.joints])
        self.lo, self.hi = np.array(S["range_rad"]).T
        self.speed = np.array(S["speed_limit_rad_s"])
        self.tau_max = np.array(S["torque_limit_nm"])
        mc = S["motor_curve"]
        self.X1, self.X2, self.Y1, self.Y2 = (np.array(mc[k]) for k in ("X1_rad_s", "X2_rad_s", "Y1_nm", "Y2_nm"))
        self.hold_kp, self.hold_kd = np.array(S["hold_gains"]["kp"]), np.array(S["hold_gains"]["kd"])
        P = S["plan"]
        self.kp_max = np.array(P["kp_max"])
        self.kd_max = np.full(len(self.joints), np.inf) if P.get("kd_max") is None else np.array(P["kd_max"])
        # the PD's damping integrated implicitly (g1_spec.json plan.pd_damping, the match's bodies/servo.py Actuators):
        # the actuators as affine-bias motors without MuJoCo's ctrl clamp; _torque sets each step's damping
        self.implicit = P.get("pd_damping") == "implicit"
        self.inertia = np.array(P["inertia_kg_m2"]) if self.implicit else None
        if self.implicit:
            m.actuator_biastype[self.aid] = int(mujoco.mjtBias.mjBIAS_AFFINE)
            m.actuator_biasprm[self.aid, :] = 0.0
            m.actuator_ctrllimited[self.aid] = 0
        self.default_kp = np.array(P.get("default_kp", S["hold_gains"]["kp"]))   # a plan without gains: waist, arms
        self.default_kd = np.array(P.get("default_kd", S["hold_gains"]["kd"]))
        self.max_rows = P["max_rows"]
        self.dt = P["row_dt_s"]
        self.sub = int(round(self.dt / S["physics"]["timestep_s"]))
        self.per_world = int(round(S["physics"]["world_step_s"] / self.dt))
        self.min_plan = int(round(P["one_plan_per_s"] / self.dt))
        F = S["falcon"]
        self.fkp, self.fkd = np.array(F["kp"]), np.array(F["kd"])
        self.cmd_max = np.array(F["command_max"])
        self.cmd_step = np.full(3, np.inf) if F.get("command_accel") is None else np.array(F["command_accel"]) * self.dt
        H = S["handover"]
        self.H = H
        self.stand_kp, self.stand_kd = np.array(H["stand_kp"] * 2, float), np.array(H["stand_kd"] * 2, float)
        self.base = m.body("pelvis").id
        fj = m.body("pelvis").jntadr[0]
        self.fq, self.fv = int(m.jnt_qposadr[fj]), int(m.jnt_dofadr[fj])
        bj = m.joint("ball")
        self.bq, self.bv = int(m.jnt_qposadr[bj.id]), int(m.jnt_dofadr[bj.id])
        self.bb, self.bg = m.body("ball").id, m.geom("ball").id
        self.wrist = [m.body("left_wrist_yaw_link").id, m.body("right_wrist_yaw_link").id]
        self.palm = [m.site("left_palm").id, m.site("right_palm").id]
        self.eq = [m.equality("grip_left").id, m.equality("grip_right").id]
        hd = S["hand"]
        self.anchor = [
            np.array(hd["palm"][s]) + np.array(hd["palm_normal"][s]) * (r + hd["hold_gap_m"]) for s in ("left", "right")
        ]
        self.feet = [m.site("left_foot").id, m.site("right_foot").id]
        A = math.pi * r * r
        self.k_drag = 0.5 * b["air_density"] * b["drag_coefficient"] * A
        self.k_magnus = b["magnus_k"] * 0.5 * b["air_density"] * A * r
        self.rr = b["mass_kg"] * b["rolling_deceleration_mps2"] * 5.0 / 3.0
        self.walker = FP.Walker(FP.Policy(HERE / "falcon_g1_29dof.npz"))
        self.reset(ball=ball)

    # ------------------------------------------------------------------ setup
    def reset(self, ball="right", arms=None, x=0.0, y=0.0, yaw=0.0):
        """Standing at (x, y) facing yaw (FALCON fresh); arms: 14 angles (default: the rest pose, the carry pose for
        the arm holding the ball); ball: "right" / "left" (in that closed hand) or None (on the floor, 3 m ahead)."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.fq : self.fq + 3] = (x, y, self.S["standing_pelvis_z"])
        d.qpos[self.fq + 3 : self.fq + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        q = np.zeros(29)
        q[self.G["legs"]] = FP.DEFAULT[:12]
        rest = [0.2, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 1.28, 0.0, 0.0, 0.0]
        a = np.array(rest if arms is None else arms, float)
        if arms is None and ball in ("left", "right"):
            k = 0 if ball == "left" else 7
            c = list(self.S["carry_right_arm"])
            a[k : k + 7] = c if ball == "right" else [c[0], -c[1], -c[2], c[3], -c[4], c[5], -c[6]]
        q[self.G["arms"]] = a
        d.qpos[self.qadr] = q
        self.k = self.n = self.step_i = 0
        self.owner = {"legs": "walk", "waist": "walk", "arms": "hold"}
        self.plans = {}
        self.q_b = q.copy()
        self.kp = np.r_[self.fkp[:12], self.fkp[12:15], self.hold_kp[15:]]
        self.kd = np.r_[self.fkd[:12], self.fkd[12:15], self.hold_kd[15:]]
        self.qd_des = np.zeros(29)
        self.ff = np.zeros(29)
        self.bias = np.r_[np.zeros(15, bool), np.ones(14, bool)]
        self.cmd = np.zeros(3)
        self.cmd_req = np.zeros(3)
        self.waist_cmd = np.zeros(3)
        self.k_walk = 0
        self.ho = self.settle = None
        self.last_plan = -(10**9)
        self.walker.reset()
        self.hands = [False, False]
        self.grip_events = []
        self.holder_hand = None
        self.grip_k, self.grip_from = None, None
        self.exclude_until = -1
        self.release = None
        self.fallen = False
        mujoco.mj_forward(m, d)
        if ball in ("left", "right"):
            h = 0 if ball == "left" else 1
            self.hands[h] = True
            self._attach(h, instant=True)
        mujoco.mj_forward(m, d)

    def sync(self, state):
        """Set the practice robot to an observed state (the observation's robot object): its pose and velocities, its
        joints and their targets, the ball in the hand that holds it (else lying 3 m ahead). FALCON's memory is not
        observable and starts fresh: a rehearsal from a synced state is exact (up to the observation's rounding) for
        the joint groups your plans hold."""
        hand = state.get("ball_hand") if state.get("has_ball") else None
        p = state["pose"]
        self.reset(
            ball=None, arms=np.array(state["joints"]["q"], float)[self.G["arms"]], x=p["x"], y=p["y"], yaw=p["yaw"]
        )
        d = self.d
        d.qpos[self.fq : self.fq + 3] = (p["x"], p["y"], p["z"])
        d.qpos[self.fq + 3 : self.fq + 7] = p["quat"]
        d.qvel[self.fv : self.fv + 3] = state["velocity"]["linear"]
        d.qvel[self.fv + 3 : self.fv + 6] = state["velocity"]["angular_body"]
        d.qpos[self.qadr] = state["joints"]["q"]
        d.qvel[self.vadr] = state["joints"]["dq"]
        self.q_b = np.array(state["joints"]["target"], float)
        mujoco.mj_forward(self.m, d)
        if hand in ("left", "right"):
            h = ("left", "right").index(hand)
            self.hands[h] = True
            self._attach(h, instant=True)
        mujoco.mj_forward(self.m, d)

    # ------------------------------------------------------------------ the hand
    def _attach(self, h, instant=False):
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        c = d.qpos[self.bq : self.bq + 3].copy()
        b = self.wrist[h]
        anchor = d.xmat[b].reshape(3, 3).T @ (c - d.xpos[b])
        for k in (0, 1):
            d.eq_active[self.eq[k]] = int(k == h)
        m.eq_data[self.eq[h], 0:3] = anchor
        m.eq_data[self.eq[h], 3:6] = 0.0
        self.holder_hand, self.grip_k, self.grip_from = h, self.k, anchor.copy()
        m.geom_conaffinity[self.bg] = 0
        if instant:
            self.grip_from = self.anchor[h].copy()
            m.eq_data[self.eq[h], 0:3] = self.anchor[h]
            mujoco.mj_kinematics(m, d)
            d.qpos[self.bq : self.bq + 3] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ self.anchor[h]
            d.qvel[self.bv : self.bv + 6] = 0.0

    def _release(self, how):
        d = self.d
        h = self.holder_hand
        for k in (0, 1):
            d.eq_active[self.eq[k]] = 0
        self.holder_hand = None
        self.exclude_until = self.k + int(round(0.2 / self.S["physics"]["world_step_s"]))
        v = d.qvel[self.bv : self.bv + 3].copy()
        p = d.qpos[self.bq : self.bq + 3].copy()
        self.release = dict(
            t=round(self.n * self.S["physics"]["timestep_s"], 4),
            hand=("left", "right")[h],
            how=how,
            pos=p.tolist(),
            vel=v.tolist(),
            speed=float(np.linalg.norm(v)),
            elevation_deg=math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))),
            heading_deg=math.degrees(math.atan2(v[1], v[0])),
        )

    def _open_delay(self):
        """An opening hand lets go this long after its command (the match's hand: g1_spec.json hand)."""
        lat = float(self.S["hand"]["open_latency_s"])
        if self.jitter is None:
            return lat
        return max(0.0, lat + float(self.S["hand"]["open_jitter_s_in_a_game"]) * float(self.jitter.standard_normal()))

    def _set_hand(self, h, closed):
        if self.holder_hand == h and not closed:
            other = 1 - h
            if (
                self.hands[other]
                and np.linalg.norm(self.d.site_xpos[self.palm[other]] - self.ball()[0]) <= self.S["hand"]["reach_m"]
            ):
                self.hands[h] = False
                self._attach(other)
                return
            self.hands[h] = False
            self._release("open")
            return
        self.hands[h] = closed

    def _catch(self):
        if self.holder_hand is not None or not any(self.hands) or self.fallen or self.k <= self.exclude_until:
            return
        d = self.d
        bp, bv = d.qpos[self.bq : self.bq + 3], d.qvel[self.bv : self.bv + 3]
        vel = np.zeros(6)
        best = None
        for h in (0, 1):
            if not self.hands[h]:
                continue
            dist = float(np.linalg.norm(d.site_xpos[self.palm[h]] - bp))
            if dist > self.S["hand"]["reach_m"] or (best is not None and dist >= best[0]):
                continue
            mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_SITE, self.palm[h], vel, 0)
            if float(np.linalg.norm(bv - vel[3:])) <= self.S["hand"]["catch_relative_speed_max"]:
                best = (dist, h)
        if best:
            self._attach(best[1])

    def grip_force(self):
        if self.holder_hand is None:
            return 0.0
        d = self.d
        e = self.eq[self.holder_hand]
        sel = (d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[: d.nefc] == e)
        return float(np.linalg.norm(d.efc_force[: d.nefc][sel]))

    # ------------------------------------------------------------------ commands
    def act(self, cmd: dict) -> dict:
        if self.fallen:
            return {"refused": "fallen (practice: reset())"}
        t = cmd.get("type")
        why = None
        if t == "walk":
            why = self._walk(cmd.get("v"), cmd.get("waist"))
        elif t == "plan":
            why = self._plan(cmd)
            if why is None:
                n0 = self.n
                self.grip_events = [e for e in self.grip_events if e[0] < n0]
                for tt, hand, state in cmd.get("grip") or []:
                    for h in (0, 1) if hand == "both" else ((0,) if hand == "left" else (1,)):
                        late = 0.0 if state == "close" else self._open_delay()
                        at = n0 + int(round((float(tt) + late) / self.S["physics"]["timestep_s"]))
                        self.grip_events.append((at, h, state == "close"))
                self.grip_events.sort()
        elif t == "release":
            why = self._release_group(cmd.get("group"))
        elif t == "grip":
            self.grip_events = []
            for h, side in enumerate(("left", "right")):
                if side not in cmd:
                    continue
                if cmd[side] == "close":
                    self._set_hand(h, True)
                else:
                    at = self.n + int(round(self._open_delay() / self.S["physics"]["timestep_s"]))
                    self.grip_events.append((at, h, False))
            self.grip_events.sort()
        else:
            why = f"unknown command {t!r}"
        return {"refused": why} if why else {}

    def _walk(self, v, waist=None):
        c = np.asarray(v, float).reshape(3)
        if not np.all(np.isfinite(c)):
            return "the walking command must be 3 finite numbers"
        if waist is not None:
            self.waist_cmd = np.clip(np.asarray(waist, float).reshape(3), -FP.WAIST_MAX, FP.WAIST_MAX)
        self.cmd_req = FP.clip_command(c, self.cmd_max)
        if self.owner["legs"] in ("plan", "hold"):
            self._start_handover()
        if self.owner["waist"] in ("hold", "plan"):
            self.plans.pop("waist", None)
            self.owner["waist"] = "walk"
        return None

    def _release_group(self, g):
        if g not in self.G:
            return f"unknown group {g!r}"
        self.plans.pop(g, None)
        if g == "legs":
            if self.owner["legs"] in ("plan", "hold"):
                self.cmd_req = np.zeros(3)
                self._start_handover()
            return None
        ix = self.G[g]
        if g == "waist":
            self.owner["waist"] = "walk"
            return None
        self.kp[ix], self.kd[ix] = self.hold_kp[ix], self.hold_kd[ix]
        self.bias[ix] = True
        self.ff[ix] = 0.0
        self.owner[g] = "hold"
        return None

    def _plan(self, cmd):
        groups = list(cmd.get("groups") or [])
        if self.step_i - self.last_plan < self.min_plan:
            return "one plan per 20 ms"
        if (
            not groups
            or any(g not in self.G for g in groups)
            or len(set(groups)) != len(groups)
            or groups != sorted(groups, key=GROUP_ORDER.index)
        ):
            return "groups must be some of legs, waist, arms, in that order"
        ix = np.concatenate([self.G[g] for g in groups])
        Q = np.atleast_2d(np.asarray(cmd.get("q"), float))
        if Q.shape[1] != len(ix) or not 1 <= Q.shape[0] <= self.max_rows or not np.all(np.isfinite(Q)):
            return f"q: 1..{self.max_rows} rows of {len(ix)} finite numbers"
        if ((Q < self.lo[ix] - 1e-9) | (Q > self.hi[ix] + 1e-9)).any():
            return "a row outside the joint ranges"
        step = self.speed[ix] * self.dt * (1 + 1e-6) + 1e-12
        if len(Q) > 1 and (np.abs(np.diff(Q, axis=0)) > step).any():
            return "consecutive rows faster than the speed limits"
        ref = self.q_b[ix].copy()
        for g in groups:
            if self.owner[g] not in ("plan", "hold"):
                sel = np.isin(ix, self.G[g])
                ref[sel] = self.d.qpos[self.qadr[ix[sel]]]
        if (np.abs(Q[0] - ref) > step).any():
            return "continuity: the first row too far from the group's current target"
        arrs = {}
        for k in ("qd", "tau"):
            if cmd.get(k) is not None:
                A = np.atleast_2d(np.asarray(cmd[k], float))
                if A.shape != Q.shape or not np.all(np.isfinite(A)):
                    return f"{k} must have q's shape"
                lim = self.speed[ix] if k == "qd" else self.tau_max[ix]
                if (np.abs(A) > lim * (1 + 1e-6) + 1e-9).any():
                    return f"{k} above its limit"
                arrs[k] = A
        gains = {}
        for k, cap in (("kp", self.kp_max), ("kd", self.kd_max)):
            v = cmd.get(k)
            if v is None:
                gains[k] = None
                continue
            a = np.broadcast_to(np.asarray(v, float), (len(ix),)).copy()
            if not np.all(np.isfinite(a)) or (a < 0).any():
                return f"{k} must be >= 0"
            gains[k] = np.minimum(a, cap[ix])        # above the simulator's stability bound: clipped (as the arbiter)
        if "legs" in groups:
            self.ho = self.settle = None
        for g in groups:
            sel = np.isin(ix, self.G[g])
            gi = self.G[g]
            dkp = self.fkp[gi] if g == "legs" else self.default_kp[gi]
            dkd = self.fkd[gi] if g == "legs" else self.default_kd[gi]
            self.plans[g] = dict(
                Q=Q[:, sel],
                QD=None if "qd" not in arrs else arrs["qd"][:, sel],
                TAU=None if "tau" not in arrs else arrs["tau"][:, sel],
                i=0,
                kp=gains["kp"][sel] if gains["kp"] is not None else dkp,
                kd=gains["kd"][sel] if gains["kd"] is not None else dkd,
            )
            if self.owner[g] not in ("plan", "hold"):
                self.q_b[gi] = self.d.qpos[self.qadr[gi]]
            self.owner[g] = "plan"
        self.last_plan = self.step_i
        return None

    # ------------------------------------------------------------------ the legs back to FALCON
    def _start_handover(self):
        L = self.G["legs"]
        self.plans.pop("legs", None)
        self.ho = dict(
            i=0,
            n=int(self.H["blend_steps"]),
            q_from=self.d.qpos[self.qadr[L]].copy(),
            kp_from=self.kp[L].copy(),
            kd_from=self.kd[L].copy(),
        )
        self.settle = None
        self.owner["legs"] = "handover"

    def _support_ff(self):
        m, d = self.m, self.d
        com = d.subtree_com[self.base]
        W = float(m.body_subtreemass[self.base]) * 9.81
        pl, pr = d.site_xpos[self.feet[0]], d.site_xpos[self.feet[1]]
        ax = pl[:2] - pr[:2]
        t = float(np.clip((com[:2] - pr[:2]) @ ax / max(ax @ ax, 1e-9), 0.0, 1.0))
        gen = np.zeros(m.nv)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for s, w in ((0, t), (1, 1.0 - t)):
            if w <= 0:
                continue
            p = d.site_xpos[self.feet[s]]
            F = np.array([0.0, 0.0, w * W])
            r = np.array([com[0] - p[0], com[1] - p[1], 0.0])
            mujoco.mj_jacSite(m, d, jp, jr, self.feet[s])
            gen += jp.T @ F + jr.T @ np.cross(r, F)
        L = self.vadr[self.G["legs"]]
        return d.qfrc_bias[L] - gen[L]

    def _stability(self):
        R = self.d.xmat[self.base].reshape(3, 3)
        tilt = math.acos(max(-1.0, min(1.0, R[2, 2])))
        om = float(np.linalg.norm(self.d.qvel[self.fv + 3 : self.fv + 6]))
        mujoco.mj_subtreeVel(self.m, self.d)
        return tilt, om, float(np.linalg.norm(self.d.subtree_linvel[self.base][:2]))

    # ------------------------------------------------------------------ simulation
    def _control_step(self):
        d, L, W = self.d, self.G["legs"], self.G["waist"]
        self.q_a = self.q_b.copy()
        # the planned and held groups' targets first (FALCON reads this step's arm targets), then the legs' (as the
        # match's arbiter, bodies/control/arbiter.py begin_step)
        for g, ix in self.G.items():
            if self.owner[g] != "plan":
                if g not in ("legs",) and not (g == "waist" and self.owner[g] == "walk"):
                    self.q_a[ix] = self.q_b[ix]
                    self.qd_des[ix] = 0.0
                continue
            P = self.plans[g]
            self.kp[ix], self.kd[ix] = P["kp"], P["kd"]
            self.bias[ix] = False
            if P["i"] < len(P["Q"]):
                i = P["i"]
                self.q_b[ix] = P["Q"][i]
                self.q_a[ix] = self.q_b[ix]
                self.qd_des[ix] = P["QD"][i] if P["QD"] is not None else 0.0
                self.ff[ix] = P["TAU"][i] if P["TAU"] is not None else 0.0
                P["i"] += 1
            else:
                self.q_a[ix] = self.q_b[ix]
                self.qd_des[ix] = 0.0
        o = self.owner["legs"]
        if o == "handover":
            ho = self.ho
            if ho["i"] < ho["n"]:
                k = _minjerk((ho["i"] + 1) / ho["n"])
                stand = FP.DEFAULT[:12]
                self.q_a[L] = self.q_b[L]
                self.q_b[L] = ho["q_from"] + (stand - ho["q_from"]) * k
                self.qd_des[L] = 0.0
                self.kp[L] = ho["kp_from"] + (self.stand_kp - ho["kp_from"]) * k
                self.kd[L] = ho["kd_from"] + (self.stand_kd - ho["kd_from"]) * k
                self.ff[L] = self._support_ff()
                ho["i"] += 1
            else:  # the blend is done: FALCON, re-initialised, takes the legs in this step
                self.ho = None
                self.k_walk = 0
                self.cmd = np.zeros(3)
                self.settle = dict(i=0, w=[])
                self.owner["legs"] = o = "walk"
        if o == "walk":
            if self.k_walk == 0:
                self.walker.reset()
            if self.settle is not None:
                st, H = self.settle, self.H
                st["w"].append(self._stability())
                st["i"] += 1
                w = int(H["stable_window"])
                if len(st["w"]) >= w:
                    a = np.array(st["w"][-w:]).max(0)
                    if (
                        a[0] < H["stable_tilt_rad"]
                        and a[1] < H["stable_omega_rad_s"]
                        and a[2] < H["stable_com_speed_m_s"]
                    ):
                        self.settle = None
                if self.settle is not None and st["i"] >= int(H["timeout_steps"]):
                    self.settle = None
            req = np.zeros(3) if self.settle is not None else self.cmd_req
            self.cmd = self.cmd + np.clip(req - self.cmd, -self.cmd_step, self.cmd_step)
            if self.k_walk % 2 == 0:
                t = self.walker.step(
                    self.cmd,
                    self.waist_cmd,
                    d.qpos[self.qadr],
                    d.qvel[self.vadr],
                    d.qvel[self.fv + 3 : self.fv + 6],
                    d.xmat[self.base].reshape(3, 3),
                    self.q_b[self.G["arms"]],
                )
                self.q_b[L] = t[:12]
                if self.owner["waist"] == "walk":
                    self.q_b[W] = t[12:15]
            self.k_walk += 1
            self.kp[L], self.kd[L], self.ff[L] = self.fkp[:12], self.fkd[:12], 0.0
            self.q_a[L] = self.q_b[L]
            self.qd_des[L] = 0.0
            if self.owner["waist"] == "walk":
                self.q_a[W] = self.q_b[W]
                self.kp[W], self.kd[W], self.ff[W] = self.fkp[W], self.fkd[W], 0.0
                self.bias[W] = False
                self.qd_des[W] = 0.0
        self.step_i += 1

    def _torque(self, j):
        d = self.d
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        s = j / self.sub
        q_des = self.q_a + (self.q_b - self.q_a) * s
        tau = self.kp * (q_des - q) + self.kd * (self.qd_des - qd) + self.ff
        tau = tau + np.where(self.bias, d.qfrc_bias[self.vadr], 0.0)
        a = np.abs(qd)
        with np.errstate(invalid="ignore"):
            fall = np.clip(1.0 - (a - self.X1) / np.maximum(self.X2 - self.X1, 1e-9), 0.0, 1.0)
        along = np.minimum(self.Y1 * np.where(a < self.X1, 1.0, fall), self.tau_max)
        against = np.minimum(self.Y2, self.tau_max)
        lim = np.where(tau * qd > 0, along, against)
        t = np.clip(np.clip(tau, -lim, lim), -self.tau_max, self.tau_max)
        if not self.implicit:
            d.ctrl[self.aid] = t
            return
        free = (t == tau) | ((t * qd < 0) & (a * self.inertia < self.S["physics"]["timestep_s"] * np.abs(t)))
        k = np.where(free, self.kd, 0.0)
        self.m.actuator_biasprm[self.aid, 2] = -k
        d.ctrl[self.aid] = t + k * qd

    def step(self, n: int = 1, each=None):
        """n world steps (20 ms each): per 10 ms control step the commands' targets, per 1 ms physics step the PD
        law, the motor curves, the hand's scheduled events, the ball's forces, catches and slips. each(self): called
        after every physics step (practice only: e.g. to record the ball at 1 ms)."""
        m, d = self.m, self.d
        dt = self.S["physics"]["timestep_s"]
        for _ in range(n):
            if self.holder_hand is not None and self.grip_k is not None:
                u = min(
                    1.0, (self.k - self.grip_k + 1) * self.S["physics"]["world_step_s"] / self.S["hand"]["settle_s"]
                )
                h = self.holder_hand
                m.eq_data[self.eq[h], 0:3] = self.grip_from + u * (self.anchor[h] - self.grip_from)
            for _c in range(self.per_world):
                self._control_step()
                for j in range(1, self.sub + 1):
                    self._torque(j)
                    while self.grip_events and self.grip_events[0][0] <= self.n:
                        _, h, closed = self.grip_events.pop(0)
                        self._set_hand(h, closed)
                    d.xfrc_applied[self.bb] = 0.0
                    if self.holder_hand is None:
                        v = d.qvel[self.bv : self.bv + 3]
                        w = d.qvel[self.bv + 3 : self.bv + 6]
                        f = -self.k_drag * float(np.linalg.norm(v)) * v + self.k_magnus * np.cross(w, v)
                        if d.qpos[self.bq + 2] < self.S["ball"]["radius_m"] + 0.005:
                            vh = float(math.hypot(v[0], v[1]))
                            if vh > 1e-6:
                                f[:2] -= self.rr * min(1.0, vh / 0.05) * v[:2] / vh
                        d.xfrc_applied[self.bb, :3] = f
                    mujoco.mj_step(m, d)
                    self.n += 1
                    if each is not None:
                        each(self)
                    self._catch()
                    if (
                        self.holder_hand is not None
                        and (self.k - self.grip_k) * self.S["physics"]["world_step_s"] >= self.S["hand"]["settle_s"]
                        and self.grip_force() > self.S["hand"]["slip_force_n"]
                    ):
                        self.hands[self.holder_hand] = False
                        self._release("slip")
            self.k += 1
            if self.holder_hand is None and self.k > self.exclude_until:
                m.geom_conaffinity[self.bg] = 2
            if d.qpos[self.fq + 2] < self.S["fall_pelvis_z_m"]:
                self.fallen = True
        del dt

    # ------------------------------------------------------------------ what the robot knows
    def ball(self):
        return self.d.qpos[self.bq : self.bq + 3].copy(), self.d.qvel[self.bv : self.bv + 3].copy()

    def state(self) -> dict:
        d = self.d
        quat = d.qpos[self.fq + 3 : self.fq + 7]
        w, x, y, z = quat
        R = d.xmat[self.base].reshape(3, 3)
        return dict(
            pose=dict(
                x=float(d.qpos[self.fq]),
                y=float(d.qpos[self.fq + 1]),
                z=float(d.qpos[self.fq + 2]),
                yaw=math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
                quat=quat.tolist(),
            ),
            velocity=dict(
                linear=d.qvel[self.fv : self.fv + 3].tolist(), angular_body=d.qvel[self.fv + 3 : self.fv + 6].tolist()
            ),
            imu=dict(gravity=(-R[2, :]).tolist()),
            joints=dict(q=d.qpos[self.qadr].tolist(), dq=d.qvel[self.vadr].tolist(), target=self.q_b.tolist()),
            owners=dict(self.owner),
            palms=dict(left=d.site_xpos[self.palm[0]].tolist(), right=d.site_xpos[self.palm[1]].tolist()),
            has_ball=self.holder_hand is not None,
            ball_hand=None if self.holder_hand is None else ("left", "right")[self.holder_hand],
            hands=dict(left="closed" if self.hands[0] else "open", right="closed" if self.hands[1] else "open"),
            fallen=self.fallen,
            t=self.k * self.S["physics"]["world_step_s"],
        )
