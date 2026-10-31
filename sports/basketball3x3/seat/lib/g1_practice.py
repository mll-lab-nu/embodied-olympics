"""A practice simulator of your robot alone (the toolkit, /opt/ro/lib/g1_practice.py): the G1 of the match
(/opt/ro/g1_robot_only.xml) standing on a floor, with the ball, driven by the same joint-level commands as in the match
and executed by the same code: the robot library itself (/opt/ro/bodies: the rig, the open-control arbiter
bodies/control/opencontrol.py with the match's gains mode, FALCON on the legs as the optional walking service, the
motor curves of bodies/servo.py; the walker's warm start after a placement as the match's referee does it: _Arbiter),
with this sport's hands and ball (the numbers: /opt/ro/lib/g1_spec.json, also in the
game's /spec). It is not the match's simulator: no court, no hoop, no other robot, no referee. Deterministic.

    from g1_practice import Practice
    P = Practice()                         # standing at the origin facing +x, the ball in the closed right hand
    P.act({"type": "joints", "q": rows_of_29, "kp": .., "kd": .., "grip": [[0.42, "right", "open"]]})
    P.act({"type": "plan", "groups": ["arms"], "q": rows, "kp": 300, "kd": 6, "grip": [[0.42, "right", "open"]]})
    P.step(50)                             # 50 world steps of 20 ms (commands take effect at the next step)
    P.state()                              # the robot's own state, as in the match's observation (the joints as
                                           # the joint sensors report them: Practice(sensing_seed=None) for exact)
    P.ball()                               # (position, velocity) of the ball: practice only (the match has cameras)
    P.release                              # the last release: time, ball position and velocity, how
    P.sync(state)                          # the robot set to an observed state (rehearse a command from the match)
    P.arb, P.rig, P.m, P.d                 # the arbiter (OpenArbiter), the rig, the MuJoCo model and data

Commands (as in the match; a refused command returns {"refused": reason} and changes nothing):
    joints   {"q": 29 or 17 targets (one row or rows), "walk", "qd", "tau", "kp", "kd", "grip"}: OpenArbiter.command
             (saturated at the ranges and speed limits, counted: P.arb.saturation())
    walk     {"v": [vx, vy, wz]}: FALCON takes the legs at once
    plan     {"groups": [...], "q": rows, "qd": rows, "tau": rows, "kp": .., "kd": .., "grip": [[t_s, hand, state]]}
    release  {"group": "legs" | "waist" | "arms"}
    grip     {"left": "open" | "close", "right": "open" | "close"}
An opening hand (a grip command or a command's grip event) lets the ball go hand.open_latency_s later (the match's
hand); Practice(jitter_seed=...) adds a game's opening jitter.

Differences from the match (documented, small): the robot's links touch only the robot itself here (its self-collision
pairs, as in the match: an arm is stopped by the torso, the hip or the other arm); with the floor and the ball only the
feet and the hands' boxes touch (in the match the links also touch the ball, other robots and, in a fall, the floor: a
fall here is only the pelvis below fall_pelvis_z_m, and the robot is not made limp); the ball's flight here has the
match's drag, Magnus and rolling forces and its floor and robot contacts (g1_spec.json ball), but no hoop.
"""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "g1_spec.json").read_text())
MODEL = HERE.parent / "g1_robot_only.xml"
for _root in (HERE.parent, *HERE.parents[2:4]):  # /opt/ro in the seat (the robot library: /opt/ro/bodies), else the
    if (_root / "bodies" / "control" / "opencontrol.py").is_file() and str(_root) not in sys.path:  # repository
        sys.path.insert(0, str(_root))
        break

from bodies import load_body  # noqa: E402
from bodies.control.opencontrol import OpenArbiter  # noqa: E402

GROUP_ORDER = ("legs", "waist", "arms")


class _Arbiter(OpenArbiter):
    """The match's arbiter: OpenArbiter with the walker's warm start after a placement (g1_spec.json open_control
    walker_warm_start; the match's world.RobotArbiter): the walker's first step after a reset fills its observation
    history with that step's frame, as if the robot had stood there (without it the zero history of a fresh start
    turns a standing robot by about 0.1 rad in its first second)."""

    def __init__(self, rig, gains, feedforward, warm_start, sensing=None):
        self.warm_start, self._warm = bool(warm_start), False
        super().__init__(rig, gains=gains, feedforward=feedforward, sensing=sensing)

    def reset(self, d, legs="walk"):
        super().reset(d, legs)
        self._warm = self.warm_start

    def _walk_targets(self, d):
        if self._warm and self.k_walk % 2 == 0:
            self._warm = False
            pol, rig, G = self.rig.policy, self.rig, self.GROUPS
            if all(hasattr(pol, a) for a in ("frame", "history", "history_len")):
                j, v = rig.fqadr, rig.fvadr
                jq, jqd = self.measured(d)  # the joint sensors' reading (the exact state right after a placement)
                f, _ = pol.frame(d.qpos[j + 3 : j + 7], d.qvel[v + 3 : v + 6], jq, jqd,
                                 self.cmd, self.q_b[G["arms"]], self.q_b[G["waist"][0]])
                pol.history = np.tile(f, pol.history_len)
        super()._walk_targets(d)


class Practice:
    def __init__(self, model=MODEL, ball="right", spec=SPEC, jitter_seed=None, sensing_seed=0):
        """jitter_seed: None (default) opens the hand exactly open_latency_s after its command, as in the skill test;
        a seed adds a game's opening jitter (N(0, open_jitter_s_in_a_game), drawn from this seed). sensing_seed: the
        joint sensors' seed (g1_spec.json open_control sensing, as in the match: the PD, FALCON and state() read
        the encoders' quantum and noise; a match seeds them from its own seed, so the noise there differs); None:
        the exact joint state."""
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
            solref=b.get("geom_solref", "0.02 1"),  # the ball against the robot (the match's; MuJoCo's default before)
            mass="0",
        )
        con = root.find("contact")
        if con is None:
            con = ET.SubElement(root, "contact")
        ET.SubElement(
            con,
            "pair",
            geom1="ball",
            geom2="floor",
            solref=b["floor_solref"],
            friction=" ".join(map(str, b["floor_friction"])),
            condim=str(b["condim"]),
            **({"solreffriction": b["floor_solreffriction"]} if "floor_solreffriction" in b else {}),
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
        O = S["open_control"]
        self.rig = load_body("unitree_g1").rig(m, "", hand=None, walker=O["walker"])
        sense = None if sensing_seed is None or O.get("sensing") is None else (int(sensing_seed), 0)
        self.arb = _Arbiter(self.rig, O["gains"], O["feedforward"], O.get("walker_warm_start", False), sense)
        assert list(self.arb.JOINTS) == list(self.joints)
        self.qadr, self.vadr, self.aid = self.arb.qadr, self.arb.vadr, self.arb.aid
        self.per_world = int(round(S["physics"]["world_step_s"] / S["physics"]["control_dt_s"]))
        self.base = m.body("pelvis").id
        self.fq, self.fv = self.rig.fqadr, self.rig.fvadr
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
        A = math.pi * r * r
        self.k_drag = 0.5 * b["air_density"] * b["drag_coefficient"] * A
        self.k_magnus = b["magnus_k"] * 0.5 * b["air_density"] * A * r
        self.rr = b["mass_kg"] * b["rolling_deceleration_mps2"] * 5.0 / 3.0
        self.reset(ball=ball)

    # ------------------------------------------------------------------ setup
    def reset(self, ball="right", arms=None, x=0.0, y=0.0, yaw=0.0):
        """Standing at (x, y) facing yaw as the match's referee places a robot (FALCON fresh on the legs, the waist and
        the arms held by the body); arms: 14 angles (default: the rest pose, the carry pose for the arm holding the
        ball, as the check ball's holder); ball: "right" / "left" (in that closed hand) or None (on the floor, 3 m
        ahead)."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        self.rig.place(d, self.rig.rest, pos=(x, y, self.S["standing_pelvis_z"]), yaw=yaw)
        mujoco.mj_kinematics(m, d)
        self.arb.reset(d)
        A = self.G["arms"]
        if arms is not None or ball in ("left", "right"):
            a = np.array(d.qpos[self.qadr[A]] if arms is None else arms, float)
            if arms is None:
                k = 0 if ball == "left" else 7
                c = list(self.S["carry_right_arm"])
                a[k : k + 7] = c if ball == "right" else [c[0], -c[1], -c[2], c[3], -c[4], c[5], -c[6]]
            d.qpos[self.qadr[A]] = a
            d.qvel[self.vadr[A]] = 0.0
            self._hold_arms(a)
            self.rig.sync(d)
        self.k = self.n = 0
        self.hands = [False, False]
        self.grip_events = []
        self.holder_hand = None
        self.grip_k, self.grip_from = None, None
        self.exclude_until = -1
        self.release = None
        self.fallen = False
        self.saturated = set()
        mujoco.mj_kinematics(m, d)
        if ball in ("left", "right"):
            h = 0 if ball == "left" else 1
            self.hands[h] = True
            self._attach(h, instant=True)
        mujoco.mj_forward(m, d)

    def _hold_arms(self, q):
        """The arms held at q by the body (owner hold: the servo gains with gravity compensation), as the match's
        referee holds the check ball's carry pose."""
        arb, ix = self.arb, self.arb.GROUPS["arms"]
        arb.plans.pop("arms", None)
        arb.q_a[ix] = arb.q_b[ix] = np.asarray(q, float)
        arb.kp[ix], arb.kd[ix] = arb.servo_kp[ix], arb.servo_kd[ix]
        arb.bias_mask[ix] = True
        arb.ff[ix] = 0.0
        arb.qd_des[ix] = 0.0
        arb._set_owner("arms", "hold", "placed")

    def sync(self, state):
        """Set the practice robot to an observed state (the observation's robot object): its pose and velocities, its
        joints and their targets (held where they are: the waist and the arms by the body, the legs by FALCON), the
        ball in the hand that holds it (else lying 3 m ahead). FALCON's memory is not observable and starts fresh: a
        rehearsal from a synced state is exact (up to the observation's rounding) for the joint groups your commands
        hold."""
        hand = state.get("ball_hand") if state.get("has_ball") else None
        p = state["pose"]
        self.reset(ball=None, arms=np.array(state["joints"]["q"], float)[self.G["arms"]], x=p["x"], y=p["y"],
                   yaw=p["yaw"])
        d, arb = self.d, self.arb
        d.qpos[self.fq : self.fq + 3] = (p["x"], p["y"], p["z"])
        d.qpos[self.fq + 3 : self.fq + 7] = p["quat"]
        d.qvel[self.fv : self.fv + 3] = state["velocity"]["linear"]
        d.qvel[self.fv + 3 : self.fv + 6] = state["velocity"]["angular_body"]
        d.qpos[self.qadr] = state["joints"]["q"]
        d.qvel[self.vadr] = state["joints"]["dq"]
        tgt = np.array(state["joints"]["target"], float)
        arb.q_a[:] = arb.q_b[:] = tgt
        arb.walker_q = tgt[self.G["legs"]].copy()
        mujoco.mj_forward(self.m, d)
        self.rig.sync(d)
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
        arb, d = self.arb, self.d
        t = cmd.get("type")
        why = None
        if t == "joints":
            why = arb.command(d, **{k: cmd.get(k) for k in ("q", "walk", "qd", "tau", "kp", "kd")})
            if why is None:
                self._schedule(cmd.get("grip"))
        elif t == "walk":
            why = arb.walk(d, cmd.get("v"))
        elif t == "plan":
            why = arb.plan(d, list(cmd.get("groups") or []), cmd.get("q"), cmd.get("qd"), cmd.get("tau"),
                           cmd.get("kp"), cmd.get("kd"))
            if why is None:
                self._schedule(cmd.get("grip"))
        elif t == "release":
            why = arb.release(d, cmd.get("group"))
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

    def _schedule(self, events):
        """A command's hand events from now (1 ms resolution): they replace the hand events still to come."""
        if events is None:
            return
        n0 = self.n
        self.grip_events = [e for e in self.grip_events if e[0] < n0]
        for tt, hand, state in events:
            for h in (0, 1) if hand == "both" else ((0,) if hand == "left" else (1,)):
                late = 0.0 if state == "close" else self._open_delay()
                at = n0 + int(round((float(tt) + late) / self.S["physics"]["timestep_s"]))
                self.grip_events.append((at, h, state == "close"))
        self.grip_events.sort()

    # ------------------------------------------------------------------ simulation
    def step(self, n: int = 1, each=None):
        """n world steps (20 ms each): per 10 ms control step the arbiter's targets (OpenArbiter.begin_step), per 1 ms
        physics step its PD law and the motor curves (apply), the hand's scheduled events, the ball's forces, catches
        and slips. each(self): called after every physics step (practice only: e.g. to record the ball at 1 ms)."""
        m, d, arb = self.m, self.d, self.arb
        for _ in range(n):
            if self.holder_hand is not None and self.grip_k is not None:
                u = min(
                    1.0, (self.k - self.grip_k + 1) * self.S["physics"]["world_step_s"] / self.S["hand"]["settle_s"]
                )
                h = self.holder_hand
                m.eq_data[self.eq[h], 0:3] = self.grip_from + u * (self.anchor[h] - self.grip_from)
            self.saturated = set()
            for _c in range(self.per_world):
                arb.begin_step(d)
                self.saturated.update(j for j, _ in arb.saturated)
                for j in range(1, arb.substeps + 1):
                    arb.apply(d, j)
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

    # ------------------------------------------------------------------ what the robot knows
    def ball(self):
        return self.d.qpos[self.bq : self.bq + 3].copy(), self.d.qvel[self.bv : self.bv + 3].copy()

    def state(self) -> dict:
        """The robot's own state with the match observation's keys (robot object): pose, velocity, imu, joints (q, dq,
        tau, target), owners, plans, walk, walker, saturated, palms, has_ball, ball_hand, hands, fallen; plus t."""
        d, arb = self.d, self.arb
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
            joints=dict(q=arb.measured(d)[0].tolist(), dq=arb.measured(d)[1].tolist(),   # the joint sensors' reading
                        tau=d.actuator_force[self.aid].tolist(), target=arb.q_b.tolist()),
            owners=dict(arb.owner),
            plans={g: dict(rows=len(p["Q"]), done=int(p["i"])) for g, p in arb.plans.items()},
            walk=dict(command=arb.cmd.tolist(), requested=arb.cmd_req.tolist()),
            walker=dict(name=self.rig.walker, active=arb.owner["legs"] == "walk", targets=arb.walker_q.tolist()),
            saturated=sorted(self.saturated, key=self.joints.index),
            palms=dict(left=d.site_xpos[self.palm[0]].tolist(), right=d.site_xpos[self.palm[1]].tolist()),
            has_ball=self.holder_hand is not None,
            ball_hand=None if self.holder_hand is None else ("left", "right")[self.holder_hand],
            hands=dict(left="closed" if self.hands[0] else "open", right="closed" if self.hands[1] else "open"),
            fallen=self.fallen,
            t=self.k * self.S["physics"]["world_step_s"],
        )
