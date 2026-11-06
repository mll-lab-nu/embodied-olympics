"""Rules on how an implement is thrown, judged during the trial: one class per rule, an event's `style` (or None).
A rule gives facts() (what it records, empty), watch(model, implement body) (a watcher: step(data, facts) every control
step before the release, release(data, facts) as the hand lets go) and judge(facts) (why the throw breaks it, or None).
Each is measured on the robot ([deviation] in the sport's sport.toml):

  Put           TR 33.1 (shot put): the shot is put from the shoulder with one hand only; as the put begins it touches
                or is close to the neck or the chin, the hand is not dropped below this position, and the shot is not
                taken behind the line of the shoulders. The put begins the first time the shot's centre comes within
                near_m of the robot's chin point (before, the robot may carry it anywhere: it is taking its stance);
                from then until the release the shot's centre may not drop more than drop_m against the chin point
                (below where it was then: a crouch lowers both), nor go behind the vertical plane through the two
                shoulders. One hand: the shot is held in the right hand and touches nothing else of the robot.
  OverShoulder  TR 38.1 (javelin): thrown over the shoulder or the upper part of the throwing arm, not slung or hurled:
                as the hand lets go, the throwing hand (its wrist) is at least as high as the throwing shoulder, and
                (min_arm_deg, opt-in) the arm at least min_arm_deg above horizontal out to the side: the wrist's height
                above the shoulder against its reach square to the implement's horizontal heading (45: as high as it
                is out to the side; a sidearm sling is low).
  Aligned       TR 38.1 (javelin): non-orthodox styles are not permitted, measured: as the hand lets go, the angle
                between the javelin's axis (tail to tip) and its velocity is at most max_deg (not thrown sideways).
  FacesThrow    TR 38.3 (javelin): until the javelin has been thrown, the athlete does not turn its back towards the
                throwing arc, measured: as the hand lets go, the torso's forward direction (its body +x, horizontal) is
                at most max_deg from the throwing direction (+x). Only at the release: a robot may wind up with its
                waist so that its torso faces away during the withdrawal.
  Rules         several rules at once (their facts side by side; the first one broken is the reason).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


def _body(model, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


@dataclass(frozen=True)
class Put:
    near_m: float                 # "close proximity": the shot's centre within this of the chin point
    drop_m: float                 # "not dropped below": the shot's centre at most this lower against the chin point
    chin: tuple                   # (body, (x, y, z) in its frame): the robot's chin point
    shoulders: tuple              # (left body, right body)

    def facts(self) -> dict:
        """When the put began (None: never), and since then how far the shot's centre dropped at most against the
        chin point and its least distance in front of the shoulders' plane (m)."""
        return {"start": None, "z0": None, "low": math.inf, "front": math.inf}

    def watch(self, model, shot: int):
        return _PutWatch(self, model, shot)

    def judge(self, f: dict) -> str | None:
        if f["start"] is None:
            return "the shot was not put from the neck"
        if f["low"] < -self.drop_m:
            return "the hand dropped below the neck during the put"
        if f["front"] < 0.0:
            return "the shot was taken behind the line of the shoulders"
        return None


class _PutWatch:
    def __init__(self, rule: Put, model, shot: int):
        self.rule, self.shot = rule, shot
        self.chin, self.chin_pos = _body(model, rule.chin[0]), np.asarray(rule.chin[1], float)
        self.left, self.right = (_body(model, b) for b in rule.shoulders)

    def step(self, data, f: dict) -> None:
        p = data.xpos[self.shot]
        chin = data.xpos[self.chin] + data.xmat[self.chin].reshape(3, 3) @ self.chin_pos
        if f["start"] is None:
            if np.linalg.norm(p - chin) > self.rule.near_m:
                return
            f["start"], f["z0"] = round(float(data.time), 4), float(p[2] - chin[2])
        left, right = data.xpos[self.left, :2], data.xpos[self.right, :2]
        ahead = np.array([left[1] - right[1], right[0] - left[0]])   # horizontal, square to the shoulders' line
        ahead /= max(float(np.linalg.norm(ahead)), 1e-9)
        f["low"] = min(f["low"], round(float(p[2] - chin[2] - f["z0"]), 4))
        f["front"] = min(f["front"], round(float(ahead @ (p[:2] - (left + right) / 2)), 4))

    def release(self, data, f: dict) -> None:
        self.step(data, f)                                           # the last moment of the put: the hand lets go


@dataclass(frozen=True)
class OverShoulder:
    hand: str                     # the throwing hand's body
    shoulder: str                 # the throwing arm's shoulder body
    min_arm_deg: float | None = None   # the arm at least this far above horizontal out to the side (None: not judged)

    def facts(self) -> dict:
        """How high the hand is above the shoulder as it lets go (m) and how far the arm is above horizontal out to
        the side (deg: atan2(above, the hand's reach from the shoulder square to the implement's horizontal heading));
        None: no release."""
        return {"above": None, "arm_deg": None}

    def watch(self, model, implement: int):
        return _OverWatch(self, model, implement)

    def judge(self, f: dict) -> str | None:
        if f["above"] is not None and f["above"] < 0.0:
            return "the javelin was not thrown over the shoulder"
        if self.min_arm_deg is not None and f["arm_deg"] is not None and f["arm_deg"] < self.min_arm_deg:
            return (f"the javelin was slung, not thrown over the shoulder (the arm {f['arm_deg']:.0f} deg above "
                    f"horizontal out to the side)")
        return None


class _OverWatch:
    def __init__(self, rule: OverShoulder, model, implement: int):
        self.hand, self.shoulder = _body(model, rule.hand), _body(model, rule.shoulder)
        self.dof = model.jnt_dofadr[model.body_jntadr[implement]]

    def step(self, data, f: dict) -> None:
        pass

    def release(self, data, f: dict) -> None:
        a = data.xpos[self.hand] - data.xpos[self.shoulder]
        v = data.qvel[self.dof:self.dof + 2]                         # the implement's horizontal velocity
        h = v / max(float(np.linalg.norm(v)), 1e-9)
        side = abs(float(a[0] * -h[1] + a[1] * h[0]))                # the hand's reach square to the heading
        f["above"] = round(float(a[2]), 4)
        f["arm_deg"] = round(math.degrees(math.atan2(float(a[2]), side)), 2)


@dataclass(frozen=True)
class Aligned:
    max_deg: float                # the largest angle between the javelin's axis and its velocity as the hand lets go

    def facts(self) -> dict:
        """The angle (deg) between the implement's axis (its body +x, tail to tip) and its velocity as the hand lets
        go (None: no release)."""
        return {"axis_deg": None}

    def watch(self, model, implement: int):
        return _AlignedWatch(model, implement)

    def judge(self, f: dict) -> str | None:
        if f["axis_deg"] is not None and f["axis_deg"] > self.max_deg:
            return f"the javelin was not thrown along its axis ({f['axis_deg']:.0f} deg off its flight)"
        return None


class _AlignedWatch:
    def __init__(self, model, implement: int):
        self.body, self.dof = implement, model.jnt_dofadr[model.body_jntadr[implement]]

    def step(self, data, f: dict) -> None:
        pass

    def release(self, data, f: dict) -> None:
        v = data.qvel[self.dof:self.dof + 3]                         # a free body: its velocity in the world frame
        axis = data.xmat[self.body].reshape(3, 3)[:, 0]
        c = float(axis @ v) / max(float(np.linalg.norm(v)), 1e-9)
        f["axis_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, c)))), 2)


@dataclass(frozen=True)
class FacesThrow:
    torso: str                    # the body whose +x is the robot's front (the chest)
    max_deg: float                # the largest angle between its forward direction and the throw's (+x) at the release

    def facts(self) -> dict:
        """The angle (deg) between the torso's horizontal forward direction and the throwing direction (+x) as the
        hand lets go (None: no release)."""
        return {"chest_deg": None}

    def watch(self, model, implement: int):
        return _FacesWatch(_body(model, self.torso))

    def judge(self, f: dict) -> str | None:
        if f["chest_deg"] is not None and f["chest_deg"] > self.max_deg:
            return (f"the robot's back was towards the throwing arc as it let go (its chest {f['chest_deg']:.0f} deg "
                    f"from the throw's direction)")
        return None


class _FacesWatch:
    def __init__(self, torso: int):
        self.torso = torso

    def step(self, data, f: dict) -> None:
        pass

    def release(self, data, f: dict) -> None:
        fwd = data.xmat[self.torso].reshape(3, 3)[:, 0]
        f["chest_deg"] = round(abs(math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))), 2)


@dataclass(frozen=True)
class Rules:
    rules: tuple                  # rules whose facts have different keys

    def facts(self) -> dict:
        return {k: v for r in self.rules for k, v in r.facts().items()}

    def watch(self, model, implement: int):
        return _RulesWatch([r.watch(model, implement) for r in self.rules])

    def judge(self, f: dict) -> str | None:
        return next((why for r in self.rules if (why := r.judge(f))), None)


class _RulesWatch:
    def __init__(self, watches: list):
        self.watches = watches

    def step(self, data, f: dict) -> None:
        for w in self.watches:
            w.step(data, f)

    def release(self, data, f: dict) -> None:
        for w in self.watches:
            w.release(data, f)
