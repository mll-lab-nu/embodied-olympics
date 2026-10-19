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
                as the hand lets go, the throwing hand (its wrist) is at least as high as the throwing shoulder.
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

    def facts(self) -> dict:
        """How high the hand is above the shoulder as it lets go (m; None: no release)."""
        return {"above": None}

    def watch(self, model, implement: int):
        return _OverWatch(self, model)

    def judge(self, f: dict) -> str | None:
        if f["above"] is not None and f["above"] < 0.0:
            return "the javelin was not thrown over the shoulder"
        return None


class _OverWatch:
    def __init__(self, rule: OverShoulder, model):
        self.hand, self.shoulder = _body(model, rule.hand), _body(model, rule.shoulder)

    def step(self, data, f: dict) -> None:
        pass

    def release(self, data, f: dict) -> None:
        f["above"] = round(float(data.xpos[self.hand][2] - data.xpos[self.shoulder][2]), 4)
