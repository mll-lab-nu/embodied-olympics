"""The fielders' hands (deviation D7): the glove catches, the throwing hand throws.

- The scoop stick (the "glove", D7): a ball whose centre comes within robots.GLOVE["pocket_r"] of the pocket's site
  (the middle of its head) is caught at any speed, in the air or on the ground (scooped; an estimate: the head's net
  stops a batted or thrown ball), unless its robot let it go less than EXCLUDE_S ago or has fallen: it is welded to the
  head where it is (the weld soft for SETTLE_S, which stops it in the pocket and passes its momentum to the arm) and
  drawn to the pocket meanwhile.
- The pocket holds the ball while the head pushes it into its net: the ball spills out when the force the head puts
  on it has more than POCKET_N outside POCKET_CONE of the net's normal (the head's +z; both estimates: a deep pocket's
  walls, the mesh's give), at any time but the catch's SETTLE_S and while the pocket lies on the ground
  (GROUNDED_Z: the ground holds the ball in it).
- Release: the holder lets go at a scheduled physics step (the throwing hand opens; the stick's head turns the ball
  out: the sling) with the hand's or the head's velocity and spin (a weld, so the ball turns with it), its direction
  scattered (D9: SCATTER, more for a faster ball); a ball in the hand slips out when the fingers would have to hold it
  with more than SLIP_N (basketball's Dex3-1 estimate): the force the hand puts on the ball, less what presses it into
  the palm (the palm bears that).
The holds are weld equalities ball <-> wrist link (scene.py: <p>glove_ball, <p>hand_ball), inactive unless held.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

import ball as BL
import robots as R

EXCLUDE_S = 0.2                                  # s: a robot's glove ignores the ball it has just let go
SETTLE_S = 0.2                                   # s: a caught ball is drawn into the pocket (its impact absorbed:
                                                 # the pocket's hold is judged after; an estimate: a 15 m/s catch
                                                 # stays in, a 20 m/s one still spills)
POCKET_CONE, POCKET_N = 70.0, 6.0               # deg, N: the stick's pocket holds the ball (estimates: a deep
                                                 # pocket's walls; the mesh's give, about 4 x the ball's weight)
GROUNDED_Z = 0.12                                # m: a pocket this low lies on the ground, which holds the ball in it
SLIP_N = 30.0                                    # N: the throwing hand's hold (Dex3-1, an estimate)
HOLD_GAP = 0.005                                 # m: a held ball's surface off the palm
SOFT, HARD = 0.02, 0.004                         # s: the welds' time constant (solref, critically damped) at a
                                                 # catch, stiffening to the hold's over its settling
SCATTER = 0.32                                   # deg per m/s: an opening's scatter (D9): the sigma of the ball's
                                                 # elevation and heading, each, per m/s of its speed (an estimate:
                                                 # speed against control)
CLEAR_S = 0.02                                   # s: the scatter turns the ball this long after the opening, once it
                                                 # has left the hand (turned at once, it would brush the fingers)


def hold_point(side: str) -> np.ndarray:
    """Where a held ball's centre sits in its wrist link's frame: the pocket, or off the right palm."""
    if side == "glove":
        return np.array(R.GLOVE["pocket"], float)
    return np.array(R.PALM, float) + np.array([0.0, R.PALM_N["right"] * (BL.RADIUS + HOLD_GAP), 0.0])


def scattered(v: np.ndarray, error) -> np.ndarray:
    """v with its elevation and heading moved by error[0], error[1] times SCATTER x its speed (deg)."""
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        return v
    de, da = np.radians(SCATTER * s * np.asarray(error, float))
    e, a = math.asin(np.clip(v[2] / s, -1.0, 1.0)) + de, math.atan2(v[1], v[0]) + da
    return s * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


class Hands:
    """The holds of the ball by the fielders (robots 1..n-1) of world `w` (its model, data, ball and steps)."""

    def __init__(self, m, d, n: int, h: float):
        self.m, self.d, self.h = m, d, h
        self.fielders = [i for i in R.DEFENCE if i < n]
        self.eq = {(i, s): m.equality(f"{R.prefix(i)}{s}_ball").id for i in self.fielders for s in ("glove", "hand")}
        self.wrist = {(i, s): m.body(f"{R.prefix(i)}{'left' if s == 'glove' else 'right'}_wrist_yaw_link").id
                      for i in self.fielders for s in ("glove", "hand")}
        self.pocket = {i: m.site(f"{R.prefix(i)}pocket").id for i in self.fielders}
        self.ball = m.body("ball").id
        self.reset()

    def reset(self):
        for e in self.eq.values():
            self.d.eq_active[e] = 0
        self.holder = None                       # (robot, "glove" | "hand") or None
        self.settle = None                       # (physics step it ends, start relpose position, its s) settling
        self.excluded: dict[int, int] = {}       # robot -> physics step its glove takes the ball again
        self.release_at = None                   # (robot, physics step it lets go, its scatter)
        self.scatter_at = None                   # (physics step, scatter) of the last opening's turn of the ball
        self.released = None                     # (robot, physics step, velocity) of the last release

    # ------------------------------------------------------------------ attaching and letting go
    def _weld(self, key, rel_pos: np.ndarray, rel_quat: np.ndarray, solref: float):
        m, d, e = self.m, self.d, self.eq[key]
        for k in self.eq.values():
            d.eq_active[k] = 0
        m.eq_data[e, 0:3] = 0.0
        m.eq_data[e, 3:6] = rel_pos
        m.eq_data[e, 6:10] = rel_quat
        m.eq_solref[e] = [solref, 1.0]
        d.eq_active[e] = 1
        self.holder = key

    def _relative(self, key) -> tuple[np.ndarray, np.ndarray]:
        """The ball's pose in the wrist link's frame now."""
        d, b = self.d, self.wrist[key]
        Rw = d.xmat[b].reshape(3, 3)
        pos = Rw.T @ (d.xpos[self.ball] - d.xpos[b])
        q = np.zeros(4)
        qi = np.zeros(4)
        mujoco.mju_negQuat(qi, d.xquat[b])
        mujoco.mju_mulQuat(q, qi, d.xquat[self.ball])
        return pos, q

    def give(self, i: int, side: str = "hand"):
        """Robot i holds the ball at once (the referee's new ball: the pitcher's), moving with its hand or head (their
        poses and velocities brought up to the state first: after a physics step they lag it by one)."""
        d, b, key = self.d, self.wrist[(i, side)], (i, side)
        for f in (mujoco.mj_kinematics, mujoco.mj_comPos, mujoco.mj_comVel):
            f(self.m, d)
        r = d.xmat[b].reshape(3, 3) @ hold_point(side)
        j = self.m.jnt_qposadr[self.m.body_jntadr[self.ball]]
        v = self.m.jnt_dofadr[self.m.body_jntadr[self.ball]]
        vel = np.zeros(6)                                             # the wrist link's (angular, linear) velocity
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_XBODY, b, vel, 0)
        d.qpos[j:j + 3], d.qpos[j + 3:j + 7] = d.xpos[b] + r, d.xquat[b]
        d.qvel[v:v + 3] = vel[3:] + np.cross(vel[:3], r)
        d.qvel[v + 3:v + 6] = d.xmat[b].reshape(3, 3).T @ vel[:3]       # a free joint's spin: in its own frame
        self._weld(key, hold_point(side), np.array([1.0, 0.0, 0.0, 0.0]), HARD)
        self.settle = None

    def let_go(self, step: int, how: str = "open", error=(0.0, 0.0)) -> dict | None:
        """The holding hand opens (or the ball slips, or the robot falls): the ball flies with the hand's motion; an
        opening's direction scattered by `error` (two standard normal draws: elevation, heading; SCATTER) CLEAR_S
        later."""
        if self.holder is None:
            return None
        i, side = self.holder
        self.d.eq_active[self.eq[self.holder]] = 0
        self.holder = self.settle = self.release_at = None
        self.excluded[i] = step + round(EXCLUDE_S / self.h)
        self.scatter_at = (step + round(CLEAR_S / self.h), tuple(error)) if any(error) else None
        v = self.ball_vel()
        self.released = (i, step, v)
        return {"robot": i, "side": side, "how": how, "speed": round(float(np.linalg.norm(v)), 3)}

    def ball_vel(self) -> np.ndarray:
        """The ball's velocity now (its free joint's: the body's cvel lags a physics step)."""
        v = self.m.jnt_dofadr[self.m.body_jntadr[self.ball]]
        return self.d.qvel[v:v + 3].copy()

    def schedule_release(self, i: int, step: int, error=(0.0, 0.0)):
        """Robot i lets the ball go at physics step `step` (a plan's `open`: its throwing hand opens, or its stick's
        head turns the ball out), its direction scattered by `error` (let_go); if it does not hold it then, nothing
        happens."""
        self.release_at = (i, step, error)

    # ------------------------------------------------------------------ each physics step
    def after_step(self, step: int, fallen) -> list[dict]:
        """After a physics step: a due release, the settling hold hardens, a held ball slips or spills, a free ball
        is caught. fallen(i) -> bool. Returns the events."""
        events = []
        if self.scatter_at is not None and step >= self.scatter_at[0]:
            if self.holder is None:
                dof = self.m.jnt_dofadr[self.m.body_jntadr[self.ball]]
                self.d.qvel[dof:dof + 3] = scattered(self.ball_vel(), self.scatter_at[1])
            self.scatter_at = None
        if self.release_at is not None and step >= self.release_at[1]:
            i, _, error = self.release_at
            if self.holder is not None and self.holder[0] == i:
                events.append({"ev": "release", **self.let_go(step, error=error)})
            self.release_at = None
        if self.settle is not None:
            end, start, seconds = self.settle
            e = self.eq[self.holder]
            s = min(1.0, 1.0 - (end - step) * self.h / seconds)
            f = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5               # minimum jerk: no snap at either end
            self.m.eq_data[e, 3:6] = start + (hold_point(self.holder[1]) - start) * f
            self.m.eq_solref[e, 0] = SOFT * (HARD / SOFT) ** f      # stiffening as smoothly
            if step >= end:
                self.settle = None
        if self.holder is not None:
            i, side = self.holder
            if fallen(i):
                events.append({"ev": "drop", **self.let_go(step, "fall")})
            elif self.settle is None and side == "hand" and self.finger_load(i) > SLIP_N:
                events.append({"ev": "slip", **self.let_go(step, "slip")})
            elif (self.settle is None and side == "glove" and self.d.site_xpos[self.pocket[i]][2] > GROUNDED_Z and
                  self.pocket_load(i) > POCKET_N):
                events.append({"ev": "spill", **self.let_go(step, "spill")})
            return events
        c = self.d.xpos[self.ball]
        best = None
        for i in self.fielders:
            if self.excluded.get(i, -1) > step or fallen(i):
                continue
            dist = float(np.linalg.norm(self.d.site_xpos[self.pocket[i]] - c))
            if dist <= R.GLOVE["pocket_r"] and (best is None or dist < best[0]):
                best = (dist, i)
        if best is not None:
            i = best[1]
            pos, q = self._relative((i, "glove"))
            speed = float(np.linalg.norm(self.ball_vel()))
            self._weld((i, "glove"), pos, q, SOFT)
            self.settle = (step + round(SETTLE_S / self.h), pos, SETTLE_S)
            events.append({"ev": "catch", "robot": i, "speed": round(speed, 3)})
        return events

    def _held_force(self) -> np.ndarray:
        """The force on the held ball now (N): its mass times its acceleration less gravity's."""
        v = self.m.jnt_dofadr[self.m.body_jntadr[self.ball]]
        return BL.MASS * (self.d.qacc[v:v + 3] - self.m.opt.gravity)

    def finger_load(self, i: int) -> float:
        """What the throwing hand's fingers bear now (N): the force on the held ball less its part pressing the ball
        into the palm."""
        f = self._held_force()
        n = self.d.xmat[self.wrist[(i, "hand")]].reshape(3, 3)[:, 1] * R.PALM_N["right"]   # out of the palm
        return float(np.linalg.norm(f - max(0.0, float(f @ n)) * n))

    def pocket_load(self, i: int) -> float:
        """What the pocket cannot bear now (N): the force on the held ball's part outside POCKET_CONE of the net's
        normal (the head's +z, the left wrist link's), its distance to that cone."""
        f = self._held_force()
        size = float(np.linalg.norm(f))
        n = self.d.xmat[self.wrist[(i, "glove")]].reshape(3, 3)[:, 2]
        off = math.acos(np.clip(float(f @ n) / max(size, 1e-9), -1.0, 1.0)) - math.radians(POCKET_CONE)
        return 0.0 if off <= 0 else size if off >= math.pi / 2 else size * math.sin(off)

    def memory(self) -> list:
        """The holds' state for a state hash."""
        return [self.holder, None if self.settle is None else self.settle[0], sorted(self.excluded.items()),
                self.release_at, self.scatter_at]
