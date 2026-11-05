"""The fielders' hands (deviation D7): the glove catches, the throwing hand takes the ball from it and throws.

- The glove (robots.GLOVE: a G1 hand cannot close one, so the catch stands in for its closing): a ball whose centre
  comes within CAPTURE_R of the pocket's middle (the site `<p>pocket`) moving into it (its velocity relative to the
  pocket against the opening's normal, the site's z, or slower than STILL_MPS: picked up), having come within at
  most CATCH_MPS relative (judged as it comes within: a faster ball is not caught as the leather slows it), is caught, in the air or on the ground, as is a ball at rest the glove touches at most STILL_MPS (trapped on the
  ground), unless its robot let it go less than EXCLUDE_S ago or has fallen: it is
  welded to the glove where it is (the weld soft for SETTLE_S, which stops it in the pocket and passes its momentum to
  the arm) and drawn to the pocket meanwhile. A ball missing the pocket bounces off the glove (scene.contact_bits).
- The glove, closed on the ball (the catch), holds it as the throwing hand does: it spills out when the glove would
  have to hold it with more than SLIP_N on average over GLOVE_WINDOW (a jolt of a step or two does not open a glove),
  at any time but the catch's SETTLE_S.
- The transfer: a ball held in the glove goes to the throwing hand once its palm's hold point comes within
  TRANSFER_R of it (the hand reaching into the pocket), settling into the hand as a catch does.
- Release: the holder lets go at a scheduled instant (the throwing hand opens, or the glove turns the ball out of
  its opening) off by the release's timing scatter (D9: delta ~ N(0, SIGMA_T), one standard normal draw per release),
  the ball leaving with the hand's or the glove's state at that instant (its position, velocity and spin interpolated
  within the physics step, then flown freely to the step's end); for CLEAR_S after it the ball meets neither the glove
  nor the hands of the robot that let it go; a ball in the hand slips out when the fingers would have to hold it
  with more than SLIP_N (basketball's Dex3-1 estimate): the force the hand puts on the ball, less what presses it into
  the palm (the palm bears that).
The holds are weld equalities ball <-> wrist link (scene.py: <p>glove_ball, <p>hand_ball), inactive unless held.
"""
from __future__ import annotations


import mujoco
import numpy as np

import ball as BL
import robots as R
import simplify
from scene import BALL

EXCLUDE_S = 0.2                                  # s: a robot's glove ignores the ball it has just let go
SETTLE_S = 0.2                                   # s: a caught ball is drawn into the pocket (its impact absorbed:
                                                 # the pocket's hold is judged after; an estimate: a 15 m/s catch
                                                 # stays in, a 20 m/s one still spills)
CAPTURE_R = 0.06                                 # m: the pocket's catching radius: half the web's top, 4.5 in at
                                                 # most (OBR 3.07(c))
CATCH_MPS = 25.0                                 # m/s: the fastest catch (relative): the ball's momentum over the
                                                 # catch's 0.05 s at the pocket's 0.1 m from the wrist within the
                                                 # wrist's peak torque, 8.6 N m (W4010-25: about 30 m/s), with margin
GLOVE_WINDOW = round(0.010 / simplify.PHYS_S)    # physics steps: the glove's hold judged on its load's mean over
                                                 # 10 ms (10 steps; RCB_BB_PHYS_MS, simplify.py)
STILL_MPS = 0.3                                  # m/s: a ball this slow relative to the pocket is caught from any side
TRANSFER_R = 0.09                                # m: the throwing palm's hold point this near the ball takes it
                                                 # (before the hand presses on it: its fingers about the ball)
SLIP_N = 30.0                                    # N: the throwing hand's hold (Dex3-1, an estimate), and the closed
                                                 # glove's
HOLD_GAP = 0.005                                 # m: a held ball's surface off the palm
SOFT, HARD = 0.02, 0.004                         # s: the welds' time constant (solref, critically damped) at a
                                                 # catch, stiffening to the hold's over its settling
SIGMA_T = 0.0015                                 # s: a release's timing scatter (D9): the hand or the glove lets go
                                                 # N(0, SIGMA_T) off its scheduled instant (a robot's release-timing
                                                 # jitter; the platform's pitcher's strikes at the zone's middle 0.57
                                                 # / 0.66 / 0.59 at 8 / 9.25 / 10.5 m/s, about MLB's: b9.py scatter)
CLEAR_S = 0.1                                    # s: after a release the ball meets neither the glove nor the hands
                                                 # of the robot that let it go (the glove's follow-through met it
                                                 # within 40 ms and pushed it up to +1.2 m/s: the throw study)
G = np.array([0.0, 0.0, -9.81])


def hold_point(side: str) -> np.ndarray:
    """Where a held ball's centre sits in its wrist link's frame: the pocket, or off the right palm."""
    if side == "glove":
        return np.array(R.GLOVE["pocket"], float)
    return np.array(R.PALM, float) + np.array([0.0, R.PALM_N["right"] * (BL.RADIUS + HOLD_GAP), 0.0])


class Hands:
    """The holds of the ball by the fielders (robots 1..n-1) of world `w` (its model, data, ball and steps)."""

    def __init__(self, m, d, n: int, h: float):
        self.m, self.d, self.h = m, d, h
        self.fielders = [i for i in R.DEFENCE if i < n]
        self.eq = {(i, s): m.equality(f"{R.prefix(i)}{s}_ball").id for i in self.fielders for s in ("glove", "hand")}
        self.wrist = {(i, s): m.body(f"{R.prefix(i)}{'left' if s == 'glove' else 'right'}_wrist_yaw_link").id
                      for i in self.fielders for s in ("glove", "hand")}
        self.pocket = {i: m.site(f"{R.prefix(i)}pocket").id for i in self.fielders}
        self.glove = {m.geom(f"{R.prefix(i)}{g}").id: i for i in self.fielders for g in R.GLOVE_GEOMS}
        self.ball_geom = m.geom("ball").id
        self.ball = m.body("ball").id
        self.qadr = m.jnt_qposadr[m.body_jntadr[self.ball]]
        self.vadr = m.jnt_dofadr[m.body_jntadr[self.ball]]
        self.clear_geoms = {i: [g for g in range(m.ngeom) if m.geom_conaffinity[g] & BALL and
                                any(self._under(m.geom_bodyid[g], self.wrist[(i, s)]) for s in ("glove", "hand"))]
                            for i in self.fielders}     # its glove's and both hands' geoms that meet the ball
        self.affinity = m.geom_conaffinity.copy()
        self.reset()

    def _under(self, b: int, root: int) -> bool:
        while b not in (0, root):
            b = self.m.body_parentid[b]
        return b == root

    def reset(self):
        for e in self.eq.values():
            self.d.eq_active[e] = 0
        self.holder = None                       # (robot, "glove" | "hand") or None
        self.settle = None                       # (physics step it ends, start relpose position, its s) settling
        self.excluded: dict[int, int] = {}       # robot -> physics step its glove takes the ball again
        self._clear(None)
        self.release_at = None                   # (robot, the instant it lets go: physics steps, fractional)
        self.clear = None                        # (robot, physics step) its glove and hands meet the ball again
        self.last = None                         # (physics step, the ball's state then: _state) the step before
        self.released = None                     # (robot, physics step, velocity) of the last release
        self.glove_load: list[float] = []        # the glove's last GLOVE_WINDOW loads (N)
        self.entered: dict[int, bool] = {}       # robot -> the ball within its CAPTURE_R: entered slow enough?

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
        self.last = None

    def _state(self) -> np.ndarray:
        """The ball's position, linear velocity and spin now (its free joint's)."""
        d = self.d
        return np.concatenate((d.qpos[self.qadr:self.qadr + 3], d.qvel[self.vadr:self.vadr + 6]))

    def _clear(self, i):
        """Robot i's glove and hands meet the ball no more (i None: every robot's meet it again)."""
        m = self.m
        if i is None:
            m.geom_conaffinity[:] = self.affinity
            gs = [g for v in self.clear_geoms.values() for g in v]
        else:
            gs = self.clear_geoms[i]
            m.geom_conaffinity[gs] = self.affinity[gs] & ~BALL
        for b in {int(m.geom_bodyid[g]) for g in gs}:   # the broad phase's bodies' bits (scene.contact_bits)
            a = m.body_geomadr[b]
            m.body_conaffinity[b] = np.bitwise_or.reduce(m.geom_conaffinity[a:a + m.body_geomnum[b]], initial=0)

    def let_go(self, step: int, how: str = "open", at: float | None = None) -> dict | None:
        """The holding hand opens (or the ball slips, or the robot falls): the ball flies with the hand's motion. An
        opening (how "open") at the instant `at` (physics steps, within the last one: the timing scatter's) leaves with
        the held ball's state then (interpolated from the step before, flown freely to now), and its robot's glove and
        hands meet the ball again CLEAR_S later."""
        if self.holder is None:
            return None
        i, side = self.holder
        self.d.eq_active[self.eq[self.holder]] = 0
        self.holder = self.settle = self.release_at = None
        self.excluded[i] = step + round(EXCLUDE_S / self.h)
        if at is not None and self.last is not None and self.last[0] == step - 1 and step - 1 < at < step:
            f, dt = at - (step - 1), (step - at) * self.h
            x = self.last[1] + f * (self._state() - self.last[1])
            d = self.d
            d.qpos[self.qadr:self.qadr + 3] = x[:3] + dt * x[3:6] + 0.5 * dt * dt * G
            d.qvel[self.vadr:self.vadr + 3] = x[3:6] + dt * G
            d.qvel[self.vadr + 3:self.vadr + 6] = x[6:9]
        if how == "open":
            self._clear(i)
            self.clear = (i, step + round(CLEAR_S / self.h))
        v = self.ball_vel()
        self.released = (i, step, v)
        return {"robot": i, "side": side, "how": how, "speed": round(float(np.linalg.norm(v)), 3)}

    def ball_vel(self) -> np.ndarray:
        """The ball's velocity now (its free joint's: the body's cvel lags a physics step)."""
        v = self.m.jnt_dofadr[self.m.body_jntadr[self.ball]]
        return self.d.qvel[v:v + 3].copy()

    def schedule_release(self, i: int, step: int, error: float = 0.0):
        """Robot i lets the ball go at physics step `step` (a plan's `open`: its throwing hand opens, or its glove turns
        the ball out) off by `error` x SIGMA_T (error: a standard normal draw, D9); if it does not hold it then,
        nothing happens."""
        self.release_at = (i, step + round(float(error) * SIGMA_T / self.h, 9))   # (no rounding's 1e-16 of a step)

    # ------------------------------------------------------------------ each physics step
    def after_step(self, step: int, fallen) -> list[dict]:
        """After a physics step: a due release, the settling hold hardens, a held ball slips, spills or goes to the
        throwing hand, a free ball is caught. fallen(i) -> bool. Returns the events."""
        events = []
        if self.clear is not None and step >= self.clear[1]:
            self._clear(None)
            self.clear = None
        if self.release_at is not None and step >= self.release_at[1]:
            i, at = self.release_at
            if self.holder is not None and self.holder[0] == i:
                events.append({"ev": "release", **self.let_go(step, at=at)})
            self.release_at = None
        self.last = (step, self._state())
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
            elif self.settle is None and side == "glove" and self._palm_near(i):
                self._take(step, (i, "hand"))
                events.append({"ev": "transfer", "robot": i})
            elif self.settle is None and side == "glove" and self._glove_spills():
                events.append({"ev": "spill", **self.let_go(step, "spill")})
            return events
        c, v = self.d.xpos[self.ball], self.ball_vel()
        best, gloves = None, self._gloves_touching()
        for i in self.fielders:
            dist = float(np.linalg.norm(self.d.site_xpos[self.pocket[i]] - c))
            if dist > CAPTURE_R:
                self.entered.pop(i, None)
            elif i not in self.entered:
                self.entered[i] = self._relative_speed(i, v) <= CATCH_MPS
            if self.excluded.get(i, -1) > step or fallen(i) or self.entered.get(i) is False:
                continue
            if (dist <= CAPTURE_R and self._into(i, v) or self._trapped(i, v, gloves)) and (best is None or dist < best[0]):
                best = (dist, i)
        if best is not None:
            i = best[1]
            self._take(step, (i, "glove"))
            events.append({"ev": "catch", "robot": i, "speed": round(float(np.linalg.norm(v)), 3)})
        return events

    def _glove_spills(self) -> bool:
        """The glove's load this step into its window: is the window's mean above SLIP_N?"""
        self.glove_load = [*self.glove_load[-(GLOVE_WINDOW - 1):], float(np.linalg.norm(self._held_force()))]
        return len(self.glove_load) == GLOVE_WINDOW and sum(self.glove_load) / GLOVE_WINDOW > SLIP_N

    def _take(self, step: int, key):
        """`key` holds the ball from where it is: welded softly, drawn to its hold point over SETTLE_S."""
        self.glove_load, self.entered = [], {}
        pos, q = self._relative(key)
        self._weld(key, pos, q, SOFT)
        self.settle = (step + round(SETTLE_S / self.h), pos, SETTLE_S)

    def _rel(self, i: int, v: np.ndarray) -> np.ndarray:
        """A ball's velocity v relative to robot i's pocket."""
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, self.pocket[i], vel, 0)
        return v - vel[3:]

    def _relative_speed(self, i: int, v: np.ndarray) -> float:
        return float(np.linalg.norm(self._rel(i, v)))

    def _into(self, i: int, v: np.ndarray) -> bool:
        """Does a ball moving at v enter robot i's pocket (relative to it: into its opening, or nearly still, and at
        most CATCH_MPS)?"""
        rel = self._rel(i, v)
        speed = float(np.linalg.norm(rel))
        n = self.d.site_xmat[self.pocket[i]].reshape(3, 3)[:, 2]
        return speed <= CATCH_MPS and (speed < STILL_MPS or float(rel @ n) < 0.0)

    def _gloves_touching(self) -> set:
        """The robots whose glove the ball touches this physics step."""
        d = self.d
        if d.ncon == 0:
            return set()
        g = d.contact.geom[:d.ncon]
        other = np.where(g[:, 1] == self.ball_geom, g[:, 0], np.where(g[:, 0] == self.ball_geom, g[:, 1], -1))
        return {self.glove[x] for x in other[other >= 0].tolist() if x in self.glove}

    def _trapped(self, i: int, v: np.ndarray, gloves: set) -> bool:
        """Is the ball touching robot i's glove (gloves: _gloves_touching) at most STILL_MPS relative to its pocket (a
        ball at rest trapped)?"""
        return i in gloves and self._relative_speed(i, v) < STILL_MPS

    def _palm_near(self, i: int) -> bool:
        """Is robot i's throwing palm's hold point within TRANSFER_R of the ball?"""
        b = self.wrist[(i, "hand")]
        at = self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ hold_point("hand")
        return float(np.linalg.norm(at - self.d.xpos[self.ball])) <= TRANSFER_R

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

    def memory(self) -> list:
        """The holds' state for a state hash."""
        return [self.holder, None if self.settle is None else self.settle[0], sorted(self.excluded.items()),
                self.release_at, self.clear, [round(x, 4) for x in self.glove_load], sorted(self.entered.items()),
                None if self.last is None else [self.last[0], *np.round(self.last[1], 6).tolist()]]
