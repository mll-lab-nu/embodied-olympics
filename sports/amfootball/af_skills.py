"""The platform's contact skills for the skill layer (the scripted levels and the practice player; never given to an
Engineer seat): INTERFACES.md §4 (owner WS2). Pure Python + NumPy over the robot's own learned walking policy (the
Loco instance the world runs for that robot: its last action and gait clock carry over when a skill starts or ends),
deterministic (no randomness, float64).

load(body, joint_names, lo, hi, base) -> {kind: skill}:
  "loco"    the walking policy (skills.Loco); rl/skills/<body>/loco_contact.npz when present (the contact-robust
            fine-tune of the walking skill: same observation layout), else the world's loco.npz
  "getup"   the get-up (skills.Getup); getup_pile.npz when present (fine-tuned with robots lying on / beside it)
  "tackle"  step(quat, w_b, q, qd, want, rel) -> q_tgt; done(); rel = (dx, dy, vx, vy): the target's trunk position
            and its ground velocity, both in the tackler's trunk (heading) frame (the caller's estimate, not truth)
  "block"   step(quat, w_b, q, qd, want) -> q_tgt: walk `want` with the hands at the chest (upper arms down,
            forearms forward: BLOCK_R)
  "protect" step(quat, w_b, q, qd, want, hold_side, stiff_arm) -> q_tgt: the ball carrier's walk: the holding arm
            in the tuck (as af_world's tuck: TUCK_ARM, the shoulder leads, HOLD_ARM_RATE); with stiff_arm == the free
            side the free arm is held out straight toward that side's front (STIFF_R), else it is the policy's own
every skill: reset(). The world passes q / qd with only the head replaced (HEAD_OBS_POSE) and sets the head targets
itself. Held arms and the walking policy: gait v1 (loco.npz, never trained with held arms) walks and takes contact
better when the held arms are hidden from it (it sees its own arm targets and zero arm speeds, as af_world's hold
does); a walking policy trained with held arms in view (npz key arms_visible = 1) sees them. The skills do this
themselves (P["HIDE_<KIND>"]: -1 by the policy, 1 hide, 0 show), so the world must not hide the arms again.

The tackle (a state machine, one call per 20 ms control step from the command on; P holds the parameters):
  approach  pursue the lead point (the target's position + its velocity x min(LEAD_MAX, d / V_APPROACH)) at up to
            V_APPROACH, turning toward it first when it is beside or behind
  gather    within D_GATHER: the arms forward and open (WRAP_OPEN_R), the target's velocity + V_CLOSE toward it
  wrap      within D_WRAP (and not behind): the arms close around the target (WRAP_CLOSE_R), K_FOLLOW x the target's
            velocity + V_DRIVE toward it for T_DRIVE (s). A target running at the tackler (closing faster than
            HEADON_V at the gather) is met without arms (ARMS_HEADON 0: a shoulder hit; with arms the tackler fell
            more and downed fewer), from the side or behind with the wrap
  release   after the drive, when the tackler tilts past TILT_RELEASE in the wrap (TILT_ABORT before), or the target
            gets away (> D_LOST, or T_GATHER in the gather): the arms back to the policy's, V_BACK for T_BACK, then
            done() (the world walks again)
A tackle that never gets within D_GATHER ends after T_MAX.
"""
from __future__ import annotations

import math
import os

import numpy as np

import skills as SKL

CTRL_DT = 0.02
RELEASE_RATE = 10.0                     # rad/s: held arms going back to the walking policy's after a skill
ARM_KEYS = ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw")
SIDES = ("left", "right")


def arm_targets(right4, left4=None):
    """{joint: target} for both arms from the right arm's (shoulder pitch, shoulder roll, elbow pitch, elbow yaw);
    the left arm mirrored (roll and elbow yaw negated) unless left4 (the left arm's own values) is given"""
    out = {}
    if left4 is None:
        left4 = (right4[0], -right4[1], right4[2], -right4[3])
    for i, k in enumerate(ARM_KEYS):
        out[f"left_{k}_joint"] = float(left4[i])
        out[f"right_{k}_joint"] = float(right4[i])
    return out


def one_arm(side, right4):
    p, r, ep, ey = right4
    v = (p, r, ep, ey) if side == "right" else (p, -r, ep, -ey)
    return {f"{side}_{k}_joint": float(v[i]) for i, k in enumerate(ARM_KEYS)}


REST_R = (0.2, 1.3, 0.0, 0.5)                   # the T1's rest pose (body.toml [rest]), the right arm
TUCK_R = (-0.02, 1.32, 0.36, 1.04)              # afconst.TUCK_ARM (the ball pressed to the flank)
COVER_R = (-0.45, 1.55, -1.1, -0.9)             # the free arm across the belly over the tucked ball (ESTIMATE)
STIFF_R = (-1.45, 1.05, 0.0, 0.5)               # the stiff-arm: straight, forward and a little out
BLOCK_R = (0.0, 1.3, -1.4, 0.5)               # the blocker: upper arms down, forearms forward (hands at the chest)
WRAP_OPEN_R = (-1.2, 0.85, -0.4, 0.0)           # arms forward and apart
WRAP_CLOSE_R = (-1.15, 1.62, -1.3, -0.6)        # arms closed in, elbows bent (around the target's trunk)

# the tackle's parameters. Experiments only (tests/scenes.py sweeps; never set in a match): with
# AMFB_SKILLS_EXPERIMENT=1
# the environment may override them (AMFB_TACKLE="KEY=VAL,..."), the poses (AMFB_POSE="NAME=a:b:c:d;..."), the policy
# files (AMFB_LOCO_CONTACT_NPZ, AMFB_GETUP_PILE_NPZ) and switch them off (AMFB_LOCO=v1, AMFB_GETUP=v1)
EXP = os.environ.get("AMFB_SKILLS_EXPERIMENT") == "1"
P = dict(V_APPROACH=1.8, LEAD_MAX=1.0, D_GATHER=1.3, V_CLOSE=1.0, D_WRAP=0.62, V_DRIVE=1.5, T_DRIVE=0.8,
         TILT_RELEASE=0.35, TILT_ABORT=0.6, D_LOST=1.4, V_BACK=-0.4, T_BACK=0.5, T_MAX=8.0, T_GATHER=2.5,
         ARM_RATE=10.0, K_YAW=2.5, K_FOLLOW=0.0, W_TWIST=0.0, V_MAX=2.0, VY_MAX=0.8, VY_REL=0.0, WZ_MAX=2.0,
         WZ_MAX_FAST=2.0, HEAD_RUN=0.0, ARMS=1.0, ARMS_HEADON=0.0, HEADON_V=1.0,
         CHASE_V=0.5, V_PULL=1.5, K_FOLLOW_CHASE=0.0,
         D_HYBRID=2.5, HYB_COS=0.8, HYB_V=0.5,
         HIDE_TACKLE=-1.0, HIDE_BLOCK=-1.0, HIDE_PROTECT=-1.0)
for _kv in filter(None, os.environ.get("AMFB_TACKLE", "").split(",") if EXP else []):
    _k, _v = _kv.split("=")
    P[_k] = float(_v)
for _k in ("V_DRIVE", "T_DRIVE", "K_FOLLOW", "TILT_RELEASE", "V_CLOSE"):     # the side / behind wrap's own: the
    P.setdefault(_k + "_SIDE", 1.5 if _k == "V_CLOSE" else P[_k])     # head-on value (after any override), except
#                                       V_CLOSE: closing faster on a carrier running across / away (side 22 -> 34 %)
for _kv in filter(None, os.environ.get("AMFB_POSE", "").split(";") if EXP else []):
    _k, _v = _kv.split("=")
    globals()[_k] = tuple(float(x) for x in _v.split(":"))


def _tilt(quat):
    w, x, y, z = (float(v) for v in quat)
    return math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))


class _Arms:
    """the arm overlay over the walking policy: rate-limited targets for the held joints, the arms hidden from the
    policy while an overlay is on (hide). The state (the policy's own arm targets of the last step, the overlay's
    current targets) lives on the Loco instance, so the skills of one robot hand over to each other smoothly; it
    re-seeds from the measured arms when they are far from it (a placement, a fall)."""

    def __init__(self, loco, joint_names, lo, hi, kind=""):
        self.loco = loco
        self.kind = kind
        self.names = list(joint_names)
        self.idx = {j: self.names.index(j) for s in SIDES for j in (f"{s}_{k}_joint" for k in ARM_KEYS)}
        self.order = list(self.idx)
        self.ai = np.array(list(self.idx.values()))
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        z = getattr(getattr(loco, "net", None), "z", None)
        # a walking policy trained with held arms in view (loco_contact.npz: arms_visible = 1) sees them; gait v1
        # (never trained with held arms) walks better with them hidden
        visible = z is not None and "arms_visible" in z.files and int(z["arms_visible"]) == 1
        h = P.get(f"HIDE_{kind.upper()}", -1.0)     # 1 hide, 0 show, -1 by the policy (arms_visible)
        self.hide = (not visible) if h < 0 else bool(h)
        if not hasattr(loco, "_af_arms"):
            loco._af_arms = dict(cur=None, own=None)
            base_reset, base_step = loco.reset, loco.step
            loco._af_step = base_step
            release = _Arms.__new__(_Arms)
            release.__dict__.update(self.__dict__)
            release.hide, release.st = not visible, loco._af_arms

            def reset():                                   # the walking policy reset (a placement, after a get-up):
                base_reset()                               # the arms start afresh too
                loco._af_arms.update(cur=None, own=None)

            def step(quat, w_b, q, qd, want):              # plain walking (the world's walk / stand) after a skill held
                if loco._af_arms["cur"] is None:           # the arms: they go back to the policy's own at the rate
                    return base_step(quat, w_b, q, qd, want)   # limit, hidden until then
                return release.step(quat, w_b, q, qd, want, None, RELEASE_RATE)
            loco.reset, loco.step = reset, step
        self.st = loco._af_arms

    @property
    def cur(self):
        return self.st["cur"]

    @property
    def own(self):
        return self.st["own"]

    def reset(self):
        """the skill's own state only: the arms carry over (rate-limited) to whatever runs next"""

    def step(self, quat, w_b, q, qd, want, goal, rate):
        """one control step: the walking policy on `want` (physical), the joints in `goal` ({joint: target}; None:
        none) moved toward their targets at `rate` rad/s, the other arm joints toward the policy's own; returns the
        joint targets"""
        st = self.st
        qa = np.asarray(q, float)[self.ai]
        if st["cur"] is not None and float(np.max(np.abs(qa - st["cur"]))) > 1.0:
            st["cur"], st["own"] = None, None          # placed or fallen meanwhile: start from the measured arms
        qs, qds = np.array(q, float), np.array(qd, float)
        on = goal is not None or st["cur"] is not None
        if on and st["own"] is not None and self.hide:
            qs[self.ai], qds[self.ai] = st["own"], 0.0
        t = self.loco._af_step(quat, w_b, qs, qds, want)
        own = st["own"] = t[self.ai].copy()
        if goal is None and st["cur"] is None:
            return t
        g = own.copy()
        for j, x in (goal or {}).items():
            g[self.order.index(j)] = x
        cur = qa.copy() if st["cur"] is None else st["cur"]
        step = rate * CTRL_DT
        cur = cur + np.clip(g - cur, -step, step)
        t[self.ai] = np.clip(cur, self.lo[self.ai], self.hi[self.ai])
        st["cur"] = None if (goal is None and float(np.max(np.abs(g - cur))) < 1e-9) else cur
        return t


class Tackle:
    name = "tackle"

    def __init__(self, loco, joint_names, lo, hi):
        self.loco = loco
        self.arms = _Arms(loco, joint_names, lo, hi, "tackle")
        self.reset()

    def reset(self):
        self.arms.reset()
        self.phase, self.t, self.t_phase = "approach", 0, 0
        self._done = False
        self.contact_k = None
        self.head_on = False
        self.chase = False

    def done(self):
        return self._done

    def _p(self, k):
        """a wrap parameter: the side / behind tackle's own value (KEY_SIDE) when it has one"""
        return P[k] if self.head_on or (k + "_SIDE") not in P else P[k + "_SIDE"]

    def _arms(self):
        return bool(P["ARMS_HEADON"] if self.head_on else P["ARMS"])

    def _go(self, ph):
        self.phase, self.t_phase = ph, 0

    def step(self, quat, w_b, q, qd, want, rel):
        dx, dy, vx, vy = (float(x) for x in rel)
        d = math.hypot(dx, dy)
        self.t += 1
        self.t_phase += 1
        tilt = _tilt(quat)
        ph = self.phase
        if (ph == "wrap" and tilt > self._p("TILT_RELEASE")) or \
                (ph in ("approach", "gather") and tilt > P["TILT_ABORT"]):
            self._go("release")
        elif ph == "approach" and d < P["D_GATHER"]:
            self._go("gather")
            u0 = np.array([dx, dy]) / max(d, 1e-6)          # head-on: the target comes at us
            self.head_on = float(vx * u0[0] + vy * u0[1]) < -P["HEADON_V"]
            self.chase = float(vx * u0[0] + vy * u0[1]) > P["CHASE_V"]   # the target runs away: a tackle from behind
        elif ph == "gather" and d < P["D_WRAP"] and dx > -0.1:
            self._go("wrap")
        elif ph in ("approach", "gather") and self.t * CTRL_DT > P["T_MAX"]:
            self._go("release")
        elif ph == "gather" and (d > P["D_LOST"] + 0.5 or self.t_phase * CTRL_DT > P["T_GATHER"]):
            self._go("release")
        elif ph == "wrap" and (self.t_phase * CTRL_DT >= self._p("T_DRIVE") or d > P["D_LOST"]):
            self._go("release")
        elif ph == "release" and self.t_phase * CTRL_DT >= P["T_BACK"]:
            self._done = True
        ph = self.phase
        brg = math.atan2(dy, dx)
        wz = float(np.clip(P["K_YAW"] * brg, -2.0, 2.0))
        u = np.array([dx, dy]) / max(d, 1e-6)
        vt = np.array([vx, vy])
        goal = None
        if ph == "approach":
            lead = min(P["LEAD_MAX"], d / max(P["V_APPROACH"], 0.3))
            a = np.array([dx, dy]) + vt * lead
            na = float(np.hypot(*a))
            v = a / max(na, 1e-6) * min(P["V_APPROACH"], 1.2 * na)
            ab = math.atan2(a[1], a[0])
            v = v * max(0.2, math.cos(ab))          # turn first toward a lead point behind or beside
            wz = float(np.clip(P["K_YAW"] * ab, -2.0, 2.0))
        elif ph == "gather":
            v = vt + self._p("V_CLOSE") * u
            v = v * max(0.3, math.cos(brg))
            goal = arm_targets(WRAP_OPEN_R) if self._arms() else None
        elif ph == "wrap":
            if self.chase:                             # from behind: hold on (follow) and pull back on it
                v = P["V_PULL"] * u + P["K_FOLLOW_CHASE"] * vt
            else:
                v = self._p("V_DRIVE") * u + self._p("K_FOLLOW") * vt
            if P["W_TWIST"]:
                wz = float(np.clip(wz + P["W_TWIST"] * (1.0 if dy >= 0 else -1.0), -2.0, 2.0))
            goal = arm_targets(WRAP_CLOSE_R) if self._arms() else None
        else:
            side = -1.0 if dy >= 0 else 1.0                 # step away from the target's side
            v = np.array([P["V_BACK"], P["VY_REL"] * side]) if not self._done else np.zeros(2)
            goal = None
        if ph in ("gather", "wrap") and P["HEAD_RUN"] > 0 and float(np.hypot(*v)) > 0.8:
            hv = math.atan2(v[1], v[0])                 # run along the chase: face between the motion and the target
            wz = float(np.clip(P["K_YAW"] * ((1 - P["HEAD_RUN"]) * brg + P["HEAD_RUN"] * hv), -2.0, 2.0))
        sp = float(np.hypot(*v))
        if sp > P["V_MAX"]:
            v = v * (P["V_MAX"] / sp)
            sp = P["V_MAX"]
        wmax = P["WZ_MAX"] if sp < 1.0 else P["WZ_MAX_FAST"]   # no hard turns at a run (the chase's falls)
        wz = float(np.clip(wz, -wmax, wmax))
        cmd = (float(v[0]), float(np.clip(v[1], -P["VY_MAX"], P["VY_MAX"])), wz)
        lo, hi = self.loco.cmd_lo, self.loco.cmd_hi
        want_p = np.clip(np.asarray(cmd, float), lo, hi)
        return self.arms.step(quat, w_b, q, qd, want_p, goal, P["ARM_RATE"])


class LearnedTackle:
    """the learned tackle (rl/skills/<body>/tackle.npz; trainer train_tackle.py, outside the repository): a residual
    over the robot's own walking policy plus the walking command it asks for (as skills.BallSkill), on the target's
    (dx, dy, vx, vy) in the heading frame. done() after task_max control steps, or when the target is > 4 m away
    after 1 s. Observation: g_b, 0.25 w_b, q - default, 0.05 qd (the head as the world passes it), the last action
    (NJ + 3), the walking command, the clock (sin, cos; zero when still), the target (clipped to 5 m / 3 m/s),
    t / task_max."""
    name = "tackle"

    def __init__(self, path, loco, joint_names, lo, hi):
        import hashlib
        self.net = SKL.Net(path)
        z = self.net.z
        if [str(j) for j in z["joints"]] != list(joint_names):
            raise ValueError(f"{path}: joint order differs from the body entry")
        sha = hashlib.sha256(open(loco.path, "rb").read()).hexdigest()
        if str(z["loco_sha"]) != sha:
            raise ValueError(f"{path}: trained over another walking policy")
        self.path = path
        self.loco = loco
        self.default = np.asarray(z["default"], float)
        self.scale = np.asarray(z["scale"], float)
        self.cmd_scale = np.asarray(z["cmd_scale"], float)
        self.res_clip = float(z["res_clip"])
        self.task_max = int(z["task_max"])
        self.base_cmd = "base_cmd" in z.files and int(z["base_cmd"]) == 1
        self.cmd_dscale = np.asarray(z["cmd_dscale"], float) if "cmd_dscale" in z.files else np.zeros(3)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.n = len(joint_names)
        self.reset()

    @staticmethod
    def pursuit(r):
        """the trainer's base walking command (train_tackle.pursuit): walk at the lead point, up to 1.8 m/s"""
        d = math.hypot(r[0], r[1])
        lead = min(d / 2.0, 1.0)
        ax, ay = r[0] + r[2] * lead, r[1] + r[3] * lead
        brg = math.atan2(ay, ax)
        sp = min(1.2 * math.hypot(ax, ay), 1.8)
        return np.array([sp * max(math.cos(brg), 0.2), float(np.clip(sp * math.sin(brg), -0.6, 0.6)),
                         float(np.clip(2.5 * brg, -2.0, 2.0))])

    def reset(self):
        self.act = np.zeros(self.n + 3)
        self.t = 0
        self._done = False
        self.phase = "learned"

    def done(self):
        return self._done

    def step(self, quat, w_b, q, qd, want, rel):
        L = self.loco
        r = np.asarray(rel, float)
        tr = np.concatenate([np.clip(r[:2], -5.0, 5.0), np.clip(r[2:4], -3.0, 3.0)])
        mv = 1.0 if np.abs(L.cmd).sum() > 0.05 else 0.0
        ph = 2 * math.pi * L.phase
        o = np.concatenate([SKL.gravity_body(quat), 0.25 * np.asarray(w_b, float), np.asarray(q, float) - self.default,
                            0.05 * np.asarray(qd, float), self.act, L.cmd, [math.sin(ph) * mv, math.cos(ph) * mv], tr,
                            [min(self.t / self.task_max, 2.0)]])
        self.act = np.clip(self.net(o), -SKL.ACT_CLIP, SKL.ACT_CLIP)
        self.t += 1
        if self.t >= self.task_max or (self.t > 50 and math.hypot(r[0], r[1]) > 4.0):
            self._done = True
        if self.base_cmd:                              # the pursuit of the lead point + the policy's correction
            w = self.pursuit(r) + np.clip(self.act[self.n:self.n + 3], -1.0, 1.0) * self.cmd_dscale
        else:
            w = np.clip(self.act[self.n:self.n + 3], -1.0, 1.0) * self.cmd_scale
        la = L.action(quat, w_b, q, qd, w)
        if getattr(L, "_af_arms", None) is not None:   # the learned tackle moves the arms itself: no overlay state
            L._af_arms.update(cur=None, own=None)      # carries over to the skills after it
        res = np.clip(self.act[:self.n], -self.res_clip, self.res_clip)
        return np.clip(self.default + self.scale * (la + res), self.lo, self.hi)


class HybridTackle:
    """the scripted tackle for a target running at the tackler (head-on: the shoulder hit downs more there), the learned
    one otherwise (side, behind: it downs more and its tackler falls far less); decided as soon as the target runs
    faster than HYB_V, comes within D_HYBRID or after 0.5 s (the scripted pursuit until then): ahead of the tackler
    and running against its heading (within acos(HYB_COS)) -> the scripted hit"""
    name = "tackle"

    def __init__(self, scripted, learned):
        self.s, self.l = scripted, learned
        self.loco = scripted.loco
        self.reset()

    def reset(self):
        self.s.reset()
        self.l.reset()
        self.cur = self.s                              # (until decided: the scripted approach, a plain pursuit)
        self.decided = False
        self.t_und = 0

    @property
    def phase(self):
        return "learned" if self.cur is self.l else self.s.phase

    def done(self):
        return self.cur.done()

    def step(self, quat, w_b, q, qd, want, rel):
        if not self.decided:
            dx, dy, vx, vy = (float(x) for x in rel)
            d = max(math.hypot(dx, dy), 1e-6)
            if math.hypot(vx, vy) > P["HYB_V"] or d < P["D_HYBRID"] or self.t_und > 25:   # once it runs
                sp = max(math.hypot(vx, vy), 1e-6)         # head-on: ahead, running against the tackler's heading
                head_on = dx > 0.0 and vx < -P["HYB_COS"] * sp and abs(math.atan2(dy, dx)) < math.radians(60)
                self.decided = True
                if not head_on:
                    self.l.reset()
                    self.cur = self.l
            self.t_und += 1
        return self.cur.step(quat, w_b, q, qd, want, rel)


class Block:
    name = "block"

    def __init__(self, loco, joint_names, lo, hi):
        self.arms = _Arms(loco, joint_names, lo, hi, "block")

    def reset(self):
        self.arms.reset()

    def step(self, quat, w_b, q, qd, want):
        return self.arms.step(quat, w_b, q, qd, np.asarray(want, float), arm_targets(BLOCK_R), 10.0)


class Protect:
    """the carrier: tuck (+ cover or stiff-arm with the free arm)"""
    name = "protect"
    HOLD_RATE = 8.0                         # afconst.HOLD_ARM_RATE
    LEAD = 0.3                              # af_world.HOLD_LEAD_RAD

    def __init__(self, loco, joint_names, lo, hi, cover=False):
        self.arms = _Arms(loco, joint_names, lo, hi, "protect")
        self.cover = cover

    def reset(self):
        self.arms.reset()

    def step(self, quat, w_b, q, qd, want, hold_side="right", stiff_arm=None):
        side = hold_side or "right"
        other = "left" if side == "right" else "right"
        goal = dict(one_arm(side, TUCK_R))
        if stiff_arm == other:
            goal.update(one_arm(other, STIFF_R))
        elif self.cover:
            goal.update(one_arm(other, COVER_R))
        a = self.arms
        qa = np.asarray(q, float)
        i_sh = a.idx[f"{side}_shoulder_pitch_joint"]
        if abs(float(qa[i_sh]) - goal[f"{side}_shoulder_pitch_joint"]) > self.LEAD:   # the tuck's shoulder leads:
            for k in ("elbow_pitch", "elbow_yaw"):                                     # the elbows wait (af_world)
                j = f"{side}_{k}_joint"
                goal[j] = float(a.cur[a.order.index(j)]) if a.cur is not None else float(qa[a.idx[j]])
        return a.step(quat, w_b, q, qd, np.asarray(want, float), goal, self.HOLD_RATE)


def _npz(body, name):
    p = (os.environ.get(f"AMFB_{name.upper()}_NPZ") if EXP else None) or SKL.skill_path(body, name)
    return p if os.path.isfile(p) else None


def load(body, joint_names, lo, hi, base=None):
    base = dict(base or {})
    out = {}
    p = _npz(body, "loco_contact")
    if p and not (EXP and os.environ.get("AMFB_LOCO") == "v1"):
        out["loco"] = SKL.Loco(p, joint_names, lo, hi)
    p = _npz(body, "getup_pile")
    if p and not (EXP and os.environ.get("AMFB_GETUP") == "v1"):
        out["getup"] = SKL.Getup(p, joint_names, lo, hi)
    loco = out.get("loco") or base.get("loco")
    if loco is None:                                   # no world instance given: the skills' own (returned as "loco",
        p = _npz(body, "loco")                         # so the world walks with the instance the skills share)
        if p is None:
            return out
        loco = out["loco"] = SKL.Loco(p, joint_names, lo, hi)
    if not hasattr(loco, "cmd_lo"):
        return out
    out["tackle"] = Tackle(loco, joint_names, lo, hi)
    p = _npz(body, "tackle")
    if p and not (EXP and os.environ.get("AMFB_TACKLE_KIND") == "scripted"):
        try:
            lt = LearnedTackle(p, loco, joint_names, lo, hi)
            mode = os.environ.get("AMFB_TACKLE_KIND", "hybrid") if EXP else "hybrid"
            out["tackle"] = lt if mode == "learned" else HybridTackle(out["tackle"], lt)
        except ValueError:                             # trained over another walking policy: the scripted tackle
            pass
    out["block"] = Block(loco, joint_names, lo, hi)
    out["protect"] = Protect(loco, joint_names, lo, hi)
    return out
