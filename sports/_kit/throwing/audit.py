"""The physical-consistency audit of a throwing event (docs/construction_zh.md, "physical-realism audit"): does the simulator let
the robot do what a real G1 cannot? Trials: every technique of the event (techniques.json) in still air, and each in
MATCH_ROUNDS rounds of a match's conditions (wind, gripper timing error), from the technique's own stance.

  self-penetration  every 10 ms of every trial, the robot's pose in a check model where every pair of the robot's
                    collision geoms touches (MuJoCo's parent filter kept: a body and its parent are skipped), the
                    held implement with every robot geom but its hand and the link above: the deepest penetration
                    (convex hulls, mj_geomDistance) per pair; pairs already penetrating in the stand are structural
                    (listed, not counted); and the same over N_RANDOM random legal poses (bodies/selfcollision.py
                    rig_sampler), told apart: met in a trial, or only in random poses
  contacts on       the match model's contact is not disabled and its self-collision and implement pairs exist
  limits (1 ms)     per physics step: joint speed (against its limit), acceleration, jerk, motor torque rate
  release           the release speed of each technique
  after_release     (for the events' tests) a trial let go early, the arm swinging on or stopped, the implement maybe
                    sent at the robot's head: what touches it after the release (ThrowEvent.free_after_release)

    python3 -m kit.throwing.audit sports/<event>/plugin.py [--rounds N] [--random N] [--out FILE]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from collections import Counter

import mujoco
import numpy as np

from bodies import selfcollision as SC
from kit.throwing import sport as TS, world as W

MATCH_ROUNDS = 10
N_RANDOM = 1000
TOL = 1e-3                     # m: a penetration shallower than this is a touch


def check_pairs(world) -> list[tuple[int, int]]:
    """Every pair of the robot's collision geoms (not of one body, nor of a body and its parent) and the implement's
    collision geoms with the robot's, but the hand that holds it and the link above it."""
    m = world.model
    rob = sorted(g for g in world.robot_geoms if m.geom_contype[g] in (1, 4))   # not the kick's sensing boxes (8)
    parent = lambda b: int(m.body_parentid[b])                                    # noqa: E731
    out = []
    for i, a in enumerate(rob):
        for b in rob[i + 1:]:
            ba, bb = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
            if ba != bb and parent(ba) != bb and parent(bb) != ba:
                out.append((a, b))
    hand = m.body(world.ev.robot.hand).id
    own = {hand, parent(hand)}
    held = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("implement").id
            and (m.geom_contype[g] or m.geom_conaffinity[g])]
    out += [(h, g) for h in held for g in rob if int(m.geom_bodyid[g]) not in own]
    return out


def depths(m, d, pairs) -> np.ndarray:
    """The penetration (m, >= 0) of each pair in the pose of d (its kinematics computed)."""
    return np.array([max(0.0, -mujoco.mj_geomDistance(m, d, a, b, TOL, None)) for a, b in pairs])


class Recorder:
    """A trial's poses every 10 ms and its joints and motors every 1 ms (World.on_step)."""

    def __init__(self, world):
        self.w, self.poses, self.qd, self.tau = world, [], [], []
        world.on_step = self

    def __call__(self):
        w, d = self.w, self.w.data
        self.qd.append(d.qvel[w.vadr].copy())
        self.tau.append(w.arb.act.tau.copy())          # the motors' torque (not d.ctrl: implicit damping)
        if w.k % W.SUBSTEPS == 0:
            self.poses.append(d.qpos.copy())


def audit(ev, rounds: int = MATCH_ROUNDS, n_random: int = N_RANDOM, seed: int = 0) -> dict:
    from core.rng import stream
    from core.sport import MatchConfig
    from kit import wind as windmod
    from kit.throwing.sport import judge, start
    w = W.World(ev)
    m = w.model
    pairs = check_pairs(w)
    gname = lambda g: m.geom(g).name or f"{m.body(m.geom_bodyid[g]).name}#{g}"   # noqa: E731
    cd = mujoco.MjData(m)
    cd.qpos[:] = w.ready
    mujoco.mj_kinematics(m, cd)
    structural = depths(m, cd, pairs) > TOL
    limit = np.array([j.speed for j in ev.robot.joints])
    trial = np.zeros(len(pairs))
    lim = {"speed_over_limit": 0.0, "acc_rad_s2": 0.0, "jerk_rad_s3": 0.0, "torque_rate_nm_s": 0.0}
    fastest = {}                  # the fastest joint against its limit: which, in which trial, driven or carried
    rec = Recorder(w)
    releases = {}
    for name, t in sorted(ev.techniques.items()):
        stance, plan = t.commands(ev.robot)
        for k in range(rounds + 1):
            if k == 0:
                wind, jit = np.zeros(3), 0.0
            else:
                c = MatchConfig(sport=ev.name, format="solo", seats=("A",), seed=100 + k, first="A",
                                action_level="low")
                wind = windmod.draw(c, "round1", ev.wind_max)
                jit = float(np.clip(stream(c, "jitter/1/round1").normal(0.0, ev.jitter_s), -3 * ev.jitter_s,
                                    3 * ev.jitter_s))
            rec.poses, rec.qd, rec.tau = [], [], []
            r = w.throw(plan["rows"], plan["release_s"], start(stance), wind, jit, qd=plan["qd"])
            if k == 0:
                releases[name] = {"speed_m_s": (r["release"] or {}).get("speed"), "mark": judge(ev, r)[0]}
            for q in rec.poses:
                cd.qpos[:] = q
                mujoco.mj_kinematics(m, cd)
                trial = np.maximum(trial, depths(m, cd, pairs))
            qd, tau = np.array(rec.qd), np.array(rec.tau)
            acc = np.diff(qd, axis=0) / W.DT
            ratio = np.abs(qd) / limit
            k_, j_ = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
            if ratio[k_, j_] > lim["speed_over_limit"]:
                lim["speed_over_limit"] = float(ratio[k_, j_])
                fastest = {"joint": ev.robot.joints[j_].name, "technique": name, "round": k, "t_s": round(k_ * W.DT, 3),
                           "motor_power_w": round(float(tau[k_, j_] * qd[k_, j_]), 2),   # > 0 driven, <= 0 carried
                           "over_limit_steps": int((ratio[:, j_] > 1.0).sum())}
            lim["acc_rad_s2"] = max(lim["acc_rad_s2"], float(np.abs(acc).max()))
            lim["jerk_rad_s3"] = max(lim["jerk_rad_s3"], float(np.abs(np.diff(acc, axis=0) / W.DT).max()))
            lim["torque_rate_nm_s"] = max(lim["torque_rate_nm_s"], float(np.abs(np.diff(tau, axis=0) / W.DT).max()))
    w.on_step = None
    sample = SC.rig_sampler(w.rig, m, w.ready)
    rng = np.random.default_rng(seed)
    rand = np.zeros(len(pairs))
    hits = np.zeros(len(pairs), int)
    for _ in range(n_random):
        cd.qpos[:] = sample(rng)
        mujoco.mj_kinematics(m, cd)
        x = depths(m, cd, pairs)
        rand = np.maximum(rand, x)
        hits += x > TOL

    def worst(x, n=8):
        idx = [i for i in np.argsort(-x) if x[i] > TOL and not structural[i]][:n]
        return [[gname(pairs[i][0]), gname(pairs[i][1]), round(float(x[i]) * 100, 2)] for i in idx]
    in_trials = [i for i in range(len(pairs)) if trial[i] > TOL and not structural[i]]
    only_random = [i for i in range(len(pairs)) if rand[i] > TOL and trial[i] <= TOL and not structural[i]]
    return {
        "event": ev.name,
        "contacts_on": {"contact_disabled": bool(m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT),
                        "self_collision_pairs": sum(SC.is_tag(m.pair(i).name, "selfcol") for i in range(m.npair)),
                        "implement_pairs": sum(SC.is_tag(m.pair(i).name, W.HELD) for i in range(m.npair))},
        "check_pairs": len(pairs), "structural_in_stand": [[gname(a), gname(b)] for (a, b), s in zip(pairs, structural)
                                                           if s],
        "trials": len(ev.techniques) * (rounds + 1),
        "in_trials": {"pairs": len(in_trials), "deepest_cm": round(float(max([trial[i] for i in in_trials] or [0])) * 100, 2),
                      "worst": worst(trial)},
        "random_poses": {"n": n_random, "pairs_only_there": len(only_random),
                         "deepest_cm": round(float(max([rand[i] for i in only_random] or [0])) * 100, 2),
                         "worst": worst(np.where(trial > TOL, 0.0, rand))},
        "limits_1ms": {k: round(v, 3) for k, v in lim.items()}, "fastest": fastest,
        "release": releases,
    }


def after_release(ev, stance: dict, plan: dict, early_s: float, free: bool, swing: bool = True,
                  at_head_m_s: float = 0.0) -> dict:
    """A trial of a technique (stance, plan: Technique.commands) let go early_s early (slow), in still air, with
    ThrowEvent.free_after_release = free: after the release the arm swings on (swing) or stops, and the implement may
    be sent at the robot's head (at_head_m_s: its speed then, towards the trunk's highest collision geom: the head).
    Returns the release and the landing, the implement's path (qpos per physics step from the release until it lands;
    the last: the landing step, whose ground contact is solved with the robot's contacts), the robot's contacts with
    it that push (steps per body) and the steps it overlaps the trunk without pushing (let go free)."""
    w = W.World(dataclasses.replace(ev, free_after_release=free))
    m = w.model
    rs = plan["release_s"] - early_s
    rows, qd = np.array(plan["rows"], float), np.array(plan["qd"], float)
    if not swing:
        after = int(rs / W.BODY.dt) + 2                                  # the rows after the release
        rows[after:], qd[after:] = rows[after], 0.0
    held = set(w.held)
    trunk = {g for g in w.robot_geoms if m.body(m.geom_bodyid[g]).name == "torso_link"}
    path, push, overlap = [], Counter(), [0]

    def on():
        d = w.data
        if w.out["release"] is None or w.out["landing"] is not None:
            return
        if at_head_m_s and not path:
            aim = d.geom_xpos[max(trunk, key=lambda g: d.geom_xpos[g][2])] - d.qpos[w.adr:w.adr + 3]
            d.qvel[w.dof:w.dof + 3] = at_head_m_s * aim / np.linalg.norm(aim)
            d.qvel[w.dof + 3:w.dof + 6] = 0.0
        path.append(d.qpos[w.adr:w.adr + 7].copy())
        for c in d.contact[:d.ncon]:
            g = c.geom2 if c.geom1 in held else c.geom1 if c.geom2 in held else None
            if g in w.robot_geoms:
                if c.efc_address >= 0:
                    push[m.body(m.geom_bodyid[g]).name] += 1
                elif g in trunk:
                    overlap[0] += 1
    w.on_step = on
    out = w.throw(rows, rs, TS.start(stance), np.zeros(3), qd=qd)
    return {"release": out["release"], "landing": out["landing"], "path": np.array(path), "push": dict(push),
            "overlap": overlap[0]}


def main():
    from core.episode import load_plugin
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("plugin")
    ap.add_argument("--rounds", type=int, default=MATCH_ROUNDS)
    ap.add_argument("--random", type=int, default=N_RANDOM)
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = audit(load_plugin(a.plugin).ev, a.rounds, a.random)
    text = json.dumps(rep, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
