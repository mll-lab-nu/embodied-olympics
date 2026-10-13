"""The high level's skills (Agent as Athlete): what they take and how each is lowered to the low level's commands
(lowcmd.py; only those are logged, sport rule 3). Body actions, no results (P1): a throw is the ball's velocity at the
release, a swing the bat's contact time and place, a glove or a scoop a point for the stick's pocket.

  pitch(speed, elevation, azimuth)      the pitcher's throw from its hand (throwing.py)
  throw(entity, speed, elevation, azimuth)  a fielder's, from where it holds the ball: the stick's sling (the ball in
                                        its head; the legs held where they stand: it turns on its feet, no step;
                                        then back to walking), or the hand's throw (each from the ready pose, eased
                                        back to it first if the arms are elsewhere: MOVE_EASE_S)
  swing(t, height, y?)                  the sweet spot's contact at match time t (s), at height (m), y across the
                                        plate (m, + towards the batter) (batting.py)
  move(entity, x, y, face?, speed?)     walk there around the other robots (avoid.py), the upper body eased to the
                                        ready pose, once a motion under way has run (the batter-runner drops its bat)
  glove(entity, x, y, z)                the stick's pocket to a point in REACH_S; scoop(entity, x, y): down to a
                                        ball on the ground in SCOOP_S (fielding.Reacher: the IK closed on the pelvis)
  crouch(entity) / stand(entity)        down to the ground and back up (fielding.py)
  align(stations)                       the fielders' stations from the next pitch on (match.Baseball.align)
"""
from __future__ import annotations

import numpy as np

import batting
import fielding
import robots as R
import skill_api as API
import throwing
from core.sport import Refused
from match import ROBOT
from world import DT, SUB

CARRY_EASE_S = 1.5                          # s: each stage of the stick's way up with the ball in its pocket (its
                                            # stop at the top must not outpull the net: under about 4 m/s^2)
READY_TOL = 0.05                            # rad: a throw's arms this near the ready pose start from where they are
MOVE_EASE_S = 0.8                           # s: a move's upper body back to the ready pose (its head's stop
                                            # slow enough for a ball in its pocket: hands.POCKET_N)

ENT = ("pitcher", "fielder1", "fielder2", "fielder3", "batter")


def schema(entities) -> dict:
    """The high level's acts for a seat commanding `entities`: every contract's request (skill_api.CONTRACTS, the
    single source; the same acts batting and fielding: one for a robot you do not have now is not done, lower()),
    with the robot's role for the acts of one robot."""
    ents = list(entities)
    ent = {"type": "enum", "values": ents, "default": ents[0], "doc": "which of your robots (its role)"}
    return {a: {**({} if a in API.ENTITY_FREE else {"entity": ent}), **c.request_schema()[a]}
            for a, c in API.CONTRACTS.items()}


def lower(match, side, cmd, prepared=None) -> tuple[dict, dict]:
    """Side's act as one low-level command (a batch of them if it takes several), or a noop and why not."""
    kind = cmd["type"]
    if kind == "align":
        return {"type": "align", "stations": cmd["stations"]}, {}
    ent = "batter" if kind == "swing" else "pitcher" if kind == "pitch" else cmd["entity"]
    if ent not in match.roles_of(side):
        return {"type": "noop"}, {"not_done": f"{ent} is not your robot now"}
    i = ROBOT[ent]
    W, team = match.W, match.W.team
    arb = team.arbs[i]
    now = arb.target()[12:29]
    if kind == "swing":
        if not batting.GRID:
            return {"type": "noop"}, {"not_done": "no calibrated swing"}
        plan = batting.plan(cmd["t"], cmd["height"], cmd.get("y", 0.0), arb, now)
        if plan["k0"] <= match.k:
            return {"type": "noop"}, {"not_done": "too late: the swing takes "
                                                  f"{(match.k - plan['k0']) * DT:.2f} s more than there is"}
        return {"type": "batch", "cmds": [{**c, "entity": ent} for c in batting.commands(team, i, plan)]}, {}
    if kind in ("pitch", "throw"):
        held = W.hands.holder
        if held is None or held[0] != i or kind == "pitch" and held[1] != "hand":
            why = "the robot does not hold the ball" + (" in its hand" if kind == "pitch" else "")
            return {"type": "noop"}, {"not_done": why}
        ready = np.asarray(R.READY[R.PITCHER], float)  # as calibrated: from the ready pose (eased back to it first)
        up = None if np.abs(now - ready).max() <= READY_TOL else fielding.ease(now, ready, MOVE_EASE_S)
        k = match.k if up is None else match.k + len(up) - 1
        got, why = throwing.plan(cmd["speed"], cmd["elevation"], cmd["azimuth"], team.heading(i), k, arb,
                                 now if up is None else ready, throwing.TABLES[held[1]])
        if why:
            return {"type": "noop"}, {"not_done": why}
        plan, n, cell = got
        low, *after = throwing.commands(team, i, {**plan, "now": None if up is None else ready})
        cmds = [{**low, "open": round(n * DT / SUB, 3)}, *after]
        if up is not None:
            cmds.insert(0, team.lower(i, {"goal": None, "face": None, "wait": False, "rows": up}))
        info = {"release": {k: round(cell[k], 2) for k in ("speed", "elevation")}}
        cmds = [{**c, "entity": ent} for c in cmds]
        return (cmds[0] if len(cmds) == 1 else {"type": "batch", "cmds": cmds}), info
    if kind == "move":                      # the upper body eased back to a fielder's ready pose (walking twisted
        ready = R.READY[R.PITCHER]          # from a swing or a throw, the walking policy turns against its command)
        end = None if i in W.reacher.jobs else motion_end(team, i)   # a swing, throw or sling runs to its end first
                                            # (a reach does not: the move takes over at once)
        start = {} if end is None else {"k0": end[0], "now": end[1]}
        q0 = np.asarray(start.get("now", now), float)
        goal = {"goal": [cmd["x"], cmd["y"], cmd["speed"]], "face": cmd.get("face"), "wait": False,
                "rows": fielding.ease(q0, ready, MOVE_EASE_S), **start}
        if W.hands.holder == (i, "glove") and np.abs(q0 - ready).max() > READY_TOL:
            # the ball in the stick held out: up to the ready pose standing, lifted first (fielding.lift_rows), then
            # the walk (walking with the stick out shakes the ball out of its pocket)
            goal["rows"] = fielding.carry_rows(W.reacher, team, W.data, i, q0, ready, CARRY_EASE_S)
            k_up = start.get("k0", match.k) + len(goal["rows"]) - 1
            up = {**team.lower(i, {**goal, "goal": None, "face": None}), "entity": ent}
            go = {**team.lower(i, {**goal, "rows": "hold", "k0": k_up, "now": ready}), "entity": ent}
            return {"type": "batch", "cmds": [up, go]}, {}
        low = {**team.lower(i, goal), "entity": ent}
        if i == R.BATTER and W.bat_held() and match.stage == "play":     # the swing finished, the bat dropped
            return {"type": "batch", "cmds": [{"type": "drop_bat", "entity": ent, "k0": start.get("k0", match.k)},
                                              low]}, {}
        return low, {}
    if kind in ("glove", "scoop"):         # the platform's reach (fielding.Reacher): closed on the pelvis as it moves
        if i == R.BATTER:
            return {"type": "noop"}, {"not_done": "the batter has no stick"}
        z, seconds = (cmd["z"], fielding.REACH_S) if kind == "glove" else (fielding.SCOOP_Z, fielding.SCOOP_S)
        return {"type": "reach", "entity": ent, "x": cmd["x"], "y": cmd["y"], "z": z, "s": seconds}, {}
    legs = W.data.qpos[arb.qadr[:12]].tolist()
    if kind == "crouch":
        return {**fielding.crouch(legs, now, arb.lo, arb.hi), "entity": ent}, {}
    if kind == "stand":
        cmds = fielding.stand(legs, now, arb.lo, arb.hi, R.STANCE, R.READY[R.role(i)], match.k)
        return {"type": "batch", "cmds": [{**c, "entity": ent} for c in cmds]}, {}
    raise Refused(f"unknown act {kind}")


def motion_end(team, i) -> tuple[int, np.ndarray] | None:
    """The control step robot i's planned upper-body motion under way (a swing's, a throw's, a sling's, a reach's)
    ends and its 17 waist and arm targets then, or None."""
    arb = team.arbs[i]
    plans = {g: arb.plans.get(g) for g in ("waist", "arms") if arb.owner[g] == "plan"}
    left = max((len(P["Q"]) - P["i"] for P in plans.values() if P is not None), default=0)
    if left <= 0:
        return None
    q = arb.target()[12:29].copy()
    for g, P in plans.items():
        if P is not None:
            q[np.asarray(arb.GROUPS[g]) - 12] = P["Q"][-1]
    return team.k + left, q


