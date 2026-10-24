"""The high level's skills (Agent as Athlete): what they take and how each is lowered to the low level's commands
(lowcmd.py; only those are logged, sport rule 3). Body actions, no results (P1): a throw is the ball's velocity at the
release, a swing the bat's contact time and place, a glove or a scoop a point for the glove's pocket.

  pitch(speed, elevation, azimuth)      the pitcher's throw from its hand (throwing.py)
  throw(entity, speed, elevation, azimuth)  a fielder's, standing: the hand's throw of the pitch (the legs held where
                                        they stand: it turns on its feet, no step; then back to walking), from the
                                        set position (robots.SET: the hands together, throwing.set_up; a ball in
                                        the glove goes to the hand there: hands.py)
  swing(t, height, y?)                  the sweet spot's contact at match time t (s), at height (m), y across the
                                        plate (m, + towards the batter) (batting.py)
  move(entity, x, y, face?, speed?)     walk there around the other robots (avoid.py), the upper body eased to the
                                        ready pose, once a motion under way has run (the batter-runner drops its bat)
  glove(entity, x, y, z)                the glove's pocket to a point in REACH_S (fielding.Reacher: the IK closed on
                                        the pelvis); scoop(entity, x, y): the pocket down to a ball on the ground
                                        in SCOOP_S, crouched (crouching first if standing: CROUCH_S; then the
                                        glove arm alone, the waist kept for balance)
  crouch(entity) / stand(entity)        down to a crouch and back up to the stance and the ready pose (fielding.py)
  square(entity)                        the scripted team's: its stopped runner's staggered feet squared by FALCON
                                        standing them (the legs held SQUARE_HOLD, then handed to FALCON: g1team swap);
                                        its next move or release of the legs hands them back to the runner (a move
                                        with walker "stand": FALCON walks it, its last metre to a scoop)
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
from match import FIELDING, LINEUP
from world import DT, SUB

MOVE_EASE_S = 0.8                           # s: a move's upper body back to the ready pose
SQUARE_HOLD = 20                            # control steps a square's legs are held before FALCON takes them

ENT = FIELDING + LINEUP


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
    if kind == "swing":
        b = match.game.batter
        if side != match.batting() or b is None:
            return {"type": "noop"}, {"not_done": "you have no batter at the plate now"}
        ent = LINEUP[b]
    else:
        ent = "pitcher" if kind == "pitch" else cmd["entity"]
    if ent not in match.roles_of(side):
        return {"type": "noop"}, {"not_done": f"{ent} is not your robot now"}
    i = match.robot_of(side, ent)
    if i is None:
        return {"type": "noop"}, {"not_done": f"{ent} is not on the field now"}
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
        if fielding.crouched(float(W.data.qpos[team.rigs[i].fqadr + 2])):
            return {"type": "noop"}, {"not_done": "crouched: stand first"}
        setup, start, n_up = throwing.set_up(team, i)         # as calibrated: from the set position (a fielder's
        table = throwing.TABLES["fielder" if setup else "hand"]   # set up first, the pitcher's there already)
        got, why = throwing.plan(cmd["speed"], cmd["elevation"], cmd["azimuth"], team.heading(i), match.k + n_up,
                                 arb, start, table)
        if why:
            return {"type": "noop"}, {"not_done": why}
        plan, n, cell = got
        low, *after = throwing.commands(team, i, {**plan, "now": start if setup else None})
        cmds = [*setup, {**low, "open": round(n * DT / SUB, 3)}, *after]
        info = {"release": {k: round(cell[k], 2) for k in ("speed", "elevation")}}
        cmds = [{**c, "entity": ent} for c in cmds]
        return (cmds[0] if len(cmds) == 1 else {"type": "batch", "cmds": cmds}), info
    if kind == "move":                      # the upper body eased back to a fielder's ready pose (walking twisted
        ready = R.READY[R.PITCHER]          # from a swing or a throw, the walking policy turns against its command)
        end = None if i in W.reacher.jobs else motion_end(team, i)   # a swing, pitch or throw runs to its end first
                                            # (a reach does not: the move takes over at once)
        if end is not None and cmd.get("at_once") and np.allclose(end[1], ready, atol=1e-6):
            end = None                      # the scripted team's: an ease to the ready pose under way (a move's) is
                                            # taken over at once (waiting for it, each move began up to 0.8 s late)
        start = {} if end is None else {"k0": end[0], "now": end[1]}
        q0 = np.asarray(start.get("now", now), float)
        goal = {"goal": [cmd["x"], cmd["y"], cmd["speed"]], "face": cmd.get("face"), "wait": False,
                "hold_face": bool(cmd.get("hold_face")) and cmd.get("face") is not None,
                "rows": fielding.ease(q0, ready, MOVE_EASE_S), **start}
        low = {**team.lower(i, goal), "entity": ent}
        if team.walker_on[i] == "stand" and arb.owner["legs"] == "walk" and end is None and \
                cmd.get("walker") != "stand":       # FALCON has the legs (the scripted team's square): the runner
            hold = {**team.lower(i, {"goal": None, "face": None, "wait": False, "rows": "hold",    # runner back first
                                     "legs": "hold"}), "entity": ent}
            return {"type": "batch", "cmds": [hold, {**team.release_legs(hold, match.k, "run"), "entity": ent},
                                              low]}, {}
        if W.bat_held(i) and match.stage == "play":                      # the swing finished, the bat dropped
            return {"type": "batch", "cmds": [{"type": "drop_bat", "entity": ent, "k0": start.get("k0", match.k)},
                                              low]}, {}
        return low, {}
    if kind in ("glove", "scoop"):         # the platform's reach (fielding.Reacher): closed on the pelvis as it moves
        if i in R.OFFENCE:
            return {"type": "noop"}, {"not_done": "a batting robot has no glove"}
        if kind == "glove":
            reach = {"type": "reach", "entity": ent, "x": cmd["x"], "y": cmd["y"], "z": cmd["z"], "s": fielding.REACH_S}
            return ({**reach, "face": cmd["face"]} if cmd.get("face") is not None else reach), {}
        at, me = np.array([cmd["x"], cmd["y"]], float), np.asarray(team.pos(i), float)
        at -= fielding.SCOOP_BEHIND * (at - me) / max(float(np.linalg.norm(at - me)), 1e-9)
        reach = {"type": "reach", "entity": ent, "x": float(at[0]), "y": float(at[1]), "z": fielding.SCOOP_Z,
                 "s": fielding.SCOOP_S}
        if fielding.crouched(float(W.data.qpos[team.rigs[i].fqadr + 2])):
            return reach, {}
        down = {**fielding.crouch(W.data.qpos[arb.qadr[:12]].tolist(), now, arb.lo, arb.hi), "entity": ent}
        return {"type": "batch", "cmds": [down, {**reach, "k0": match.k + len(down["q"])}]}, {}
    legs = W.data.qpos[arb.qadr[:12]].tolist()
    if kind == "square":
        if team.walker_on[i] != "run" or arb.owner["legs"] != "walk":
            return {"type": "noop"}, {"not_done": "its legs are not on the runner"}
        hold = {**team.lower(i, {"goal": None, "face": None, "wait": False, "rows": "hold", "legs": "hold"}),
                "entity": ent}
        return {"type": "batch", "cmds": [hold, {**team.release_legs(hold, match.k + SQUARE_HOLD, "stand"),
                                                 "entity": ent}]}, {}
    if kind == "crouch":
        return {**fielding.crouch(legs, now, arb.lo, arb.hi), "entity": ent}, {}
    if kind == "stand":
        cmds = fielding.stand(legs, now, arb.lo, arb.hi, arb.rig.policy.default, R.READY[R.role(i)], match.k)
        return {"type": "batch", "cmds": [{**c, "entity": ent} for c in cmds]}, {}
    raise Refused(f"unknown act {kind}")


def motion_end(team, i) -> tuple[int, np.ndarray] | None:
    """The control step robot i's planned upper-body motion under way (a swing's, a pitch's, a throw's, a reach's)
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


