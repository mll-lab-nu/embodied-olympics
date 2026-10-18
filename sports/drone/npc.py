"""The scripted pilot of the match format (seat race.NPC, "opponent"): an NPC flown inside the simulator, part of the
world like the scripted car of the racing sport. It knows the true course (gates, panels, this heat's shutter periods
and phases) and where the other drones are, flies the reference's racing line (builtin_players.Pilot with the truth)
through the platform's fly controller (flyskill.FlyController: a fly every 0.1 s, the controller's acro command every
20 ms, applied at once), at a pace set by the level, and keeps to traffic rules so that it is never the drone at
fault in a mid-air collision:

  start        it flies gate 1 in its start slot's half of the opening, 0.2 m off the centre (gusts push a drone
               0.375 m off into the frame); at L1 and L2 it
               leaves the start line 3 s / 1.5 s late (the player gets a clean start)
  separation   it never closes on another drone faster than 1 m/s within 2 m (the allowed closing speed grows by
               2 m/s per metre beyond that) and does not close at all inside 1.5 m: it slows down on its line
               (builtin_players.keep_clear)
  overtaking   (L2, L3) faster than a drone up to 6 m ahead on its line (within 0.6 m of it sideways), and more
               than 4 m before its next gate: it
               moves sideways (1.5 m/s) to the side away from that drone to pass it; at L1 it never overtakes
  yielding     a drone up to 4 m behind (any drone at L1 and L2, a faster one at L3): it moves sideways (1.2 m/s)
               away from the hall's centre to let it by; at L1 and L2 it also eases off to 0.75 x its speed
               (no sideways moves within 4 m of its next gate)
  braking      its speed profile brakes at most 7 m/s^2 (below the brake-test rule's 8)

Levels (the course level of the match, sport.toml [formats.match]): the planner's lateral acceleration and gate speed
scaled for 0.3 / 0.75 / 1.0 x the reference's cornering speed and a top speed of 5 / 10 / 25 m/s at L1 / L2 / L3. Deterministic (no randomness)."""
from __future__ import annotations

import math

import numpy as np

import builtin_players as bp
import flyskill
import race as R

PACE = {1: 0.3, 2: 0.75, 3: 1.0}
VMAX = {1: 5.0, 2: 10.0, 3: 25.0}       # m/s: its top speed on the straights
GIVE_START_S = {1: 3.0, 2: 1.5}          # L1, L2: it leaves the start line this long after the heat starts
PASS_AHEAD_M, PASS_GATE_M, PASS_V, PASS_PACE = 6.0, 4.0, 1.5, 0.75
YIELD_BEHIND_M, YIELD_V, YIELD_SLOW = 4.0, 1.2, 0.75
IN_LINE_M = 0.6                         # a drone this close to its line (sideways) is on its line


class ScriptedPilot:
    def __init__(self, level):
        self.level = int(level)
        self.pace = PACE[self.level]

    def start(self, world):
        """A new heat: a new pilot with this heat's true course, a new controller."""
        sp = world.spec(R.NPC)
        sp["race_timing"] = sp.pop("timing")
        truth = {"gates": [(g.center, g.normal) for g in world.gates],
                 "panels": [{"center": p.center, "dir": np.array([math.cos(p.yaw), math.sin(p.yaw), 0.0])}
                            for p in world.panels],
                 "shutters": [{"gate": s.gate.number, "amplitude": s.amplitude, "period": s.period, "phase": s.phase}
                              for s in world.shutters]}
        self.pilot = bp.Pilot(sp, bp.Reference.VMAX, truth)
        self.pilot.plan.A_LAT = bp.Planner.A_LAT * self.pace ** 2
        self.pilot.plan.V_GATE = bp.Planner.V_GATE * self.pace
        self.pilot.plan.vmax = self.pilot.vmax = VMAX[self.level]
        self.ctl = flyskill.FlyController(_skill_spec())
        self.next_k = 0
        lane, delay = bp.start_lane(world.slot_of[R.NPC], len(world.seats), exact=False)   # its slot's half, 0.2 m off
        self.pilot.plan.cross_off[1] = lane
        delay = max(delay, GIVE_START_S.get(self.level, 0.0))   # L1, L2: the player gets a clean start
        self.go_k = round(delay / R.DT)

    def control(self, world):
        me = world.crafts[R.NPC]
        k = world.tick
        st = me.status()
        st.update(step=k, heat=world.round_no, world="running", flight_over=me.done)
        if k >= self.next_k:
            self.next_k = k + round(bp.CADENCE / R.DT)
            v, yr = self.pilot.command(st, None)
            v = np.zeros(3) if k < self.go_k else self.traffic(world, me, np.asarray(v, float))
            c = bp.fly_cmd(v, yr)
            cmd = self.ctl.fly(c["vx"], c["vy"], c["vz"], c["yaw_rate"], c["duration"], st)
        elif k % 2 == 0:
            cmd = self.ctl.step(st)
        else:
            return
        if cmd and cmd.get("type") == "acro":
            me.act({x: cmd[x] for x in ("throttle", "rates", "duration")})

    def traffic(self, world, me, v):
        p, own = me.pos().copy(), me.vel().copy()
        others = [(o.pos().copy(), o.vel().copy()) for o in world.crafts.values() if o is not me and not o.done]
        out = v * bp.keep_clear(v, p, others)
        if self.pace < 1.0 and any(float((op - p) @ out) < 0 and float(np.linalg.norm(op - p)) < YIELD_BEHIND_M
                                   for op, _ in others):
            out = out * YIELD_SLOW                     # L1, L2: a drone close behind: ease off and let it by
        speed = float(np.linalg.norm(v))
        heading = v / speed if speed > 1e-6 else np.array([1.0, 0.0, 0.0])
        side = np.array([-heading[1], heading[0], 0.0])
        if float(np.linalg.norm(side)) < 1e-6:
            return out
        side /= float(np.linalg.norm(side))
        g = world.gates[me.passed % world.n]
        if -g.local(p)[0] <= PASS_GATE_M:
            return out                                 # near its next gate: no sideways moves
        for op, ov in others:
            d = op - p
            dist = float(np.linalg.norm(d))
            if dist < 1e-6:
                continue
            ahead = float(d @ heading) / dist
            o_speed = float(np.linalg.norm(ov))
            if float(np.linalg.norm(d - float(d @ heading) * heading)) > IN_LINE_M:
                continue                               # not on its line (e.g. the other gate-1 lane): no move
            if self.pace >= PASS_PACE and ahead > 0.7 and dist < PASS_AHEAD_M and speed > o_speed + 0.5:
                out += (-PASS_V if float(d @ side) > 0 else PASS_V) * side
            elif ahead < -0.5 and dist < YIELD_BEHIND_M and (o_speed > float(np.linalg.norm(own)) + 0.5
                                                              or self.pace < 1.0):
                centre = np.array([R.CENTRE[0], R.CENTRE[1], p[2]]) - p
                out += (-YIELD_V if float(centre @ side) > 0 else YIELD_V) * side
        return out


def _skill_spec():
    return {"vehicle": {**R.VEHICLE, "flight_controller": R.FC}, "race_timing": {"control_dt_s": R.DT}}
