"""The scripted pair of the single format (levels 1-3): two robots that read the ball's true state (they are part of
the world) and play it through the same planner as the players' high level (plan.py). A level is how late they react,
how well they judge the ball (read_m: their reading of its position, 4 x that of its velocity per second) and the wind
(wind_m_s: off by about that for the match), how far off they aim, how many touches they play (touches: a beginner
plays every ball straight back over; L2 and L3 pass to the partner, who attacks) and whether they serve at the
receiver that has returned their services worse (target: L2, L3).

They receive with a block (a still straight arm, its wrist on its stop: plan.py), its normal for a pass to the
partner's spot SET or, a level of one touch, back over the net (tactics.Flight.block_aim), standing where the arm meets
the ball (plan.block_plan); while none can be made, the robot walks to where it would stand and looks again. They serve
with two hands, as players do (a recipe of serves.json: servefit.py): the server turns to aim it, then its left palm
tosses the ball (aimed by the toss's previews on the world's copy) while its right arm winds up and strikes it near the
top of its flight; they attack with the strokes of the library (strokes.py): the attacker walks to where a stroke meets
the pass, aimed into the other
half, and once it stands picks of the strokes whose contact the ball's path meets in time the one the model sends
nearest the aim; a stroke is made only once its preview with the ball (the world's copy) sends it in. Every level aims
its next service by half its last one's landing error. The partner keeps GIVE out of the hitter's way. The levels are set so that simple
players lose to each and L2, L3 beat L1 (docs/screening/beachvolleyball.md)."""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import numpy as np

import plan as P
import strokes as S
import tactics as T
from core.rng import stream
from court import ANTENNA_Y, HALF_L, HALF_W, NET_TOP, SERVICE_APEX, SERVICE_LINE
from referee import in_service_flight
from tactics import COLS, Flight

SETTLE = 50                    # control steps from a placement to the server's first move (the robots settle)
RUNNER = False                 # the pair runs with the platform's running policy (world.py World.give: runner/) in place
                               # of FALCON; off until the levels are set again with it (Team(..., runner=True) for one)

# L1, a beginner: slow (1.0 s), misjudges the ball (3 cm) and the wind, aims loose, serves high, short and in the
# middle, plays every ball straight back. target: serves at the receiver that returns them worse.
LEVELS = {1: {"react": 100, "aim_m": 3.0, "touches": 1, "read_m": 0.03, "wind_m_s": 1.0, "serve_x": (3.6, 4.6),
              "serve_y": 0.6, "serve_aim_m": 0.3, "serve_high": 0.6},
          2: {"react": 15, "aim_m": 1.2, "touches": 2, "read_m": 0.02, "wind_m_s": 0.5, "serve_x": (3.6, 5.6),
              "serve_y": 1.8, "serve_aim_m": 0.8, "serve_high": 0.3, "target": True},
          3: {"react": 15, "aim_m": 0.6, "touches": 2, "read_m": 0.0, "wind_m_s": 0.2, "serve_x": (3.6, 5.6),
              "serve_y": 2.3, "serve_aim_m": 0.6, "serve_high": 0.2, "target": True}}
                                                       # (lengths: 2 x those of the 6 x 3.05 m court they were set on)
COURT = (HALF_L, HALF_W, NET_TOP, ANTENNA_Y, SERVICE_LINE)
SET = (1.8, 0.0)                                       # where the pass goes (x from the net, y): the attack is made there
DEFEND = 4.0                                           # m off the net: where the pair waits after its attack
GIVE = 0.8                                             # m: the partner keeps at least this far from where the hitter
                                                       # stands (two robots after one ball meet arm to arm)
RISE = 0.8                                             # m: a block's pass rises at least this above the contact
SERVE_TURN = 0.7                                       # rad: the server turns at most this far off facing the net
SERVE_TRIES = 4                                        # recipes (their tosses aimed) tried at one heading
SERVE_TURN_TOL = 0.1                                   # rad: a recipe tried at the heading turned to if aimed within
SERVE_AFTER = 10                                       # control steps a service's preview watches after its contact
GAP = 0.04                                             # m: a stroke meets the ball whose centre passes this close
                                                       # (across) to its contact's
PREVIEWS = 6                                           # strokes previewed for one hit
TOSS_TRIES = 4                                         # a service's toss aimed by its preview's released ball
SEARCH = 8                                             # a stroke's timing made up by its previews' balls; a
                                                       # service's toss aimed again (BALL_SCATTER)
BALL_SCATTER = 0.015                                   # m: how far a service's toss is aimed off the recipe's ball
DELAYS = np.arange(-0.03, 0.0301, 0.002)               # s: a stroke's timing tried against the ball along its preview
MARGIN = (0.15, 0.1)                                   # m: in the pair's model a ball lands this far inside the lines
                                                       # and passes this far above the net (and the service's 4 m)
NET_CLEAR = 0.45                                       # m: no stroke from a pelvis closer to the net
BEST_AZ = np.radians((30.0, 50.0, 70.0))               # the upper bound's blocks (tech "late"): the arm this far
                                                       # outwards of the heading,
BEST_AZ_COST = 0.05                                    # m a stance's rank loses per rad of it (the arm far out leans
                                                       # the robot more);
BEST_TRIES = 6                                         # the nearest stances previewed;
BEST_FIX = (0.4, 0.25)                                 # s before the contact: the arm planned again (and at "late");
BEST_ITERS = 200                                       # rounds of its arm's posture (plan.block_arm; the levels' 60);
BEST_AIM = 2                                           # times its walk's goal is moved by where a preview stops it;
BEST_PREVIEWS = 2                                      # times its arm is planned again on a preview's trunk;
BEST_TILT, BEST_WAIST = math.radians(5.0), 0.35        # rad: a trunk leaning more is turned back by the waist (its roll
                                                       # and pitch at most this far)


class Team:
    def __init__(self, match, robots, level, runner=None):
        self.m, self.robots, self.tech = match, robots, LEVELS[level]
        if RUNNER if runner is None else runner:         # (before the robots' placement: their policy starts fresh)
            for i in robots:
                match.W.give(i, "runner")
        self.g = stream(match.cfg, f"scripted/{level}")
        wind = match.W.wind[:2] + self.g.normal(0, self.tech["wind_m_s"], 2)   # its reading of the wind
        self.flight = Flight(match.W.spec["ball"] | {"air_density_kg_m3": match.W.spec["air_density_kg_m3"]}, wind)
        self.stand = match.robot_spec["walking"]["stand_trunk_m"]
        self.misses, self.served_to = {}, None   # the receivers' services not returned (the serves won), whose
        self.serve_err, self.aimed = {}, None    # half -> our services' landing (x, y) past their aim (half the
        self.new_rally()                         # error more after each)

    def new_rally(self):
        self.watch(over=True)
        p = self.m.points[-1] if self.m.points else None         # our service won the last point: its receiver
        if p and self.served_to is not None and p["server"] in self.robots and p["winner"] == self.m.team[p["server"]]:
            self.misses[self.served_to] = self.misses.get(self.served_to, 0) + 1   # did not return it
        self.served_to = None
        self.ch = self.m.channels                                # robot -> (placement, channels): plan.channels
        self.planned, self.wait, self.block = None, int(self.tech["react"]), None
        self.serving, self.attack = None, None                   # the service's plan and step; the attack's plan
        self.aimed, self.seen = None, None                       # (half, aim) of our service in flight, its flight
                                                                 # seen (last state)

    def act(self):
        m = self.m
        r, b = m.rally, m.W.ball
        if not r.served:                                 # the service is the server's own timing, not a reaction
            if m.server in self.robots:
                self.serve()
            return
        self.watch()
        if self.attack and self.strike():                # an attack's stroke once its robot stands
            return
        self.wait -= 1
        if self.wait > 0:
            return
        self.wait = int(self.tech["react"])
        h = m.side_of_robot(self.robots[0])
        hits = r.hits if r.owner == h else 0
        if hits >= 3:
            return
        e = self.tech["read_m"]                                  # how far off it judges the ball (per look)
        ball = (b.p + self.g.normal(0, e, 3), b.v + self.g.normal(0, 4 * e, 3))
        path = self.flight.path(*ball)
        nxt = hits + 1 if r.owner == h else 1
        if not self.coming(path, h):                     # going (or gone) to the other half: not ours to play
            if self.planned != "defend" and r.last_side == h:
                self.planned, self.attack = "defend", None
                self.defend(h)
            return
        last = r.last.get("robot") if r.owner == h and r.last else None
        if self.role(nxt) == 3 and nxt > 1:
            self.plan_attack(path, h, last, ball)
        else:
            self.plan_block(path, h, nxt, last)

    # ------------------------------------------------------------------ receiving: a block
    def plan_block(self, path, h, nxt, last):
        """Our block of this touch (a pass to SET, or back over for a level of one touch): the robot whose stance is
        nearer makes it (move and hit, all or none); none can be made: the nearer walks there and looks again. The
        upper bound (tech "late") blocks its own way (block_best)."""
        if self.tech.get("late") is not None:
            return self.block_best(path, h, nxt, last)
        chase = None
        for arm in ("right", "left"):
            plan = P.block_plan(self.m.body, self.flight, path, h, arm, (h * SET[0], SET[1]), COURT[:4], self.stand,
                                self.role(nxt) == 3, RISE)
            if plan is None or plan[0] < 0.3:
                continue
            t, centre, n, stand, yaw = plan
            who = self.pick(nxt, stand, last)
            key = (who, nxt, round(centre[0], 1), round(centre[1], 1))
            if key == self.planned:
                return
            steps = [{"type": "move", "x": float(stand[0]), "y": float(stand[1]), "yaw": yaw},
                     {"type": "hit", "in_s": t, "arm": arm, "p": list(centre), "n": list(n), "speed": 0.0}]
            chase = chase or (who, steps[0])
            if self.together(who, steps):
                break
        else:
            if chase and not (isinstance(self.planned, tuple) and self.planned[1] == nxt):
                self.intent(*chase)
            return
        self.planned = key
        self.block = {"who": who, "arm": arm, "k_c": self.m.k + int(round(t * P.RATE)), "stand": stand, "yaw": yaw,
                      "p": centre, "n": n}                  # (the block under way: b9.py's diagnostics)
        other = next(i for i in self.robots if i != who)
        spot = self.clear_of(np.array((h * (SET[0] + 0.5), SET[1]) if self.role(nxt) == 1 else
                                      (h * DEFEND, -math.copysign(1.0, centre[1] or 1))), stand, h)
        self.intent(other, {"type": "move", "x": spot[0], "y": spot[1], "yaw": 0.0 if h < 0 else math.pi})

    def block_best(self, path, h, nxt, last):
        """The upper bound's block (b9.py BEST; the true ball): once a touch, of the stances (either arm, BEST_AZ
        outwards of the heading) the BEST_TRIES nearest a robot are previewed (the robot walking there, its own walker
        on its solo world, until the contact), planned again for the trunk's height the preview has then, its goal
        moved BEST_AIM times by where the preview stops it; the one it gets nearest to is made: the robot walks there
        and its arm moves into the block on the preview's trunk (its lean) where its straight arm meets the ball's
        path, planned again on its previews' trunks (aimed_block); then the arm is planned again on the trunk the
        robot will have at the contact (World.ahead) BEST_FIX and `late` s before it (fix_block)."""
        m, W = self.m, self.m.W
        b = self.block
        if b is not None and b["nxt"] == nxt:
            return self.fix_block(b)

        def plan(arm, az, stand_trunk):
            got = P.block_plan(m.body, self.flight, path, h, arm, (h * SET[0], SET[1]), COURT[:4], stand_trunk,
                               self.role(nxt) == 3, RISE, az, BEST_ITERS)
            return None if got is None or got[0] < 0.3 else got

        def walk(i, stand, yaw):
            return {"type": "walk_plan", "goal": [float(stand[0]), float(stand[1]), W.walking[i]["vx_max_m_s"]],
                    "face": yaw, "hold_face": True}
        cands = []
        for arm in ("right", "left"):
            for az in BEST_AZ:
                got = plan(arm, az, self.stand)
                for i in ([] if got is None else [self.pick(nxt, got[3], last)] if nxt > 1 else self.robots):
                    cands.append((math.hypot(*(np.array(self.pos(i)) - got[3])), i, arm, az, got))
        best = None
        cands.sort(key=lambda c: c[0] + BEST_AZ_COST * c[3])
        for _, i, arm, az, (t, _, _, stand, yaw) in cands[:BEST_TRIES]:
            tp, tR, v = W.preview(i, walk(i, stand, yaw), int(round(t * P.RATE)))["trunk"]
            got = plan(arm, az, float(tp[2]))                  # (the trunk's height the runner has then)
            if got is None:
                continue
            t, centre, n, stand, yaw = got
            goal = np.asarray(stand, float)
            for _ in range(BEST_AIM):                          # its goal moved by where the preview stops it
                goal = goal + stand - tp[:2]
                tp, tR, v = W.preview(i, walk(i, goal, yaw), int(round(t * P.RATE)))["trunk"]
            st = W.robot_state(i)

            def rows_of(t_, q, arms=st["arm_targets"], arm=arm):
                return P.block_rows(m.body, arms, t_, arm, q)
            aim = self.aimed_block(i, arm, n, (tp, tR), [x for x in path if abs(x[0] - t) <= 0.15],
                                   [walk(i, goal, yaw)], rows_of, st, v)
            miss = math.hypot(tp[0] - stand[0], tp[1] - stand[1])
            key = miss + (aim[3] if aim is not None else 9.0)
            if best is None or key < best[0]:
                best = (key, i, arm, az, got, goal, aim, miss)
            if aim is not None and aim[3] < 0.02:
                break
        if best is None:
            return
        _, who, arm, az, (t, centre, n, stand, yaw), goal, aim, miss = best
        st, cmd, off, why = W.robot_state(who), None, None, "the arm cannot meet the ball (a block)"
        if aim is not None:
            (cmd, t, n, off), why = aim, None
        W.command(who, walk(who, goal, yaw))
        if cmd is not None:
            W.command(who, cmd)
        self.planned = (who, nxt)
        self.block = {"who": who, "arm": arm, "k_c": m.k + int(round(t * P.RATE)), "stand": stand, "yaw": yaw,
                      "p": centre, "n": n, "nxt": nxt, "fixed": set(), "why": why, "az": round(math.degrees(az)),
                      "miss": round(miss, 3), "off": off}
        other = next(i for i in self.robots if i != who)
        spot = self.clear_of(np.array((h * (SET[0] + 0.5), SET[1]) if self.role(nxt) == 1 else
                                      (h * DEFEND, -math.copysign(1.0, centre[1] or 1))), stand, h)
        self.intent(other, {"type": "move", "x": spot[0], "y": spot[1], "yaw": 0.0 if h < 0 else math.pi})

    def fix_block(self, b):
        """The block's arm planned again on the trunk its robot will have at the contact (World.ahead: its solo world as
        it goes; plan.block_meet: a normal near the planned one whose straight arm meets the ball's path, still a
        pass), once at each of BEST_FIX and `late` s before the contact."""
        m, W = self.m, self.m.W
        left = b["k_c"] - m.k
        due = [f for f in (*BEST_FIX, self.tech["late"]) if f not in b["fixed"] and left <= f * P.RATE + 0.5]
        if not due or left < 2:
            return
        b["fixed"].update(due)
        st, now = W.ahead(b["who"], left), W.robot_state(b["who"])
        trunk = P.torso_frame(st, [st["x"], st["y"], st["z"], st["yaw"]])
        ball = W.ball
        path = [x for x in self.flight.path(ball.p, ball.v, t_max=left / P.RATE + 0.3, dt=0.005)
                if x[0] >= max(0.04, left / P.RATE - 0.12)]
        got = self.aimed_block(b["who"], b["arm"], b["n"], trunk, path, [],
                               lambda t, q: P.block_fix(m.body, now["arm_targets"], t, b["arm"], q), now,
                               (st["vx"], st["vy"]))
        why = "no normal near the planned one meets the ball and passes" if got is None else None
        if got is not None:                                   # the contact where the arm meets the ball
            cmd, t, b["n"], b["off"] = got
            b["k_c"] = m.k + int(round(t * P.RATE))
            W.command(b["who"], cmd)
        b.setdefault("fixes", []).append((left, why))

    def aimed_block(self, who, arm, n, trunk, path, before, rows_of, now, v=(0.0, 0.0)):
        """A block's arm on `trunk` (the trunk at the contact): where its straight arm meets the ball on `path`
        (plan.block_meet, a normal near n), its rows (rows_of(the time, the arm's angles): from the robot's state now),
        previewed (World.preview: the commands `before`, then them, until the contact) and planned again on the trunk
        the preview has then (the arm's swing moves the robot), BEST_PREVIEWS times: the one whose palm's centre in the
        preview is nearest its plan's (across the normal): (its command, the time, the normal, that miss in m) or
        None. v: the trunk's horizontal velocity then (the palm moves with it: the ball's rebound). A trunk leaning
        more than BEST_TILT is turned back upright by the waist's roll and pitch (with_waist)."""
        m, W = self.m, self.m.W
        h, side, best = m.side_of_robot(who), 0 if arm == "left" else 1, None
        waist = np.asarray(now["joints"][P.WAIST_YAW:P.WAIST_YAW + 3], float)
        for _ in range(BEST_PREVIEWS + 1):
            tp, tR = (np.asarray(x, float) for x in trunk)
            z = tR[:, 2]
            lean = math.acos(max(-1.0, min(1.0, float(z[2]))))
            if lean > BEST_TILT:                              # the waist turns the trunk upright (its roll, pitch)
                axis = tR.T @ np.cross(z, [0.0, 0.0, 1.0]) / math.sin(lean)
                turn = np.clip(waist[1:] + lean * axis[:2], -BEST_WAIST, BEST_WAIST) - waist[1:]
                waist = waist + np.r_[0.0, turn]
                tR = tR @ P.axis_mat((1.0, 0.0, 0.0), turn[0]) @ P.axis_mat((0.0, 1.0, 0.0), turn[1])
            got = P.block_meet(m.body, self.flight, now["arm_targets"], arm, n, (tp, tR), path, h,
                               (h * SET[0], SET[1]), COURT[:4], RISE, BEST_ITERS, np.r_[v[:2], 0.0])
            rows = None if got is None else rows_of(got[0], got[1])
            if rows is None:
                break
            t, q, n2 = got
            cmd = self.with_waist(who, dict(P.block_cmd(m.body, now, rows, arm), k0=W.k + 1), now, waist, t)
            seen = W.preview(who, before + [cmd], int(round(t * P.RATE)))
            err = m.body.fk(tp, tR, arm, q)[0] - seen["palms"][side][0]
            err = float(np.linalg.norm(err - (err @ n2) * n2))
            if best is None or err < best[3]:
                best = (cmd, t, n2, round(err, 4))
            if err < 0.005:
                break
            trunk, v = seen["trunk"][:2], seen["trunk"][2]
        return best

    def with_waist(self, who, cmd, now, waist, t):
        """An arm command (block_cmd) with the waist going to angles `waist` too (a minimum-jerk move done 0.1 s before
        the contact, t s on, at the body's servo gains), or as it is if the waist stays."""
        w0 = np.asarray(now["joints"][P.WAIST_YAW:P.WAIST_YAW + 3], float)
        if np.allclose(waist, w0, atol=1e-3):
            return cmd
        arb, n = self.m.W.arbs[who], len(cmd["q"])
        k_b = max(1, int(round((t - 0.1) * P.RATE)))
        rows = np.array([w0 + P.minjerk(min(1.0, k / k_b)) * (waist - w0) for k in range(1, n + 1)])
        qd = np.diff(np.vstack([w0, rows]), axis=0) * P.RATE
        ix = slice(P.WAIST_YAW, P.WAIST_YAW + 3)
        return {**cmd, "groups": ["waist", "arms"], "q": np.c_[rows, cmd["q"]].round(4).tolist(),
                "qd": np.c_[qd, cmd["qd"]].round(4).tolist(), "kp": np.r_[arb.servo_kp[ix], cmd["kp"]].tolist(),
                "kd": np.r_[arb.servo_kd[ix], cmd["kd"]].tolist(), "tau": np.c_[np.zeros((n, 3)), cmd["tau"]].tolist()}

    # ------------------------------------------------------------------ attacking: a stroke
    def plan_attack(self, path, h, last, ball):
        """Our attack: where the hitter (not the robot of the last touch) stands for a stroke that meets the pass and
        sends it at our aim in the other half (aim_stroke), the walk there; the stroke itself once it stands
        (strike)."""
        who = next(i for i in self.robots if i != last) if last in self.robots else self.robots[0]
        if self.attack and self.attack["who"] == who:
            return
        target = self.target(h)
        got = self.aim_stroke(who, path, h, target)
        if got is None:
            return
        stand, yaw = got
        self.planned = ("attack", who)
        self.attack = {"who": who, "h": h, "target": target, "stand": stand, "yaw": yaw}
        self.intent(who, {"type": "move", "x": float(stand[0]), "y": float(stand[1]), "yaw": yaw})
        other = next(i for i in self.robots if i != who)
        spot = self.clear_of(np.array((h * DEFEND, -math.copysign(1.0, stand[1] or 1))), stand, h)
        self.intent(other, {"type": "move", "x": spot[0], "y": spot[1], "yaw": 0.0 if h < 0 else math.pi})

    def aim_stroke(self, i, path, h, target):
        """(where to stand, the heading) for robot i's stroke at a ball on `path` (tactics.attack_aim): the robot can
        walk there in time (about: its walk, the library's windup, HOLD_MIN and LEAD before the contact) and stands no
        nearer the net than NET_CLEAR on our half; its ball crosses into the other half (over); or None."""
        st, lib = self.m.W.robot_state(i), P.library()
        tab = lib.table("arbiter", "right")
        lead = (tab[:, COLS["k"]] + lib.n_windup + P.HOLD_MIN + P.LEAD) / P.RATE

        def can(rows, t, stand):
            walk = np.hypot(stand[:, 0] - st["x"], stand[:, 1] - st["y"]) / 0.5 + 0.6
            return (t > walk + lead[rows]) & (h * stand[:, 0] > NET_CLEAR)
        got = T.attack_aim(self.flight, tab, path, target, self.over(h), can)
        return None if got is None else got[1:]

    def strike(self) -> bool:
        """The attack's stroke (stroke), once its robot stands at its stance; whether the attack is over (made, or the
        ball past)."""
        a, b = self.attack, self.m.W.ball
        st = self.m.W.robot_state(a["who"])
        if math.hypot(st["x"] - a["stand"][0], st["y"] - a["stand"][1]) > 0.08 or math.hypot(st["vx"], st["vy"]) > 0.1 \
                or self.m.k % 3:                                  # (a look every 30 ms)
            return False
        got = self.stroke(a["who"], self.flight.path(b.p, b.v), a["target"], self.over(a["h"]), P.LEAD,
                          (b.p.copy(), b.v.copy()))
        if got is None:
            return False
        self.attack = None
        return self.together(a["who"], [{"type": "stroke", "q": got[0], "qd": got[1]}])

    def stroke(self, i, path, target, judge, start: int, ball):
        """Robot i's stroke of its right arm at a ball on path (Flight.path, the time from now) whose rows start
        `start` control steps from now (the ball for the previews: ball): of the library's contacts (the robot as it
        stands then) the path meets (tactics.meeting, GAP) in time (the windup within the planner's share of the
        joints' speeds, HOLD_MIN), those whose ball the model sends in (judge) first, then the rest, nearest target
        first, a stroke at most once, timed (timed). Its rows (q, qd), or None."""
        W, lib = self.m.W, P.library()
        st = W.ahead(i, start)
        arms = np.asarray(st["arm_targets"], float)
        tab, vmax = lib.table("arbiter", "right"), self.m.body.vmax
        rows, t, B, vo = T.meeting(self.flight, tab, np.array([st["x"], st["y"], st["yaw"]]), path, GAP)
        var, k = tab[rows, COLS["variant"]].astype(int), tab[rows, COLS["k"]].astype(int)
        n_w = np.array([S.windup_steps(lib.params[v], arms, "right", vmax, P.STROKE_SHARE) for v in var])
        hold = np.floor(t * P.RATE) - start - n_w - k                          # the contact's step from the rows'
        land, top, cross = self.flight.fly(B, vo)
        ok = np.flatnonzero(hold >= P.HOLD_MIN - DELAYS[0] * P.RATE)
        order = ok[np.lexsort((np.hypot(*(land[ok, :2] - target).T), ~judge(land[ok], top[ok], cross[ok])))]
        tried = set()
        for j in order:
            if var[j] in tried or len(tried) >= PREVIEWS:
                continue
            tried.add(var[j])
            got = self.timed(i, path, target, judge, lambda q, qd: [dict(P.stroke_cmd(q, qd), k0=W.k + start)], ball,
                             var[j], "right", arms, n_w[j], hold[j], k[j])
            if got:
                return got
        return None

    def timed(self, i, path, target, judge, make, ball, v, side, arms, n_w, hold, k):
        """Stroke v by arm `side` (its windup n_w steps from the arms then, hold steps held, its contact k steps into
        it; make(q, qd) -> the commands that carry its rows, from now) timed to the ball on path: previewed on the
        world's copy without the ball (within the limits: plan.fits), its palm's track; the ball's contact along it
        (strokes.along) for each delay of DELAYS; the delay whose ball the model sends nearest target among those
        judge passes, previewed with the ball; the model made up by the preview's ball, SEARCH times. Its rows (q, qd)
        once a preview's ball goes in, else None."""
        W, lib, vmax = self.m.W, P.library(), self.m.body.vmax
        Q, QD = S.rows(lib.params[v], arms, side, int(n_w), int(hold), 0.0, vmax)
        cmds = make(Q, QD)
        K = int(cmds[-1].get("k0", W.k) - W.k + n_w + hold + k)               # the contact's step from now
        palm = {"left": 0, "right": 1}[side]
        seen = W.preview(i, cmds, K + 8, track=(palm, K - 8, K + 8))         # (no ball: no impulse)
        if not P.fits(seen):
            return None
        fine = [(q + path[0][0], p, u) for q, p, u in self.flight.path(path[0][1], path[0][2], dt=0.001,
                                                                       t_max=K / P.RATE + 0.1 - path[0][0])]
        tc, pc, vc = S.along(seen["track"], fine, self.flight.r, self.flight.e, self.flight.m, DELAYS)
        met = np.flatnonzero(np.isfinite(tc))
        bias, tried = np.zeros(3), set()
        for _ in range(SEARCH):                                            # the delay: the model, made up by what
            land, top, cross = self.flight.fly(pc[met], vc[met] + bias)       # the previews' balls did
            score = np.hypot(*(land[:, :2] - target).T) + 100.0 * ~judge(land, top, cross) + 50.0 * np.abs(DELAYS[met])
            left = [x for x in met[np.argsort(score)] if x not in tried]
            if not left:
                break
            tried.add(left[0])
            d = DELAYS[left[0]]
            steps = int(math.floor(d * P.RATE + 1e-9))
            if hold + steps < P.HOLD_MIN:
                break
            Q, QD = S.rows(lib.params[v], arms, side, int(n_w), int(hold) + steps, d - steps / P.RATE, vmax)
            touch = next((x for x in W.preview(i, make(Q, QD), K + steps + 6, ball=ball)["ball"]
                          if x[1]["kind"] == "touch"), None)
            if touch is None or touch[1]["part"] != "palm":
                continue
            if judge(*self.flight.fly(touch[2], touch[3][None]))[0]:
                return Q, QD
            bias = touch[3] - vc[left[0]]
        return None

    # ------------------------------------------------------------------ serving
    def serve(self):
        """Our service, step by step: the robots settle; the server turns to aim a recipe (serve_plan); then its
        two-hand service by the recipes aimed from that heading (serve_stroke), the first whose preview's ball is a
        legal service; none: another heading (the recipes tried left out)."""
        m = self.m
        i = m.server
        st = m.W.robot_state(i)
        if self.serving is None:                                  # (the robots settle on their feet after a placement)
            self.serving = {"step": "settle", "until": m.k + SETTLE, "tried": set()}
        s = self.serving
        if s["step"] == "settle":
            if m.k < s["until"] or (plan := self.serve_plan(i, s["tried"])) is None:
                return
            self.serving = s = dict(plan, tried=s["tried"])
            self.intent(i, {"type": "move", "x": st["x"], "y": st["y"], "yaw": s["yaw"]})
            return
        if s["step"] == "turn":                                   # turned: the service
            if abs((st["yaw"] - s["yaw"] + math.pi) % (2 * math.pi) - math.pi) > 0.03 or abs(st["wz"]) > 0.1:
                return
            todo = [x[0] for x in self.serve_recipes(i, s["target"], s["h"], s["apex"], st["yaw"])
                    if x[0] not in s["tried"]]
            for j in todo[:SERVE_TRIES]:
                s["tried"].add(j)
                got = self.serve_stroke(i, recipes()[j], s)
                if got and self.together(i, got):
                    s["step"], self.aimed = "served", (s["h"], s["aim"])
                    return
            self.serving = {"step": "settle", "until": m.k, "tried": s["tried"]}

    def serve_plan(self, i, tried=()):
        """The service's aim (the level's spread, at the worse receiver, less half our last landing error) and the
        heading to turn to: that of the recipe nearest it (serve_recipes; not one of `tried`); or None."""
        m = self.m
        h = m.side_of_robot(i)
        tx = -h * float(self.g.uniform(*self.tech["serve_x"])) + float(self.g.normal(0, self.tech["serve_aim_m"]))
        y0 = float(self.g.uniform(-self.tech["serve_y"], self.tech["serve_y"]))
        them = [k for k in range(4) if m.team[k] != m.team[i]]
        if self.tech.get("target") and len(set(self.misses.get(k, 0) for k in them)) > 1:   # at the worse receiver
            y0 = float(np.clip(self.pos(max(them, key=lambda k: self.misses.get(k, 0)))[1], -self.tech["serve_y"],
                               self.tech["serve_y"]))
        self.served_to = min(them, key=lambda k: math.hypot(self.pos(k)[0] - tx, self.pos(k)[1] - y0))
        ty = float(np.clip(y0 + self.g.normal(0, self.tech["serve_aim_m"]), -HALF_W + 0.2, HALF_W - 0.2))
        aim = np.array([tx, ty])
        target = aim - self.serve_err.get(h, np.zeros(2))
        for apex in (SERVICE_APEX + self.tech["serve_high"], SERVICE_APEX + MARGIN[1]):   # as high as the level likes
            got = [x for x in self.serve_recipes(i, target, h, apex) if x[0] not in tried]
            if got:
                break
        return {"step": "turn", "h": h, "aim": aim, "target": target, "yaw": got[0][1], "apex": apex} if got else None

    def serve_recipes(self, i, target, h, apex, yaw=None):
        """The service recipes (serves.json: servefit.py) whose ball the model sends in as a legal service from robot
        i turned to aim each at target (SERVE_TURN at most), or facing yaw (within SERVE_TURN_TOL of the recipe's
        own aim), nearest target first (tactics.recipe_aim): [(recipe, heading)]."""
        st = self.m.W.robot_state(i)
        return T.recipe_aim(self.flight, recipes(), (st["x"], st["y"]), target, self.legal(h, apex),
                            0.0 if h < 0 else math.pi, SERVE_TURN, yaw, SERVE_TURN_TOL)

    def serve_stroke(self, i, rec, s):
        """Our two-hand service by a recipe (serves.json), the robot as it stands: its rows (plan.serve_rows), the toss
        aimed by the world's copy at the recipe's ball at its contact step (its velocity corrected TOSS_TRIES times by
        the preview's released ball: plan.toss_step on where the pair's flight model has it then), previewed with the
        ball; while that ball is not a service the model takes for legal, the toss aimed again at a point scattered
        about it (BALL_SCATTER: the contact a little earlier or later, elsewhere on the palm), SEARCH times. The stroke
        intent of the rows whose preview's ball is legal, else None."""
        W, body = self.m.W, self.m.body
        st = W.robot_state(i)
        R, o = P.rot_z(st["yaw"]), np.array([st["x"], st["y"], 0.0])
        B0, k_c, v = o + R @ np.array(rec["ball_at"]), rec["k_c"], R @ np.array(rec["v_toss"])
        kp, kd = (x.tolist() for x in P.serve_gains(W.arbs[i]))
        judge = self.legal(s["h"], s["apex"])
        for n in range(SEARCH):
            B = B0 + (self.g.normal(0, BALL_SCATTER, 3) if n else 0.0)
            tries = []
            for _ in range(TOSS_TRIES):
                Q, QD, why = P.serve_rows(body, st, st["arm_targets"], np.array(rec["params"]), rec["n_windup"],
                                          rec["n_hold"], rec["k_toss"], v, body.vmax)
                c = None if why else dict(P.stroke_cmd(Q, QD), kp=kp, kd=kd)
                rel = None if c is None else next((x for x in W.preview(i, c, rec["k_toss"] + 25, ball="held")["ball"]
                                                   if x[1]["kind"] == "toss"), None)
                if rel is None or k_c - rel[0] < 5:
                    return None
                t = (k_c - rel[0]) / P.RATE
                path = self.flight.path(rel[2], rel[3], t_max=t + 0.02, dt=0.002)
                tries.append((v, B - next((q for q in path if q[0] >= t), path[-1])[1]))
                if np.linalg.norm(tries[-1][1]) < 0.002:
                    break
                v = P.toss_step(tries, t)
            v = tries[-1][0]                                      # (the rows previewed last)
            seen = W.preview(i, c, k_c + SERVE_AFTER, ball="held")
            touch = [x for x in seen["ball"] if x[1]["kind"] == "touch"]
            if touch and P.fits(seen) and all(x[1]["part"] == "palm" for x in touch) and \
                    judge(*self.flight.fly(touch[-1][2], touch[-1][3][None]))[0]:
                return [{"type": "stroke", "q": c["q"], "qd": c["qd"], "kp": kp, "kd": kd, "k0": W.k}]
        return None

    def over(self, h):
        """The flights from half h that the pair takes for in (tactics.over, MARGIN, its reading of the wind)."""
        return lambda land, top, cross: T.over(land, top, cross, h, COURT, self.flight.r, MARGIN)

    def legal(self, h, apex):
        """The flights from half h the pair takes for legal services rising to apex (tactics.legal_service)."""
        return lambda land, top, cross: T.legal_service(land, top, cross, h, COURT, self.flight.r, MARGIN, apex)

    # ------------------------------------------------------------------ the rest of the play
    def target(self, h) -> np.ndarray:
        """Our aim in the other half (the level's spread)."""
        aim = self.tech["aim_m"]
        tx = -h * float(self.g.uniform(3.2, HALF_L - 0.8)) + float(self.g.normal(0, aim))
        ty = float(np.clip(self.g.uniform(-HALF_W + 0.8, HALF_W - 0.8) + self.g.normal(0, aim), -HALF_W + 0.2,
                           HALF_W - 0.2))
        return np.array([float(np.clip(tx, -HALF_L + 0.3, HALF_L - 0.3)), ty])

    @staticmethod
    def clear_of(spot, stand, h) -> list:
        """The partner's spot moved GIVE away from where the hitter stands if nearer (on our half)."""
        off = spot - np.asarray(stand[:2], float)
        if np.linalg.norm(off) < GIVE:
            u = off / np.linalg.norm(off) if np.linalg.norm(off) > 1e-6 else np.array([0.0, -math.copysign(1, stand[1])])
            spot = np.asarray(stand[:2], float) + GIVE * u
        return [h * min(HALF_L, max(0.5, h * float(spot[0]))), min(HALF_W, max(-HALF_W, float(spot[1])))]

    def watch(self, over=False):
        """Our service in flight: its last state; once it is played or down, half its landing's error past the aim
        more into serve_err."""
        r, b = self.m.rally, self.m.W.ball
        if not self.aimed:
            return
        if not over and in_service_flight(r) and r.last["robot"] in self.robots:
            self.seen = (b.p.copy(), b.v.copy())
            return
        if self.seen:
            h, aim = self.aimed
            got = np.array(self.flight.path(*self.seen)[-1][1][:2])
            self.serve_err[h] = self.serve_err.get(h, np.zeros(2)) + 0.5 * (got - aim)
        self.aimed = self.seen = None

    def defend(self, h):
        """After our attack: both back to defence."""
        yaw = 0.0 if h < 0 else math.pi
        for i, y in zip(self.robots, (1.5, -1.5)):
            self.intent(i, {"type": "move", "x": h * DEFEND, "y": y, "yaw": yaw})

    def coming(self, path, h) -> bool:
        """The ball comes down on our half (or near it)."""
        return path[-1][1][0] * h > -0.5

    def pick(self, nxt, p, last) -> int:
        if nxt == 1:
            return min(self.robots, key=lambda i: math.hypot(*(np.array(self.pos(i)) - p[:2])))
        return next(i for i in self.robots if i != last) if last in self.robots else self.robots[0]

    def pos(self, i):
        st = self.m.W.robot_state(i)
        return st["x"], st["y"]

    def role(self, nxt) -> int:
        """Our hit number nxt as 1 (the pass to the partner) or 3 (over the net): a level that plays fewer touches
        sends its last one over."""
        return 3 if nxt >= self.tech.get("touches", 2) else 1

    def intent(self, i, cmd) -> None:
        low, _ = P.lower_intent(P.channels(self.ch, self.m.W, i), self.m, i, cmd)
        if low:
            self.m.W.command(i, low)

    def together(self, i, cmds) -> bool:
        """Apply intents of robot i: all checked first (a hit that fails would leave the robot moved to the wrong spot),
        then lowered and sent in turn (a hit's preview sees the walk sent before it, and refuses a swing that would hit
        the body, as the players'). Whether every one was made (a walk may go without its hit: the robot is on its
        way)."""
        ch = dict(P.channels(self.ch, self.m.W, i))
        if any(P.check(ch, self.m, i, cmd) for cmd in cmds):
            return False
        for cmd in cmds:
            low, why = P.lower_intent(P.channels(self.ch, self.m.W, i), self.m, i, cmd)
            if why:
                return False
            if low:
                self.m.W.command(i, low)
        return True


@functools.cache
def recipes() -> list:
    """The scripted server's two-hand services (servefit.py table: rehearsed on the arbiter): the right arm's stroke
    (strokes.rows params, windup, hold), the left palm's toss (its start, its velocity in the robot's frame), the
    contact step and the ball's centre then (ball_at: the robot's frame), the ball sent out (point, v_out: its mean
    state just after)."""
    return [r for r in json.loads((Path(__file__).resolve().parent / "serves.json").read_text())
            if r["control"] == "arbiter"]
