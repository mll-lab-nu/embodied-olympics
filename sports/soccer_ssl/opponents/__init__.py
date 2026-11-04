"""The scripted opponents of wheeled robot soccer (format `match`; interfaces §9, skill_api.py): Division A (11 v 11
on the 12 x 9 m field, the main configuration) and the Division B preview (5 v 5, 9 x 6 m).

A scripted team sees what a player of its team sees (Chi 10-22): in Division A's main formats SSL-Vision's packets
(its own noise stream, the same realism as the player's: plugin.SSLMatch.opponent_view) and its own robots' sensors,
read through BP.VisionTrack (ScriptedTeam.vision_view); in the preview formats (camera images, Division B) it reads the
truth (World.truth_view(team): team frame, no images, no robot sensors). Either way it adds the reaction delay of its
level itself (it buffers what it saw), and plays through the same commands as the agent (move / kick /
dribble, the same robot limits; a lower speed cap is a choice of arrival times, not a different robot): a PEER of the
agent's team, never a privileged one. The plugin calls `ScriptedTeam(level, team, rng, field=F.geometry()).act(truth)`
every control step and executes the returned commands through World.execute (check_act first) L control steps
later, as a player's acts (core 0.4.7, core/parity.py PlatformLink; core 0.5.0: L = 0, no reaction delay D); the team decides
every second call (20 ms) and repeats nothing in between. `field` (sim/field.py geometry(), /spec field_geometry)
points builtin_players at the division's field (configure_field): every position below is scaled from the 9 x 6 m
numbers it was tuned on (SX, SY, SG = 1 in B, so B plays exactly as before Division A existed).

Levels (review-notes/screening/soccer_ssl_players_zh.md has the B calibration):

  L1  warm-up    sees the world 0.4 s late, robots at most 1.5 m/s; keeper + field robots that chase the ball (B: all
                 four; A: the two nearest the ball, the other eight hold the team's zones, builtin_players.HOME_A,
                 shifted with the ball); with the ball: shoots from the attacking half, else kicks it towards the
                 goal. No passes.
  L2  official   0.2 s late, 2.5 m/s; man-to-man with a double press: the robot nearest the ball presses it and
                 a second one closes the ball's line to the goal at 0.35 m (HABIT: always two on the ball, so one
                 attacker is always free), the others mark the most advanced attackers loosely (0.6 m, ball side),
                 one stays forward as the outlet. With the ball: the reference's decisions (no chips), including its
                 shooting rule; in A the seven robots without a job in possession hold the team's zones (with the
                 reference's supports, as L3, it drew level with L3: 9-5-10 in 24 matches). Shot defence:
                 the planning keeper (see "Both official levels" below); when the ball is within 5 m of the goal the
                 second presser becomes a shot screen 0.9 m from the ball on the bisector of the goal's angle, the
                 first job filled after the presser, and holds it. Without it, programs that shoot on sight from 2-3.5 m
                 beat the 0.2 s keeper (screening at the former reaction delay D = 2 steps:
                 review-notes/screening/soccer_ssl_walkthrough_zh.md).
  L3  official   no reaction delay (sees the truth now), 3.0 m/s; man-to-man: the nearest robot presses the ball,
                 a blocker on the ball's line to the goal when it is within 4.5 m, the others mark the most advanced
                 attackers tightly (0.4 m, ball side; HABIT: markers follow their man anywhere and stand ball-side,
                 so runs that drag them open lanes and the space behind them), one outlet forward; any robot that can
                 reach a moving ball first goes for it. With the ball: the reference's decisions (chips only as
                 clearances), including its shooting rule (shoots from within 6.5 m when the goal point's margin is
                 above -0.4 s; user 10-12); in A its supports are the reference's (at most five receivers, a
                 safety, the rest goal-side of the most dangerous counter-attackers).
  Both official levels' shot defence (soccer_ssl-8, 10-26; RoboCup 2025 logs: about 9 shots per team per 10 min, half
  of them blocked by a defender): when the ball is within 8 m of the own goal two robots form a wall 0.9 m from the
  ball, each on the bisector of one half of the goal's angle (wall, screen_r); the attackers within 7 m of the own
  goal are marked goal side, on their line to the goal (mark_goal_r); the receiver of a pass in flight is marked
  first, at its receiving point, goal side (press_recv). L2 marks at 0.3 m (was 0.6). Tuned on seeds 8001-8010
  (World level), validated on 9401-9420 and on the served path (review-notes/screening/ssl_teamtactics_1026_zh.md).
  Both official levels' keeper plans its save (10-26; RoboCup 2025's keepers save about half of the shots that reach
  them and nearly all from beyond 5 m, review-notes/screening/ssl_teamtactics_1026_zh.md): it waits on the bisector
  of the angle the goal mouth subtends from the ball, at the depth inside the own defense area where a 6.5 m/s shot at
  either post leaves it the most time; a ball heading for the mouth: it goes to the point of the ball's predicted path
  it can reach with the most time to spare (its robot's 3 m/s, 4.7 m/s^2; the level's own late view; its decision period
  and D), else runs through the first point reachable at speed, else the nearest miss. Before 10-26 the keeper stepped
  back onto the goal line at the ball's crossing point (L2: angle keeping, reading the shooter's heading) and let in
  most shots from 3-5 m.
  Both official levels: when three or more of the other team's field robots are at the ball (a swarm), nobody marks;
  outlets wait deep on the wings (L2: two; L3: one, plus a second screen between the ball and the goal), and whoever
  wins the ball passes to them at once (the counter-attack habit that punishes an attack committing everybody to the
  ball). The ball is seen `delay` late but carried forward over that latency with the rolling model (a kick or
  deflection is seen late; a rolling ball where it is).
  All levels share builtin_players.TeamBase's restarts, including Division A's ball placement by the robots (§5.2:
  the nearest robot fetches the ball, also from the field margin, and carries it backwards onto the position; the
  other team keeps 0.5 m from the ball, the position and the line between them) and its 11 v 11 manners (a crash
  guard with the braking distance, sliding along a robot in contact instead of pushing it).

An exhibition opponent (a note, not implemented): TIGERs Mannheim's open-source AI, Sumatra (Java; Division A
champions 2024-2026), could play exhibition matches in Division A, its natural division. Its licence allows use "free of
charge ... for any educational, research or non-commercial purpose" and forbids selling it or "any commercial
purpose": fine for a research benchmark, but it must stay a separate tool that is fetched and built outside the
repository, never vendored or shipped in a task image. It would run through the SSL bridge
(review-notes/screening/ssl_bridge_zh.md): Sumatra speaks the SSL protocols (vision / game-controller /
simulation-control protobuf over UDP), so it drives the other team in an SSL simulator (ER-Force simulator-cli) with
ssl-game-controller and the AutoReferee, while the agent's program keeps our HTTP interface through the bridge;
it is not a peer of our world (different simulator, real-time only, no seeded determinism), so its results would be
an exhibition column, not an official level. In the bridge's Division B tests the reference lost 0:9 to it.
"""
from __future__ import annotations

import math
import os
import sys
from collections import deque
from dataclasses import replace

_sport = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _sport not in sys.path:
    sys.path.insert(0, _sport)
import builtin_players as BP  # noqa: E402

LEVELS = {
    1: dict(delay=0.4, vmax=1.5, scheme="chase", passing=False),
    2: dict(delay=0.2, vmax=2.5, scheme="man_mark", passing=True, double_press=True, blocker=False, mark_d=0.3,
            shoot_range=6.5, shoot_margin=-0.4,
            # shot defence: the keeper plans its save (10-26, Scripted.keeper); within 8 m of the goal a two-robot
            # wall on the shot (screen_prio: it holds its place), the attackers near the goal marked goal side, the
            # receiver of a pass pressed at its receiving point (soccer_ssl-8, 10-26: RoboCup 2025's shot volume)
            keeper="plan", screen_r=8.0, screen_prio=True, wall=True, mark_goal_r=7.0, press_recv=True),
    3: dict(delay=0.0, vmax=3.0, scheme="man_mark", passing=True, double_press=False, blocker=True, mark_d=0.4,
            press_short=True,
            swarm_screen=True, shoot_range=6.5, shoot_margin=-0.4, keeper="plan",
            screen_r=8.0, wall=True, mark_goal_r=7.0, press_recv=True),
}
# (scheme "zone_press": presser + second presser + one zone player + outlet; the L2 of 10-11 afternoon, kept for
# comparison: it lost the L2-L3 ordering, review-notes/screening/soccer_ssl_players_zh.md 2.3)
OFFICIAL = (2, 3)
WARMUP = (1,)


KEEPER_LAT = 0.03      # the planning keeper: its decision period (20 ms) + D (10 ms)
KEEPER_REACH = 0.09    # robot centre -> ball centre at contact (0.09 + 0.0215 m, 2 cm margin)
KEEPER_SHOT_V = 6.5    # the fastest legal shot (rules 8.4.2)


def _t_stop(d, u, a=None, vmax=None):
    """time to travel d and stop there, starting at speed u along the way (u < 0: moving away)."""
    a = BP.A_MAX if a is None else a
    vmax = BP.V_MAX if vmax is None else vmax
    t0 = 0.0
    if u < 0:
        t0, d, u = -u / a, d + u * u / (2 * a), 0.0
    if d <= u * u / (2 * a):
        return t0 + u / a
    vp = math.sqrt((2 * a * d + u * u) / 2)
    if vp <= vmax:
        return t0 + (vp - u) / a + vp / a
    d_acc, d_dec = (vmax * vmax - u * u) / (2 * a), vmax * vmax / (2 * a)
    return t0 + (vmax - u) / a + (d - d_acc - d_dec) / vmax + vmax / a


def _t_pass(d, u, a=None, vmax=None):
    """time to cover d without stopping, starting at speed u along the way."""
    a = BP.A_MAX if a is None else a
    vmax = BP.V_MAX if vmax is None else vmax
    t0 = 0.0
    if u < 0:
        t0, d, u = -u / a, d + u * u / (2 * a), 0.0
    u = min(u, vmax)
    t_acc = (vmax - u) / a
    d_acc = u * t_acc + 0.5 * a * t_acc * t_acc
    if d <= d_acc:
        return t0 + (-u + math.sqrt(u * u + 2 * a * d)) / a
    return t0 + t_acc + (d - d_acc) / vmax


def v_t(team):
    return team.v.t


class Scripted(BP.Reference):
    """the scripted team's decisions (see the module docstring); a BP team: update(TeamView) -> commands."""

    name = "scripted"

    def __init__(self, level=2, team="yellow", seed=0, rng=None, **over):
        P = dict(LEVELS[int(level)])
        P.update(over)
        self.level, self.P = int(level), P
        super().__init__(team=team, seed=seed, rng=rng, passing=P["passing"], vmax=P["vmax"], chip=int(level) >= 3,
                         lookahead=0.0, shoot_range=float(P.get("shoot_range", 0.0)), shot_reach=6.0,
                         shoot_always=False,
                         shoot_margin=float(P.get("shoot_margin", 0.0)))
        self.delay = float(P["delay"])
        self.hist = deque()
        self.kick_lead = 0.02  # its commands take effect at the next control step
        self.kick_window = 0.3  # the beam is judged from positions: keep the kick armed a little longer

    # perception: the ball and the other team as they were `delay` seconds ago; the own robots now
    def update(self, view):
        self.hist.append((view.t, view.ball, view.ball_v, view.opp))
        while len(self.hist) > 1 and view.t - self.hist[1][0] >= self.delay - 1e-6:
            self.hist.popleft()
        t_seen, b, bv, opp = self.hist[0]
        lag = view.t - t_seen
        if any(r.on and (r.beam if getattr(self, "sensors", False) else BP.dist(r.p, view.ball) < 0.25)
               for r in view.own.values()):
            b, bv = view.ball, view.ball_v  # a ball at an own robot's dribbler is felt at once (its own sensors)
        elif lag > 0 and math.hypot(*bv) > 0.3:
            # what it saw, carried forward over its own latency with the rolling model: a ball that keeps rolling
            # is where it expects it; a kick or a deflection it sees `delay` late
            P = BP.BallPath(b, bv)
            sp = P.v_at(lag)
            b, bv = P.at(lag), (P.d[0] * sp, P.d[1] * sp)
        if lag > 0:
            opp = {k: replace(o, p=(o.p[0] + o.v[0] * lag, o.p[1] + o.v[1] * lag)) if o.on else o
                   for k, o in opp.items()}
        v2 = replace(view, ball=b, ball_v=bv, opp=opp)
        if not getattr(self, "sensors", False):
            for r in v2.own.values():  # no sensors in the truth: the beam from (delayed) positions
                if r.on:
                    r.beam = BP.geometric_beam(r, b) or BP.geometric_beam(r, view.ball)
        return super().update(v2)

    def short_handed(self):
        """press_short (L3, soccer_ssl-11, Chi 11-02): the other team has fewer robots on the field than this one (a
        robot sent off after a red card, or still off after a yellow): press it, so that a sending-off costs goals
        (exploit_soccer_ssl_1102_zh.md 3: ramming with the crash guard off cost nothing against L3)."""
        if not self.P.get("press_short"):
            return False
        return sum(1 for r in self.v.opp.values() if r.on) < sum(1 for r in self.v.own.values() if r.on)

    def play(self):
        v = self.v
        sc = self.P["scheme"]
        short = self.short_handed()
        self.shoot_always = short   # outnumbering: the carrier shoots whenever within shoot_range (6.5 m)
        ids = [k for k in self.field_ids() if self.locked_until.get(k, -1) <= v.t]
        carrier = next((k for k in ids if self.has_ball(k)), None)
        for k in self.field_ids():
            if k not in ids:
                self.move(k, v.own[k].p, v.own[k].yaw)
        if sc == "chase":
            chasers = ids
            if len(ids) > 4:  # Division A: the two nearest the ball chase it, the others hold the team's zones
                chasers = sorted(ids, key=lambda k: BP.dist(v.own[k].p, v.ball))[:2]
                if carrier is not None and carrier not in chasers:
                    chasers.append(carrier)
                rest = [k for k in ids if k not in chasers]
                for k, p in BP.assign(rest, BP.zone_spots(v.ball)[: len(rest)], v).items():
                    self.move(k, p, math.atan2(v.ball[1] - p[1], v.ball[0] - p[0]))
                    self.dribble(k, 3000)
            for k in chasers:
                if k == carrier:
                    self.attack_l1(k)
                else:
                    self.collect(k, aim=BP.OPP_GOAL)
            self.keeper()
            return
        P = self.path()
        its = BP.intercepts([v.own[k].p for k in ids], [v.own[k].v for k in ids], P, vmax=self.vmax)
        mine = {k: (it if it is not None else (9.0, v.ball)) for k, it in zip(ids, its)}
        oo = [r for r in v.opp.values() if r.on]
        theirs = min((it[0] for it in BP.intercepts([r.p for r in oo], [r.v for r in oo], P) if it is not None),
                     default=9.0)
        agent_ctrl = self.opp_with_ball()
        if self.pass_ is not None:
            pr = self.pass_
            if carrier is not None and carrier == pr["recv"]:
                self.stats["pass_ok"] += 1
                self.pass_ = None
            elif (carrier is not None and (carrier != pr.get("from") or v.t - pr["t"] > 0.4)) \
                    or (agent_ctrl is not None and v.t - pr["t"] > 0.3) or v.t > pr["deadline"]:
                self.stats["pass_lost"] += 1
                self.log.append((round(v.t, 2), "pass_lost", pr["recv"], [round(c, 2) for c in v.ball]))
                self.pass_ = None
        if carrier is not None or (self.pass_ is not None and self.pass_["recv"] in ids):
            g = carrier if carrier is not None else self.pass_["recv"]
            if g == carrier:
                self.attack(g)
            else:
                self.collect(g)
            rest = [k for k in ids if k != g]
            if sc == "counter":
                spots = self.counter_spots(len(rest), attacking=True)
            elif self.level >= 3:
                spots = self.attack_spots(len(rest), g)
            else:
                b = v.ball
                spots = [BP.clamp_play((b[0] + 1.5, 1.6 * BP.SY)), BP.clamp_play((b[0] + 1.5, -1.6 * BP.SY)),
                         BP.clamp_play((b[0] - 1.5, -b[1] * 0.5))]
                if self.in_shot_zone():  # in possession near the own goal: the safety stays on the shot's line
                    spots[2] = self.screen_spot(max(1.2, float(self.P.get("screen_d", 0.9))))
                if len(rest) > len(spots):  # Division A: the others hold the team's zones
                    spots += BP.zone_spots(b)[: len(rest) - len(spots)]
            for k, p in BP.assign(rest, spots[: max(len(rest), 1)], v).items():
                self.move(k, p, math.atan2(v.ball[1] - p[1], v.ball[0] - p[0]))
                self.dribble(k, 3000)
            self.keeper()
            return
        if not ids:
            self.keeper()
            return
        presser = min(ids, key=lambda k: mine[k][0])
        loose = agent_ctrl is None and math.hypot(*v.ball_v) > 1.0
        rest = [k for k in ids if k != presser]
        jobs = {}
        b = v.ball
        if sc == "counter":
            # compact: the presser goes only when the ball is in its half or it is clearly first to a loose ball;
            # otherwise it holds the line in front of the ball
            if b[0] < 0.5 or (loose and mine[presser][0] < theirs - 0.1):
                self.collect(presser, aim=BP.OPP_GOAL)
            else:
                ux, uy = BP.unit(-BP.HALF_L - b[0], -b[1])
                q = BP.push_out_of_own_da((b[0] + ux * 0.8, b[1] + uy * 0.8))
                self.move(presser, q, math.atan2(b[1] - q[1], b[0] - q[0]))
                self.dribble(presser, 0)
            spots = self.counter_spots(len(rest), attacking=False)
            pos = BP.assign(rest, spots[: max(len(rest), 1)], v)
            for k, p in pos.items():
                striker = p[0] > 0.5
                if loose and not striker and mine[k][0] < theirs - 0.05:
                    jobs[k] = "intercept"
                else:
                    jobs[k] = p
            for k, job in jobs.items():
                if job == "intercept":
                    self.collect(k)
                else:
                    self.move(k, job, math.atan2(b[1] - job[1], b[0] - job[0]))
                    self.dribble(k, 3000)
            self.keeper()
            return
        self.collect(presser, aim=BP.OPP_GOAL)
        if sc == "zone_press":
            ux, uy = BP.unit(-BP.HALF_L - b[0], -b[1])
            second = BP.push_out_of_own_da((b[0] + ux * 0.35, b[1] + uy * 0.35))
            zx = max(-3.2 * BP.SX, min(-0.6 * BP.SX, b[0] - 1.4))
            side = 1.0 if b[1] >= 0 else -1.0
            zones = [(zx, side * 1.0)]  # one zone player on the ball's side
            o1 = self.outlet()
            if self.swarm():  # the other team has committed everybody to the ball: a second outlet, no zone
                zones = []
                spots = [second, o1, (o1[0] - 0.6, -o1[1])]
            else:
                spots = [second] + zones + [o1]
            pos = BP.assign(rest, spots[: max(len(rest), 1)], v)
            for k, p in pos.items():
                if loose and p in zones and mine[k][0] < theirs - 0.05 and BP.dist(mine[k][1], p) < 1.4:
                    jobs[k] = "intercept"
                else:
                    jobs[k] = p
        else:  # man_mark
            # a blocker on the ball's line to the goal when the ball is within 4.5 m of it; all but one of the others
            # mark; the last one is the outlet
            spots = []
            ux, uy = BP.unit(-BP.HALF_L - b[0], -b[1])
            zone = self.in_shot_zone()
            screen = None
            wall = []
            if zone and len(rest) >= (1 if self.P.get("screen_prio") else 2):
                # the shooting zone: the second robot screens the shot (on the bisector of the goal's angle, between
                # the ball and the goal) instead of pressing; `wall`: two robots side by side, each on the bisector of
                # one half of the goal's angle (together they cover the whole mouth from there)
                if self.P.get("wall") and len(rest) >= 3:
                    wall = self.wall_spots(float(self.P.get("screen_d", 0.9)))
                    spots += wall
                    screen = wall[0]
                else:
                    screen = self.screen_spot(float(self.P.get("screen_d", 0.9)))
                    spots.append(screen)
            elif (self.P.get("double_press") or short) and len(rest) >= 2:  # L2's habit (L3 when outnumbering): two on the ball
                spots.append(BP.push_out_of_own_da((b[0] + ux * 0.35, b[1] + uy * 0.35)))
            elif self.P.get("blocker", True) and BP.dist(b, BP.OWN_GOAL) < 4.5 and len(rest) >= 2:
                spots.append(BP.push_out_of_own_da((b[0] + ux * 0.9, b[1] + uy * 0.9)))
            n_mark = max(0, len(rest) - 1 - len(spots))
            if self.swarm():  # nobody to mark away from the ball
                n_mark = 0
                o1 = self.outlet()
                if self.P.get("swarm_screen"):
                    # a second screen between the ball and the goal (blocks the swarm's shots) and one outlet
                    d2 = min(2.0, max(1.2, BP.dist(b, BP.OWN_GOAL) - 1.3))
                    spots.append(BP.push_out_of_own_da((b[0] + ux * d2, b[1] + uy * d2 + 0.35)))
                else:
                    spots.append((o1[0] - 0.6, -o1[1]))  # a second outlet on the other wing
            marks = sorted((r for r in v.opp.values() if r.on and BP.dist(r.p, b) > 0.4),
                           key=lambda r: r.p[0])[:n_mark]  # the most advanced attackers (lowest x here)
            recv = self.pass_receiver() if self.P.get("press_recv") and loose else None
            if recv is not None and recv[0] not in [id(r) for r in marks] and n_mark > 0:
                marks = [recv[1]] + marks[:-1]          # the receiver of a pass in flight is marked first
            for r in marks:
                md = float(self.P.get("mark_d", 0.4))
                if recv is not None and r is recv[1]:
                    # pressing the receiver: at its receiving point, goal side, arriving with the ball
                    q = recv[2]
                    gx, gy = BP.unit(-BP.HALF_L - q[0], -q[1])
                    spots.append(BP.push_out_of_own_da((q[0] + gx * 0.3, q[1] + gy * 0.3)))
                    continue
                if BP.dist(r.p, BP.OWN_GOAL) < float(self.P.get("mark_goal_r", 0.0)):
                    # near the own goal: goal side of the man, on its line to the goal (a body on its shot)
                    mx, my = BP.unit(-BP.HALF_L - r.p[0], -r.p[1])
                else:
                    mx, my = BP.unit(b[0] - r.p[0], b[1] - r.p[1])
                spots.append(BP.push_out_of_own_da((r.p[0] + mx * md, r.p[1] + my * md)))
            if len(rest) > len(spots):
                spots.append(self.outlet())
            if len(rest) > 4 and len(rest) > len(spots) + 1:  # Division A: more robots than jobs: the team's zones
                spots += BP.zone_spots(b)[: len(rest) - len(spots)]
            while len(spots) < len(rest):
                spots.append((max(-BP.HALF_L + BP.DA_DEPTH + 0.2, b[0] - 2.0), 0.0))
            pos = BP.assign(rest, spots, v)
            for k, p in pos.items():
                if (screen is not None and p == screen or p in wall) and self.P.get("screen_prio"):
                    jobs[k] = p  # the screen holds its place (a loose ball is the presser's)
                    continue
                jobs[k] = "intercept" if loose and mine[k][0] < theirs - 0.05 else p
        for k, job in jobs.items():
            if job == "intercept":
                self.collect(k)
            else:
                self.move(k, job, math.atan2(b[1] - job[1], b[0] - job[0]))
                self.dribble(k, 3000)
        self.keeper()

    # ------------------------------------------------------------------------------------------------ shot defence
    def in_shot_zone(self):
        """the ball within `screen_r` m of the own goal (0 = no shot screen)."""
        r = float(self.P.get("screen_r", 0.0))
        return r > 0 and BP.dist(self.v.ball, BP.OWN_GOAL) < r

    def bisector(self, b):
        """the unit direction from the ball that halves the angle the goal mouth subtends (posts at +-GOAL_HALF_W)."""
        gx = -BP.HALF_L
        u1 = BP.unit(gx - b[0], -BP.GOAL_HALF_W - b[1])
        u2 = BP.unit(gx - b[0], BP.GOAL_HALF_W - b[1])
        return BP.unit(u1[0] + u2[0], u1[1] + u2[1])

    def wall_spots(self, d):
        """two robots `d` m from the ball, each on the bisector of one half of the goal's angle (posts and centre),
        side by side: together they cover the whole mouth; kept out of the own defense area."""
        b = self.v.ball
        gx = -BP.HALF_L
        dg = BP.dist(b, BP.OWN_GOAL)
        d = min(d, max(0.35, dg - (BP.DA_DEPTH + 0.3)))
        out = []
        for y0, y1 in ((-BP.GOAL_HALF_W, 0.0), (0.0, BP.GOAL_HALF_W)):
            u1 = BP.unit(gx - b[0], y0 - b[1])
            u2 = BP.unit(gx - b[0], y1 - b[1])
            ux, uy = BP.unit(u1[0] + u2[0], u1[1] + u2[1])
            out.append(BP.push_out_of_own_da((b[0] + ux * d, b[1] + uy * d)))
        if BP.dist(out[0], out[1]) < 0.19:      # far out the two halves overlap: side by side across the bisector
            ux, uy = self.bisector(b)
            c = (b[0] + ux * d, b[1] + uy * d)
            out = [BP.push_out_of_own_da((c[0] - uy * 0.095, c[1] + ux * 0.095)),
                   BP.push_out_of_own_da((c[0] + uy * 0.095, c[1] - ux * 0.095))]
        return out

    def pass_receiver(self):
        """an opponent pass in flight: (id, the receiving robot, its receiving point) for the opponent nearest the
        ball's predicted path ahead of it (within 0.6 m of it), else None."""
        v = self.v
        if math.hypot(*v.ball_v) < 1.5:
            return None
        P = BP.BallPath(v.ball, v.ball_v)
        best = None
        for r in v.opp.values():
            if not r.on:
                continue
            rx, ry = r.p[0] - v.ball[0], r.p[1] - v.ball[1]
            s = rx * P.d[0] + ry * P.d[1]
            if s <= 0.3 or s > P.s_stop + 0.3:
                continue
            off = abs(-rx * P.d[1] + ry * P.d[0])
            if off < 0.6 and (best is None or s < best[0]):
                q = (v.ball[0] + P.d[0] * s, v.ball[1] + P.d[1] * s)
                best = (s, r, q)
        return (id(best[1]), best[1], best[2]) if best else None

    def screen_spot(self, d):
        """a robot `d` m from the ball on the bisector of the goal's angle: its body covers the middle of every shot
        from there (at 2-4 m it covers the corners a shooter aims for), kept out of the own defense area."""
        b = self.v.ball
        ux, uy = self.bisector(b)
        dg = BP.dist(b, BP.OWN_GOAL)
        d = min(d, max(0.35, dg - (BP.DA_DEPTH + 0.3)))
        return BP.push_out_of_own_da((b[0] + ux * d, b[1] + uy * d))

    def keeper(self, n=BP.KEEPER, react=0.0, clear_fn=None):
        """keeper="plan": the planning keeper (module docstring); otherwise the team's keeper (TeamBase)."""
        if self.P.get("keeper") != "plan":
            return super().keeper(n, react, clear_fn)
        r = self.v.own.get(n)
        if r is None or not r.on:
            return
        b, bv = self.v.ball, self.v.ball_v
        gx = -BP.HALF_L
        sp = math.hypot(*bv)
        if sp > 0.8 and bv[0] < -0.3:
            tcross = (gx - b[0]) / bv[0]
            if 0 < tcross < 3.0 and abs(b[1] + bv[1] * tcross) < BP.GOAL_HALF_W + 0.15:
                self._keeper_intercept(n, r, b, bv)
                return
        if BP.own_da_dist(b) == 0.0 and sp < 0.8:
            # a slow ball in the own area: clear it. soccer_ssl-11 (Chi 11-02; exploit_soccer_ssl_1102_zh.md: a ball
            # rolled softly into the area drew 7.9 KEEPER_HELD_BALL fouls a match from L2): whoever stands near, and
            # with a clearance's tolerance (0.15 rad; the shot's 0.02 rad left the keeper turning on the ball)
            t0 = self.da_rest_t0 = getattr(self, "da_rest_t0", None) or v_t(self)
            if v_t(self) - t0 > 2.5 and BP.dist(r.p, b) < 0.3:
                # 2.5 s in the area (5 s is the foul) and the chip not away (a ball off the dribbler's centre does
                # not break the beam): carry it out of the area, away from the own goal
                ux, uy = BP.unit(b[0] + BP.HALF_L, b[1])
                tgt = (b[0] + ux * 0.6, b[1] + uy * 0.6)
                self.move(n, tgt, math.atan2(uy, ux), vmax=1.0, da=False, avoid=False)
                self.dribble(n, 3000)
                return
            if self.has_ball(n):
                side = -b[1] if abs(b[1]) > 0.1 else 1.0
                self.turn_and_kick(n, (0.0, math.copysign(2.0 * BP.SY, side)), 4.0, "chip", tol=0.15)
            else:
                self.collect(n, aim=(0.0, 0.0))
            return
        self.da_rest_t0 = None
        p = self._keeper_wait_spot(b)
        self.move(n, p, math.atan2(b[1] - p[1], b[0] - p[0]), da=False, avoid=False, vmax=BP.V_MAX)
        self.dribble(n, 0)

    def _keeper_intercept(self, n, r, b, bv):
        """go to the point of the ball's predicted path reachable with the most time to spare (stopping there), else
        run through the first one reachable at speed, else the one missed by the least."""
        gx = -BP.HALF_L
        P = BP.BallPath(b, bv)
        best_stop = best_pass = best_any = None
        t = 0.0
        while t < 3.0:
            t += 0.01
            q = P.at(t)
            if q[0] < gx - 0.05 or P.v_at(t) <= 0.0:
                break
            dx, dy = q[0] - r.p[0], q[1] - r.p[1]
            dd = math.hypot(dx, dy)
            d = max(0.0, dd - KEEPER_REACH)
            u = (r.v[0] * dx + r.v[1] * dy) / dd if dd > 1e-6 else 0.0
            ts = t - KEEPER_LAT - _t_stop(d, u)
            tp = t - KEEPER_LAT - _t_pass(d, u)
            if ts >= 0 and (best_stop is None or ts > best_stop[0]):
                best_stop = (ts, q, dx, dy, dd)
            if tp >= 0 and best_pass is None:
                best_pass = (tp, q, dx, dy, dd)
            if best_any is None or tp > best_any[0]:
                best_any = (tp, q, dx, dy, dd)
        if best_any is None:
            return
        if best_stop is not None:
            tgt = best_stop[1]
        else:
            _, q, dx, dy, dd = best_pass if best_pass is not None else best_any
            ux, uy = (dx / dd, dy / dd) if dd > 1e-6 else (0.0, 0.0)
            tgt = (q[0] + ux * 0.4, q[1] + uy * 0.4)
        tgt = (max(gx + 0.02, tgt[0]), tgt[1])
        self.sent_move.pop(n, None)          # never skipped as a near-repeat
        self.move(n, tgt, math.atan2(b[1] - tgt[1], b[0] - tgt[0]), da=False, avoid=False, vmax=BP.V_MAX)
        self.dribble(n, 3000)

    def _keeper_wait_spot(self, b):
        """on the bisector of the goal's angle from the ball, at the depth (inside the own area) that leaves the most
        time against a 6.5 m/s shot 3 cm inside either post."""
        gx, G = -BP.HALF_L, BP.GOAL_HALF_W
        ux, uy = self.bisector(b)
        if ux > -1e-3:                               # the ball level with or behind the goal line
            return gx + 0.1, max(-G + 0.05, min(G - 0.05, b[1]))
        t0 = (gx - b[0]) / ux
        y0 = b[1] + uy * t0
        best = None
        rad, dmax = 0.08, min(BP.DA_DEPTH - 0.1, t0 - 0.3)
        while rad <= max(0.08, dmax) + 1e-9:
            k = (gx - ux * rad, y0 - uy * rad)
            worst = 9.0
            for ys in (-G + 0.03, G - 0.03):
                ex, ey = BP.unit(gx - b[0], ys - b[1])
                s = (k[0] - b[0]) * ex + (k[1] - b[1]) * ey
                if s <= 0:
                    worst = -9.0
                    break
                dp = abs((k[0] - b[0]) * ey - (k[1] - b[1]) * ex)
                worst = min(worst, s / KEEPER_SHOT_V - KEEPER_LAT - _t_stop(max(0.0, dp - KEEPER_REACH), 0.0))
            if best is None or worst > best[0]:
                best = (worst, k)
            rad += 0.04
        return max(gx + 0.08, best[1][0]), best[1][1]

    def keeper_spot(self, b):
        if self.P.get("keeper") == "plan":
            return self._keeper_wait_spot(b)
        if self.P.get("keeper") != "angle":
            return super().keeper_spot(b)
        # angle keeping: on the bisector of the angle the goal mouth subtends from the ball (both posts equally far
        # off its body), stepping out as the ball comes closer to cut the angle, inside the own defense area
        gx = -BP.HALF_L
        ux, uy = self.bisector(b)
        if abs(ux) < 1e-6:
            return super().keeper_spot(b)
        t0 = (gx - b[0]) / ux                       # where the bisector meets the goal line
        y0 = b[1] + uy * t0
        d = BP.dist(b, (gx, 0.0))
        rad = min(float(self.P.get("keeper_out", 0.5)) * BP.SG, max(0.15, 0.15 + (d - 1.2) * 0.2))
        rad = min(rad, max(0.1, t0 - 0.35))          # never closer than 0.35 m to the ball
        x, y = gx - ux * rad, y0 - uy * rad
        x = max(gx + 0.1, min(gx + BP.DA_DEPTH - 0.12, x))
        if self.P.get("keeper_read"):
            # reading the shooter: an opponent with the ball shoots along its heading (the kick leaves along the
            # robot's heading); when that line enters the goal mouth, the keeper stands on it at its depth
            k = self.opp_with_ball()
            o = self.v.opp.get(k) if k is not None else None
            if o is not None and BP.dist(b, BP.OWN_GOAL) < 6.0:
                yaw = o.yaw + o.w * min(0.15, self.delay)
                cx, cy = math.cos(yaw), math.sin(yaw)
                if cx < -0.2:
                    ty = b[1] + cy * (gx - b[0]) / cx
                    if abs(ty) < BP.GOAL_HALF_W + 0.2:
                        y = b[1] + cy * (x - b[0]) / cx
        y = max(-BP.GOAL_HALF_W + 0.05, min(BP.GOAL_HALF_W - 0.05, y))
        return x, y

    def outlet(self):
        """the robot left forward while defending: on the far side, ahead of the ball, where a quick pass after
        winning the ball finds it alone (it punishes an attack that commits everybody to the ball)."""
        b = self.v.ball
        side = -1.0 if b[1] >= 0 else 1.0
        x = max(0.5 * BP.SX, min(3.0 * BP.SX, b[0] + 3.2))
        if self.swarm():  # the other team has committed (almost) everybody to the ball: wait deep in its half
            x = 2.4 * BP.SX
        q = (x, side * 1.6 * BP.SY)
        # away from the nearest opponent
        o = min((r for r in self.v.opp.values() if r.on), key=lambda r: BP.dist(r.p, q), default=None)
        if o is not None and BP.dist(o.p, q) < 0.8:
            q = (q[0], q[1] - math.copysign(0.7, o.p[1] - q[1]))
        return BP.clamp_play(q, 0.3)

    def counter_spots(self, n, attacking):
        """the counter-attacking team's shape: one striker always high on the weak side; the others a compact screen
        between the ball and the own goal (defending) or safe supports behind the ball (attacking)."""
        b = self.v.ball
        side = -1.0 if b[1] >= 0 else 1.0
        sx = max(1.0 * BP.SX, min(3.0 * BP.SX, b[0] + 3.0))
        striker = (sx, side * 1.4 * BP.SY)
        o = min((r for r in self.v.opp.values() if r.on), key=lambda r: BP.dist(r.p, striker), default=None)
        if o is not None and BP.dist(o.p, striker) < 0.8:
            striker = (striker[0], striker[1] - math.copysign(0.7, o.p[1] - striker[1]))
        striker = BP.push_out_of_opp_da(BP.clamp_play(striker, 0.3), 0.3)
        spots = [striker]
        ux, uy = BP.unit(-BP.HALF_L - b[0], -b[1])
        px, py = -uy, ux
        if attacking:
            spots += [BP.clamp_play((b[0] - 1.3, b[1] * 0.5 + 1.0), 0.3), BP.clamp_play((b[0] - 1.3, b[1] * 0.5 - 1.0), 0.3)]
        else:
            d1 = min(1.6, max(0.9, BP.dist(b, BP.OWN_GOAL) - 1.4))
            spots += [BP.push_out_of_own_da((b[0] + ux * d1 + px * 0.45, b[1] + uy * d1 + py * 0.45)),
                      BP.push_out_of_own_da((b[0] + ux * (d1 + 0.6) - px * 0.45, b[1] + uy * (d1 + 0.6) - py * 0.45))]
        while len(spots) < n:
            spots.append((max(-3.2 * BP.SX, b[0] - 2.0), 0.0))
        return spots[:max(n, 1)]

    def swarm(self):
        """three or more of the other team's field robots within 1.5 m of the ball."""
        b = self.v.ball
        return sum(1 for k, o in self.v.opp.items() if o.on and k != BP.KEEPER and BP.dist(o.p, b) < 1.5) >= 3

    def decide(self, n, dd):
        """the reference's decision, plus the counter-attack habit: right after winning the ball with two or more
        opponents around it, the ball goes to the outlet (the robot left forward) if its lane is anywhere near open."""
        v = self.v
        b = v.ball
        if self.P["scheme"] == "counter" and b[0] < 1.5 and BP.dist(b, BP.OPP_GOAL) > 3.2:
            # the counter-attack: the ball goes forward to the most advanced teammate at once, through any lane that is
            # nearly open, else long towards it (a clearance it can run onto)
            mates = sorted((k for k in self.field_ids() if k != n), key=lambda k: -v.own[k].p[0])
            for k in mates[:2]:
                if v.own[k].p[0] < b[0] + 1.5:
                    continue
                best = None
                for q in self.pass_points(k):
                    o = self._pass_option(n, k, q)
                    if o is not None and o["margin"] > -0.25 and (best is None or o["margin"] > best["margin"]):
                        best = o
                if best is not None:
                    return dict(num=n, kind="pass", target=best["target"], speed=best["speed"], mode=best["mode"],
                                recv=k, T=best["T"], t=v.t, margin=best["margin"], redirect=best.get("redirect"))
            if mates and v.own[mates[0]].p[0] > b[0] + 2.0 and \
                    min((BP.dist(o.p, b) for o in v.opp.values() if o.on), default=9.0) < 0.8:
                s_ = v.own[mates[0]].p
                tgt = (min(s_[0] + 0.8, BP.HALF_L - 1.4), s_[1])
                return dict(num=n, kind="push", target=tgt, speed=min(5.5, 2.0 + 0.6 * BP.dist(b, tgt)), mode="flat",
                            t=v.t)
        crowd = sum(1 for o in v.opp.values() if o.on and BP.dist(o.p, b) < 1.0)
        if self.P["scheme"] != "chase" and crowd >= 2 and self.passing and BP.dist(b, BP.OPP_GOAL) > 3.2:
            best = None
            cands = [(k, v.own[k].p) for k in self.receivers(n) if v.own[k].p[0] >= b[0] + 1.0]
            for (k, q), o in zip(cands, self._pass_options(n, cands)):
                # (Division A, the physical kicker: only lanes that are open; a risky one lost the ball 2 of 3 times)
                mmin = 0.0 if BP.FAST else -0.2
                if o is not None and o["margin"] > mmin and (best is None or q[0] > best[1]["target"][0]):
                    best = (k, o)
            if best is not None:
                k, o = best
                return dict(num=n, kind="pass", target=o["target"], speed=o["speed"], mode=o["mode"], recv=k,
                            T=o["T"], t=v.t, margin=o["margin"], redirect=o.get("redirect"))
        return super().decide(n, dd)

    def attack_l1(self, n):
        """L1 with the ball: shoot from the attacking half, else kick it towards the goal (no passes)."""
        r = self.v.own[n]
        b = self.v.ball
        if self.kick_cool.get(n, -1) > self.v.t:
            return
        sp = self.kick_speed if b[0] > 0 else 4.0
        if self.turn_and_kick(n, (BP.HALF_L, 0.0), sp, "flat", tol=0.08):
            self.kick_cool[n] = self.v.t + 0.4
            self.stats["shots" if b[0] > 0 else "clears"] += 1
        elif self.track_hold(n) > 0.7 and r.beam:
            self.kick(n, 3.0)
            self.kick_cool[n] = self.v.t + 0.4

    def formation(self):
        v = self.v
        ids = self.field_ids()
        if not ids:
            return {}
        nxt_ours = v.ref.next_ours if v.ref.state in ("STOP", "BALL_PLACEMENT") else v.ref.ours
        b = v.ball
        if nxt_ours:
            spots = [(min(2.9 * BP.SX, b[0] + 1.5), 1.6 * BP.SY), (min(2.9 * BP.SX, b[0] + 1.5), -1.6 * BP.SY),
                     BP.clamp_play((b[0] - 1.5, 0.0)), (max(-3.0 * BP.SX, b[0] - 2.5), 0.0)]
            if len(ids) > len(spots):  # Division A: the others hold the team's zones
                spots += BP.zone_spots(b)[: len(ids) - len(spots)]
        else:
            spots = self.defend_spots(len(ids))
        spots = [BP.push_out_of_opp_da(BP.push_out_of_own_da(q), 0.45) for q in spots]
        return BP.assign(ids, spots[: len(ids)], v)


class ScriptedTeam:
    """the plugin's interface: ScriptedTeam(level, team, rng).act(truth) -> [command bodies] (skill_api.py), called
    every control step with World.truth_view(team)."""

    EFFECT_S = 0.01   # its commands take effect at the next control step (the platform link's L = 1; SSLS14 tracker)

    def __init__(self, level, team="yellow", rng=None, every=2, field=None, **over):
        if field is not None:  # the plugin's field (sim/field.py geometry(): the division of the match)
            BP.configure_field(field)
        self.level = int(level)
        if self.level not in LEVELS:
            raise ValueError(f"opponent level must be one of {sorted(LEVELS)}")
        self.team = Scripted(level=self.level, team=team, rng=rng, **over)
        self.every = int(every)
        self.calls = 0

    def act(self, truth: dict) -> list:
        self.calls += 1
        if (self.calls - 1) % self.every:
            return []
        if "vision" in truth:  # Division A's main formats: SSL-Vision's packets, as the player sees them
            view = self.vision_view(truth)
            if view is None:
                return []
            cmds = self.team.update(view)
            trk = getattr(self, "own_trk", None)
            if trk is not None:   # own_state "vision" (SSLS14): the moves its own tracker rolls forward on
                for n, skill, args in cmds:
                    if skill == "move":
                        trk.command(n, view.t, "pose", (args["x"], args["y"], args.get("theta", 0.0)))
            return [BP.to_act(n, skill, args) for n, skill, args in cmds]
        view = BP.view_from_truth(truth)
        return [BP.to_act(n, skill, args) for n, skill, args in self.team.update(view)]

    def vision_view(self, obs: dict):
        """the level's TeamView from what a player of its team gets (plugin.SSLMatch.opponent_view): its own robots
        (pose, velocity and break beam from their own sensors, S14), the referee, and the ball and the other team
        from SSL-Vision's packets (BP.VisionTrack)."""
        if not hasattr(self, "vt"):
            self.vt = BP.VisionTrack()
            self.team.sensors = True  # the own robots' break beams come from their sensors
        if obs.get("own_state") == "vision" or BP.needs_own_tracking(obs["us"]):
            # own_state "vision" (SSLS14): no own pose; its robots from SSL-Vision's packets through the standard team
            # filter with its own moves as the latency compensation (BP.OwnTracker; a command takes effect at the next
            # control step: EFFECT_S)
            if getattr(self, "own_trk", None) is None:
                self.own_trk = BP.OwnTracker(effect_s=self.EFFECT_S)
            sign = int(obs["sign"])
            frames = BP.vision_frames(obs["vision"], self.own_trk.last_cap)
            self.own_trk.observe(frames, sign, obs["team"])
            own = self.own_trk.own(float(obs["t"]), obs["us"])
            res = self.vt.update(float(obs["t"]), sign, obs["vision"], own, obs["team"])
            if res is None:
                return None
            ball, bv, opp = res
            self.last_view = BP.TeamView(t=float(obs["t"]), team=obs["team"], sign=sign, ball=ball, ball_v=bv,
                                         own=own, opp=opp, ref=BP.ref_from_view(obs["referee"]))
            return self.last_view
        own = {}
        for n, r in obs["us"].items():
            if not r.get("on_field", True) or "pose" not in r:
                own[int(n)] = BP.Bot((9.0, 9.0), 0.0, on=False)
                continue
            x, y, yaw = r["pose"]
            vx, vy, w = r["vel"]
            own[int(n)] = BP.Bot((x, y), yaw, (vx, vy), w, True, beam=bool(r.get("ball_in_beam")))
        res = self.vt.update(float(obs["t"]), int(obs["sign"]), obs["vision"], own, obs["team"])
        if res is None:
            return None
        ball, bv, opp = res
        return BP.TeamView(t=float(obs["t"]), team=obs["team"], sign=int(obs["sign"]), ball=ball, ball_v=bv,
                           own=own, opp=opp, ref=BP.ref_from_view(obs["referee"]))

    @property
    def stats(self):
        return self.team.stats
