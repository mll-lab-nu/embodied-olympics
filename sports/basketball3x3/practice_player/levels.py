# Vendored by sports/basketball3x3/screen/pp_vendor.py from sports/basketball3x3/coach.py (the practice player
# plays official level 3's players without the level's handicaps: README.md, the practice player). Do not edit.
"""basketball3x3: the scripted team of the `match` format (team B, the platform side "opponent"; private_official in
sport.toml [package]: only the official world builds it, never the seat or a practice sandbox).

The levels (low-11, agent LV 2026-10-31; development opponents, not calibrated targets: README "The scripted
levels"). From low-11's check ball (8.4-8.6 m from the ring) every level's holder walks in
from it with the reference's walk-in data (builtin_players walkin_*: a walking program from the check ball's standing
state, then a whole-body throw for the stance reached); the levels differ in how surely they shoot it and in what
their other robots do; none of them plays by contact:

  L1  coarse     the holder walks its facing's bin's program and throws that program's nominal throw (coarse_throw:
                 the throw the builder solved for the bin's centre facing at 8.5 m, never re-aimed for where the
                 placement put the ring, the release at its centre ms); the others play off the ball (low-18,
                 LEVEL_STYLE: the spacing on offence, on defence the press with open hands and the ball-side slide;
                 no pick-up, chase or crash; up to low-17 they stood where the referee placed them)
  L2  shooter    the holder plays the reference's walk-in shot (the program with the best planned P, the plan for
                 the stance reached under the 2 ms jitter); the others as L1's
  L3  reference  the reference team (builtin_players.Reference on each robot: its walk-in shot, pick-up, take after
                 the other team scores and defence with the press) with surer shots: its throws start from its legs'
                 state predicted to the step they take effect (its own reaction delay compensated), low-10's audited
                 aim corrections and its own turn programs for the table's throws (Level3); low-13: its three robots
                 under the camera reference coach's act scheduler, one act a decision (TeamQueue), so it defends as
                 that coach does; low-18: its robots 2 and 3 slide to the ball's side on defence (LEVEL_STYLE) instead
                 of standing at the reference's defence spots under the ring, and its presser raises its arms (ARMS_UP)

Nobody takes the ball after a basket: a made basket ends the check ball (D2, the owner 2026-10-31: 16 check balls in
turn), so L3's take under the ring and L1 / L2 standing there change nothing. Every level plays on the placement's clock (OnTime: it decides for the step its commands
take effect, PLACE_S counted from the referee's placement on the placement's decision grid, ScriptedTeam), so its
walk-in programs start at phase 0 of their data. low-10's levels (L1 narrow: the table's throw from where it was
placed; L2 shooter: the table's throws with the turn programs; L3 the reference team) had no shot from low-11's check
ball (L1, L2) or only the reference's (L3).

Every level is a camera-only peer of the entrant: each of its robots is played by its own player instance on what a
team-format seat of that robot gets (its own state, the referee's information and the team's events of the unit; no
ball or other robot coordinates) and that robot's head camera image (the players' scene, the task's renderer), and
its commands go through the same action layer (RobotLayer.parse: the same shapes, the same real limits, a fallen
robot's command refused) and the same world.command as the entrant's.

Planning off the world thread (core 0.4.1, Match.platform_commands): every EVERY world steps from the unit's
placement (timed so that a decision's commands take effect a multiple of EVERY steps after it) without a
decision in flight, the plugin snapshots the three robots' observations and cameras under the world lock and hands
them to the team's brain (its own process, `python3 coach.py peer`; a thread where processes cannot start). wait=True
(core/local.py, no wall clock) waits for every decision due; wait=False (real time) returns only the finished ones (a
late one carries late_steps; the Host counts it as a plan miss). The commands are recorded as the platform side's
command rows: a replay applies them and never plans.

Platform parity (core 0.4.7, core/parity.py; 10-24: the opponent plays under the seat's timing and information):
  information  each robot's player reads what a seat gets through the seat's channels with the seat's latency: the
               state (its robot, the referee, the team's events) of the snapshot's step s, as a seat's observation
               delivered at s (state latency 0), and its head camera's image of the frame the seat's camera delivers
               at s: the frame of step s - L_cam (the seat's camera latency, [observation] latency_steps = 2;
               core.parity.PlatformLink.sense keeps every step's frame), with the seat's frame stamps; at a new unit
               the frames start again, as a seat's camera does; before the first frame of a unit is delivered its
               players decide on the state alone
  action       its decision step is s + LEAD_STEPS (its planning budget: a level's reaction delay of 3 steps, 60 ms,
               a handicap) and its commands take effect the seat's L steps after it (core 0.5.0: no D; decided_step,
               info_steps on every command: core/acts.ActionQueue holds and measures them like a seat's acts), i.e. at
               s + LEAD_STEPS + L: never sooner after the state they answer than a seat's act
  handicaps    a decision every EVERY steps, LEAD_STEPS older information than a seat that answers at once, each robot
               seeing only its own state and camera (a coach seat sees all three robots), and in real time no decision
               before its brain has started (its robots stand meanwhile); core/testkit t_parity lists them; nothing in
               its favour, so nothing is declared in sport.toml [[asymmetry]]
"""

from __future__ import annotations

import math
import os

import numpy as np

import reference_play as BP

LEVELS = {1: "coarse", 2: "shooter", 3: "reference"}
# low-15 (the coordinator 11-04: the reference's own walker left L2 and L3 level with each other, point shares 0.490 and
# 0.482, paired difference +0.009 [-0.021, +0.040], 60 matches): L2 throws L1's coarse aim on this share of its check
# balls (drawn per robot and check ball from the match's seed: one knob, as tennis_g1's level style knobs), so that the
# reference does clearly better against L2 than against L3 and still worse than against L1
L2_COARSE_SHARE = 0.5
EVERY = 5  # it decides every 5 world steps (0.1 s, the built-in players' tick in core/local.py)
LEAD_STEPS = 3  # its planning budget = its reaction delay (world steps; 60 ms of wall at the official x1 since low-17, 0.3 s at low-14..16's x5, 0.6 s at low-13's x10: three renders, three players)
PROCESS = True  # the brain in its own process (False: a thread of the world's process; the same results)

# ------------------------------------------------------------------------------------------------ the levels' style
# low-18 (the owner 2026-11-05: robots that stand still look too bad; fouls are acceptable, the ladder stays and the
# attack is unchanged). Agent VB's measurement on low-17 (in process, seeds 1-3): on defence L1's and L2's three robots
# walked 0.5-0.6 m a minute (balance sway only; robots 2 and 3 never took a step in a match), and L3's robots 2 and 3
# walked back to their defence spots 1.7 m from the ring and stood there, 5-8 m from the ball. What each level's robots
# do OFF the ball, one row per level, so that the ladder can be tuned level by level. Nothing here touches the attack:
# the holder's walk-in and throw, L2's coarse share, LEAD_STEPS and EVERY are as before.
#   offball       the robots without the ball play the reference's team play (Reference.decide: on offence the spacing
#                 spots beyond the arc, on defence the press on the held ball and the defence spots) instead of standing
#                 where the referee placed them (L1 / L2 up to low-17); L3 always did
#   pickup, chase, crash   a floor ball picked up, a low loose ball chased, a shot in the air crashed to the ring (L1 /
#                 L2 False: no rebound play, as before; a chase on defence, a dribble seen low near the presser, keeps
#                 the press instead); L3 True, as before
#   press_arms    the presser's arms: "ready" (ARMS_READY, the reference's) or "up" (ARMS_UP: palms about 1.47 m; L3)
#   press_hands   the presser's hands: "close" (a dribbled ball within reach is stolen, D19; the reference's) or "open"
#   press_tol     m: the presser's position tolerance (the reference's 0.08)
#   press_gap     m: how far from the held ball the presser stands, on the ball's line to the ring (the reference's
#                 builtin_players.PRESS_GAP 1.2: low-10 found that at 0.8 m with the arms forward the defender's hands
#                 stopped every shot and knocked held balls loose; L1 / L2 1.2, as up to low-17; L3 1.075, below)
#   press_gap_after_foul   m or None (off): once the referee has called a foul on this level's team in a check ball,
#                 the presser keeps this gap instead of press_gap for the rest of that check ball and its replays (a
#                 closer press can push the holder again and again: a foul loop); back to press_gap at the next check
#                 ball. Read from what the level already sees (OnTime.note_fouls: the referee's team fouls and check
#                 ball, the unit's foul stoppages)
#   slide         robots 2 and 3 on defence: the ball-side slide (OnTime.defence_spot) instead of the reference's
#                 defence spots under the ring
#   slide_arms, slide_hands   their arms ("ready" / "catch": ARMS_READY / ARMS_CATCH) and hands meanwhile
#   spacing_tol   m: the position tolerance of the spacing walk on offence (the reference's 0.08 shuffles in place:
#                 FALCON cannot walk slower than 0.2 m/s, so a walk short of its spot is a WALK_MIN pulse)
LEVEL_STYLE = {
    1: dict(offball=True, pickup=False, chase=False, crash=False, press_arms="ready", press_hands="open",
            press_tol=0.15, press_gap=1.2, press_gap_after_foul=None, slide=True, slide_arms="ready",
            slide_hands="open", spacing_tol=0.18),
    2: dict(offball=True, pickup=False, chase=False, crash=False, press_arms="ready", press_hands="open",
            press_tol=0.15, press_gap=1.2, press_gap_after_foul=None, slide=True, slide_arms="ready",
            slide_hands="open", spacing_tol=0.18),
    3: dict(offball=True, pickup=True, chase=True, crash=True, press_arms="up", press_hands="close",
            press_tol=0.08, press_gap=1.075, press_gap_after_foul=1.2, slide=True, slide_arms="catch",
            slide_hands="close", spacing_tol=0.18),
}
# L3's press with its arms up (agent VB's screen, the coordinator's rule: adopt it if the reference's made per check ball
# against L3 drops by no more than about 0.1; in process, seeds 1-6, 48 of the reference's check balls each): made 37/48
# (0.77) with the arms ready, 33/48 (0.69) with them up (-0.08); blocks by L3's presser 4 -> 11; fouls on L3 0 -> 0
# (2 on the reference's holder walking into the raised arms); L3's palms above 1.3 m 83 % of the time it guards. L1 / L2
# keep "ready" (not screened)
# L3's press distance (agent VB's screens of the press gap and the back-off, in process, seeds 1-6, the reference
# against L3, 48 of its check balls each): gap 1.2: the reference's made per check ball 0.69, point share 0.429; 1.05:
# 0.46, with up to 4 fouls by L3 in one check ball (each foul replays it: a foul loop); 1.05 backing off to 1.2 after a
# foul: 0.40; 1.075 backing off to 1.2 (the owner's choice, 11-06): 0.54, share 0.400, blocks and knocked-loose balls
# 0.33 per check ball, fouls by L3 0.17 per check ball, at most 1 in a check ball. L1 / L2 keep 1.2 with no back-off
# (L2 at 1.0 fouled a standing shooter into a win; at 1.1 it showed no defence)
# the ball-side slide (robots 2 and 3 on defence, agent VB 11-05): its spot SLIDE_R from the ring's centre on the
# ball's bearing turned SLIDE_THETA towards the robot's own side (robot 2 the +y side, robot 3 the -y side, as the
# referee places them), moved SLIDE_HELP towards the ball when the ball is on that side (its bearing beyond SLIDE_SIDE);
# a new spot is taken only when it moved more than SLIDE_DB (a dead-band: no shuffle); the walk at SLIDE_VMAX at most
# (walk_to: at least WALK_MIN 0.21 m/s while it walks), stopping within SLIDE_TOL, facing the ball as it was seen when
# the spot was taken. On the recorded ball paths of low-17's matches: about 1.1-1.3 m a robot and defensive check ball,
# never nearer than 3.4 m to the holder (tools: agent VB's vb_slide_sim.py)
SLIDE_R, SLIDE_THETA, SLIDE_HELP, SLIDE_SIDE = 3.5, 0.75, 0.6, 0.15
SLIDE_DB, SLIDE_VMAX, SLIDE_TOL = 0.25, 0.5, 0.18
ARMS_UP = [-2.6, 0.15, 0.0, 1.6, 0.0, 0.0, 0.0, -2.6, -0.15, 0.0, 1.6, 0.0, 0.0, 0.0]  # palms about 1.47 m, 0.24 m ahead
UP_PALMS_MIN = 1.2  # m: the presser's palms below this with no arm plan running: its arms are not up (a refused plan)


class OnTime(BP.Reference):
    """Every level's clock (agent T, low-10: a throw that starts one world step off its data's start can slip or
    miss): it decides for the step its commands take effect (the state's time read LEAD_STEPS later) and counts
    PLACE_S from the referee's placement (live_in_s), on the placement's decision grid (ScriptedTeam), so its check-ball
    play starts exactly PLACE_S after the placement, as its data was measured: the walk-in programs at phase 0, the
    table's throws at their start. low-18: its robots off the ball play by its level's row of LEVEL_STYLE (`style`;
    level 3's by default: the practice player plays L3's players, practice_player/team.py): the press, the ball-side
    slide, the spacing."""

    def __init__(self, spec, seat, seed=0, style=None):
        self.style = dict(LEVEL_STYLE[3] if style is None else style)
        self.slide_tgt, self.slide_face, self.sit_now = None, None, None
        self.fouls_seen, self.foul_cb, self.cb_now = None, None, None  # (note_fouls: press_gap_after_foul)
        super().__init__(spec, seat, seed)
        m = spec.get("match") or {}
        self.dt = float(m.get("world_step_s", 0.02))
        self.live_s = float(m.get("check_ball_live_s", 0.5))
        self.lead_s = LEAD_STEPS * self.dt
        self.placed_hold = False

    def act(self, view):
        now = view.get("state") or {}
        self.note_fouls(now)
        if "t" in now:
            view = dict(view, state=dict(now, t=round(float(now["t"]) + self.lead_s, 6)))
        return self.play(view)

    def note_fouls(self, now):
        """The check ball under way (the referee's check_ball n) and the one in which the referee last called a foul on
        this level's team (foul_cb), from what every robot of the level already sees: the referee's team fouls (a
        rise since its last look: this check ball if it is now replayed, else the one that just ended) and the unit's
        foul stoppages by one of its robots (their check ball and replay). For press_gap_after_foul (press_gap_now)."""
        ref = now.get("referee") or {}
        cbi = ref.get("check_ball") or {}
        n = cbi.get("n")
        self.cb_now = n
        tf = (ref.get("team_fouls") or {}).get("us")
        if tf is not None:
            if self.fouls_seen is not None and tf > self.fouls_seen and n is not None:
                self.foul_cb = n if cbi.get("replay") else n - 1
            self.fouls_seen = tf
        for e in now.get("events") or ():
            if e.get("ev") == "stoppage" and e.get("kind") == "foul" and str(e.get("robot") or "").startswith("us") \
                    and e.get("check_ball") is not None:
                self.foul_cb = int(e["check_ball"]) if e.get("replay") else int(e["check_ball"]) - 1

    def press_gap_now(self):
        """The press's gap now: press_gap_after_foul in a check ball with a foul called on this team (when set), else
        press_gap."""
        s = self.style
        af = s.get("press_gap_after_foul")
        if af is not None and self.foul_cb is not None and self.foul_cb == self.cb_now:
            return float(af)
        return float(s["press_gap"])

    def play(self, view):
        """One call on the effect step's clock (the level's own play: the reference's)."""
        return BP.Reference.act(self, view)

    def placement(self, now, t):
        new = now.get("stoppages") != self.unit
        super().placement(now, t)
        if new:
            self.slide_tgt, self.slide_face = None, None
        live = (now.get("referee") or {}).get("live_in_s")
        if new and live is not None and float(live) > 0.0:  # the placement's time (its first live_in_s)
            self.placed_t = t - self.lead_s - (self.live_s - float(live))
            self.place_exact = self.placed_t  # (the walk-in's phase: the placement on the effect steps' clock)
            self.placed_hold = True

    def placed_holder(self):
        """The holder the referee placed holds the ball since the placement (its first call comes up to EVERY steps
        later: a hold_t0 0.1 s after placed_t would read as a holder that moved)."""
        if self.placed_hold:
            self.placed_hold = False
            if self.hold_t0 is not None and self.placed_t is not None and self.hold_t0 - self.placed_t < 0.5:
                self.hold_t0 = self.placed_t

    def offence(self, st, ref, t):
        self.placed_holder()
        return super().offence(st, ref, t)

    # -------------------------------------------------------------- low-18: off the ball, by the level's style
    def situation(self, now, ref):
        """The reference's (a static method there), the situation's kind kept for chase()."""
        out = BP.Reference.situation(now, ref)
        self.sit_now = out[0]
        return out

    def pick_target(self, st, t, sit):
        return super().pick_target(st, t, sit) if self.style["pickup"] else None

    def chase(self, st, b, vmax=0.5):
        """A low loose ball near: chased (style chase), else on defence the presser keeps pressing (a dribble seen low)
        and its mates keep their spots; otherwise it stands."""
        if self.style["chase"]:
            return super().chase(st, b, vmax)
        if self.sit_now == "theirs":
            return self.guard(st, b) if self.me == BP.PRESSER else self.defence_spot(st, b)
        return self.ready(st, "ready", "open") or self.stand(st)

    def crash(self, st):
        if self.style["crash"]:
            return super().crash(st)
        return self.ready(st, "ready", "open") or self.stand(st)

    def guard(self, st, b):
        """The press on a held ball (Reference.guard: a spot PRESS_GAP from the ball on its line to the ring, facing the
        ball, at PRESS_V) with the level's distance (press_gap_now: press_gap, or press_gap_after_foul), arms
        (press_arms), hands (press_hands) and tolerance (press_tol); the reference's own is (1.2, "ready", "close",
        0.08). Arms "up": a plan to ARMS_UP that did not take (its palms still below UP_PALMS_MIN with no arm plan
        running: a refused plan) is sent again."""
        s = self.style
        p = st["pose"]
        c = self.spec["hoop"]["ring_centre_xy_m"]
        u = np.array([c[0] - b[0], c[1] - b[1]])
        u = u / max(float(np.hypot(*u)), 1e-6)
        tgt = np.array(b[:2]) + self.press_gap_now() * u
        face = math.atan2(b[1] - p["y"], b[0] - p["x"])
        if s["press_arms"] == "up":
            pl = (st.get("plans") or {}).get("arms")
            running = bool(pl) and int(pl.get("done", 0)) < int(pl.get("rows", 0))
            palms = st.get("palms") or {}
            low = max(float((palms.get(h) or (0.0, 0.0, 9.0))[2]) for h in ("left", "right")) < UP_PALMS_MIN
            if self.arms == "up" and low and not running:
                self.arms = None
            arms = self.set_arms(st, ARMS_UP, "up")
        else:
            arms = self.set_arms(st, BP.ARMS_READY, "ready")
        return arms or self.hands_cmd(s["press_hands"]) or BP.walk_to(st, tgt, face=face, vmax=BP.PRESS_V,
                                                                      tol=s["press_tol"])

    def spacing(self, st, holder):
        """Reference.spacing (beyond the arc out of the holder's way) at the level's tolerance (spacing_tol)."""
        mates = sorted(k for k in (1, 2, 3) if k != (holder or BP.TAKER))
        spot = BP.court_spot(BP.SPACING[0] if self.me == mates[0] else BP.SPACING[1], self.spec["court"]["arc_radius_m"])
        return BP.walk_to(st, spot, face=math.atan2(-spot[1], -spot[0]), vmax=0.6, tol=self.style["spacing_tol"])

    def defence_spot(self, st, bxy):
        """Robots 2 and 3 on defence (style slide): the ball-side slide (SLIDE_*: a spot SLIDE_R from the ring on the
        ball's bearing turned SLIDE_THETA to its own side, SLIDE_HELP towards the ball on the ball's side, a new spot
        only beyond the dead-band SLIDE_DB), from the robot's own ball estimate (seen within 2 s; none yet: it stands;
        lost: it keeps its spot). Robot 1, or no slide: the reference's defence spot."""
        s = self.style
        if not s["slide"] or self.me == BP.PRESSER:
            return super().defence_spot(st, bxy)
        pre = self.ready(st, s["slide_arms"], s["slide_hands"])
        if pre is not None:
            return pre
        if bxy is not None:
            b = np.asarray(bxy[:2], float)
            c = np.asarray(self.spec["hoop"]["ring_centre_xy_m"][:2], float)
            side = 1.0 if self.me == 2 else -1.0
            ab = math.atan2(b[1] - c[1], b[0] - c[0])
            a = ab + side * SLIDE_THETA
            spot = c + SLIDE_R * np.array([math.cos(a), math.sin(a)])
            if side * ab > SLIDE_SIDE:  # the ball on its side: help towards it
                d = b - spot
                spot = spot + SLIDE_HELP * d / max(float(np.hypot(*d)), 1e-6)
            if self.slide_tgt is None or float(np.hypot(*(spot - self.slide_tgt))) > SLIDE_DB:
                self.slide_tgt = spot
                self.slide_face = math.atan2(b[1] - spot[1], b[0] - spot[0])
        if self.slide_tgt is None:
            return self.stand(st)
        return BP.walk_to(st, self.slide_tgt, face=self.slide_face, vmax=SLIDE_VMAX, tol=SLIDE_TOL)


def coarse_throw(d, p, ph, b=0):
    """L1's throw for walk-in program p started at phase ph: the throw the builder solved for that program's nominal
    check ball (the bin's centre facing, 8.5 m from the ring) at that phase, base b's grid centre (its genes, waist
    yaw, crouch gene and release ms), not re-aimed for the stance reached: (genes x, waist yaw, release ms, P nan)."""
    ph = min(max(int(ph), 0), int(d["meta"]["phases"]) - 1)
    cdl, cca, cn = (float(v) for v in d["a"][f"C_{p}_{ph}_{b}"])
    wg = d["a"].get(f"W_{p}_{ph}_{b}")
    x = np.array(d["meta"]["programs"][p]["base"][b]["x"] if wg is None else wg, float)
    x[0] = float(min(max(cca, 0.0), 1.0))
    return x, cdl, int(round(cn)), float("nan")


class ShootNow(OnTime):
    """L1 / L2: the holder of a check ball walks in and shoots (the reference's walk-in programs and throws:
    builtin_players walkin_*), never clearing and never walking with the ball otherwise (a ball it holds anywhere else:
    the reference's shot from where it stands, at most MAX_TURNS turns, no step); the others (low-18) play off the
    ball by the level's style (LEVEL_STYLE: the reference's spacing and press, the ball-side slide; no pick-up, chase
    or crash; up to low-17 they stood where they were; after a basket the check ball ends, D2). L2: the reference's walk-in shot (the program with the best planned P for the stance
    it will reach, then the plan for the stance reached under the 2 ms jitter). L1 (coarse): the program of its
    facing's bin (the nearest bin centre) and that program's nominal throw (coarse_throw: solved for the bin's centre
    facing and 8.5 m, never re-aimed for where the placement put the ring: up to 0.025 rad of facing, i.e. about
    0.2 m sideways at the ring, and 0.1 m of distance off; the release at the centre's ms, no choice under the
    jitter). Camera-only: the reference's perception (the holder needs none)."""

    def __init__(self, spec, seat, seed=0, coarse=False, coarse_share=0.0, style=None):
        super().__init__(spec, seat, seed, style=LEVEL_STYLE[1 if coarse else 2] if style is None else style)
        self.coarse_always = bool(coarse)
        self.coarse_share = float(coarse_share)  # L2: the share of its check balls it throws L1's coarse aim on
        self.coarse_seed = int(seed)
        self.coarse = bool(coarse)

    def placement(self, now, t):
        """A check ball: L2 draws whether it throws the coarse aim on it (L2_COARSE_SHARE; per robot and check ball,
        from the match's seed, so a replay and a rerun draw the same)."""
        unit = self.unit
        super().placement(now, t)
        if self.unit != unit and not self.coarse_always and self.coarse_share > 0.0:
            g = np.random.default_rng([self.coarse_seed, int(self.me), int(self.unit or 0), 2])
            self.coarse = bool(g.random() < self.coarse_share)

    def play(self, view):
        now = view["state"]
        st = now.get("robot")
        if st is None or st.get("fallen"):
            return None
        t = float(now.get("t", 0.0))
        self.placement(now, t)
        if st.get("has_ball") or self.mode in ("throw", "pickup"):
            return super().play(view)
        if self.style["offball"]:  # low-18: off the ball the reference's team play, by the level's style (LEVEL_STYLE)
            return super().play(view)
        self.perceive(view, st, t)
        home = self.waist_home(st)  # open control: the waist back to straight
        if home is not None:
            return home
        return self.ready(st, "ready", "open") or self.stand(st)

    def offence(self, st, ref, t):
        self.placed_holder()
        if self.mode in ("throw", "pickup") or st.get("ball_hand") == "left" or self.arms != "carry":
            return super().offence(st, ref, t)
        if any(pl["done"] < pl["rows"] for pl in st.get("plans", {}).values()):
            return None
        cmd = self.walk_in_shot(st, ref, t)  # a check ball (low-11: 8.4-8.6 m from the ring): walk in, shoot
        if cmd is not False:
            return cmd
        return self.shoot(st, ref, t, walk=False)

    def walkin_pick(self, st, phase):
        if not self.coarse:
            return super().walkin_pick(st, phase)
        d = BP.walkin_data(self.spec["hoop"]["ring_height_m"])
        r, bear = BP.ring_geometry(st, self.spec)
        if d is None or not BP.WALKIN_R[0] <= r <= BP.WALKIN_R[1]:
            return None
        progs = d["meta"]["programs"]
        drift = BP.WALKIN_START_DRIFT  # (low-12: the bins are the placement's facing; the start is after FALCON's settle)
        return min(range(len(progs)), key=lambda i: abs(-bear - float(progs[i]["yc"]) - drift)), 1.0

    def walkin_aim(self, st, p, phase):
        if not self.coarse:
            return super().walkin_aim(st, p, phase)
        return coarse_throw(BP.walkin_data(self.spec["hoop"]["ring_height_m"]), p, phase)


LEGS_GAP_S = 0.25  # L3's leg velocity: from its own two last decisions' leg angles at most this far apart (s)


class Level3(OnTime):
    """L3: the reference team's play (builtin_players.Reference: its walk-in shot, throw, turn programs, pick-up,
    take, defence with the press) with surer shots: its throw's joint rows start from its legs' state predicted to the
    step the command takes effect (low-11, agent LV: the reaction delay otherwise starts the open-loop throw from a
    stance 60 ms old: the walk-in shot in the solo world 43 and 45 of 60 against 58 and 57 with the prediction, 59
    without the delay); low-10's audited aim corrections for the table's throws (safe; no such throw: the reference's)
    and its own turn programs (extended: builtin_players.LEVEL_PROGRAMS on); every level's clock (OnTime).

    The prediction (low-13, agent BL3 2026-11-01): the legs' measured angles + LEAD_STEPS x their velocity estimated
    from the difference of the angles it measured at its own last two decisions (0.1 s apart), not the state's dq.
    Since low-12 the joint sensors report dq with 0.05 rad/s of noise per joint (body.toml [sensing]), twice the legs'
    true speed at a walk-in's throw (they stand 1.5 s after the walk): q + 0.06 s x dq started the throw 0.0099 rad
    (norm, 12 joints) from the true legs, twice the stale state's 0.0048, and the walk-in shot fell below L2's (solo
    world, 420 paired check balls: 330 against L2's 351; the release candidate's games: 65 % against 72 %); the
    angles' noise is 2e-4 rad, so the difference's velocity is good to about 0.003 rad/s (start error 0.0027 rad; solo
    361 of 420; of the first 120: the true dq 99, no delay 99, L2 97). The aim (walkin_plan's stance model, its feet)
    stays on the measured state (predicting it with the state's dq too: 86 of 120)."""

    def __init__(self, spec, seat, seed=0, style=None):
        super().__init__(spec, seat, seed, style=style)
        self.safe, self.extended = True, True
        self.legs_seen = []  # [(unit, state t, the legs' measured q)] of its last two decisions

    def act(self, view):
        now = view.get("state") or {}
        st = now.get("robot") or {}
        q = (st.get("joints") or {}).get("q")
        if q is not None and "t" in now and not st.get("fallen"):
            seen = [x for x in self.legs_seen if x[0] == now.get("stoppages")]  # (a new unit: placed anew)
            self.legs_seen = (seen + [(now.get("stoppages"), float(now["t"]), [float(v) for v in q[:12]])])[-2:]
        else:
            self.legs_seen = []
        return super().act(view)

    def guard(self, st, b):
        """The press on a held ball (builtin_players.Reference.guard: PRESS_GAP from the ball on its line to the ring,
        facing it, at PRESS_V; the level's press_gap: OnTime.guard), with the camera reference coach's arms (low-13,
        the coordinator 2026-11-01, agent BL3). The coach's presser flips between guard (ARMS_READY) and a chase or a
        lost ball (ARMS_CATCH, hands
        forward) as the shooter's wind-up takes the ball low; its plan back to ARMS_READY, made while the plan to
        ARMS_CATCH still runs, goes out a call or two later (its act scheduler, TeamQueue) and the low level refuses it
        (plan continuity: it no longer starts where the arm is); its player counts the arms as back and never resends,
        so they stay forward on the shooter-ring line (BU's level games: every refusal, 150-173 a level, the coach's;
        at the levels' releases its presser 1.27 m ahead with its palms at 0.98 m, median, 10 of 16 above 0.9 m; 15-19
        % of their shots blocked). L3's plans, 3 steps after their state, arrive in time and are not refused (its arms
        came down before the coach's releases, palms 0.57-0.64 m), so the refusal is taken as given here: a plan back
        to ARMS_READY while its arms' plan to ARMS_CATCH still runs (the state's plans) is not sent and the arms count
        as ARMS_READY, as the coach's player counts them. (Keeping the hands forward through every press instead
        stopped 13 of the coach's first 24 shots, 5 caught: far beyond the coach's defence.)"""
        pl = (st.get("plans") or {}).get("arms")
        if self.arms == "catch" and pl and int(pl.get("done", 0)) < int(pl.get("rows", 0)):
            self.arms = "ready"  # (the coach's plan back would be refused: the arms stay forward)
        return super().guard(st, b)

    def _skill_state(self, st, t):
        """The state its throw is planned on: the legs' joints extrapolated to the effect step by their velocity
        between its last two decisions (none without two decisions of this unit LEGS_GAP_S apart at most)."""
        s = super()._skill_state(st, t)
        j = s.get("joints") or {}
        if "q" not in j or len(self.legs_seen) < 2:
            return s
        (_, t1, q1), (_, t2, q2) = self.legs_seen
        if not 0.0 < t2 - t1 <= LEGS_GAP_S:
            return s
        q = [float(v) for v in j["q"]]
        for i in range(min(12, len(q))):  # the legs (the arbiter's order: legs, waist, arms)
            q[i] += self.lead_s * (q2[i] - q1[i]) / (t2 - t1)
        return {**s, "joints": {**j, "q": q}}
