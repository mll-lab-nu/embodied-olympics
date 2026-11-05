# Vendored by sports/basketball3x3/screen/pp_vendor.py from sports/basketball3x3/coach.py (the practice player
# is official level 3's program, repackaged: README.md, the practice player). Do not edit: rerun the script.
"""basketball3x3: the scripted team of the `match` format (team B, the platform side "opponent"; private_official in
sport.toml [package]: only the official world builds it, never the seat or a practice sandbox).

The levels (low-11, agent LV 2026-10-31; development opponents, not calibrated targets: README "The scripted
levels"). From low-11's check ball (8.4-8.6 m from the ring) every level's holder walks in
from it with the reference's walk-in data (builtin_players walkin_*: a walking program from the check ball's standing
state, then a whole-body throw for the stance reached); the levels differ in how surely they shoot it and in what
their other robots do; none of them plays by contact:

  L1  coarse     the holder walks its facing's bin's program and throws that program's nominal throw (coarse_throw:
                 the throw the builder solved for the bin's centre facing at 8.5 m, never re-aimed for where the
                 placement put the ring, the release at its centre ms); the others stand (no defence, no pick-up)
  L2  shooter    the holder plays the reference's walk-in shot (the program with the best planned P, the plan for
                 the stance reached under the 2 ms jitter); the others stand
  L3  reference  the reference team (builtin_players.Reference on each robot: its walk-in shot, pick-up, take after
                 the other team scores and defence with the press) with surer shots: its throws start from its legs'
                 state predicted to the step they take effect (its own reaction delay compensated), low-10's audited
                 aim corrections and its own turn programs for the table's throws (Level3); low-13: its three robots
                 under the camera reference coach's act scheduler, one act a decision (TeamQueue), so it defends as
                 that coach does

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

Platform parity (core 0.4.7, core/parity.py; Chi 10-24: the opponent plays under the seat's timing and information):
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


class OnTime(BP.Reference):
    """Every level's clock (agent T, low-10: a throw that starts one world step off its data's start can slip or
    miss): it decides for the step its commands take effect (the state's time read LEAD_STEPS later) and counts
    PLACE_S from the referee's placement (live_in_s), on the placement's decision grid (ScriptedTeam), so its check-ball
    play starts exactly PLACE_S after the placement, as its data was measured: the walk-in programs at phase 0, the
    table's throws at their start."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        m = spec.get("match") or {}
        self.dt = float(m.get("world_step_s", 0.02))
        self.live_s = float(m.get("check_ball_live_s", 0.5))
        self.lead_s = LEAD_STEPS * self.dt
        self.placed_hold = False

    def act(self, view):
        now = view.get("state") or {}
        if "t" in now:
            view = dict(view, state=dict(now, t=round(float(now["t"]) + self.lead_s, 6)))
        return self.play(view)

    def play(self, view):
        """One call on the effect step's clock (the level's own play: the reference's)."""
        return BP.Reference.act(self, view)

    def placement(self, now, t):
        new = now.get("stoppages") != self.unit
        super().placement(now, t)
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
    the reference's shot from where it stands, at most MAX_TURNS turns, no step); the others stand where they are
    (no defence, no pick-up, no chase; after a basket the check ball ends, D2). L2: the reference's walk-in shot (the program with the best planned P for the stance
    it will reach, then the plan for the stance reached under the 2 ms jitter). L1 (coarse): the program of its
    facing's bin (the nearest bin centre) and that program's nominal throw (coarse_throw: solved for the bin's centre
    facing and 8.5 m, never re-aimed for where the placement put the ring: up to 0.025 rad of facing, i.e. about
    0.2 m sideways at the ring, and 0.1 m of distance off; the release at the centre's ms, no choice under the
    jitter). Camera-only: the reference's perception (the holder needs none)."""

    def __init__(self, spec, seat, seed=0, coarse=False, coarse_share=0.0):
        super().__init__(spec, seat, seed)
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

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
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
        facing it, at PRESS_V), with the camera reference coach's arms (low-13, the coordinator 2026-11-01, agent
        BL3). The coach's presser flips between guard (ARMS_READY) and a chase or a lost ball (ARMS_CATCH, hands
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
