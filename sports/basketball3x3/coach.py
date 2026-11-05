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

import builtin_players as BP
from core import parity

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


def robot_player(level, spec, seat, seed):
    """One robot's player of level `level` (spec: that robot's team-format /spec)."""
    kind = LEVELS[int(level)]
    if kind == "reference":
        return Level3(spec, seat, seed)
    return ShootNow(spec, seat, seed, coarse=kind == "coarse", coarse_share=L2_COARSE_SHARE if kind == "shooter" else 0.0)


# ------------------------------------------------------------------------------------------------ the brain
class TeamQueue(BP.CoachReference):
    """L3's three players under the camera reference coach's act scheduler (low-13, the coordinator 2026-11-01: L3
    defends as the camera reference coach does, reusing its code): builtin_players.CoachReference.act, one act a
    decision: the holder's command first (its walk-in and throw keep their timing), else the command that has waited
    longest; a robot whose command has not gone out is not asked again; a new unit drops the commands not sent. On
    defence its robots' commands so go out up to two decisions after the state they answer, as the coach's do (a call
    every 5 steps, one act a call), and an arm plan that no longer starts where the arm is by then is refused by the
    low level while its player counts its arms as moved, so a presser can stand in its "catch" arms (hands forward)
    on the shooter-ring line, as the coach's defender does (agent BL3: the coach's robots' only refusals in BU's level
    games, 150-173 a level, all plan continuity; at the levels' releases its defender stood 1.27 m ahead with its
    palms at 0.98 m, median, where L3's stood 1.50 m ahead with them at 0.57). Each robot still sees only its own
    state and image (tiles: the brain draws one image a robot)."""

    @staticmethod
    def tiles(obs):
        return obs  # {robot: its own observation}: the brain's per-robot views, not a coach seat's tiled image


class _Brain:
    """The team's three players and their camera, where it plans (its process or a thread)."""

    def __init__(self, init):
        self.cam = None
        if init.get("scene") is not None:  # (None: no images, the players play blind; the tests without a renderer)
            from core.observe import CameraWorker

            self.cam = CameraWorker(init["scene"], init.get("renderer"))
        self.players = {
            n: robot_player(init["level"], init["specs"][n], f"{init['team']}{n}", init["seed"]) for n in init["specs"]
        }
        self.queue = None  # L3: its players under the coach's act scheduler (TeamQueue)
        if LEVELS[int(init["level"])] == "reference":
            n0 = min(init["specs"])
            self.queue = TeamQueue(init["specs"][n0], init["team"], init["seed"], players=self.players)

    def decide(self, job):
        """job: {"robots": {n: observation}, "render": the frame's qpos state or None (no frame delivered yet), "cams":
        {n: [camera]}, "frame": the seat's frame stamps} -> [(n, act body)]."""
        import base64

        views = {}
        for n, obs in job["robots"].items():
            view = {"state": obs, "observation": {}}
            if self.cam is not None and job.get("render") is not None:
                img = self.cam.draw(job["render"], job["cams"][n], 1)
                fr = job.get("frame") or {}
                view["observation"] = {"image_png_b64": base64.b64encode(img["png"]).decode(), "tiles": img["tiles"],
                                       **fr, "frames": [dict(c, camera=job["cams"][n][0].get("name"))
                                                        for c in fr.get("frames") or []]}
            views[n] = view
        if self.queue is not None:  # L3: one act a decision, as the coach's seat (TeamQueue)
            if not views:
                return []
            first = views[min(views)]["state"]
            now = {k: v for k, v in first.items() if k not in ("robot", "your_robot", "seat")}
            now["robots"] = {str(n): v["state"].get("robot") for n, v in views.items()}
            body = self.queue.act({"state": now, "observation": {n: v["observation"] for n, v in views.items()}})
            if not isinstance(body, dict):
                return []
            n = next((m for m in views if str(m) == str(body.get("entity"))), None)
            return [] if n is None else [(n, {k: v for k, v in body.items() if k != "entity"})]
        out = []
        for n, view in views.items():
            body = self.players[n].act(view)
            if isinstance(body, dict):
                out.append((n, body))
        return out


def brain_cpus() -> list:
    """The CPUs of the brain's process: the platform side's own CPUs (core 0.5.5: RO_PLATFORM_CPUS, "last:N" of the
    world's container or a list, within it; core/workers.platform_cpus), [] when none are set (then it shares the
    world process's CPUs, as before). Agent BJ, x1 (2026-11-03): started on the world's CPUs, the brain's start-up
    (imports, the scene, the renderer, its first decisions) stalled the world thread 100-170 ms at the match start."""
    try:
        from core.workers import platform_cpus

        return sorted(platform_cpus())
    except Exception:  # noqa: BLE001 - an older core, no affinity on this system: the world's CPUs, as before
        return []


class _Process:
    """Its brain in `python3 coach.py peer` (a pipe of pickles, as drone's peer pilot and table tennis' planner), on
    brain_cpus() from its first instruction: the thread that starts it moves there first and the process inherits
    its CPUs at the fork (that thread, the _Worker's, then runs there too: it only passes the jobs)."""

    def __init__(self, init):
        import subprocess
        import sys
        import threading

        self.cpus = brain_cpus()
        if self.cpus:
            try:
                os.sched_setaffinity(threading.get_native_id(), self.cpus)
            except (AttributeError, OSError):
                self.cpus = []
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        here = os.path.dirname(os.path.abspath(__file__))
        self.proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "peer"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=here,
            env=env,
        )
        self._send(init)
        if self._recv() != "ready":
            raise RuntimeError("the scripted team's process did not start")

    def _send(self, obj):
        import pickle
        import struct

        b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.write(struct.pack("<Q", len(b)) + b)
        self.proc.stdin.flush()

    def _recv(self):
        import pickle
        import struct

        h = self.proc.stdout.read(8)
        if len(h) < 8:
            raise EOFError("the scripted team's process closed its pipe")
        return pickle.loads(self.proc.stdout.read(struct.unpack("<Q", h)[0]))

    def decide(self, job):
        self._send(job)
        ok, value = self._recv()
        if not ok:
            raise RuntimeError(value)
        return value

    def close(self):
        """Its stdin closed: the process ends after the job it may be running (never waited for here)."""
        try:
            self.proc.stdin.close()
        except OSError:
            pass


class _Worker:
    """One helper thread that first starts the brain (its process, else in this thread) and then runs the jobs one at
    a time in submission order: the world's thread never waits for the start or a decision (except wait=True)."""

    def __init__(self, init, process=True):
        from concurrent.futures import ThreadPoolExecutor

        self.impl = None
        self.ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bb3-coach")
        self.ready = self.ex.submit(self._start, init, process)

    def _start(self, init, process):
        if process:
            try:
                self.impl = _Process(init)
                return
            except Exception:  # noqa: BLE001 - no processes here: this thread does the same work
                pass
        self.impl = _Brain(init)

    def submit(self, job):
        return self.ex.submit(lambda: self.impl.decide(job))

    def close(self):
        self.ex.shutdown(wait=False, cancel_futures=True)
        if self.impl is not None and hasattr(self.impl, "close"):
            self.impl.close()


def _peer_main():
    """The brain's process: the init, then jobs until stdin closes."""
    import pickle
    import struct
    import sys

    try:
        os.nice(2)  # below the world's thread, like the platform's plan workers
    except OSError:
        pass
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer

    def recv():
        h = inp.read(8)
        if len(h) < 8:
            raise EOFError
        return pickle.loads(inp.read(struct.unpack("<Q", h)[0]))

    def send(obj):
        b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        out.write(struct.pack("<Q", len(b)) + b)
        out.flush()

    brain = _Brain(recv())
    send("ready")
    while True:
        try:
            job = recv()
        except EOFError:
            return
        try:
            send((True, brain.decide(job)))
        except Exception as exc:  # noqa: BLE001
            import traceback

            send((False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}"))


# ------------------------------------------------------------------------------------------------ the platform side
class ScriptedTeam:
    """The match format's team B. The plugin calls due(match, k, wait) at every boundary (Match.platform_commands);
    its commands, recorded, come back through Match.apply("opponent", cmd)."""

    def __init__(self, level, seed=0, team="B", timing=None):
        if int(level) not in LEVELS:
            raise ValueError(f"opponent level must be one of {sorted(LEVELS)}")
        self.level, self.seed, self.team = int(level), int(seed), team
        self.brain, self.jobs, self.n_jobs = None, [], 0
        self.timing = {"jobs": 0, "late": 0, "late_steps_max": 0, "dropped": 0, "refused": 0, "errors": 0,
                       "waited_s": 0.0}
        # core 0.4.7 (core/parity.py): the seat's timing (the Host's MatchConfig.timing, else sport.toml); the link
        # keeps every step's frame and hands back the one the seat's camera delivers (its views only: the commands'
        # timing goes through decided_step to the core's queue, which measures it)
        self.seat = timing if timing is not None else parity.SeatTiming()
        self.link = parity.PlatformLink(self.seat, "opponent")
        self.view_unit, self.drawn = None, True
        self.k0 = 0  # the current unit's first step: decisions every EVERY steps from it, timed so that their
        # commands take effect a multiple of EVERY steps after the placement (LEAD_STEPS + L after the decision)

    def due(self, match, k, wait):
        """Its commands due at the boundary before step k ([(side, cmd)]), and a new decision when none is in flight.
        A decision of an ended unit (a reviewed stoppage since its snapshot) is dropped, as the core drops an entrant's
        acts."""
        import time

        out = []
        playing = match.phase().state == "playing"
        frame = None
        if playing:  # the seat's camera: this step's frame kept, the one delivered now returned (L_cam steps older)
            if match.unit() != self.view_unit:
                self.link.reset_views()  # a new unit: the frames start again (a seat's camera too)
                self.view_unit = match.unit()
                self.k0 = int(k)  # the unit's first step (the referee's placement): its decision grid
            frame = self.link.sense("camera", int(k), match.platform_frame())
        while self.jobs and self.jobs[0]["k_eff"] <= k:
            job = self.jobs[0]
            if job["unit"] != match.unit():
                self.jobs.pop(0)
                self.timing["dropped"] += 1
                continue
            if not job["fut"].done():
                if not wait:
                    break
                t0 = time.perf_counter()
                job["fut"].result()
                self.timing["waited_s"] += time.perf_counter() - t0
            self.jobs.pop(0)
            late = int(k - job["k_eff"])
            try:
                acts = job["fut"].result() or []
            except Exception:  # noqa: BLE001 - real time: a failed decision is none (counted), the world goes on
                if wait:
                    raise
                self.timing["errors"] += 1
                acts = []
            if late > 0 and acts:
                self.timing["late"] += 1
                self.timing["late_steps_max"] = max(self.timing["late_steps_max"], late)
            for n, body in acts:
                cmd = match.platform_parse(n, body)
                if cmd is None:
                    self.timing["refused"] += 1
                    continue
                out.append((match.platform_side, {**cmd, **({"late_steps": late} if late > 0 else {}),
                                                  "decided_step": job["decided"], "info_steps": dict(job["info"])}))
        if not self.jobs and (k - self.k0) % EVERY == (EVERY - LEAD_STEPS - self.seat.lead()) % EVERY and playing:
            if self.brain is None:
                self.brain = _Worker(self._init(match), PROCESS)
            if not self.brain.ready.done() and not wait:
                return out  # real time: its robots stand until the brain has started
            if not wait and self.brain.ready.exception() is not None:
                self.timing["errors"] += 1  # real time: a brain that could not start leaves its robots standing
                return out
            self.brain.ready.result()  # (wait: a start that failed raises here)
            k_frame = self.link.step_of("camera") if frame is not None and self.drawn else None
            job = match.platform_snapshot(frame if k_frame is not None else None, k_frame, int(k))
            # core 0.4.7: decided at k + LEAD_STEPS on the state of k and the frame of k_frame; in effect L later
            decided = int(k) + LEAD_STEPS
            info = {"state": int(k), **({"camera": int(k_frame)} if k_frame is not None else {})}
            self.n_jobs += 1
            self.timing["jobs"] += 1
            self.jobs.append({"k_eff": decided + self.seat.lead(), "decided": decided, "info": info,
                              "unit": match.unit(), "fut": self.brain.submit(job)})
        return out

    def prestart(self, match):
        """The brain started now (its process on brain_cpus(), off the world's thread), before the match starts: the
        live match service calls it while the seats prepare (plugin BasketballMatch.__init__), so its start-up is
        over when the world runs. Elsewhere the first decision starts it (due), as before."""
        if self.brain is None:
            self.brain = _Worker(self._init(match), PROCESS)

    def _init(self, match):
        init = {**match.platform_init(), "level": self.level, "seed": self.seed, "team": self.team}
        self.drawn = init.get("scene") is not None  # (no scene: its players play blind, no frame is used)
        return init

    def close(self):
        if self.brain is not None:
            self.brain.close()
            self.brain = None


if __name__ == "__main__":
    import sys as _sys

    if _sys.argv[1:2] == ["peer"]:
        _peer_main()
