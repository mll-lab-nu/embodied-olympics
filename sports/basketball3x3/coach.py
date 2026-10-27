"""basketball3x3: the scripted team of the `match` format (team B, the platform side "opponent"; private_official in
sport.toml [package]: only the official world builds it, never the seat or a practice sandbox).

The levels are PLACEHOLDERS (2026-10-22: built from the screening's existing players; to be calibrated against the
entrant's oracle once the camera latency and the reaction delay D are measured):

  L1  shootnow   the holder shoots at once from where it holds the ball (turning to the ring first), never walks
                 with it; the others stand where they are (no press, no defence)
  L2  reflex     as L1, but every robot without the ball chases it whenever it sees it (hands closed: steals)
  L3  reference  the camera reference team of the team format (builtin_players.Reference on each robot)

Every level is a camera-only peer of the entrant: each of its robots is played by its own player instance on what a
team-format seat of that robot gets (its own state, the referee's information and the team's events of the unit; no
ball or other robot coordinates) and that robot's head camera image (the players' scene, the task's renderer), and
its commands go through the same action layer (RobotLayer.parse: the same shapes, the same real limits, a fallen
robot's command refused) and the same world.command as the entrant's.

Planning off the world thread (core 0.4.1, Match.platform_commands): at every EVERY-th world step without a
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
               a handicap) and its commands take effect the seat's D + L steps after it (decided_step, info_steps on
               every command: core/acts.ActionQueue holds and measures them like a seat's acts), i.e. at
               s + LEAD_STEPS + D + L: never sooner after the state they answer than a seat's act
  handicaps    a decision every EVERY steps, LEAD_STEPS older information than a seat that answers at once, each robot
               seeing only its own state and camera (a coach seat sees all three robots), and in real time no decision
               before its brain has started (its robots stand meanwhile); core/testkit t_parity lists them; nothing in
               its favour, so nothing is declared in sport.toml [[asymmetry]]
"""

from __future__ import annotations

import math
import os

import numpy as np

import builtin_players as BP
from core import parity

LEVELS = {1: "shootnow", 2: "reflex", 3: "reference"}
EVERY = 5  # it decides every 5 world steps (0.1 s, the built-in players' tick in core/local.py)
LEAD_STEPS = 3  # its planning budget = its reaction delay (world steps; 0.6 s of wall at x10: three renders, three players)
PROCESS = True  # the brain in its own process (False: a thread of the world's process; the same results)


class ShootNow(BP.Reference):
    """L1 / L2 (opt reflex): the holder shoots at once from where it holds the ball (the reference's check-ball
    handling, its hand swap and its throw); the others stand (L2: chase the ball when they see it). Camera-only: the
    reference's perception (builtin_players.Reference.perceive). After the screening's ShootNow (screen/hooks.py),
    which read the ball's true position."""

    def __init__(self, spec, seat, seed=0, reflex=False):
        super().__init__(spec, seat, seed)
        self.reflex = bool(reflex)

    def act(self, view):
        now = view["state"]
        st = now.get("robot")
        if st is None or st.get("fallen"):
            return None
        t = float(now.get("t", 0.0))
        self.placement(now, t)
        if st.get("has_ball") or self.mode == "throw":
            return super().act(view)
        self.perceive(view, st, t)
        home = self.waist_home(st)  # open control: the waist stays where the throw aimed it; turned back to straight
        if home is not None:
            return home
        bxy = None if self.ball is None or t - self.ball[1] > 2.0 else self.ball[0]
        if self.reflex and bxy is not None:
            return self.chase(st, bxy)
        return self.ready(st, "ready", "open") or self.stand(st)

    def offence(self, st, ref, t):
        if self.mode == "throw" or st.get("ball_hand") == "left" or self.arms != "carry":
            return super().offence(st, ref, t)
        if any(pl["done"] < pl["rows"] for pl in st.get("plans", {}).values()):
            return None
        p = st["pose"]
        face = math.atan2(-p["y"], -p["x"])
        if abs(BP.wrap(face - p["yaw"])) > math.radians(25):
            return {"type": "walk", "v": [0.0, 0.0, round(float(np.clip(1.5 * BP.wrap(face - p["yaw"]), -0.8, 0.8)), 2)]}
        if self.still_t is None or t - self.still_t < BP.SETTLE_S or (ref.get("live_in_s") or 0.0) > BP.EARLY_S:
            return self.stand(st)
        req = BP.shot_request(st, self.spec, self.bal, prefer=float(self.rng.choice(BP.ARCS)))
        if req is None:
            return self.stand(st)
        return self.throw(st, t, req)


def robot_player(level, spec, seat, seed):
    """One robot's player of level `level` (spec: that robot's team-format /spec)."""
    kind = LEVELS[int(level)]
    if kind == "reference":
        return BP.Reference(spec, seat, seed)
    return ShootNow(spec, seat, seed, reflex=kind == "reflex")


# ------------------------------------------------------------------------------------------------ the brain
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

    def decide(self, job):
        """job: {"robots": {n: observation}, "render": the frame's qpos state or None (no frame delivered yet), "cams":
        {n: [camera]}, "frame": the seat's frame stamps} -> [(n, act body)]."""
        import base64

        out = []
        for n, obs in job["robots"].items():
            p = self.players[n]
            view = {"state": obs, "observation": {}}
            if self.cam is not None and job.get("render") is not None:
                img = self.cam.draw(job["render"], job["cams"][n], 1)
                fr = job.get("frame") or {}
                view["observation"] = {"image_png_b64": base64.b64encode(img["png"]).decode(), "tiles": img["tiles"],
                                       **fr, "frames": [dict(c, camera=job["cams"][n][0].get("name"))
                                                        for c in fr.get("frames") or []]}
            body = p.act(view)
            if isinstance(body, dict):
                out.append((n, body))
        return out


class _Process:
    """Its brain in `python3 coach.py peer` (a pipe of pickles, as drone's peer pilot and table tennis' planner)."""

    def __init__(self, init):
        import subprocess
        import sys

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
        if not self.jobs and k % EVERY == 0 and playing:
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
            # core 0.4.7: decided at k + LEAD_STEPS on the state of k and the frame of k_frame; in effect D + L later
            decided = int(k) + LEAD_STEPS
            info = {"state": int(k), **({"camera": int(k_frame)} if k_frame is not None else {})}
            self.n_jobs += 1
            self.timing["jobs"] += 1
            self.jobs.append({"k_eff": decided + self.seat.lead(), "decided": decided, "info": info,
                              "unit": match.unit(), "fut": self.brain.submit(job)})
        return out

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
