"""The scripted pilot of the match format (seat race.OPP, "opponent"): a pilot flown inside the simulator, part of the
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
import os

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
        sp = world.spec(R.OPP)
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
        lane, delay = bp.start_lane(world.slot_of[R.OPP], len(world.seats), exact=False)   # its slot's half, 0.2 m off
        self.pilot.plan.cross_off[1] = lane
        delay = max(delay, GIVE_START_S.get(self.level, 0.0))   # L1, L2: the player gets a clean start
        self.go_k = round(delay / R.DT)

    def control(self, world):
        me = world.crafts[R.OPP]
        k = world.tick
        st = me.status(truth=True)   # the platform's fly controller: the true state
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


# ================================================================================================ the peer pilot
# Revision 9 (the lead's decision of 2026-10-21: the fixed opponents L1-L3 are peers of the player): the match's
# opponent is our camera reference flown as the platform side. It sees what a player sees (its own drone's
# observation fields and its FPV image, drawn with the task's renderer from the players' scene, 30 ms late), acts
# through the player's interface (the task's action level: at the low level acro commands lowered in its own process
# by our reference velocity skill, at the high level fly commands flown by the platform's fly controller in the world,
# as a high-level player's are) with the player's timing (a decision at most every PEER_EVERY = 3 control steps while
# none is in flight; core 0.5.0, Chi 10-29: a command takes effect when its plan is done + the player's act lead L,
# its planning time being its own program latency, as a player's is), and plans in a process of its own, on reserved
# cores, drawing its FPV image with EGL when there is a GPU (core 0.4.1 Match.platform_commands: its commands are recorded rows, the replay applies them and never plans). The level sets
# only its pace and start: PEER[level].

# Revision 10 (the sport owner's decision of 2026-10-22, the re-ladder): L1 = the revision-9 L1; L2 = the revision-9
# L3 (the reference's own pace with the true course) on the level-3 circuit; L3 = the RL racing policy (rl_pilot.py)
# on the level-3 circuit. course_level: the circuit the level flies (plugin.MATCH_COURSE says the same).
PEER = {1: dict(pace=0.3, vmax=5.0, give_s=10.0),      # 0.3 x the reference's cornering speed, 5 m/s, 10 s late
        2: dict(pace=1.0, vmax=25.0, give_s=0.5, true_course=True, course_level=3),   # the reference's own pace,
                                                       # 0.5 s late, the true course (declared asymmetry, sport.toml D11)
        3: dict(rl=True, weights="rl/rl_pilot_v1.npz", course_level=3)}   # the RL racing policy: acro commands at
                                                       # either action level, the true world state (declared, D11)
RETIRED_PEERS = {"rev9_L2": dict(pace=0.9, vmax=15.0, give_s=0.0)}   # the revision-9 L2 (0.9 x, 15 m/s, at once):
                                                       # retired from the ladder, kept for screening only
PEER_EVERY = 3                                         # control steps between its decision points (its own period)
PEER_PROCESS = True                                    # its own process (False: a thread; the same results)


def keep_clear_peer(v, pos, others):
    """builtin_players.keep_clear with wider margins (the peer is the courteous one): a drone it sees on course to
    meet within 2.5 s nearer than 1.2 m: it does not close on it at all within 4 m (1 m/s more per metre beyond, up to
    12 m) and stops inside 3.5 m."""
    s = 1.0
    for p, vo in others:
        d = np.asarray(p, float) - pos
        dist = float(np.linalg.norm(d))
        if dist > 12.0 or dist < 1e-6:
            continue
        vr = np.asarray(vo, float) - v
        vv = float(vr @ vr)
        t = 0.0 if vv < 1e-9 else min(max(-float(d @ vr) / vv, 0.0), 2.5)
        if float(np.linalg.norm(d + vr * t)) > 1.2:
            continue
        u = d / dist
        along = float(v @ u)
        if along <= 1e-6:
            continue
        limit = 0.0 if dist < 4.0 else 1.0 * (dist - 4.0)
        s = min(s, max(0.0, (limit + float(np.asarray(vo, float) @ u)) / along))
        if dist < 3.5:
            s = 0.0
    return float(min(1.0, max(0.0, s)))


class Courteous(bp.Persistent):
    """The reference's traffic tracks (its camera only) with the peer's wider margins (keep_clear_peer), a drone
    seen at two decisions in a row (as Persistent). A drone that drops out of its view (its camera tilts up when it
    brakes) is remembered for MEMORY_S, moving on at its last velocity."""

    MEMORY_S = 1.0

    def see(self, rgb, hsv, robot, t):
        out = self.t.see(rgb, hsv, robot, t)
        seen = [(np.asarray(p, float), np.asarray(vo, float), float(ts)) for p, vo, ts in self.t.tracks]
        mem = [m for m in getattr(self, "mem", []) if t - m[2] <= self.MEMORY_S
               and not any(float(np.linalg.norm(q - (m[0] + m[1] * (t - m[2])))) < 2.0 for q, _, _ in seen)]
        self.mem = mem + seen
        self.t.tracks = [list(x) for x in seen] + [[p + vo * (t - ts), vo, ts] for p, vo, ts in mem]
        return out

    def adjust(self, v, pos, gate=None, corr=None, skip=None):
        v = np.asarray(v, float)
        others = [(np.asarray(p, float), vo) for p, vo, _ in self.t.tracks]
        f_skip = 1.0
        if skip is not None and others:            # revision 20: the drone it is passing (Reference._overtake): only
            k = min(range(len(others)), key=lambda i: float(np.linalg.norm(others[i][0] - skip)))   # its close rule
            if float(np.linalg.norm(others[k][0] - skip)) < 1.0:
                f_skip = bp.keep_clear(v, pos, [others[k]], clear=bp.PASS_CLEAR_M, stop=1.0)
                others = others[:k] + others[k + 1:]
        f = min(f_skip, keep_clear_peer(v, pos, others))
        used, self.prev = max(f, self.prev), f
        return v * used


def course_truth(seed, level):
    """heat -> the true course of that heat (gates, panels, this heat's shutter periods and phases): L2's
    map (its declared asymmetry; it still sees the other drones only through its camera)."""
    gates = R.course(seed, level)
    panels = R.panels_for(gates, seed, level)

    def f(heat):
        return {"gates": [(g.center, g.normal) for g in gates],
                "panels": [{"center": p.center, "dir": np.array([math.cos(p.yaw), math.sin(p.yaw), 0.0])}
                           for p in panels],
                "shutters": [{"gate": s.gate.number, "amplitude": s.amplitude, "period": s.period, "phase": s.phase}
                             for s in R.shutters_for(gates, seed, level, heat)]}
    return f


def _peer_player(spec, level, action_level, seed, lv=None):
    """The reference at the level's pace (a new pilot every heat, as the reference makes one); level 3 with
    the true course."""
    lv = dict(lv or PEER[int(level)])
    base = bp.OpenReference if action_level == "low" else bp.Reference
    truth = course_truth(int(seed), int(lv.get("course_level", level))) if lv.get("true_course") else None

    class PeerReference(base):
        def act(self, view):
            st = view["state"]
            if st.get("heat") != self.heat and "robot" in st:
                super().act({"state": {**st, "time_s": -1.0}})        # make this heat's pilot (no command yet)
                self.pilot.plan.A_LAT = bp.Planner.A_LAT * lv["pace"] ** 2
                self.pilot.plan.V_GATE = bp.Planner.V_GATE * lv["pace"]
                self.pilot.plan.vmax = self.pilot.vmax = lv["vmax"]
                self.go_t = max(self.go_t, lv["give_s"])
                self.next_t = 0.0
                if self.traffic is not None:
                    self.traffic = Courteous(getattr(self.traffic, "t", self.traffic))
                    self.traffic.t.MEMORY_S = 0.0     # Courteous keeps its own memory of drones out of view
                if self.shared:                       # gate 1 is exact from /spec start: its slot's half exactly
                    lane, _ = bp.start_lane(int(st.get("start_slot") or 0),
                                            int((self.spec.get("other_drones") or {}).get("count", 1)) + 1, exact=True)
                    self.pilot.plan.cross_off[1] = lane
            return super().act(view)

    return PeerReference(spec, R.OPP, seed, truth=truth)


def _png_view(worker, render) -> dict:
    """The image as a player's observe delivers it: core 0.4.7, with the same stamps (frames[].step: the step the image
    was taken, delivered_step: the step it is delivered; builtin_players.image_age reads them), so the peer knows the
    image's age as a player does."""
    import base64
    out = worker.draw(render["state"], render["cams"], 1)
    view = {"image_png_b64": base64.b64encode(out["png"]).decode(), "tiles": out["tiles"]}
    if render.get("frame_step") is not None:
        view["frames"] = [{"camera": "fpv", "step": int(render["frame_step"])}]
        view["delivered_step"] = int(render["delivered_step"])
    return view


class _PeerBrain:
    """The pilot and its camera, where it plans (its process or a thread)."""

    def __init__(self, init):
        self.rl = None
        if (init.get("peer") or {}).get("rl"):           # the RL level (L3): the true state, no camera
            import rl_pilot
            self.rl = rl_pilot.RLBrain(init)
            return
        from core.observe import CameraWorker
        self.cam = CameraWorker(init["scene"], init.get("renderer"))
        self.player = _peer_player(init["spec"], init["level"], init["action_level"], init["seed"], init.get("peer"))

    def decide(self, job):
        if self.rl is not None:
            return self.rl.decide(job)
        st = job["state"]
        p = self.player
        wants = (p.heat != st.get("heat")) or float(st["time_s"]) >= float(p.next_t) - 1e-6
        view = {"state": st, "observation": _png_view(self.cam, job["render"]) if wants and job["render"] else {}}
        body = p.act(view)
        return body if isinstance(body, dict) else None


def peer_cpus() -> list[int]:
    """The cores its process is pinned to, so that its strength does not follow the host's load (as table tennis'
    planner's reserved cores; the world's thread keeps off them): RO_PEER_opponent_CPUS (core/taskspec.py
    RO_<KIND>_<SEAT>_CPUS, the deployment's choice, e.g. "6-7"), else the platform seat's CPUs (sport.toml
    [platform_seat] cpus, RO_PLATFORM_CPUS: the world's other threads and processes leave them; PLATSEAT, Chi 11-02),
    else the last two of this process's cores when it has four or more (the last one with two or three; none with one:
    unpinned)."""
    v = os.environ.get(f"RO_PEER_{R.OPP}_CPUS", "")
    if v:
        out = set()
        for part in v.split(","):
            a = part.split("-")
            out.update(range(int(a[0]), int(a[-1]) + 1))
        return sorted(out)
    from core import workers
    plat = workers.platform_cpus()
    if plat:
        return sorted(plat)
    try:
        have = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return []
    n = 2 if len(have) >= 4 else 1 if len(have) >= 2 else 0
    return have[-n:] if n else []


def gpu_present() -> bool:
    """A GPU device in this container (EGL may work; the process checks and falls back to osmesa)."""
    return any(os.path.exists(p) for p in ("/dev/nvidia0", "/dev/dri/renderD128"))


class _PeerProcess:
    """Its brain in `python3 opponent_pilot.py peer` (a pipe of pickles, as table tennis' opponent planner), pinned to reserved
    cores (peer_cpus), its FPV image drawn with EGL when the container has a GPU and EGL works, else with osmesa, with
    LP_NUM_THREADS set to its cores."""

    def __init__(self, init):
        cpus = list(init.get("cpus") or [])
        self.runtime = {"cpus": cpus, "gl": None}
        for gl in (("egl", "osmesa") if gpu_present() else ("osmesa",)):
            if self._spawn(init, gl, cpus):
                self.runtime["gl"] = gl
                break
        else:
            raise RuntimeError("the peer pilot's process did not start")
        import sys
        print(f"drone peer pilot: process on cpus {cpus or 'unpinned'}, gl {self.runtime['gl']}", file=sys.stderr)

    def _spawn(self, init, gl, cpus) -> bool:
        import subprocess
        import sys
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), MUJOCO_GL=gl,
                   PYOPENGL_PLATFORM=gl, LP_NUM_THREADS=str(max(1, len(cpus) or 1)),
                   RO_PEER_PIN=",".join(str(c) for c in cpus))
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "peer"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, cwd=os.path.dirname(os.path.abspath(__file__)), env=env)
        try:
            self._send(init)
            ok = self._recv() == "ready"
        except (EOFError, OSError):
            ok = False
        if not ok:
            self.close()
        return ok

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
            raise EOFError("the peer pilot's process closed its pipe")
        return pickle.loads(self.proc.stdout.read(struct.unpack("<Q", h)[0]))

    def decide(self, job):
        self._send(job)
        ok, value = self._recv()
        if not ok:
            raise RuntimeError(value)
        return value

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()


class _PeerWorker:
    """One helper thread that first starts the brain (its process, else in this thread: the same results) and then
    runs the jobs one at a time in submission order: the world's thread never waits for the start or a plan (except
    where there is no wall clock: due(wait=True))."""

    def __init__(self, init, process=True):
        from concurrent.futures import ThreadPoolExecutor
        self.impl = None
        self.ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drone-peer")
        self.ready = self.ex.submit(self._start, init, process)

    def _start(self, init, process):
        if process:
            try:
                self.impl = _PeerProcess(init)
                return
            except Exception:  # noqa: BLE001 - no processes here: this thread does the same work
                pass
        self.impl = _PeerBrain(init)

    def submit(self, job):
        return self.ex.submit(lambda: self.impl.decide(job))

    def close(self):
        self.ex.shutdown(wait=False, cancel_futures=True)
        if self.impl is not None and hasattr(self.impl, "close"):
            self.impl.close()


def _peer_main():
    """The peer pilot's process: the init (scene, spec, level, action level, seed), then jobs until stdin closes."""
    import pickle
    import struct
    import sys
    try:
        os.nice(2)                  # below the world's thread, like the platform's plan workers
    except OSError:
        pass
    pin = {int(c) for c in os.environ.get("RO_PEER_PIN", "").split(",") if c}

    def pin_all():
        """Its reserved cores for every thread (Mesa's llvmpipe threads start after the first one is pinned)."""
        if not pin:
            return
        for t in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(t), pin)
            except (ProcessLookupError, OSError):
                pass
    pin_all()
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

    init = recv()
    if os.environ.get("MUJOCO_GL") == "egl":     # does EGL work here? (else the parent starts it with osmesa)
        try:
            from mujoco.egl import GLContext
            ctx = GLContext(8, 8)
            ctx.make_current()
            ctx.free()
        except Exception as exc:  # noqa: BLE001
            send(f"no egl: {type(exc).__name__}: {exc}")
            return
    brain = _PeerBrain(init)
    pin_all()
    send("ready")
    while True:
        try:
            job = recv()
        except EOFError:
            return
        try:
            send((True, brain.decide(job)))
            pin_all()                   # (threads a renderer starts on its first image)
        except Exception as exc:  # noqa: BLE001
            import traceback
            send((False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}"))


class PeerPilot:
    """The match's opponent from revision 9: race.Heat calls start(world) for every heat and control(world) before
    every step (the high level's in-world fly controller); the plugin calls due(match, k, wait) at every boundary
    (Match.platform_commands) and apply(world, cmd) for its recorded commands."""

    peer = True

    def __init__(self, level, action_level="low", seed=0):
        self.level, self.action_level, self.seed = int(level), action_level, int(seed)
        self.rl = bool(PEER.get(self.level, {}).get("rl"))
        self.brain, self.jobs, self.n_jobs = None, [], 0
        self.timing = {"jobs": 0, "latency_steps_max": 0, "dropped": 0, "waited_s": 0.0}
        self.heat_no, self.ctl = None, None
        self.views, self.views_heat = [], None          # core 0.4.7: [(k, render snapshot)] of this heat (parity)

    # ---------------------------------------------------------------- the world (deterministic, replayed)
    def start(self, world):
        self.heat_no = world.round_no
        self.timing["dropped"] += len(self.jobs)
        self.jobs = []                                   # (a job still running finishes unused)
        self.ctl = (flyskill.FlyController(_skill_spec()) if self.action_level == "high" and not self.rl
                    else None)                         # the RL level sends acro commands at either action level

    def control(self, world):
        """The high level: the platform's fly controller's next acro command every 2 control steps (as FlyLayer.tick
        gives a high-level player's drone)."""
        if self.ctl is None or world.tick % 2:
            return
        me = world.crafts[R.OPP]
        cmd = self.ctl.step(self._state(world, me))
        if cmd and cmd.get("type") == "acro":
            me.act({x: cmd[x] for x in ("throttle", "rates", "duration")})

    @staticmethod
    def _state(world, me):
        st = me.status(truth=True)   # the platform's fly controller: the true state
        st.update(step=world.tick, heat=world.round_no, world="running", flight_over=me.done)
        return st

    def apply(self, world, cmd):
        """One of its commands at its effect step (live or replayed): acro to its drone, fly to its controller."""
        me = world.crafts[R.OPP]
        if me.done:
            return {"ignored": "its flight of this unit is over"}
        if cmd.get("type") == "acro":
            me.act({x: cmd[x] for x in ("throttle", "rates", "duration")})
            return {"applied_tick": world.tick}
        if cmd.get("type") == "fly" and self.ctl is not None:
            low = self.ctl.fly(cmd["vx"], cmd["vy"], cmd["vz"], cmd["yaw_rate"], cmd["duration"],
                               self._state(world, me))
            if low and low.get("type") == "acro":
                me.act({x: low[x] for x in ("throttle", "rates", "duration")})
            return {"applied_tick": world.tick}
        return {"noop": True}

    # ---------------------------------------------------------------- its planning (live only; never in a replay)
    def due(self, match, k, wait):
        """Its commands at the boundary before step k ([(side, cmd)]), and a new decision when none is in flight: the
        snapshot of step k (its observation now and its camera's render job), planned in its own process. Core 0.5.0
        (Chi 10-29): a command is handed to the core when its plan is done and takes effect at that boundary + L, as a
        seat's act does at its receipt + L; its planning time is its own program latency (effect step - decision
        step, final.json reaction.platform). wait=False (real time) hands over only finished plans; wait=True (no wall
        clock: core/local.py, the practice worlds) waits for every plan decided before k, so a plan takes effect at
        the next boundary after its decision."""
        import time
        out = []
        heat = match.ev.heat
        while self.jobs and self.jobs[0]["decided"] < k:
            job = self.jobs[0]
            if job["heat"] != heat.number:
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
            body = job["fut"].result()
            if body is None:
                continue
            lat = int(k - job["decided"])                # its program latency so far (the core adds L)
            self.timing["latency_steps_max"] = max(self.timing["latency_steps_max"], lat)
            out.append((R.OPP, {**body, "decided_step": job["decided"], "info_steps": job["info"]}))   # core 0.4.7
        # core 0.4.7 (Chi 10-24, core/parity.py): its camera image is the one a player's observe delivers, taken
        # camera_latency_steps before the decision (the seat's frame of step c arrives at c + L_cam); before, it drew
        # the image of the decision step itself, 20 ms fresher than a player's
        lat = int(getattr(match, "cam_latency", 0) or 0)
        if not self.rl and match.flying(R.OPP):
            if self.views_heat != heat.number:
                self.views, self.views_heat = [], heat.number
            self.views.append((int(k), {"state": match.render_state(), "cams": match.cameras(R.OPP)}))
            while len(self.views) > 1 and self.views[1][0] <= int(k) - lat:
                self.views.pop(0)
        if not self.jobs and k % PEER_EVERY == 0 and match.flying(R.OPP):
            view = None if self.rl else next((v for kk, v in self.views if kk <= int(k) - lat), None)
            k_view = None if self.rl or view is None else self.views[0][0]
            if not self.rl and view is None:             # no image delivered yet (the heat's first steps)
                return out
            if self.brain is None:
                self.brain = self._start(match)
            # the RL level reads the true state (declared DP2: its own drone's true state and the per-gate calls);
            # the camera levels get a player's observation (sensors only, the timing system's laps)
            st = match._observe(R.OPP, truth=bool(self.rl))
            st.update(step=int(k), world="running", seat=R.OPP)
            if self.rl:                                  # the RL level: the true world state, no image
                job = {"state": _plain(st), "render": None, "truth": _plain(self._truth(heat.world))}
                info = {"state": int(k), "truth": int(k)}
            else:
                job = {"state": _plain(st), "render": _plain({**view, "frame_step": int(k_view),
                                                             "delivered_step": int(k)})}
                info = {"state": int(k), "camera": int(k_view)}
                if PEER.get(self.level, {}).get("true_course"):
                    info["truth"] = int(k)               # the true course (declared, sport.toml [[asymmetry]])
            self.n_jobs += 1
            self.timing["jobs"] += 1
            self.jobs.append({"id": self.n_jobs, "heat": heat.number, "fut": self.brain.submit(job), "decided": int(k),
                              "info": info})
        return out

    @staticmethod
    def _truth(world):
        """The RL level's privileged facts at this step: the other drone's true position and velocity while it flies."""
        others = [c for s, c in world.crafts.items() if s != R.OPP and not c.done]
        if not others:
            return {"other": None}
        o = others[0]
        return {"other": {"position": o.pos().copy(), "velocity": o.vel().copy()}}

    def _start(self, match):
        cpus = peer_cpus() if PEER_PROCESS else []
        if cpus:                                         # reserved: the world's thread (this one) keeps off them
            try:
                rest = set(os.sched_getaffinity(0)) - set(cpus)
                if rest:
                    os.sched_setaffinity(0, rest)
            except (AttributeError, OSError):
                pass
        init = {**match.peer_init(), "level": self.level, "action_level": self.action_level, "seed": self.seed,
                "peer": dict(PEER[self.level]), "cpus": cpus}   # the level's parameters as this process has them
        return _PeerWorker(init, PEER_PROCESS)

    def close(self):
        if self.brain is not None:
            self.brain.close()
            self.brain = None


def _plain(x):
    """Plain types (a pickled job, a recorded command)."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


if __name__ == "__main__":
    import sys as _sys
    if _sys.argv[1:2] == ["peer"]:
        _peer_main()
