"""The practice sandbox (package 1, "fully open practice", the user's decision of 2026-10-19): the seat's own copy of
the match's world - the same simulator code, scene, robot and physics (MuJoCo 3.3.7) - in its own container, under its
full control. In the seat: `import ro_practice` (a thin module that puts this tree, /opt/practice, on sys.path).

    import ro_practice as rp
    w = rp.new(seed=0)                      # a practice world (opponent "none"; seeds as the practice service's:
                                            # world seed 1 000 000 + S); rp.info() lists what this task offers
    w.set({...})                            # the sport's /set (ball machine, stone placement, ...)
    r = w.step([act, ...], n=10, truth=True)    # the match's act replies + ground truth after the steps
    o = w.observe(truth=True)               # the match's observation (camera images) + ground truth
    t = w.truth()                           # ground truth: e.g. the ball's position, velocity and spin
    w.reset(); w.close()
    p = rp.replay()                         # core 0.5.19, a persistent series: your previous match played back here
                                            # (seek(t=...), step(n), observe(), spectator(), truth(); `game replay`)
    w.match                                 # the sport's world object itself (its MuJoCo model / data, its referee):
                                            # read or change anything in YOUR practice world
    r = rp.rehearsal(seed=0, slowdown=1, cameras=False)   # core 0.5.4, real-time sports: a world that runs by itself
                                            # on the wall clock at the pace you choose (slowdown 1 = real time, 2 = half
                                            # speed, ...), the match's own service code; point your program at r.url
                                            # (SIM_URL=r.url SEAT=r.seat) and send start; cameras=False draws no images
                                            # (the state only) so that real time fits in your CPUs; r.set(), r.truth(),
                                            # r.close()

Speeds (core 0.5.4): w.step() runs as fast as your CPUs allow (images only when you observe, ground truth any time);
a rehearsal runs at the slowdown you give it. The match's cameras deliver a frame of every control step, which at real
time takes more CPUs than a seat has: rehearse at real time with cameras=False, or with cameras at a slowdown your
CPUs keep up with (the observation's frames say `late` when they do not); a real-time rehearsal with cameras runs in
the practice service (game practice new '{"seed": S, "realtime": true}').

It is PracticeWorld of core/practice.py run in this process (the same code as the practice service at
http://practice:8100/), so a practice world here is the match's world: the same build, action layer, observation path
and referee. What it does not contain: the official opponents (their code and parameters; practice shows public
content only, so no practice world plays them, not even as a black box), the hidden official seeds, the training
ground's fixed scenes. The official match is a separate world in another container: your deployed program sees only the match's
observation and acts through /act.

The tree holds the platform's core, renderers and robot files and the sport's public modules (its sport.toml
[package] groups shared_physics and public_practice); MANIFEST.json at the tree's root lists every file with its
sha256 and group, and the sport's private files that are not here ("withheld").

Every call appends one line to $RO_PRACTICE_LOG (default /var/log/ro_practice/usage.jsonl): time, process, call,
whether ground truth was asked for. It is a record for the platform's audit (package 1 pilot), never part of the match,
and changes nothing in what you may do.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:                    # the tree's own core (the one reader of the environment)
    sys.path.insert(0, str(HERE))
from core import taskspec  # noqa: E402

HOME = Path(taskspec.setting("RO_PRACTICE_HOME") or HERE)
LOG = taskspec.setting("RO_PRACTICE_LOG")
_n = [0]


def _log(op: str, **kw):
    try:
        with open(LOG, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "pid": os.getpid(), "op": op, **kw}) + "\n")
    except OSError:
        pass


def _cfg():
    from core.serve import config_from_env
    taskspec.scrub()                          # never set in a seat; a practice world plays 1 000 000 + S anyway
    plugin = str(HOME / taskspec.setting("RO_PLUGIN_REL"))
    return plugin, config_from_env()


def opponents() -> list[str]:
    """The opponents this sandbox can build ("none", and "self" in a duel task); the official opponents (L1, ...) are
    not available in practice (decided 10-21: practice shows public content only)."""
    return [x for x in (taskspec.setting("RO_SANDBOX_OPPONENTS") or "none").split(",") if x]


def info() -> dict:
    plugin, cfg = _cfg()
    return {"home": str(HOME), "sport": cfg.sport, "format": cfg.format, "action_level": cfg.action_level,
            "seat": taskspec.setting("SEAT", None) or cfg.seats[0], "opponents_here": opponents(),
            "opponents_practice_service": [x for x in (taskspec.setting("RO_SERVICE_OPPONENTS") or "").split(",")
                                           if x],
            "seed": "practice seed S in [0, 1000000) plays the world seed 1000000 + S"}


class World:
    """One practice world in this process (core/practice.PracticeWorld). Methods mirror the practice service's
    endpoints; every reply is the service's (the match's act replies and observation), plus "truth" on request."""

    def __init__(self, seed: int = 0, opponent: str = "none", scene: dict | None = None, first: str | None = None):
        from core.practice import PracticeWorld
        from core.sport import Refused
        if opponent not in opponents():
            raise Refused(f"opponent {opponent!r} is not in your sandbox (here: {opponents()}); the official "
                          "opponents are not available in practice (public practice opponents and self-play only)")
        plugin, cfg = _cfg()
        seat = taskspec.setting("SEAT", None) or cfg.seats[0]
        if seat not in cfg.seats:
            seat = cfg.seats[0]
        self.args = dict(seed=int(seed), opponent=opponent, scene=scene, first=first)
        t0 = time.monotonic()
        self.w = PracticeWorld(plugin, cfg, seat, opponent, int(seed), scene, first)
        _n[0] += 1
        self.id = f"local{os.getpid()}-{_n[0]}"
        _log("new", world=self.id, seed=int(seed), opponent=opponent, build_s=round(time.monotonic() - t0, 3))

    # the service's calls ----------------------------------------------------------------------------------
    def set(self, body: dict | None = None, **fields) -> dict:
        body = {**(body or {}), **fields}
        _log("set", world=self.id)
        return self.w.set(body)

    def step(self, acts=None, n: int = 1, truth: bool = False) -> dict:
        _log("step", world=self.id, n=n, truth=bool(truth))
        return self.w.step({"acts": acts or [], "n": n, "truth": bool(truth)})

    def observe(self, query: dict | None = None, truth: bool = False, seat: str | None = None) -> dict:
        _log("observe", world=self.id, truth=bool(truth))
        body = {"truth": bool(truth)}
        if query is not None:
            body["query"] = query
        if seat is not None:
            body["seat"] = seat
        return self.w.observe(body)

    def truth(self) -> dict:
        _log("truth", world=self.id, truth=True)
        return self.w.truth_of()

    def now(self) -> dict:
        return self.w.now()

    def reset(self) -> "World":
        """A fresh world with the same arguments (the same seed: the same world again)."""
        self.close()
        self.__init__(**self.args)
        return self

    def close(self):
        if getattr(self, "w", None) is not None:
            _log("close", world=self.id)
            self.w.close()
            self.w = None

    # full access --------------------------------------------------------------------------------------------
    @property
    def match(self):
        """The sport's world object of this practice world (e.g. its MuJoCo MjModel / MjData, its referee)."""
        return self.w.m

    @property
    def sport(self):
        return self.w.sport

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


def new(seed: int = 0, opponent: str = "none", scene: dict | None = None, first: str | None = None) -> World:
    return World(seed, opponent, scene, first)


class Replay:
    """core 0.5.19 (PERSISTFEED): your previous match of a persistent series, played back in this process
    (core/replayworld.py; the file /app/series/prev/replay.jsonl.gz). Methods as `game replay`: info(), seek(t=..., k=...),
    step(n), observe(query), spectator() (PNG bytes), truth(); .match is the replayed world (read anything in it)."""

    def __init__(self, path: str | None = None):
        from core.replayworld import DEFAULT_PATH, ReplayWorld
        plugin, _cfg_unused = _cfg()
        t0 = time.monotonic()
        self.w = ReplayWorld(plugin, path or DEFAULT_PATH)
        _log("replay", build_s=round(time.monotonic() - t0, 3))

    def info(self) -> dict:
        return self.w.info({})

    def seek(self, t: float | None = None, k: int | None = None, truth: bool = False) -> dict:
        _log("replay_seek", truth=bool(truth))
        return self.w.seek({**({"k": int(k)} if k is not None else {"t": float(t or 0.0)}), "truth": bool(truth)})

    def step(self, n: int = 1, truth: bool = False) -> dict:
        return self.w.step({"n": int(n), "truth": bool(truth)})

    def observe(self, query: dict | None = None, truth: bool = False) -> dict:
        _log("replay_observe", truth=bool(truth))
        return self.w.observe({"truth": bool(truth), **({"query": query} if query is not None else {})})

    def spectator(self, width: int | None = None, height: int | None = None) -> bytes:
        return self.w.spectator_png(width, height)

    def truth(self) -> dict:
        _log("replay_truth", truth=True)
        return self.w.truth_of()

    @property
    def match(self):
        return self.w.m

    def close(self):
        if getattr(self, "w", None) is not None:
            self.w.close()
            self.w = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def replay(path: str | None = None) -> Replay:
    """Your previous match of a persistent series, played back here (see Replay)."""
    return Replay(path)


class Rehearsal:
    """A real-time practice world in this container (core 0.5.4): core/practice.py's realtime world (the match's
    RealtimeService on the practice config, its own HTTP server on a loopback port) at the slowdown you choose, with or
    without cameras. Your program plays it as the match: SIM_URL=self.url, SEAT=self.seat (status, observe, act, wait,
    start, ready); reviews are answered for you."""

    def __init__(self, seed: int = 0, opponent: str = "none", slowdown: float | None = None, cameras: bool = True,
                 scene: dict | None = None, first: str | None = None):
        import socket
        import subprocess
        from multiprocessing.connection import Connection
        from core.practice import rt_speed
        from core.sport import Refused
        if opponent not in opponents():
            raise Refused(f"opponent {opponent!r} is not in your sandbox (here: {opponents()})")
        plugin, cfg = _cfg()
        seat = taskspec.setting("SEAT", None) or cfg.seats[0]
        if seat not in cfg.seats:
            seat = cfg.seats[0]
        speed = rt_speed({"slowdown": cfg.slowdown if slowdown is None else slowdown, "cameras": cameras}, cfg)
        # a process of its own (python -m core.sandbox), not a multiprocessing child: a spawned child re-imports the
        # caller's main script, so a program that calls rehearsal() at its top level would start itself again
        a, b = socket.socketpair()
        args = [plugin, cfg.to_json(), seat, opponent, int(seed), scene, first, speed]
        self.proc = subprocess.Popen([sys.executable, "-m", "core.sandbox", str(b.fileno()), json.dumps(args)],
                                     pass_fds=[b.fileno()], cwd=str(HERE))
        b.close()
        self.conn = Connection(a.detach())
        if not self.conn.poll(300):
            self.close()
            raise RuntimeError("the rehearsal world did not start in 300 s")
        code, out = self.conn.recv()
        if code != 200:
            self.close()
            raise Refused(out.get("error", "the rehearsal world did not start"), code)
        self.seat, self.port = out["seats"][0], out["port"]
        self.seats = list(out["seats"])           # core 0.5.23: opponent self, every seat (SEAT=each for its program)
        self.url = f"http://127.0.0.1:{self.port}"
        self.slowdown, self.cameras = out.get("slowdown"), out.get("cameras")
        _log("rehearsal", slowdown=self.slowdown, cameras=self.cameras, seed=int(seed), opponent=opponent)

    def _call(self, op, body):
        self.conn.send((op, body))
        code, out = self.conn.recv()
        if code != 200:
            from core.sport import Refused
            raise Refused(out.get("error", op), code)
        return out

    def set(self, body: dict | None = None, **fields) -> dict:
        return self._call("set", {**(body or {}), **fields})

    def truth(self) -> dict:
        _log("truth", world="rehearsal", truth=True)
        return self._call("truth", {})

    def close(self):
        try:
            self.conn.send(None)
        except (OSError, AttributeError):
            pass
        if getattr(self, "proc", None) is not None:
            try:
                self.proc.wait(5)
            except Exception:  # noqa: BLE001
                self.proc.kill()
            self.proc = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def rehearsal(seed: int = 0, opponent: str = "none", slowdown: float | None = None, cameras: bool = True,
              scene: dict | None = None, first: str | None = None) -> Rehearsal:
    return Rehearsal(seed, opponent, slowdown, cameras, scene, first)


if str(HOME) not in sys.path:
    sys.path.insert(0, str(HOME))
if __name__ == "__main__":                       # a rehearsal world's process (Rehearsal): FD ARGS_JSON
    from multiprocessing.connection import Connection
    from core.practice import _rt_world_proc
    _a = json.loads(sys.argv[2])
    _rt_world_proc(Connection(int(sys.argv[1])), *_a)
    sys.exit(0)
_log("import", argv=[os.path.basename(a) for a in sys.argv[:2]])
