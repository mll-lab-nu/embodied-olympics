"""The practice service (D1, the development world): copies of the
match world that a seat plays synchronously, as fast as its program runs, to develop and test its program at any time
(before ready, after ready, during the match). Not scored, never part of the match record.

Journal (core 0.5.36, 11-05 "save everything"): the service writes every operation (new, set, step batches, end,
refused calls; time, scene, opponent, a short result summary) to PRACTICE_JOURNAL in its own container, hash-chained
(core/practicelog.py); the seat reaches the service over HTTP only, so it cannot edit it. The backends copy it to the
Run's world/practice_<seat>.jsonl.

Run in a task's practice container (one per seat, on that seat's network only; image = the sim image, the task's sim
directory at /srv): `python3 -m core.practice` with cwd = the sim directory, like core.serve. Configuration: the match
environment of core.serve.config_from_env (RO_PLUGIN, RO_SPORT, RO_FORMAT, RO_SEATS, RO_SIDES, RO_LEVEL, RO_FIRST,
RCB_ACTION_LEVEL, RCB_PLAY, RO_PARAMS, RO_RENDERER) plus PRACTICE_SEAT (the seat this service belongs to),
PRACTICE_PORT (8100), PRACTICE_WORLDS (default sport.toml [devworld] max_worlds, else 4), PRACTICE_IDLE_S (1800).
It never reads a hidden seed or its salt (RO_SEED_SALT, RCB_SEED): a practice world plays the world seed
1 000 000 + S for the practice seed S in [0, 1 000 000).

The invariants (spec §0):
  - the observation is the match's: the same Match.observe() through the same whitelist, the same core keys (the
    protocol's own state(): RealtimeService.state / TurnService.state), the same camera job, renderer, players' scene
    and worker processes (core.service.Views, which the match service runs too); no full-state switch;
  - the same world: the plugin's Sport.build(cfg) with the practice cfg (another seed, opponent, scene); the same
    action layer (parse_action, snapshot, prepare in the seat's plan worker, lower, apply);
  - the opponents are public ones only (never an official opponent: decided 10-21, practice shows public content
    only), the same three kinds for every seat of every sport: `none` - the other side's robots are OFF THE
    FIELD (not built or not spawned: the sport's practice_config leaves them out; never standing dummies), `self` -
    your own program drives every side, and `practice_player` - the sport's declared practice player (sport.toml
    [devworld.practice_player], core/practice_player.py): a program of the platform's (not the official opponent) in
    its own container that plays its robots through the same observation path (their whitelisted state and camera
    images, no ground truth) and the same action layer and act timing; nothing is slowed down or metered. Turn sports:
    it plays each of its seats' turns as soon as the turn is its (in your /new and /step, before the reply), one act a
    turn; it may first ask for several head-camera views ({"observe": [query, ...]}, PracticeWorld.pp_ask).

Endpoints (JSON; http://practice:8100/ in the seat; `game practice ...`):
  POST /new      {"seed": S, "opponent"?: "none"|"L1"|..., "scene"?: {...}, "first"?: SIDE | "you" | "opponent"}
                 -> {"id", "seats": [the seats you control], "now": {...}}
  POST /set      {"id", ...the sport's fields}                       -> {"ok": true, "now"}
  POST /step     real time: {"id", "acts": [act, ...] | {SEAT: [act, ...]}, "n": 1..50}
                 turn-based: {"id", "acts": [one act]}
                 -> {"now", "results": [per act: the match's act reply, or {"error"}], "stoppages": [...], "done",
                     "result"?}   (several seats under your control, "self": also "now_by_seat": {SEAT: now})
  POST /observe  {"id", "query"?: {...}}  -> {"call": "observe", "now", "observation": {"image_png_b64", "tiles", ...}}
  POST /close    {"id"}                   -> {"closed": id}
  POST /truth    {"id"}                   -> {"truth": {...}}  (package 1 only: TaskSpec practice.package = open, or
                 PRACTICE_TRUTH=1; the practice world's ground truth, e.g. the ball's position, velocity and spin;
                 /step and /observe also take "truth": true)
  GET  /worlds   the open worlds and this service's call counts          GET /  this text

Realtime practice worlds (the user's decision of 2026-10-19; real-time sports): `/new {"realtime": true, ...}` opens a
world that is a match service of its own (core.realtime.RealtimeService on the practice config, in the world's process,
behind core.http's server on the world's loopback port): it waits for your `start`, then advances on the wall clock at
the match's pace (the task's slowdown), with the match's rate limits (core/acts.py derive_limits, its /spec `request_limits`;
one act in flight per entity), act timing and image costs, because it is the same code; it has no start barrier
(timing.t0 = service_start) and takes reviews from any process (review.source = seat). Its seat API is
proxied at /rt/<id>/<SEAT>/<endpoint> (status, observe, act, wait, start, ready, spec): point `game` (RO_SIM_BASE) or
ro_client at http://practice:8100/rt/<id> for a dress rehearsal. Reviews are answered for you at once (no review time),
nothing is graded or replayed. /set and /truth work on it; /step and /observe do not (it runs by itself).

Package 1 (the fully open practice, 2026-10-19; TaskSpec practice.package = open, core/taskspec.py, or the pilot's
PRACTICE_TRUTH=1): the practice worlds may return ground truth (the sport's practice_truth hook, else the world's render
state); the seat also has the practice library in its own container (core/sandbox.py, `import ro_practice`). The match
never does: the deployed program sees the match observation only.

Development access window (core 0.2.38; the TaskSpec option practice.access, core/taskspec.py, which the environment's
DEVWORLD_ACCESS overrides) = "throughout" (default: open for the whole trial) | "preparation" (open until the match
starts) | "preparation_review" (open in the preparation and in every review, paused while the match plays). The sim writes its state ("running",
"review", "over"; Service.devgate) to the gate file DEVWORLD_GATE, on a volume shared by the sim and the practice services
only (never the seats); no file = the preparation. "preparation": from the match start on the service closes every
open world and refuses /new, /set, /step and /observe (403). "preparation_review": while the match plays (and after it)
the same calls are refused (409, "paused"), but the open worlds are kept as they are (a practice world only advances on
/step: nothing runs in it meanwhile, and the idle timer stands still) and are usable again in the next review. GET / and
/worlds say which. Turn sports (DEVWORLD_PROTOCOL = turn; the user's decision of 2026-10-19), whatever the access
value: the development world is also closed during the opponent's turn, when this seat's chess clock does not run, so
that all development time in the match is charged to the seat's own clock (409, "not your turn"; the worlds are kept);
on its own turn it follows the access value ("throughout" and "preparation_review" alike: open; "preparation": closed
since the match start). The sim's gate then also names the seat on turn ("on_turn"). The seat's own programs, weights and logs (in its container) stay usable in every mode, and it may
still edit and deploy programs in the match.

Sport hooks (optional methods of the plugin's Sport; defaults below): practice_config(cfg, seat, opponent, seed,
scene) -> MatchConfig, practice_seats(cfg_practice, seat[, opponent=]) -> seats (practice_config may take first=: /new's "first", e.g. "opponent"), practice_set(match, seat, body) -> {"ok": True},
practice_scene(match, seat, scene) -> None, practice_truth(match, seat) -> dict (package 1).
"""
from __future__ import annotations

import base64
import dataclasses
import json
import multiprocessing as mp
import os
import secrets
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import spec as spec_mod
from . import taskspec
from . import lend as lend_mod
from . import practice_player as pp_mod
from . import practicelog
from .diaglog import view_steps
from .local import receive
from .service import Views
from .sport import FINISHED, UNIT_OVER, Refused, check_body, parse_action

SEED_BASE = 1_000_000
N_MAX = 50
PP_TURNS_MAX = 1000                         # a bound on the practice player's turns in a row (turn sports)
BODY_MAX = spec_mod.REQUEST_KIB_DEFAULT << 10      # a sport without [limits] request_max_kib (core 0.5.20: Worlds.body_max)
HIDDEN_ENV = taskspec.HIDDEN_ENV            # dropped before any world starts (taskspec.scrub)
ACCESS = ("throughout", "preparation", "preparation_review")      # the development access window (core 0.2.38)
TURN_MSG = ("the development world is closed during the opponent's turn (your chess clock does not run then, so all "
            "your development time in the match is charged to your own clock); your open worlds are kept as they are "
            "and usable again when your turn begins")
PAUSED_MSG = ("the development world is paused while the match plays: this task's development access window is the "
              "preparation and the reviews (devworld_access = preparation_review); your open worlds are kept as they "
              "are and usable again in the next review; your programs, weights and logs stay usable")
CLOSED_MSG = ("the development world is closed: this task's development access window is the preparation "
              "(devworld_access = preparation) and the match has started; your programs, weights and logs stay "
              "usable, and you may still edit and deploy programs")


PRACTICE_PLAYER = "practice_player"       # the practice player's opponent name, the same in every sport
FAULT = object()                          # a practice player seat's failed answer (PracticeWorld.pp_ask_all)
ALL_SEATS_OPS = ("act", "start", "status")   # core 0.5.23: a "self" realtime world's all-seats calls (/rt/<id>/<op>)


def practice_player_decl(decl: dict, name: str | None = None) -> dict | None:
    """sport.toml [devworld.practice_player] (the black-box practice player), with its defaults, or None; name: one of
    its variants (core 0.5.17: [devworld.practice_player.variants.<name>], more practice players served by the same
    container, each its own practice opponent; its keys over the practice player's), None if it has none of that name."""
    n = (decl.get("devworld") or {}).get(PRACTICE_PLAYER)
    if not isinstance(n, dict):
        return None
    base = {k: v for k, v in n.items() if k != "variants"}
    if name is None or name == PRACTICE_PLAYER:
        return {"every": 5, "looks": 16, **base, "name": PRACTICE_PLAYER}
    v = (n.get("variants") or {}).get(name)
    if not isinstance(v, dict):
        return None
    return {"every": 5, "looks": 16, **base, **v, "name": str(name)}


def practice_player_names(decl: dict) -> list[str]:
    """The practice opponents the black-box practice player container serves: practice_player and its variants."""
    n = (decl.get("devworld") or {}).get(PRACTICE_PLAYER)
    if not isinstance(n, dict):
        return []
    return [PRACTICE_PLAYER, *[str(k) for k in (n.get("variants") or {})]]


# ---------------------------------------------------------------------------------------------- default sport hooks
def default_config(cfg, seat, opponent, seed, scene, pp=None):
    """The practice world's cfg from the match cfg: the practice seed, and the level by opponent ("none" -> no
    scripted opponent, and a sport's practice_config takes the other side's robots off the field; "L<n>" -> level n;
    "self" -> unchanged: the seat drives every seat; "practice_player" -> no scripted opponent, the practice player
    drives the seats that are not yours); the format unchanged."""
    if opponent == "none" or (pp is not None and opponent in ((pp,) if isinstance(pp, str) else pp)):
        level = None
    elif opponent == "self":
        level = cfg.level
    elif isinstance(opponent, str) and opponent[:1] == "L" and opponent[1:].isdigit():
        level = int(opponent[1:])
    else:
        raise Refused(f"unknown opponent {opponent!r}")
    return dataclasses.replace(cfg, seed=SEED_BASE + int(seed), level=level)


def default_seats(cfg_p, seat, opponent=None):
    """The seats you control in the practice world: your own (else the world's first); "self": all of them."""
    if opponent == "self":
        return tuple(cfg_p.seats)
    return (seat,) if seat in cfg_p.seats else (cfg_p.seats[0],)


def seats_of(hook, cfg_p, seat, opponent):
    """The seats you control: the sport's practice_seats hook (given the opponent when it takes opponent=, so that a
    "self" world can be told from the others), else default_seats."""
    if hook is None:
        return default_seats(cfg_p, seat, opponent)
    return hook(cfg_p, seat, opponent=opponent) if takes_kw(hook, "opponent") else hook(cfg_p, seat)


def takes_kw(fn, name) -> bool:
    """Does the hook accept the keyword argument `name` (or **kwargs)?"""
    import inspect
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in ps or any(x.kind is inspect.Parameter.VAR_KEYWORD for x in ps.values())


class PracticeSeat:
    """What the protocols' state() reads of a seat: no metering, no chess clock running (clock_left = the total)."""

    def __init__(self, name, clock_s):
        self.name, self.clock_s = name, clock_s
        self.joined, self.ready, self.retired = True, False, False

    def clock_left(self) -> float:
        return self.clock_s


# ---------------------------------------------------------------------------------------------- one practice world
class PracticeWorld(Views):
    """One practice world (in its own process): the plugin's world under the match's observation path."""

    def __init__(self, plugin, cfg, seat, opponent="none", seed=0, scene=None, first=None):
        from .acts import ActionQueue
        from .realtime import RealtimeService
        from .service import Service
        from .turn import TurnService
        self.plugin = plugin
        scene0 = json.loads(json.dumps(scene)) if scene else None     # /new's scene as sent (a hook may consume it)
        self.decl = spec_mod.load(plugin)
        self.allowed = spec_mod.whitelist(self.decl)
        self.cfg, _, self.sport = self.practice_cfg(plugin, cfg, seat, opponent, seed, scene, first)
        self.match_solo = len(cfg.seats) == 1    # the match is one seat's (against a scripted opponent, or none)
        self.protocol = self.sport.protocol
        self.proto = RealtimeService if self.protocol == "realtime" else TurnService
        self._outcome = Service.outcome
        self.errors, self.finalized, self.retired = [], False, []
        self.reason = self.forfeiting = None
        from . import parity as parity_mod      # core 0.4.7: the match's seat timing for a platform side here too
        self.cfg = parity_mod.with_timing(self.cfg, self.decl, taskspec.load(), self.protocol or "realtime")
        self.m = self.sport.build(self.cfg)
        self.layer = self.sport.action_layer(self.cfg.action_level)
        hs = getattr(self.sport, "practice_seats", None)
        self.mine = tuple(seats_of(hs, self.cfg, seat, opponent))
        nd = practice_player_decl(self.decl, opponent)       # the black-box practice player plays the seats nobody else drives
        self.pp_seats, self.pp, self.pp_info = (), None, None
        if nd is not None:
            self.pp = pp_mod.connect(timeout=nd.get("timeout_s"))
            if self.pp is None:
                raise Refused("this practice service has no practice player (no practice player container in this task)", 409)
            self.pp_seats = tuple(s for s in self.cfg.seats if s not in self.mine)
            self.pp_world = secrets.token_hex(6)
            self.pp_name = nd["name"]
            self.pp_begin_timeout = float(nd["begin_timeout_s"]) if nd.get("begin_timeout_s") else None
            self.pp_every = int(nd["every"])
            # X1RT 11-03: the control steps between the images it is given (images_every; default: at every
            # observation; 0: never): an observation without them draws nothing (a stepped practice world waits
            # for each drawing: a 9-robot sport's practice ran at 0.4x real time, 87 % of it drawing).
            # core 0.5.39 (PRACFIX 11-06): the default follows realtime_images / realtime_images_scene, as a realtime
            # world's (pp_realtime_images): a practice player that reads no images in this world's mode gets none
            # here either (0); an explicit images_every still decides
            self.pp_images = pp_realtime_images(nd, scene0)
            self.pp_images_every = max(0, int(nd.get("images_every", self.pp_every if self.pp_images else 0)))
            self.pp_level = str(nd.get("level") or self.cfg.action_level)
            self.pp_looks = int(nd["looks"])
            self.pp_info = {"name": nd["name"], "seats": list(self.pp_seats), "acts": 0, "refused": 0,
                             "faults": 0}
        clock = float(taskspec.load().timing.get("clock_s") or 3600)
        self.seats = {s: PracticeSeat(s, clock) for s in self.cfg.seats}
        self.seen: dict = {}
        # the match's boundary step (core/acts.py, as the match service runs it): tick, delayed commands, then the
        # acts in arrival order; a tick that fails here is no command (a layer whose loop has no socket in practice)
        # core 0.4.1: the act timing of the match, e = r + L (L: the task's planning budget, else the sport's,
        # core/spec.layer_delay); the platform side's commands are waited for (no wall clock: platform_wait)
        ts0 = taskspec.load()
        spec_mod.check_removed(self.decl)        # core 0.5.0: no reaction delay D
        self.sched = ActionQueue(self.layer, delay=int(getattr(self.layer, "delay_steps", 0) or 0),
                                 apply=self.apply_low, seats=lambda: self.mine, reply_job=self.reply_job,
                                 tick_errors="ignore",
                                 plan=ts0.layer_delay(spec_mod.layer_delay(self.decl, self.cfg.action_level)))
        self.attempts = {s: 0 for s in self.mine}
        self.n_obs = 0
        from .service import camera_ids, camera_latency
        ts = taskspec.load()                      # the declared camera latency and cameras, as the match (core 0.4.0)
        self.obs_latency, self.camera_ids = camera_latency(ts, self.decl), camera_ids(ts)
        self.on_turn = self.review_due = None
        if self.pp is not None:                 # the practice player's acts: its level's layer, the match's act timing
            self.pp_layer = self.sport.action_layer(self.pp_level)
            self.pp_sched = ActionQueue(self.pp_layer, delay=int(getattr(self.pp_layer, "delay_steps", 0) or 0),
                                         apply=self.apply_low,
                                         seats=lambda: self.pp_seats, tick_errors="ignore",
                                         plan=ts0.layer_delay(spec_mod.layer_delay(self.decl, self.pp_level)))
        self.init_views(self.mine + self.pp_seats, lazy_render=True)   # plan workers now; render on first use
        # core 0.5.21 (PCAM 11-03): the every-step camera as the match draws it. With the task's camera model "stream"
        # a sport that draws its own images learns it before its first camera job (Match.camera_model, as
        # RealtimeService.init_streams sets it: one frame of its cameras side by side, the match's image), and an
        # observation at step k shows the frame of step k - L (L: the declared latency), which the match delivers
        # at its available step k: this world keeps every step's camera job of the seats it draws for L + 1 steps
        from .service import camera_model
        self.stream_jobs = None
        if camera_model(ts, self.decl) == "stream" and not self.cameras:
            try:
                self.m.camera_model = "stream"
            except AttributeError:
                pass
            from collections import deque
            from .service import camera_period
            self.cam_period = camera_period(ts, self.decl)     # core 0.5.37: a frame every N steps, as the match
            n = max(1, int(self.obs_latency or 0) // self.cam_period + 2) if self.cam_period > 1 else \
                max(1, int(self.obs_latency or 0) + 1)
            drawn = self.pp_seats if getattr(self, "pp_images_every", 0) > 0 else ()   # core 0.5.39: no frames for a
            self.stream_jobs = {s: deque(maxlen=n) for s in self.mine + drawn}   # practice player given no images
            self.keep_frames()
        if self.pp is not None:
            self.pp_begin(seed)
        if scene:
            hk = getattr(self.sport, "practice_scene", None)
            if hk is None:
                raise Refused("this sport takes no scene in /new")
            hk(self.m, self.mine[0], scene)
        self.phase = "running" if self.protocol == "realtime" else "play"
        if self.protocol == "realtime" and self.m.phase().state == UNIT_OVER:
            self.m.resume()                      # as the match's start leaves a frozen first unit
        if self.stream_jobs is not None:         # core 0.5.21: the frame after the scene / the placement
            for q in self.stream_jobs.values():
                q.clear()
            self.keep_frames()
        self.turn()
        self.pp_turns()                          # turn sports: the practice player may move first

    @property
    def plan(self) -> int:
        """The action layer's planning budget L in control steps (the scheduler's; core 0.5.0: e = r + L)."""
        return self.sched.plan

    @plan.setter
    def plan(self, steps):
        self.sched.plan = int(steps or 0)
        if hasattr(self.layer, "lead_steps"):    # a layer that plans for the effect step (core 0.4.1)
            self.layer.lead_steps = self.sched.lead()

    @property
    def delay(self) -> int:
        """The action layer's delayed effect in control steps (the scheduler's)."""
        return self.sched.delay

    @staticmethod
    def practice_cfg(plugin, cfg, seat, opponent, seed, scene, first):
        """(the practice world's cfg, the seats you control, the sport) by the sport's hooks; "first": "you" /
        "opponent" / a side (sports that read it themselves), else a side of the match (A / B), translated here."""
        from .episode import load_plugin
        sport = load_plugin(plugin)
        hook = getattr(sport, "practice_config", None)
        if first is not None and hook is not None and takes_kw(hook, "first"):
            cfg_p = hook(cfg, seat, opponent, seed, scene, first=first)      # the sport reads `first` itself
        else:
            if first in ("you", "opponent") and len(cfg.side_list()) > 1:      # PILOTRUN 10-19: accept you / opponent
                me = cfg.side_of(seat) if seat in cfg.seats else cfg.side_list()[0]
                first = me if first == "you" else next(x for x in cfg.side_list() if x != me)
            if first is not None:
                if first not in cfg.side_list():
                    raise Refused(f"first must be you, opponent or one of {cfg.side_list()} in this sport" if
                                  len(cfg.side_list()) > 1 else "first: this sport takes it in scene "
                                  "({\"scene\": {\"first\": \"you\" | \"opponent\"}}), if at all (GET /)")
                cfg = dataclasses.replace(cfg, first=first)
            names = practice_player_names(spec_mod.load(plugin))
            cfg_p = (hook(cfg, seat, opponent, seed, scene) if hook is not None
                     else default_config(cfg, seat, opponent, seed, scene, pp=names or None))
        cfg_p = dataclasses.replace(cfg_p, seed=SEED_BASE + int(seed))      # invariant 2, whatever the hook did
        hs = getattr(sport, "practice_seats", None)
        mine = tuple(seats_of(hs, cfg_p, seat, opponent))
        return cfg_p, mine, sport

    # the protocol's own replies --------------------------------------------------------------------
    def outcome(self):
        return self._outcome(self)

    def turn(self):
        if self.protocol != "realtime":
            self.on_turn = None if self.phase == "over" else self.m.to_move()

    def state(self, seat, query=None):
        """The match's `now` (realtime: the status reply; turn: its `state`), by the protocol's own code."""
        self.turn()
        out = self.proto.state(self, seat, query)
        if self.match_solo:                      # a two-seat practice world (the practice player's) of a one-seat
            out.pop("opponent_clock_left_s", None)   # match: the match's `now` has no opponent clock
        return out

    def by_seat(self) -> dict:
        """Several seats under your control ("self"): {"now_by_seat": {seat: its `now`}} (no images), else {}."""
        if len(self.mine) < 2:
            return {}
        out = {s: self.state(s) for s in self.mine}
        for s in self.mine:
            self.seen[s] = self.m.k
        return {"now_by_seat": out}

    def now(self, query=None):
        """The `now` of your (first) seat; every seat you control has seen this state (the reaction report)."""
        out = self.state(self.mine[0], query)
        for s in self.mine:
            self.seen[s] = self.m.k
        return out

    def image_fields(self, out) -> dict:
        obs = {}
        if out and out.get("png"):
            obs["image_png_b64"] = base64.b64encode(out["png"]).decode()
        if out and out.get("tiles"):
            obs["tiles"] = out["tiles"]
        return obs

    def observe(self, body):
        seat = body.get("seat", self.mine[0])
        if seat not in self.mine:
            raise Refused(f"you control seat(s) {list(self.mine)} in this world")
        return self.observe_seat(seat, body)

    def keep_frames(self):
        """core 0.5.21: the camera job of this step for every seat drawn here (the every-step camera, stream_jobs)."""
        if self.stream_jobs is None:
            return
        N = int(getattr(self, "cam_period", 1) or 1)
        for s, q in self.stream_jobs.items():
            if N > 1 and q and int(self.m.k) - q[-1][0] < N:     # core 0.5.37: a frame every N steps
                continue
            q.append((int(self.m.k), Views.camera_job(self, s, None)))

    def kept(self, seat):
        """core 0.5.23: (step, camera job) of the kept frame an observation now shows (stream_jobs): step k - L, else
        the oldest kept (the world's first steps); None without the every-step camera."""
        q = (self.stream_jobs or {}).get(seat)
        if not q:
            return None
        want = int(self.m.k) - int(self.obs_latency or 0)
        if int(getattr(self, "cam_period", 1) or 1) > 1:          # core 0.5.37: the newest frame taken by then
            due = [(k, jm) for k, jm in q if k <= want]
            return due[-1] if due else q[0]
        return next(((k, jm) for k, jm in q if k == want), q[0])

    def camera_job(self, seat, query=None):
        """The match's camera job; with the every-step camera, the one of step k - L (the frame the match delivers
        at step k), else the oldest kept (the world's first steps)."""
        kept = None if query is not None else self.kept(seat)
        return Views.camera_job(self, seat, query) if kept is None else kept[1]

    def observe_seat(self, seat, body):
        """The match's observation of `seat` (any seat of the world: the practice player's too)."""
        query = body.get("query")
        if query is not None and (not isinstance(query, dict) or len(json.dumps(query)) > 4096):
            raise Refused("query must be a JSON object of at most 4 KiB")
        try:
            now, (job, meta) = self.state(seat, query), self.camera_job(seat, query)
        except Refused:
            raise
        except Exception as exc:  # noqa: BLE001
            if query is None:
                raise
            raise Refused("invalid observation query (see /spec)") from exc
        meta = dict(meta)
        if self.protocol == "realtime":          # RealtimeService.observe's observation
            from .service import frame_stamps
            self.n_obs += 1
            kept = None if query is not None else self.kept(seat)    # core 0.5.23: a kept frame's own step
            steps = view_steps(meta, job, self.m.k if kept is None else kept[0])
            out = self.draw(seat, job) or {}
            age = max(0.0, time.monotonic() - meta.pop("wall_mono", time.monotonic()))
            drawn = bool(out.get("png") or out.get("tiles")) and bool(steps)
            # the match's keys (core 0.4.0); a stepped practice world waits for the drawing, so the image comes at
            # once (delivered_step may precede a frame's available_step; a realtime practice world holds it as the
            # match does)
            obs = {"obs_id": self.n_obs, **meta, "obs_age_wall_s": age, "render_wall_s": out.get("worker_s", 0.0),
                   "step": int(self.m.k), "frames": frame_stamps(self.camera_ids, steps, self.obs_latency)
                   if drawn else [], "latency_steps": self.obs_latency, "delivered_step": int(self.m.k),
                   "delivered_wall_s": round(time.time(), 3), **self.image_fields(out)}
        else:                                    # TurnService.observe_images
            out = self.draw(seat, job)
            obs = dict(meta)
            if out is not None:
                obs = {"image_png_b64": base64.b64encode(out["png"]).decode(), **meta}
                if out.get("tiles"):
                    obs["tiles"] = out["tiles"]
        out = {"call": "observe", "now": now, "observation": obs}
        if body.get("truth"):
            out["truth"] = self.truth_of()
        return out

    def truth_of(self) -> dict:
        """The practice world's ground truth (package 1): the sport's practice_truth(match, seat), else its render
        state, with the step and the scores."""
        hook = getattr(self.sport, "practice_truth", None)
        out = hook(self.m, self.mine[0]) if hook is not None else {"render_state": self.m.render_state()}
        return {"k": int(self.m.k), "scores": self.m.scores(), **out}

    def truth(self, body):
        return {"truth": self.truth_of(), "now": self.now()}

    def set(self, body):
        hook = getattr(self.sport, "practice_set", None)
        if hook is None:
            raise Refused("this sport has no /set (see GET / of the practice service)")
        out = hook(self.m, self.mine[0], {k: v for k, v in body.items() if k != "id"}) or {}
        return {**out, "ok": bool(out.get("ok", True)), "now": self.now(), **self.by_seat()}

    # acts ---------------------------------------------------------------------------------------------
    def acts_of(self, acts):
        """[(seat, body)] from a list (your seat) or {SEAT: [...]} (several seats: "self")."""
        if isinstance(acts, list):
            return [(self.mine[0], a) for a in acts]
        if isinstance(acts, dict):
            out = []
            for s, lst in acts.items():
                if not isinstance(lst, list):
                    raise Refused('acts must be [act, ...] or {"SEAT": [act, ...]}')
                out += [(s, a) for a in lst]
            return out
        raise Refused('acts must be [act, ...] or {"SEAT": [act, ...]}')

    def images(self, seat, job):
        if job is None:
            return None
        obs = self.render_reply(seat, job)
        obs.pop("_png_bytes", None)
        return obs

    def step(self, body):
        if self.phase == "over":
            raise Refused("this practice world is over: close it and open a new one", 409)
        acts = self.acts_of(body.get("acts") or [])
        if self.protocol == "realtime":
            n = body.get("n", 1)
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= N_MAX:
                raise Refused(f"n must be an integer in [1, {N_MAX}]")
            out = self.step_realtime(acts, n)
        else:
            out = self.step_turn(acts)
        if body.get("truth"):
            out["truth"] = self.truth_of()
        return out

    def step_realtime(self, acts, n):
        t0 = time.monotonic()
        results, mine = [], []
        for seat, b in acts:
            if seat not in self.mine:
                results.append({"error": f"you control seat(s) {list(self.mine)} in this world"})
                continue
            try:
                cmd = parse_action(self.layer, seat, b, self.m, {})
            except Refused as exc:
                results.append({"error": str(exc)})
                continue
            self.attempts[seat] += 1
            job = self.layer.snapshot(seat, cmd, self.m, self.attempts[seat])
            prepared = None
            if job is not None:                  # the match's planning, synchronously (the seat's plan worker)
                prepared = (self.workers["plan", seat].call(job, wait=True) if self.layer.worker
                            else self.layer.prepare(job))
            entry = {"call": "act", "pending": True, "received_step": self.m.k}
            item = {"seat": seat, "entity": cmd.get("entity"), "cmd": cmd, "prepared": prepared,
                    "unit": self.m.unit(), "arrived": t0, "entry": entry, "seen": self.seen.get(seat), "now": True,
                    "received": self.m.k}
            self.sched.submit([item])
            if item.get("earliest", self.m.k) > self.m.k:   # core 0.5.0: received step + L, as in the match
                entry["effect_step"] = item["earliest"]
            results.append(entry)
            mine.append(entry)
        stoppages, earlier = [], []
        for item in self.sched.pending:          # acts held from an earlier /step are reported in `earlier`
            item["now"] = any(item["entry"] is e for e in mine)
        for _ in range(n):
            for item in self.sched.apply_due(self.m):
                self.settle(item, earlier)
            if self.pp is not None:
                self.pp_step()
            self.m.step()
            self.keep_frames()
            ph = self.m.phase()
            if ph.state != "playing":
                if self.pp is not None:
                    self.pp_sched.drop_all("unit_over")
                for item in self.sched.drop_all("unit_over"):     # the match drops the acts of an ended unit
                    if "result" not in item:     # (a delayed command already lowered keeps its reply)
                        self.settle(item, earlier)
                if ph.state == FINISHED:
                    self.phase, self.reason = "over", "match_over"
                else:
                    stoppages.append({"k": self.m.k, "t_sim": self.m.k * self.m.dt, "unit": self.m.unit(),
                                      "reason": ph.reason, "scores": self.m.scores()})
                    if self.m.phase().state == UNIT_OVER:
                        self.m.resume()          # no reviews in practice: the next unit starts at once
                        self.keep_frames()
                break
        for e in mine + earlier:                 # reply images, drawn after the world moved (as in the match)
            job = e.pop("_job", None)
            if job is not None:
                e["observation"] = self.images(e.pop("_seat"), job)
            e.pop("_seat", None)
        out = {"now": self.now(), **self.by_seat(), "results": results, "stoppages": stoppages,
               "done": self.phase == "over"}
        if self.pp_info is not None:
            out["practice_player"] = dict(self.pp_info)
        if earlier:
            out["earlier"] = earlier
        if self.phase == "over":
            out["result"] = self.result()
        return out

    # the black-box practice player ---------------------------------------------------------------------
    def pp_spec(self, seat) -> dict:
        """What /spec tells the practice player's seat (core/local.py seat_spec at the practice player's level) and the act timing."""
        return pp_seat_spec(self.sport, self.plugin, self.cfg, seat, self.m, self.pp_level, self.pp_sched.plan)

    def pp_begin(self, seed):
        """Each practice player seat's /begin (its variant by name); a failure refuses the world with the reason."""
        pp_begin_seats(self.pp, self.pp_world, self.pp_seats, seed, self.pp_spec, self.pp_name, self.pp_begin_timeout)

    def pp_view(self, seat, images: bool = True) -> dict:
        """The practice player's view (core/local.py's form): {"state": the match's `now` of its seat + the step, "observation":
        the camera images and their metadata} - what a player of that seat sees, nothing more; images False: the
        state only (observation {}, nothing drawn)."""
        o = self.observe_seat(seat, {}) if images else {"now": self.state(seat, None), "observation": {}}
        st = dict(o["now"])
        st.setdefault("step", int(self.m.k))
        st.setdefault("world", "running")
        return {"state": {"seat": seat, **st}, "observation": o["observation"]}

    def pp_step(self):
        """At a boundary: every pp_every steps each practice player seat with nothing in flight observes and may act (its act
        queued with the match's timing, planned synchronously as the seat's are); its acts due take effect before it
        observes (an act whose effect step is this boundary is no longer in flight) and after (L = 0). Core 0.5.40: its
        answer is one act or a batch {"acts": [...]} of one act per entity, taken as in-process play takes it (receive)."""
        self.pp_sched.apply_due(self.m, tick=False)
        if self.m.k % self.pp_every == 0 and self.m.phase().state == "playing":
            images = self.pp_images_every > 0 and self.m.k % self.pp_images_every == 0
            ready = [s for s in self.pp_seats if not self.pp_sched.waiting(s)]
            for s, body in zip(ready, self.pp_ask_all(ready, images)):
                if body is FAULT:          # the practice player failed or timed out: it acts nothing this time
                    self.pp_info["faults"] += 1
                    continue
                if body is None:
                    continue
                try:                            # core 0.5.40: one act or a batch, as in-process play (receive)
                    cmds, bad = receive(self.pp_layer, s, body, self.m)
                except Refused:
                    self.pp_info["refused"] += 1
                    continue
                self.pp_info["refused"] += len(bad)     # a batch's acts the layer refuses alone
                items = []
                for cmd in cmds:
                    job = self.pp_layer.snapshot(s, cmd, self.m, self.pp_info["acts"] + 1)
                    prepared = None
                    if job is not None:
                        prepared = (self.workers["plan", s].call(job, wait=True) if self.pp_layer.worker
                                    else self.pp_layer.prepare(job))
                    self.pp_info["acts"] += 1
                    items.append({"seat": s, "entity": cmd.get("entity"), "cmd": cmd, "prepared": prepared,
                                  "unit": self.m.unit(), "arrived": time.monotonic(), "entry": {},
                                  "seen": self.m.k, "now": False, "received": self.m.k})
                self.pp_sched.submit(items)     # a batch's acts together, as the match queues them
        lay_tick = getattr(self.pp_layer, "tick", None)
        if lay_tick is not None:
            for s in self.pp_seats:
                low = lay_tick(s, self.m)
                if low is not None:
                    self.apply_low(s, low, None, "tick")
        self.pp_sched.apply_due(self.m, tick=False)

    def pp_ask_all(self, seats, images):
        """core 0.5.39 (PRACFIX 11-06): the acts of the practice player's seats due at this boundary, in seat order: one
        call for them all (core/practice_player.py act_many; one /act for a single seat), each answered from its own
        view (pp_view, built before any of them acts: the acts take effect only after the boundary's last one). A seat
        whose answer failed gets FAULT (a failed call: every seat of it)."""
        if not seats:
            return []
        try:
            if len(seats) == 1:
                return [self.pp.act(self.pp_world, seats[0], self.pp_view(seats[0], images)).get("act")]
            out = self.pp.act_many(self.pp_world, [(s, self.pp_view(s, images)) for s in seats])
        except Exception:  # noqa: BLE001
            return [FAULT] * len(seats)
        acts = out.get("acts") if isinstance(out, dict) else None
        if not isinstance(acts, list) or len(acts) != len(seats):
            return [FAULT] * len(seats)
        return [a.get("act") if isinstance(a, dict) and "error" not in a else FAULT for a in acts]

    def apply_low(self, seat, low, item, when):
        """The scheduler's apply: a lowered command on the practice world (nothing is recorded in practice)."""
        return self.m.apply(seat, low)

    def settle(self, item, earlier):
        """An act resolved by the scheduler: its reply entry gets took_effect (and the reply images' job) or dropped;
        an act sent in an earlier /step is reported in `earlier`."""
        e = item["entry"]
        if "dropped" in item:
            e.update(pending=False, dropped=item["dropped"])
        else:
            e.pop("pending", None)
            e.pop("effect_step", None)
            if item.get("images") is not None:
                e["_job"], e["_seat"] = item["images"], item["seat"]
            e["took_effect"] = item["result"]
        if not item["now"]:
            earlier.append(e)

    def step_turn(self, acts):
        if len(acts) != 1:
            raise Refused("turn-based: exactly one act per /step")
        seat, b = acts[0]
        if seat not in self.mine:
            raise Refused(f"you control seat(s) {list(self.mine)} in this world")
        self.pp_turns()                          # a practice player turn left open (a fault) is retried first
        self.turn()
        pp = {"practice_player": dict(self.pp_info)} if self.pp_info is not None else {}
        if self.on_turn != seat:
            return {"now": self.state(seat), "results": [{"error": "it is not your turn"}], "stoppages": [],
                    "done": self.phase == "over", **pp}
        try:
            res, job = self.turn_act(self.layer, seat, b)
        except Refused as exc:
            return {"now": self.state(seat), "results": [{"error": str(exc)}], "stoppages": [], "done": False, **pp}
        if job is not None:
            res["observation"] = self.images(seat, job)
        self.pp_turns()                          # the practice player's turns, until yours again
        out = {"now": self.state(seat), **self.by_seat(), "results": [res], "stoppages": [],
               "done": self.phase == "over"}
        self.turn()
        if self.phase != "over" and self.on_turn not in self.mine:
            out["waiting_for"] = self.on_turn    # a seat nobody drives in this world, or a practice player that faulted
        if self.pp_info is not None:
            out["practice_player"] = dict(self.pp_info)
        if self.phase == "over":
            out["result"] = self.result()
        return out

    def turn_act(self, layer, seat, body):
        """One turn act through the match's action layer (parse, lower, apply): (its reply, its reply images' job).
        Refused: not taken (nothing moved)."""
        cmd = parse_action(layer, seat, body, self.m,
                           {"clock_left_s": {s: x.clock_left() for s, x in self.seats.items()}})
        low, info = layer.lower(seat, cmd, None, self.m)
        applied = self.m.apply(seat, low) or {}
        job = self.reply_job(seat, low, applied)
        res = dict(layer.reply(seat, cmd, {**applied, **info}, self.m))
        if self.m.phase().state == FINISHED:
            self.phase, self.reason = "over", "match_over"
        return res, job

    def pp_turns(self):
        """Turn sports: the practice player plays its seats' turns (one act a turn, its level's layer) until a seat of
        yours is on turn or the world is over. A practice player that faults, sends nothing or a refused act leaves its
        turn open: your next /step asks it again (the reply's waiting_for and practice_player say so)."""
        if self.pp is None or self.protocol == "realtime":
            return
        for _ in range(PP_TURNS_MAX):
            self.turn()
            s = self.on_turn
            if self.phase == "over" or s not in self.pp_seats:
                return
            body = self.pp_ask(s)
            if body is None:
                return
            try:
                self.turn_act(self.pp_layer, s, body)
            except Refused:
                self.pp_info["refused"] += 1
                return
            self.pp_info["acts"] += 1

    def pp_ask(self, seat):
        """The practice player's act for its seat's turn, from its view (pp_view). A reply {"observe": [query, ...]}
        asks for those views first (each drawn as the seat's /observe with that query, the sport's own look limits
        applying; at most `looks` a turn): it is asked again with them in view["observations"], in order. None: no act
        (a fault, nothing sent, or a bad request for views)."""
        view, n = self.pp_view(seat), 0
        while True:
            try:
                body = self.pp.act(self.pp_world, seat, view).get("act")
            except Exception:  # noqa: BLE001  (the practice player failed or timed out)
                self.pp_info["faults"] += 1
                return None
            qs = body["observe"] if isinstance(body, dict) and set(body) == {"observe"} else None
            if qs is None:
                return body
            n += len(qs) if isinstance(qs, list) else 0
            try:
                if not isinstance(qs, list) or not qs or n > self.pp_looks:
                    raise Refused(f"observe: a list of 1 to {self.pp_looks} queries a turn")
                view["observations"] = [self.observe_seat(seat, {"query": q})["observation"] for q in qs]
            except Refused:
                self.pp_info["refused"] += 1
                return None

    def result(self):
        o = self.outcome()
        return {"scores": self.m.scores(), "winner": o.winner, "decided_by": o.decided_by, "ranking": o.ranking,
                "solo": o.solo, "reason": self.reason}

    def close(self):
        if self.pp is not None:
            try:
                self.pp.end(self.pp_world)
            except Exception:  # noqa: BLE001
                pass
        for w in self.workers.values():
            w.close()


def pp_realtime_images(nd: dict, scene) -> bool:
    """core 0.5.23: does the practice player get its seat's camera images in a realtime world?
    [devworld.practice_player] (or a variant's) realtime_images = false: no (it reads its state only: its seat gets
    no render worker, no every-step frames, no drawing per decision), unless the world's /new scene names one of
    realtime_images_scene = {KEY = [VALUE, ...]} (a mode of the player that does read images); default true.
    core 0.5.39: synchronous worlds follow it too (PracticeWorld: images_every defaults to 0 when it is false)."""
    if nd.get("realtime_images", True) is not False:
        return True
    for key, vals in (nd.get("realtime_images_scene") or {}).items():
        if isinstance(scene, dict) and scene.get(key) in (vals if isinstance(vals, list) else [vals]):
            return True
    return False


def pp_seat_spec(sport, plugin, cfg, seat, m, level, plan) -> dict:
    """What /spec tells a practice player's seat (core/local.py seat_spec at its level) and its act timing (L)."""
    from .local import seat_spec
    sp = seat_spec(sport, dataclasses.replace(cfg, action_level=level), seat, m, plugin)
    sp["action"] = {"layer_delay_steps": int(plan)}
    return json.loads(json.dumps(sp, default=float))


def pp_begin_seats(pp, world, seats, seed, spec_of, name, timeout=None):
    """Each practice player seat's /begin (its variant by name); a failure ends the world in its container and refuses
    the practice world with the reason (409)."""
    try:
        for s in seats:
            if name == PRACTICE_PLAYER:
                pp.begin(world, s, int(seed), spec_of(s))
            else:
                pp.begin(world, s, int(seed), spec_of(s), player=name, timeout=timeout)
    except Exception as exc:  # noqa: BLE001  (its container's reason: e.g. not installed, busy)
        try:
            pp.end(world)
        except Exception:  # noqa: BLE001
            pass
        raise Refused(f"the practice player {name} could not begin: {str(exc)[:300]}", 409) from None


class RTPracticePlayer:
    """core 0.5.23: the practice player in a realtime practice world. Its program runs in its own
    container, as in the synchronous worlds; here one thread per practice player seat relays for it through the
    world's own seat routes (the observe and act handlers the seat's HTTP requests reach, core/realtime.py), so it
    plays under the seat's rules while the world runs on the wall clock: at a step k at or after its next decision
    step (a multiple of its `every`, while a unit is in play) it observes its seat (the match's observation path:
    the whitelisted state, with the truth fields its sport declares for it, and its camera frame by the world's camera
    model; none in a world without cameras), its container answers /act (the world runs on meanwhile: its own
    latency), and its act goes through the act pipeline (received at the step the world is at then, effect at r + L
    of its action level, one act per robot in flight, the reply after the effect). Its next decision step is the first
    multiple of `every` at or after that effect step (the synchronous world's rule: it decides when nothing of its is
    in flight). A fault or timeout of its container is no act that time. Counts: acts (took effect), refused (by the
    layer or the admission), faults, decisions and late decisions (taken after their decision step)."""

    def __init__(self, svc, pp, world, seats, every, name):
        self.svc, self.pp, self.world, self.seats = svc, pp, world, tuple(seats)
        self.every = max(1, int(every))
        self.info = {"name": name, "seats": list(self.seats), "every": self.every, "acts": 0, "refused": 0,
                     "faults": 0, "decisions": 0, "late_decisions": 0}
        self.stop = threading.Event()
        self.lock = threading.Lock()

    def start(self):
        for s in self.seats:
            threading.Thread(target=self.run, args=(s,), daemon=True, name=f"practice-player-{s}").start()

    def count(self, key):
        with self.lock:
            self.info[key] += 1

    def report(self) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.info))

    def next_step(self, k) -> int:
        """The first multiple of `every` at or after step k."""
        return -(-int(k) // self.every) * self.every

    def wait_for(self, k):
        """Until the world runs a unit in play at step >= k -> that step; None once the world is over or stopped."""
        svc = self.svc
        with svc.cond:
            while not self.stop.is_set() and svc.phase != "over":
                if svc.phase == "running" and svc.m.k >= k and svc.m.phase().state == "playing":
                    return int(svc.m.k)
                svc.cond.wait(0.05)
        return None

    def run(self, seat):
        svc, due = self.svc, 0
        while True:
            k = self.wait_for(due)
            if k is None:
                return
            self.count("decisions")
            if due > 0 and k > due:
                self.count("late_decisions")
            due = self.next_step(k + 1)
            try:
                code, o = svc.observe(seat, {})
                if code != 200:
                    continue
                st = dict(o.get("now") or {})
                st.setdefault("step", k)
                st.setdefault("world", "running")
                view = {"state": {"seat": seat, **st}, "observation": o.get("observation") or {}}
                try:
                    body = self.pp.act(self.world, seat, view).get("act")
                except Exception:  # noqa: BLE001  (its container failed or timed out: no act this time)
                    self.count("faults")
                    continue
                if body is None:
                    continue
                try:
                    code, out = svc.pipeline.handle(seat, body)
                except Refused:
                    code, out = 400, {}
                if code != 200:
                    self.count("refused")
                    continue
                self.count("acts")
                effs = [out.get("effect_step")] + [x.get("effect_step") for x in out.get("results") or []]
                effs = [int(e) for e in effs if e is not None]
                if effs:
                    due = max(due, self.next_step(max(effs)))
            except Exception:  # noqa: BLE001  (never stop the world for the practice player)
                if self.stop.is_set() or svc.phase == "over":
                    return
                self.count("faults")
                traceback.print_exc()

    def close(self):
        self.stop.set()
        with self.svc.cond:
            self.svc.cond.notify_all()
        try:
            self.pp.end(self.world)
        except Exception:  # noqa: BLE001
            pass


class _RTService:
    """A realtime practice world: the match's RealtimeService on the practice config, no replay check at the end."""

    @staticmethod
    def make(sport, plugin, cfg_p, data, images=True, stream_seats=None, **kw):
        """kw: RealtimeService's (ts, fixture, environ; core 0.5.23: seat_levels, the practice player's level)."""
        from .realtime import RealtimeService
        streamed = None if stream_seats is None else frozenset(stream_seats)

        class PracticeMatch(RealtimeService):
            draw_images = bool(images)           # core 0.5.4: False = a world without cameras (state only)
            # X1RT 11-03: the every-step camera for the practising seat only (the other side, which nobody drives, drew
            # its frames every step for nobody: a 9-robot practice world's other half of the drawing)
            stream_seats = streamed

            def finalize(self):                  # practice: nothing graded, replayed or filmed
                # X1RT 11-03: but one last final.json (not graded) with the whole match's timing (phase over;
                # integrity and sim_lag recomputed now, not the reporter's percentiles of up to HEAVY_EVERY_S ago:
                # a short practice match kept those of step 0, and the reporter's write after the end raced with
                # this finalizer), so a practice world's x1 can be measured as a match's is
                with self.cond:                  # finalized first: this write is the last (the reporter stops) and
                    self.finalized = True        # says so (finalized true)
                try:
                    self.write_final()
                except Exception as exc:  # noqa: BLE001
                    self.errors.append({"where": "practice_final", "error": str(exc)[:300]})
                with self.cond:
                    self.cond.notify_all()
                for w in self.workers.values():
                    w.close()
        return PracticeMatch(sport, plugin, cfg_p, data, **kw)


SLOWDOWN_RANGE = (1.0, 50.0)


def rt_speed(body: dict, cfg) -> dict:
    """core 0.5.4: a realtime practice world's pace and cameras from /new: "slowdown" S (1 = real time, larger =
    slower; default the match's), "cameras" (default true; false: no images are drawn at all, so a real-time
    rehearsal of the control loop fits in the seat's CPUs; observe then returns the state only)."""
    sd = body.get("slowdown", cfg.slowdown)
    if isinstance(sd, bool) or not isinstance(sd, (int, float)) or not SLOWDOWN_RANGE[0] <= float(sd) <= SLOWDOWN_RANGE[1]:
        raise Refused(f"slowdown must be a number in [{SLOWDOWN_RANGE[0]:g}, {SLOWDOWN_RANGE[1]:g}] (1 = real time)")
    cams = body.get("cameras", True)
    if not isinstance(cams, bool):
        raise Refused("cameras must be true or false")
    return {"slowdown": float(sd), "cameras": cams}


def _rt_world_proc(conn, plugin, cfg_json, seat, opponent, seed, scene, first, speed=None):
    """A realtime practice world's process: a RealtimeService on the practice config behind core.http on a loopback
    port (the rate limits, act timing and images are the match's code), reviews answered at once. Core 0.5.23:
    opponent "self" (every seat yours: each seat's API, one caller may drive them all) and the practice player
    (its container as in the synchronous worlds, playing its seats through the world's seat routes at its own action
    level: RTPracticePlayer, RealtimeService seat_levels)."""
    import tempfile
    from pathlib import Path
    from .http import make_server
    from .sport import MatchConfig
    # the world's own settings (core 0.4.0: given to the service, never written into the process environment): no
    # video, broadcast or gate, review.source = seat (the reviews are answered below, by this process), timing.t0 =
    # service_start (no start barrier: one seat, started by the program), the preparation = the idle time, no
    # environment match limit
    env = taskspec.process_environ()
    env.update(RCB_RENDER_VIDEO="0", RCB_BROADCAST="0", RO_DEVWORLD_GATE="", SEAT_HOSTS="")
    env.pop("MATCH_TIMEOUT_S", None)
    ts = taskspec.load(env).replace(options={"review.source": "seat", "timing.t0": "service_start"},
                                    timing={"prepare_s": float(taskspec.setting("PRACTICE_IDLE_S", environ=env))})
    taskspec.process_default("OMP_NUM_THREADS", "1")
    try:
        scene0 = json.loads(json.dumps(scene)) if scene else None     # /new's scene as sent (a hook may consume it)
        probe = PracticeWorld.__new__(PracticeWorld)
        cfg_p, mine, sport = probe.practice_cfg(plugin, MatchConfig.from_json(cfg_json), seat, opponent, seed, scene,
                                                first)
        speed = speed or {}
        if speed.get("slowdown") is not None:         # core 0.5.4: the pace the program chose
            cfg_p = dataclasses.replace(cfg_p, slowdown=float(speed["slowdown"]))
        ob = spec_mod.load(plugin).get("observation") or {}
        if speed.get("cameras", True) and ob.get("camera_model") == "stream":
            # core 0.5.4: the every-step camera's drawing as the match's, scaled to the pace: the match's frames drawn
            # at once (render_workers) / the slowdown, at least one; this process's environment, which its camera
            # workers inherit (unless the deployment set them)
            import math
            k = max(1, math.ceil(int(ob.get("render_workers") or 1) / max(1.0, float(cfg_p.slowdown or 1))))
            for name, val in (("RO_CAMERA_WORKERS", k), ("RO_CAMERA_PROCS", ob.get("render_procs")),
                              ("RO_PNG_LEVEL", ob.get("png_level"))):
                if val is not None:
                    taskspec.process_default(name, str(val))
                    env.setdefault(name, str(val))
        if sport.protocol != "realtime":
            raise Refused("realtime practice worlds are for real-time sports (a turn sport waits for you anyway)")
        nd = practice_player_decl(spec_mod.load(plugin), opponent)
        pp = pp_seats = None
        kw = {}
        if nd is not None:                        # core 0.5.23: the practice player, at its own action level
            pp = pp_mod.connect()
            if pp is None:
                raise Refused("this practice service has no practice player (no practice player container in this "
                              "task)", 409)
            pp_seats = tuple(s for s in cfg_p.seats if s not in mine)
            pp_level = str(nd.get("level") or cfg_p.action_level)
            kw["seat_levels"] = {s: pp_level for s in pp_seats}
            if not pp_realtime_images(nd, scene0):  # it reads no images: its seat is not drawn for (state only)
                kw["no_image_seats"] = pp_seats
        fx = taskspec.fixture(cfg_p.seats, env)
        fx["modes"] = {s: "oracle" for s in cfg_p.seats}           # no metering in practice
        data = Path(tempfile.mkdtemp(prefix="rtworld-"))
        svc = _RTService.make(sport, plugin, cfg_p, data, ts=ts, fixture=fx, environ=env, stream_seats=mine,
                              images=speed.get("cameras", True), **kw)
        driver = None
        if pp is not None:
            world = secrets.token_hex(6)
            try:                                  # its /begin, as the synchronous world's (seat spec at its level, L)
                pp_begin_seats(pp, world, pp_seats, seed,
                               lambda s: pp_seat_spec(sport, plugin, svc.cfg, s, svc.m, pp_level, svc.plan_of(s)),
                               nd["name"], float(nd["begin_timeout_s"]) if nd.get("begin_timeout_s") else None)
            except Refused:
                svc.finalize()
                raise
            driver = RTPracticePlayer(svc, pp, world, pp_seats, nd["every"], nd["name"])
            driver.info["images"] = not kw.get("no_image_seats")
        if scene:
            hk = getattr(sport, "practice_scene", None)
            if hk is not None:
                hk(svc.m, mine[0], scene)
        threading.Thread(target=svc.loop, daemon=True).start()
        for s2 in cfg_p.seats:                    # seats nobody drives in this world are started at once (the
            if s2 not in mine:                    # practice player's too: it acts once the world runs)
                svc.routes(True)["start"](s2, {})
        if driver is not None:
            driver.start()
        srv = make_server(svc, cfg_p.seats, {}, 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        def reviews():                            # practice has no review time: every review is answered at once
            post = svc.routes(True)
            while svc.phase != "over":
                if svc.phase == "review":
                    for s2 in list(svc.due()):
                        try:
                            post["ready"](s2, {"why": "practice", "plan": "practice"})
                        except Exception:  # noqa: BLE001
                            pass
                time.sleep(0.02)
        threading.Thread(target=reviews, daemon=True).start()
        out = {"seats": list(mine), "realtime": True, "port": srv.server_address[1],
               "slowdown": svc.slowdown, "cameras": bool(svc.draw_images),
               "camera_model": "stream" if svc.streams else ("request" if svc.draw_images else None),
               "now": svc.state(mine[0])}
        if len(mine) > 1:                         # core 0.5.23: "self", every seat's `now`
            out["now_by_seat"] = {s2: svc.state(s2) for s2 in mine}
        if driver is not None:
            out["practice_player"] = driver.report()
        conn.send((200, out))
    except Refused as exc:
        conn.send((exc.code, {"error": str(exc)}))
        return
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        conn.send((500, {"error": f"the practice world did not start: {type(exc).__name__}: {str(exc)[:300]}"}))
        return
    truth_hook = getattr(sport, "practice_truth", None)
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None:
            break
        op, body = msg
        if op == "info":                          # core 0.5.23: the practice player's counts (GET /worlds), the pace
            with svc.cond:
                w = {"step": int(svc.m.k), "phase": svc.phase, "period_s": svc.period, "run_steps": svc.run_steps,
                     "run_wall_s": round(svc.run_wall + (time.monotonic() - svc.segment_start
                                                          if svc.segment_start is not None else 0.0), 3),
                     "late_max_s": round(float(svc.late_max), 4),
                     "world_lag_max_s": round(float(svc.costs.mx["lag"]), 4), "slow_steps": dict(svc.costs.slow)}
            conn.send((200, {"practice_player": driver.report() if driver is not None else None, "world": w}))
            continue
        try:
            with svc.cond:
                if op == "set":
                    hook = getattr(sport, "practice_set", None)
                    if hook is None:
                        raise Refused("this sport has no /set")
                    out = hook(svc.m, mine[0], {k: v for k, v in body.items() if k != "id"}) or {}
                    res = {**out, "ok": bool(out.get("ok", True))}
                elif op == "truth":
                    t = truth_hook(svc.m, mine[0]) if truth_hook else {"render_state": svc.m.render_state()}
                    res = {"truth": {"k": int(svc.m.k), "scores": svc.m.scores(), **t}}
                else:
                    raise Refused(f"a realtime practice world runs by itself: use /rt/<id>/{mine[0]}/... "
                                  "(status, observe, act, wait, start) instead of /step and /observe", 409)
            conn.send((200, res))
        except Refused as exc:
            conn.send((exc.code, {"error": str(exc)}))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            conn.send((500, {"error": f"practice world failed: {type(exc).__name__}: {str(exc)[:300]}"}))
    if driver is not None:
        driver.close()
    try:
        svc.end("collected") if svc.phase != "over" else None
    except Exception:  # noqa: BLE001
        pass
    srv.shutdown()


def _world_proc(conn, plugin, cfg_json, seat, opponent, seed, scene, first):
    """One world's process: build it, then answer {"op", "body"} messages until None / EOF."""
    from .sport import MatchConfig
    taskspec.process_default("OMP_NUM_THREADS", "1")
    # X1RT 11-03: the match's drawing (its tile processes, its lossless PNG level), as a realtime practice world's:
    # a single-seat sport's frame took 21 ms here at the default level 6, 7 ms in the match at its level 0
    ob = spec_mod.load(plugin).get("observation") or {}
    for name, val in (("RO_CAMERA_PROCS", ob.get("render_procs")), ("RO_PNG_LEVEL", ob.get("png_level"))):
        if val is not None:
            taskspec.process_default(name, str(val))
    try:
        w = PracticeWorld(plugin, MatchConfig.from_json(cfg_json), seat, opponent, seed, scene, first)
        conn.send((200, {"seats": list(w.mine), "now": w.now(), **w.by_seat()}))
    except Refused as exc:
        conn.send((exc.code, {"error": str(exc)}))
        return
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        conn.send((500, {"error": f"the practice world did not start: {type(exc).__name__}: {str(exc)[:300]}"}))
        return
    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                return
            if msg is None:
                return
            op, body = msg
            try:
                conn.send((200, getattr(w, op)(body)))
            except Refused as exc:
                conn.send((exc.code, {"error": str(exc)}))
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                conn.send((500, {"error": f"practice world failed: {type(exc).__name__}: {str(exc)[:300]}"}))
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------- the service
class Worlds:
    def __init__(self, plugin, cfg, seat, decl):
        dw = decl.get("devworld") or {}
        self.plugin, self.cfg, self.seat = plugin, cfg, seat
        self.opponents = list(dw.get("opponents") or ["none"])
        if "none" not in self.opponents:
            self.opponents.insert(0, "none")
        by = dw.get("opponents_by_format") or {}      # per task: "format.level" or "format" -> names (explicit:
        for key in (f"{cfg.format}.{cfg.action_level}", cfg.format):     # "none" only if listed)
            if key in by:
                self.opponents = [str(x) for x in by[key]]
                break
        if taskspec.setting("PRACTICE_OPPONENTS"):     # gen-2: the task's sidecar mounts only the public files, so it
            self.opponents = [x for x in taskspec.setting("PRACTICE_OPPONENTS").split(",") if x]   # offers what they build
        self.max = int(taskspec.setting("PRACTICE_WORLDS") or dw.get("max_worlds", 4))
        self.body_max = spec_mod.request_max_bytes(decl)    # core 0.5.20: the sport's request limit, as the match's
        self.idle = float(taskspec.setting("PRACTICE_IDLE_S"))
        self.lock = threading.Lock()
        self.w: dict = {}
        ts = taskspec.load()                     # practice.access, practice.package (DEVWORLD_ACCESS still overrides)
        self.access = ts.options["practice.access"]
        if self.access not in ACCESS:
            raise ValueError(f"DEVWORLD_ACCESS must be one of {ACCESS}")
        self.gate = taskspec.setting("DEVWORLD_GATE") or ""
        self.turn = taskspec.setting("DEVWORLD_PROTOCOL") == "turn"       # turn sports: closed off your own turn
        if (self.access != "throughout" or self.turn) and not self.gate:
            raise ValueError(f"DEVWORLD_ACCESS={self.access} (protocol {'turn' if self.turn else 'realtime'}) needs "
                             "DEVWORLD_GATE (the file the sim writes)")
        self.shut = False                       # preparation: closed for good
        self.paused = None                      # why the worlds are paused now (None: open)
        self.truth = (ts.options["practice.package"] == "open"         # package 1: ground truth on request
                      or taskspec.setting("PRACTICE_TRUTH") == "1")     # (the pilot's switch, tasks without a TaskSpec)
        self.lender = lend_mod.Lender(taskspec.setting("PRACTICE_OWN_CPUS"))   # X1RT 11-03: the world's lent vCPUs
        self.calls = {"new": 0, "set": 0, "step": 0, "observe": 0, "truth": 0, "close": 0, "with_truth": 0,
                      "refused": 0, "by_opponent": {}}             # the audit's practice counts (record only)
        self.journal = None                     # core 0.5.36: practicelog.Journal (the service's main() opens it)

    def log_post(self, ep, body, code, out):
        """core 0.5.36: one POST of the service in the journal (core/practicelog.py; close: Worlds.close writes it)."""
        j = self.journal
        if j is None:
            return
        try:
            if ep == "new":
                j.new(body, code, out)
            elif ep == "set":
                j.set(body, code, out)
            elif ep in ("step", "observe", "truth") and body.get("id") is not None and code not in (403, 409):
                j.call(ep, str(body.get("id")), body, code, out)
            elif ep == "lend/return":
                j.record("lend_return", code=code)
            elif ep != "close" or code != 200:
                j.refused(ep or "?", code, (out or {}).get("error", "") if isinstance(out, dict) else "",
                          world=str(body.get("id")) if isinstance(body, dict) and body.get("id") else None)
        except Exception:  # noqa: BLE001  (the journal never fails a call)
            traceback.print_exc()

    def match_info(self) -> dict:
        """The match's state from the gate file: {"state": "prepare" (no file yet) | "running" | "review" | "over",
        "on_turn": the seat on turn (turn sports)}."""
        try:
            with open(self.gate) as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {"state": "running"}
        except FileNotFoundError:
            return {"state": "prepare"}
        except (OSError, ValueError):
            return {"state": "running"}         # unreadable: the sim has written it, so the match has started

    def match_state(self) -> str:
        return str(self.match_info().get("state", "running"))

    def closed(self) -> str | None:
        """None if the development world is usable now, else "closed" (preparation, after the match start: every open
        world closed the first time), "paused" (preparation_review while the match plays: the worlds are kept) or
        "not_your_turn" (a turn sport, any access: during the opponent's turn, when your chess clock does not run, so
        that all development time in the match is charged to your own clock; the worlds are kept)."""
        if self.access == "throughout" and not self.turn:
            return None
        if self.shut:
            return "closed"
        info = self.match_info()
        state = str(info.get("state", "running"))
        if self.access == "preparation":
            if state == "prepare":
                return None
            self.shut = True
            for wid in list(self.w):
                self.close(wid, "gate")
            print("practice: the match has started; devworld_access = preparation: closed", flush=True)
            return "closed"
        if self.turn:                           # throughout / preparation_review: open on your own turn only
            pause = (None if state == "prepare" else "paused" if state == "over" else
                     None if info.get("on_turn") == self.seat else "not_your_turn")
        else:
            pause = "paused" if state in ("running", "over") else None
        if pause != self.paused:
            if pause is None:                   # reopened: the paused time is not idle time
                with self.lock:
                    for x in self.w.values():
                        x["last"] = time.monotonic()
            self.paused = pause
            print(f"practice: devworld_access = {self.access}: {pause or 'open'} ({state})", flush=True)
        return pause

    def refuse_closed(self):
        why = self.closed()
        if why == "closed":
            raise Refused(CLOSED_MSG, 403)
        if why == "paused":
            raise Refused(PAUSED_MSG, 409)
        if why == "not_your_turn":
            raise Refused(TURN_MSG, 409)

    def reap(self):
        if self.closed() in ("paused", "not_your_turn"):     # paused worlds are kept until they reopen
            return
        now = time.monotonic()
        with self.lock:
            dead = [(i, "ended" if not x["proc"].is_alive() else "idle") for i, x in self.w.items()
                    if x["proc"] is not None and ((now - x["last"] > self.idle and not x["lock"].locked())
                                                  or not x["proc"].is_alive())]
        for i, why in dead:
            self.close(i, why)

    def count(self, op, body, opponent=None):
        with self.lock:
            self.calls[op] = self.calls.get(op, 0) + 1
            if op == "truth" or (isinstance(body, dict) and body.get("truth")):
                self.calls["with_truth"] += 1
            if opponent is not None:
                self.calls["by_opponent"][opponent] = self.calls["by_opponent"].get(opponent, 0) + 1

    def new(self, body):
        self.refuse_closed()
        seed, opp = body.get("seed", 0), body.get("opponent", "none")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < SEED_BASE:
            raise Refused(f"seed must be an integer in [0, {SEED_BASE})")
        if opp not in self.opponents:
            raise Refused(f"opponent must be one of {self.opponents}")
        scene, first, rt = body.get("scene"), body.get("first"), body.get("realtime", False)
        if not isinstance(rt, bool):
            raise Refused("realtime must be true or false")
        speed = rt_speed(body, self.cfg) if rt else None       # core 0.5.4: the realtime world's pace and cameras
        if scene is not None and not isinstance(scene, dict):
            raise Refused("scene must be a JSON object")
        if first is not None and (not isinstance(first, str) or not 0 < len(first) <= 32):
            raise Refused("first must be a short string: a side, or what the sport accepts (e.g. you / opponent)")
        self.reap()
        self.count("new", body, opp)
        with self.lock:
            if len(self.w) >= self.max:
                return 429, {"error": f"at most {self.max} practice worlds at a time: close one first",
                             "open": list(self.w)}
            wid = secrets.token_hex(6)
            self.w[wid] = {"proc": None, "lock": threading.Lock(), "last": time.monotonic(), "opponent": opp,
                           "seed": seed, "realtime": rt}
        ctx = mp.get_context(taskspec.setting("PRACTICE_START_METHOD"))   # a fresh interpreter per world:
        a, b = ctx.Pipe()                        # never forked from a process with threads (renderers, BLAS pools)
        p = ctx.Process(target=_rt_world_proc if rt else _world_proc, daemon=True,
                        args=(b, self.plugin, self.cfg.to_json(), self.seat, opp, seed, scene, first,
                              *((speed,) if rt else ())))
        p.start()
        b.close()
        ok = a.poll(float(taskspec.setting("PRACTICE_START_S")))
        try:
            code, out = a.recv() if ok else (500, {"error": "the practice world did not start in time"})
        except (EOFError, OSError):
            code, out = 500, {"error": "the practice world's process ended while starting (see the service log)"}
        if code != 200:
            with self.lock:
                self.w.pop(wid, None)
            p.join(2)
            if p.is_alive():
                p.kill()
            return code, out
        with self.lock:
            self.w[wid].update(proc=p, conn=a, port=out.pop("port", None), seats=list(out.get("seats") or []),
                               pp=bool(out.get("practice_player")))
        if rt:
            out["seat_api"] = f"/rt/{wid}/{out['seats'][0]}/"
            if len(out["seats"]) > 1:            # core 0.5.23: "self", every seat's API and the all-seats calls
                out["seat_apis"] = {s: f"/rt/{wid}/{s}/" for s in out["seats"]}
                out["all_seats_api"] = {"act": f"POST /rt/{wid}/act", "start": f"POST /rt/{wid}/start",
                                        "status": f"GET /rt/{wid}/status"}
        return 200, {"id": wid, **out}

    def forward(self, path, method, raw, headers):
        """/rt/<id>/<SEAT>/<endpoint>: a realtime world's seat API (its own core.http server on loopback). Core 0.5.23:
        in a world with the practice player only your own seats' (its seat is its own); in a "self" world also the
        all-seats calls /rt/<id>/act, /rt/<id>/start, /rt/<id>/status (forward_all)."""
        self.refuse_closed()
        parts = path.split("?", 1)[0].strip("/").split("/", 2)
        if len(parts) < 3:
            raise Refused("use /rt/<id>/<SEAT>/<endpoint>", 404)
        with self.lock:
            x = self.w.get(parts[1])
        if x is None or not x.get("port"):
            return 404, {"error": "no such realtime practice world"}
        x["last"] = time.monotonic()
        rest = path.split("/", 3)[3] if path.count("/") >= 3 else ""
        first = rest.split("/", 1)[0].split("?", 1)[0]
        seats = x.get("seats") or []
        if len(seats) > 1 and first in ALL_SEATS_OPS and "/" not in rest.split("?", 1)[0]:
            if self.journal is not None:
                self.journal.call("rt:all/" + first, parts[1], None, 200, None)
            return self.forward_all(x, first, method, raw, headers)
        if x.get("pp") and first not in seats:
            return 403, {"error": f"you control seat(s) {seats} in this world (the practice player plays the others)"}
        self.count("rt_" + (rest.split("/")[1].split("?")[0] if "/" in rest else rest), {})
        code, out = self.forward_one(x, rest, method, raw, headers)
        if self.journal is not None:
            self.journal.call("rt:" + (rest.split("?")[0] or "?"), parts[1], None, code, None)
        return code, out

    @staticmethod
    def forward_one(x, rest, method, raw, headers):
        """One request to a realtime world's own server (path `rest`, e.g. A/act) -> (status, raw reply)."""
        import urllib.error
        import urllib.request
        url = f"http://127.0.0.1:{x['port']}/{rest}"
        hdr = {k: v for k, v in headers.items() if k.lower().startswith("x-ro-") or k.lower() == "content-type"}
        req = urllib.request.Request(url, data=raw if method == "POST" else None, headers=hdr, method=method)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except (urllib.error.URLError, OSError) as e:
            return 502, json.dumps({"error": f"the realtime practice world did not answer: {e}"}).encode()

    def forward_all(self, x, op, method, raw, headers):
        """core 0.5.23, a "self" realtime world (every seat yours), the synchronous world's shape for one caller:
        POST act {"acts": {SEAT: [act, ...]}} sends each seat's act (one act, or a batch of one act per robot) to that
        seat's act at the same time, each received and timed by the seat's own rule -> {"call": "act", "by_seat":
        {SEAT: that seat's act reply + "status"}}; POST start starts every seat; GET status -> {"now_by_seat": {SEAT:
        that seat's status reply}}."""
        seats = x["seats"]
        want = {"act": "POST", "start": "POST", "status": "GET"}[op]
        if method != want:
            return 405, {"error": f"{want} /rt/<id>/{op}"}
        if op == "act":
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                body = None
            acts = body.get("acts") if isinstance(body, dict) else None
            if (not isinstance(acts, dict) or not acts or any(s not in seats for s in acts)
                    or any(not isinstance(v, list) or not v or not all(isinstance(a, dict) for a in v)
                           for v in acts.values())):
                raise Refused(f'POST /rt/<id>/act takes {{"acts": {{"SEAT": [act, ...], ...}}}} with seats of {seats} '
                              "(one act, or one act per robot for a batch)")
            reqs = {s: json.dumps(v[0] if len(v) == 1 else {"acts": v}).encode() for s, v in acts.items()}
        else:
            reqs = {s: (raw or b"{}") if method == "POST" else None for s in seats}
        self.count("rt_all_" + op, {})
        res: dict = {}

        def one(s):
            res[s] = self.forward_one(x, f"{s}/{op}", method, reqs[s], headers)
        ts = [threading.Thread(target=one, args=(s,), daemon=True) for s in reqs]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        out = {}
        for s in reqs:
            code, b = res[s]
            try:
                r = json.loads(b) if b else {}
            except ValueError:
                r = {"error": b.decode(errors="replace")[:300]}
            out[s] = {**(r if isinstance(r, dict) else {"reply": r}), "status": code}
        if op == "status":
            return 200, {"now_by_seat": out}
        return 200, {"call": op, "by_seat": out}

    def call(self, op, body):
        self.refuse_closed()
        wid = str(body.get("id"))
        with self.lock:
            x = self.w.get(wid)
        if op == "truth" or body.get("truth"):
            if not self.truth:
                raise Refused("this task's practice service gives no ground truth (the observation is the match's)")
        self.count(op, body)
        if x is None or x.get("conn") is None:
            return 404, {"error": f"no such practice world (closed after {self.idle:g} s idle, or never opened)"}
        with x["lock"]:
            x["last"] = time.monotonic()
            try:
                x["conn"].send((op, body))
                code, out = x["conn"].recv()
            except (EOFError, OSError, BrokenPipeError):
                code, out = 500, {"error": "the practice world's process ended; open a new one"}
            x["last"] = time.monotonic()
        if code == 500:
            self.close(wid, "error")
        return code, out

    def close(self, wid, why="close"):
        with self.lock:
            x = self.w.pop(wid, None)
        if x is None:
            return 404, {"error": "no such practice world"}
        if self.journal is not None:
            self.journal.end(wid, why)
        if x.get("conn") is not None:
            try:
                x["conn"].send(None)
            except Exception:  # noqa: BLE001
                pass
        if x.get("proc") is not None:
            x["proc"].join(5)
            if x["proc"].is_alive():
                x["proc"].kill()
        return 200, {"closed": wid}

    def list(self):
        self.reap()
        closed = self.closed()
        with self.lock:
            out = {"worlds": {i: {"opponent": x["opponent"], "seed": x["seed"],
                                  "idle_s": round(time.monotonic() - x["last"], 1)} for i, x in self.w.items()},
                   "max_worlds": self.max, "access": self.access, "now": closed or "open",
                   "realtime_worlds": [i for i, x in self.w.items() if x.get("realtime")],
                   "truth": self.truth, "calls": json.loads(json.dumps(self.calls))}
            pp = {i: x for i, x in self.w.items() if x.get("realtime") and x.get("pp") and x.get("conn") is not None}
        for i, x in pp.items():                  # core 0.5.23: a realtime world's practice player counts
            with x["lock"]:
                try:
                    x["conn"].send(("info", {}))
                    code, rep = x["conn"].recv()
                except (EOFError, OSError):
                    continue
            if code == 200 and (rep or {}).get("practice_player") is not None and i in out["worlds"]:
                out["worlds"][i]["practice_player"] = rep["practice_player"]
        return out


def service_memory() -> int | None:
    """core 0.5.23: this service's memory limit in bytes (its container's cgroup: v2 memory.max, else v1), None when
    unlimited or unreadable."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                v = f.read().strip()
        except OSError:
            continue
        if v.isdigit() and int(v) < (1 << 50):
            return int(v)
        return None
    return None


def help_text(decl, worlds, protocol="realtime") -> str:
    """GET /: the player-facing usage (operations, parameters and their ranges, limits); no internals (the user's
    decision of 2026-10-19: no developer text, paths or environment names)."""
    dw = decl.get("devworld") or {}
    turn = protocol == "turn"
    mem = service_memory()
    when = {"throughout": "open the whole time: before you start, after you start and during the match.",
            "preparation": "open until the match starts; then every world is closed and calls are refused (403).",
            "preparation_review": "open while you prepare and in every review; while the match plays calls are "
                                  "refused (409) and your open worlds wait unchanged."}[worlds.access]
    if turn:
        when += " During the match it is closed while the opponent is on turn (409; your worlds are kept)."
    lines = [
        "Practice service: copies of this match's world (same robot, physics, referee, action layer, cameras) to "
        "develop and test your program. Nothing here is scored or recorded in the match.",
        "",
        f"When: {when}",
        f"Opponents: {', '.join(worlds.opponents)} (public practice opponents, self-play"
        + (f" and {', '.join(x for x in practice_player_names(decl) if x in worlds.opponents)}: practice players, "
           "programs of the platform's (not the official opponent) in their own container"
           if any(x in worlds.opponents for x in practice_player_names(decl)) else "") + "; the official opponents are "
        "not available in practice). Every opponent plays in synchronous and in realtime worlds.",
        f"Limits: at most {worlds.max} open worlds at a time (close one first, else 429); a world idle for "
        f"{worlds.idle / 60:g} minutes is closed; request bodies at most "
        f"{spec_mod.request_max_kib(decl)} KiB; seeds S in [0, {SEED_BASE}) "
        f"(the world seed is {SEED_BASE} + S, never a match's).",
        *([f"Memory: {mem / (1 << 30):.0f} GiB for this service, all its open worlds together; a realtime world with "
           "cameras keeps the frames it draws (a self world draws every seat's); when the worlds need more, a world is "
           "stopped (out of memory) and has to be opened again; your seat's own programs are not affected."]
          if mem else []),
        "",
        "POST /new {\"seed\": S, \"opponent\"?: one of the opponents (default none), \"scene\"?: {...}, "
        "\"first\"?: \"you\" | \"opponent\" (who serves / throws first, where the sport lets you choose)"
        + (", \"realtime\"?: true, \"slowdown\"?: S, \"cameras\"?: true | false" if not turn else "")
        + "}  -> {id, seats, now}",
        "POST /set {\"id\", ...}            the sport's set-up call (below)  -> {ok, now}",
        ("POST /step {\"id\", \"acts\": [ONE act]}   your one action; the world then plays until it is your turn "
         "again or the game is over  -> {now, results, done, result?}" if turn else
         f"POST /step {{\"id\", \"acts\": [act, ...], \"n\": 1..{N_MAX}}}   the acts take effect at this control step "
         "(after the layer's planning budget L, as in the match), then n control steps run; a unit's end (a point, a "
         "goal) is listed in stoppages and play goes on at once (no reviews)  -> {now, results, stoppages, done}"),
        "POST /observe {\"id\", \"query\"?: {...}}   the match's observation (same fields, cameras and image size)",
        "POST /close {\"id\"}               close a world",
        "GET  /worlds                     your open worlds and your call counts",
    ]
    if worlds.truth:
        lines += ["POST /truth {\"id\"}               the practice world's ground truth; /step and /observe "
                  "also take \"truth\": true"]
    if not turn:
        lines += ["", "Synchronous worlds (default) run only when you call /step, as fast as you like: use them for fast "
                  "iteration. Realtime worlds (/new with \"realtime\": true) are a dress rehearsal: after your start "
                  "the world runs on the wall clock at the match's pace, with the match's rate limits (its /spec "
                  "limits; one act in flight per robot), act timing and image costs. Their seat API is at "
                  "/rt/<id>/<SEAT>/<endpoint> (status, spec, observe, act, wait, start, ready): run your program with "
                  "SIM_URL=http://practice:8100/rt/<id> (the `game` command and ro_client read it). Reviews there "
                  "are answered for you; /set and /truth work, /step and /observe do not.",
                  "",
                  "Opponents in a realtime world: none; a practice player, whose program runs in its own container "
                  "and plays its robots through the same seat interface on the same clock: it observes its seat, "
                  "its acts take effect by the same timing rule as yours (its own thinking time passes in the world), "
                  "it decides at its own cadence, and its seat's API is not yours; self, where every seat is yours: "
                  "each seat's API is at /rt/<id>/<SEAT>/..., and one caller may also use POST /rt/<id>/start (every "
                  "seat), POST /rt/<id>/act {\"acts\": {\"A\": [act, ...], \"B\": [act, ...]}} (each seat's acts "
                  "sent at once, each timed by its seat's rule; one act, or one act per robot) -> {by_seat} and "
                  "GET /rt/<id>/status -> {now_by_seat}. GET /worlds shows a realtime practice player's counts "
                  "(acts, refused, faults, decisions, late decisions).",
                  "",
                  f"Speed of a realtime world (choose it per world): \"slowdown\": S runs it at 1/S of real time (1 = "
                  f"real time, the match's pace; any number in [{SLOWDOWN_RANGE[0]:g}, {SLOWDOWN_RANGE[1]:g}], default "
                  "the match's); \"cameras\": false draws no images at all, for any seat of the world (observe returns the state "
                  "only; a practice player then sees its state only), so the "
                  "control loop can be rehearsed at real time on few CPUs. With cameras, every control step's frame "
                  "is drawn as in the match; when the CPUs cannot keep up the frames come late (`late` in the "
                  "observation's frames), so pick a larger slowdown. The fastest practice is the synchronous world "
                  "(/step, no wall clock, ground truth with /truth where the task gives it)."]
    if dw.get("set"):
        lines += ["", f"/set in this sport: {dw['set']}"]
    if dw.get("note"):
        lines += ["", str(dw["note"])]
    return "\n".join(lines) + "\n"


def make_server(worlds, text, port):
    body_max = int(getattr(worlds, "body_max", 0) or BODY_MAX)     # core 0.5.20: the sport's request limit
    kib = body_max >> 10

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, code, obj):
            raw = obj.encode() if isinstance(obj, str) else json.dumps(obj, default=float).encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8" if isinstance(obj, str) else
                             "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def proxy(self, method):
            raw = b""
            if method == "POST":
                n = int(self.headers.get("Content-Length", "0") or 0)
                if not 0 <= n <= body_max:
                    return self.reply(400, {"error": f"request too large (at most {kib} KiB)"})
                raw = self.rfile.read(n)
            try:
                code, out = worlds.forward(self.path, method, raw, self.headers)
            except Refused as exc:
                if getattr(worlds, "journal", None) is not None:
                    worlds.journal.refused("rt", exc.code, str(exc))
                return self.reply(exc.code, {"error": str(exc)})
            if isinstance(out, (bytes, bytearray)):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    self.wfile.write(out)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return None
            return self.reply(code, out)

        def do_GET(self):
            if self.path.startswith("/rt/"):
                return self.proxy("GET")
            if self.path.split("?")[0].rstrip("/") == "/worlds":
                return self.reply(200, worlds.list())
            why = worlds.closed()
            return self.reply(200, text + {"closed": "\nNOW CLOSED: " + CLOSED_MSG + "\n",
                                           "paused": "\nNOW PAUSED: " + PAUSED_MSG + "\n",
                                           "not_your_turn": "\nNOW CLOSED: " + TURN_MSG + "\n"}.get(why, ""))

        def do_POST(self):
            if self.path.startswith("/rt/"):
                return self.proxy("POST")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 <= n <= body_max:
                    raise Refused(f"request too large (at most {kib} KiB)")
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise Refused("JSON object required")
                check_body(body)
            except Refused as exc:
                if getattr(worlds, "journal", None) is not None:
                    worlds.journal.refused(self.path.split("?")[0].strip("/"), exc.code, str(exc))
                return self.reply(exc.code, {"error": str(exc)})
            except Exception:  # noqa: BLE001
                if getattr(worlds, "journal", None) is not None:
                    worlds.journal.refused(self.path.split("?")[0].strip("/"), 400, "malformed request")
                return self.reply(400, {"error": f"malformed request: a JSON object of at most {kib} KiB required"})
            ep = self.path.split("?")[0].strip("/")
            try:
                if ep == "new":
                    code, out = worlds.new(body)
                elif ep in ("set", "step", "observe", "truth"):
                    code, out = worlds.call(ep, body)
                elif ep == "close":
                    code, out = worlds.close(str(body.get("id")))
                elif ep == "lend/return":            # X1RT 11-03 (core/lend.py): the world asks before it runs
                    code, out = 200, worlds.lender.give_back()
                else:
                    code, out = 404, {"error": "unknown endpoint (GET / lists them)"}
            except Refused as exc:
                code, out = exc.code, {"error": str(exc)}
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                code, out = 500, {"error": f"practice service failed: {type(exc).__name__}"}
            if hasattr(worlds, "log_post"):
                worlds.log_post(ep, body, code, out)
            self.reply(code, out)

    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    srv.daemon_threads = True
    return srv


def compare_shapes(match_reply: dict, practice_reply: dict, allowed=None) -> list[str]:
    """Conformance (spec §0.1): the differences in SHAPE between a match reply and a practice reply of the same kind
    (status `now` vs practice `now`, or match observe vs practice /observe): the key sets of `now` (the match's
    turn-based replies carry it as `state`) and of `observation`, the image's width and height and the tiles' sizes
    and cameras, and any key of `now` outside the whitelist + core keys (`allowed`: the sport's whitelist, optional).
    [] = the same shape."""
    out = []

    def now_of(r):
        if not isinstance(r, dict):
            return {}
        for k in ("now", "state"):
            if isinstance(r.get(k), dict):
                r = r[k]
                break
        return {k: v for k, v in r.items() if k != "deadlines"}   # core 0.5.14: the match's phase clock (realtime
                                                                    # status), which a practice world has none of

    a, b = now_of(match_reply), now_of(practice_reply)
    if set(a) != set(b):
        out.append(f"now keys: only in match {sorted(set(a) - set(b))}, only in practice {sorted(set(b) - set(a))}")
    if allowed is not None:
        core = {"phase", "done", "reason", "ready", "world", "step", "t_sim", "retired", "seat", "turn", "your_turn",
                "awaiting_review", "review_unit", "clock_left_s", "opponent_clock_left_s", "won", "winner", "place",
                "team_messages", "team_seq"}
        extra = sorted(k for k in b if k not in set(allowed) | core)
        if extra:
            out.append(f"practice now has keys outside the whitelist: {extra}")
    oa, ob = (match_reply or {}).get("observation"), (practice_reply or {}).get("observation")
    if (oa is None) != (ob is None):
        out.append(f"observation: match {'has' if oa is not None else 'has none'}, practice "
                   f"{'has' if ob is not None else 'has none'}")
    if isinstance(oa, dict) and isinstance(ob, dict):
        if set(oa) != set(ob):
            out.append(f"observation keys: only in match {sorted(set(oa) - set(ob))}, only in practice "
                       f"{sorted(set(ob) - set(oa))}")
        sa, sb = png_size(oa.get("image_png_b64")), png_size(ob.get("image_png_b64"))
        if sa != sb:
            out.append(f"image size: match {sa}, practice {sb}")
        ta = [(t.get("camera"), t.get("width"), t.get("height")) for t in oa.get("tiles") or []]
        tb = [(t.get("camera"), t.get("width"), t.get("height")) for t in ob.get("tiles") or []]
        if ta != tb:
            out.append(f"tiles: match {ta}, practice {tb}")
    return out


def png_size(b64) -> tuple | None:
    """(width, height) of a base64 PNG, None without one."""
    if not b64:
        return None
    raw = base64.b64decode(b64[:64] + "=" * (-len(b64[:64]) % 4))
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return ("not a png",)
    return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")


def check(opponent="none", seed=0, query=None) -> dict:
    """The conformance check of a task (python3 -m core.practice --check [OPPONENT [SEED]], in the sim image with
    cwd = the task's sim directory and its practice environment): a headless match service of the same task (no HTTP,
    no players; its data in a temporary directory) answers status and observe for the practice seat; the practice
    service (in this process, a world process as in the container) answers /new and /observe; compare_shapes() of
    both. -> {"now": [differences], "observe": [...], "sizes": ..., "ok"}."""
    import tempfile
    from pathlib import Path
    from .episode import load_plugin
    from .realtime import RealtimeService
    from .serve import config_from_env
    from .turn import TurnService
    plugin = os.path.abspath(taskspec.setting("RO_PLUGIN"))
    sport = load_plugin(plugin)
    ts = taskspec.load()
    ts = ts.replace(options={"timing.t0": "service_start"})   # the headless match starts here, without a barrier
    cfg = config_from_env(ts, sport.protocol)
    decl = spec_mod.load(plugin)
    seat = taskspec.setting("PRACTICE_SEAT") or cfg.seats[0]
    fx = taskspec.fixture(cfg.seats)
    fx["modes"] = {s: "oracle" for s in cfg.seats}
    t0 = time.monotonic()
    svc = (RealtimeService if sport.protocol == "realtime" else TurnService)(
        sport, plugin, cfg, Path(tempfile.mkdtemp(prefix="practice-check-")), ts=ts, fixture=fx)
    body = {"query": query} if query else {}
    if sport.protocol == "realtime":
        st = {"now": svc.status(seat, {})[1]}
        mo = svc.observe(seat, body)[1]
    else:
        for s in cfg.seats:
            svc.routes(True)["start"](s, {})
        st = svc.routes(False)["status"](seat, {})[1]
        mo = svc.routes(True)["observe"](seat, body)[1]
    t_match = time.monotonic() - t0
    worlds = Worlds(plugin, cfg, seat, decl)
    t0 = time.monotonic()
    code, new = worlds.new({"seed": seed, "opponent": opponent})
    if code != 200:
        return {"ok": False, "error": new}
    t_new = time.monotonic() - t0
    t0 = time.monotonic()
    code, po = worlds.call("observe", {"id": new["id"], **body})
    t_obs = time.monotonic() - t0
    steps = {}
    if sport.protocol == "realtime":         # the world runs: 10 x 50 control steps without acts
        t0, k0, stops, last = time.monotonic(), new["now"].get("step", 0), 0, {}
        for _ in range(10):
            c, last = worlds.call("step", {"id": new["id"], "acts": [], "n": 50})
            if c != 200:
                steps["error"] = last
                break
            stops += len(last.get("stoppages") or [])
            if last.get("done"):
                break
        k = (last.get("now") or {}).get("step", k0)
        dt = time.monotonic() - t0
        steps.update(control_steps=k - k0, stoppages=stops, wall_s=round(dt, 2),
                     ms_per_step=round(1000 * dt / max(1, k - k0), 2),
                     # a sport may add whitelisted keys later in a match (e.g. after a unit): after the steps only
                     # keys outside the whitelist are an error; the key difference to the start is information
                     now_shape=[x for x in compare_shapes(st, last, spec_mod.whitelist(decl)) if "outside" in x],
                     keys_vs_start=[x for x in compare_shapes(st, last) if x.startswith("now keys")])
    worlds.close(new["id"])
    svc.end("collected")
    allowed = spec_mod.whitelist(decl)
    out = {"task": f"{cfg.sport} {cfg.format} {cfg.action_level}", "seat": seat, "opponent": opponent,
           "practice_seats": new.get("seats"), "now": compare_shapes(st, new, allowed),
           "observe": compare_shapes(mo, po, allowed) if code == 200 else [f"practice observe: {code} {po}"],
           "sizes": {"match": png_size((mo.get("observation") or {}).get("image_png_b64")),
                     "practice": png_size((po.get("observation") or {}).get("image_png_b64"))},
           "seconds": {"match_build_status_observe": round(t_match, 2), "practice_new": round(t_new, 2),
                       "practice_observe": round(t_obs, 2)}, "steps": steps}
    out["ok"] = not out["now"] and not out["observe"] and not steps.get("error") and not steps.get("now_shape")
    return out


def proc_tree_cpu(pid: int) -> float:
    """CPU seconds (user + system) of process `pid` and its descendants now (Linux /proc; 0 where unreadable)."""
    tck = os.sysconf("SC_CLK_TCK")
    kids: dict = {}
    stats: dict = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                rest = f.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        kids.setdefault(int(rest[1]), []).append(int(d))           # ppid
        stats[int(d)] = (int(rest[11]) + int(rest[12])) / tck      # utime + stime
    out, todo = 0.0, [int(pid)]
    while todo:
        p = todo.pop()
        out += stats.get(p, 0.0)
        todo += kids.get(p, [])
    return out


def cgroup_cpu() -> float | None:
    """CPU seconds this container (cgroup v2 cpu.stat usage_usec) has used, None if unreadable."""
    try:
        with open("/sys/fs/cgroup/cpu.stat") as f:
            for line in f:
                if line.startswith("usage_usec"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def cgroup_peak() -> int | None:
    """This container's peak memory (cgroup v2 memory.peak), None if unreadable."""
    try:
        with open("/sys/fs/cgroup/memory.peak") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def rt_check(opponent="practice_player", seed=0, seconds=20.0, slowdown=None, cameras=True, observe=False) -> dict:
    """core 0.5.23: a realtime practice world of the task against `opponent` (the practice player and its
    variants, self or none), run as the practice service runs it (python3 -m core.practice --rt-check OPPONENT [SEED]
    [--seconds N] [--slowdown S] [--no-cameras]; tools/practice_check.py --realtime): your seats start and act nothing
    for `seconds` of wall time; -> its pace (control steps per wall second against the period's), the world's lag, the
    practice player's counts (decisions, acts, refused, faults, late decisions), the CPU seconds per wall second of
    the world's process tree and of this container. observe: your first seat observes back to back meanwhile (as a
    program does; their count and the container's peak memory are reported). ok = the world opened, kept its pace
    (>= 90 %) and the practice player acted without faults."""
    from .serve import config_from_env
    plugin = os.path.abspath(taskspec.setting("RO_PLUGIN"))
    cfg = config_from_env()
    decl = spec_mod.load(plugin)
    seat = taskspec.setting("PRACTICE_SEAT") or cfg.seats[0]
    worlds = Worlds(plugin, cfg, seat, decl)
    if opponent not in worlds.opponents:
        worlds.opponents.append(opponent)
    body = {"seed": int(seed), "opponent": opponent, "realtime": True, "cameras": bool(cameras)}
    if slowdown is not None:
        body["slowdown"] = float(slowdown)
    t0 = time.monotonic()
    code, new = worlds.new(body)
    if code != 200:
        return {"ok": False, "error": new, "code": code}
    t_new = time.monotonic() - t0
    x = worlds.w[new["id"]]
    pid = x["proc"].pid
    out = {"task": f"{cfg.sport} {cfg.format} {cfg.action_level}", "seat": seat, "opponent": opponent,
           "seats": new["seats"], "slowdown": new.get("slowdown"), "cameras": new.get("cameras"),
           "camera_model": new.get("camera_model"), "new_s": round(t_new, 2)}

    def info():
        with x["lock"]:
            x["conn"].send(("info", {}))
            return x["conn"].recv()[1]
    try:
        for s in new["seats"]:
            Worlds.forward_one(x, f"{s}/start", "POST", b"{}", {"Content-Type": "application/json"})
        end = time.monotonic() + 300
        while info()["world"]["phase"] == "prepare" and time.monotonic() < end:
            time.sleep(0.1)
        stop, seen = threading.Event(), {"n": 0, "bad": 0}

        def looker():                            # --observe: a program's observations, back to back
            while not stop.is_set():
                c, _ = Worlds.forward_one(x, f"{new['seats'][0]}/observe", "POST", b"{}",
                                          {"Content-Type": "application/json"})
                seen["n" if c == 200 else "bad"] += 1
        if observe:
            threading.Thread(target=looker, daemon=True).start()
        i0, c0, g0, w0 = info(), proc_tree_cpu(pid), cgroup_cpu(), time.monotonic()
        while time.monotonic() - w0 < float(seconds):         # until the time is up or the world is over
            time.sleep(0.5)
            if info()["world"]["phase"] == "over":
                break
        i1, c1, g1, w1 = info(), proc_tree_cpu(pid), cgroup_cpu(), time.monotonic()
        stop.set()
    finally:
        worlds.close(new["id"])
    wall = w1 - w0
    a, b = i0["world"], i1["world"]
    run_s = max(1e-9, b["run_wall_s"] - a["run_wall_s"])
    rate = (b["run_steps"] - a["run_steps"]) / run_s
    out.update(wall_s=round(wall, 2), phase_end=b["phase"], steps=b["step"] - a["step"],
               steps_per_s=round(rate, 2), steps_per_s_wanted=round(1.0 / b["period_s"], 2),
               pace=round(rate * b["period_s"], 3), world_lag_max_s=b["world_lag_max_s"], late_max_s=b["late_max_s"],
               slow_steps=b["slow_steps"], practice_player=i1.get("practice_player"),
               cpu={"world_tree_per_s": round((c1 - c0) / wall, 2) if c1 >= c0 else None,   # (None: its workers
                    #   ended with the world, their time left the tree; the container's counts them)
                    "container_per_s": None if g0 is None or g1 is None else round((g1 - g0) / wall, 2)})
    if observe:
        out["observations"] = dict(seen)
    out["memory_peak_bytes"] = cgroup_peak()
    pp = out["practice_player"]
    out["ok"] = bool(out["pace"] >= 0.9 and (pp is None or (pp["acts"] > 0 and pp["faults"] == 0)))
    return out


# ---------------------------------------------------------------------------------------------- numeric consistency
# The practice environment (fw-v1): (a) the same practice world in the seat's image (its practice sandbox) and in
# the official world's image differs only in the floating-point tail (max |difference| <= NUMERIC_TOL of the ball's and
# the joints' state); (b) the same practice world on the public-only sandbox tree and on the full code has the same
# state hash. tools/practice_check.py --numeric runs both on a generated open task.
NUMERIC_TOL = 1e-9


def numbers_of(x, out=None) -> list:
    """Every number of a JSON-like value as floats, in a fixed order (dict keys sorted); strings and None skipped."""
    out = [] if out is None else out
    if isinstance(x, dict):
        for k in sorted(x, key=str):
            numbers_of(x[k], out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            numbers_of(v, out)
    elif isinstance(x, (bool, int, float)):
        out.append(float(x))
    elif hasattr(x, "tolist"):                   # numpy arrays and scalars
        numbers_of(x.tolist(), out)
    return out


def numeric_run(plugin, cfg, seat, probe: dict) -> dict:
    """One practice world driven by `probe` in this process: {"seed" (default 0), "opponent" (default "none"),
    "scene"?, "first"?, "calls": [{"op": "set" | "step", "body": {...}, "repeat"?: n}]} (sport.toml [devworld.numeric]).
    After every call: the world's state digest (Match.state_digest, the golden replays' hash) and its numbers (the
    practice world's ground truth: the sport's practice_truth, else its render state; k and the scores).
    -> {"digests", "numbers", "k", "calls", "wall_s", "versions"}."""
    t0 = time.monotonic()
    w = PracticeWorld(plugin, cfg, seat, probe.get("opponent", "none"), int(probe.get("seed", 0)), probe.get("scene"),
                      probe.get("first"))
    digests, nums, ops = [], [], []
    calls = [c for c in probe.get("calls") or [] for _ in range(int(c.get("repeat", 1)))]
    try:
        for c in calls:
            if c.get("op") not in ("set", "step"):
                raise ValueError(f"numeric probe: op must be set or step, not {c.get('op')!r}")
            if w.phase == "over":                # the world ended (e.g. a game decided): the rest of the probe is moot
                break
            getattr(w, c["op"])(json.loads(json.dumps(c.get("body") or {})))
            digests.append(str(w.m.state_digest()))
            nums.append(numbers_of(w.truth_of()))
            ops.append(c["op"])
    finally:
        w.close()
    vers = {"python": sys.version.split()[0]}
    for mod in ("numpy", "mujoco", "scipy"):
        m = sys.modules.get(mod)
        if m is not None:
            vers[mod] = getattr(m, "__version__", "?")
    return {"digests": digests, "numbers": nums, "k": int(w.m.k), "calls": ops,
            "wall_s": round(time.monotonic() - t0, 2), "versions": vers}


def numeric_compare(a: dict, b: dict, tol: float = NUMERIC_TOL) -> dict:
    """Two numeric_run results of the same probe: {"same_shape", "max_abs_diff", "first_call_over_tol",
    "digests_equal", "first_digest_diff", "within_tol"}."""
    na, nb = a.get("numbers") or [], b.get("numbers") or []
    shape = len(na) == len(nb) and all(len(x) == len(y) for x, y in zip(na, nb))
    worst, first = 0.0, None
    for i, (x, y) in enumerate(zip(na, nb)):
        d = max((abs(p - q) for p, q in zip(x, y)), default=0.0)
        worst = max(worst, d)
        if d > tol and first is None:
            first = i
    da, db = a.get("digests") or [], b.get("digests") or []
    dd = next((i for i, (x, y) in enumerate(zip(da, db)) if x != y), None if len(da) == len(db) else min(len(da),
                                                                                                         len(db)))
    return {"same_shape": shape, "max_abs_diff": worst, "first_call_over_tol": first, "digests_equal": dd is None,
            "first_digest_diff": dd, "within_tol": shape and worst <= tol}


def main():
    from .serve import config_from_env
    taskspec.scrub(HIDDEN_ENV)               # never read: dropped before any world starts
    if sys.argv[1:2] == ["--check"]:
        a = sys.argv[2:]
        res = check(a[0] if a else "none", int(a[1]) if len(a) > 1 else 0, json.loads(a[2]) if len(a) > 2 else None)
        print(json.dumps(res, indent=1), flush=True)
        return 0 if res.get("ok") else 1
    if sys.argv[1:2] == ["--rt-check"]:     # core 0.5.23: --rt-check OPPONENT [SEED] [--seconds N] [--slowdown S]
        a = sys.argv[2:]                    # [--no-cameras] [--observe] (tools/practice_check.py --realtime)
        kw = {}
        for flag, key in (("--seconds", "seconds"), ("--slowdown", "slowdown")):
            if flag in a:
                i = a.index(flag)
                kw[key] = float(a[i + 1])
                a = a[:i] + a[i + 2:]
        for flag, key, val in (("--no-cameras", "cameras", False), ("--observe", "observe", True)):
            if flag in a:
                kw[key] = val
                a.remove(flag)
        res = rt_check(a[0] if a else "practice_player", int(a[1]) if len(a) > 1 else 0, **kw)
        print(json.dumps(res, indent=1), flush=True)
        return 0 if res.get("ok") else 1
    if sys.argv[1:2] == ["--compare"]:      # --compare RUN_A.json RUN_B.json: numeric_compare of two runs
        with open(sys.argv[2]) as fa, open(sys.argv[3]) as fb:
            print(json.dumps(numeric_compare(json.load(fa), json.load(fb))), flush=True)
        return 0
    if sys.argv[1:2] == ["--numeric"]:      # --numeric PROBE_JSON [--against RUN.json] (tools/practice_check.py)
        a = sys.argv[2:]
        cfg = config_from_env()
        seat = taskspec.setting("PRACTICE_SEAT") or taskspec.setting("SEAT", None) or cfg.seats[0]
        res = numeric_run(os.path.abspath(taskspec.setting("RO_PLUGIN")), cfg, seat if seat in cfg.seats else cfg.seats[0],
                          json.loads(a[0]))
        if "--against" in a:
            with open(a[a.index("--against") + 1]) as f:
                res["against"] = numeric_compare(json.load(f), res)
        print(json.dumps(res), flush=True)
        return 0
    plugin = os.path.abspath(taskspec.setting("RO_PLUGIN"))
    cfg = config_from_env()
    decl = spec_mod.load(plugin)
    seat = taskspec.setting("PRACTICE_SEAT") or cfg.seats[0]
    if seat not in cfg.seats:
        raise ValueError(f"PRACTICE_SEAT {seat!r} is not a seat of {cfg.seats}")
    worlds = Worlds(plugin, cfg, seat, decl)
    port = int(taskspec.setting("PRACTICE_PORT"))
    jpath = taskspec.setting("PRACTICE_JOURNAL")      # core 0.5.36: the operation journal (core/practicelog.py)
    if jpath and jpath not in ("-", "off"):
        worlds.journal = practicelog.Journal(jpath, seat)
        worlds.journal.start(sport_format=cfg.format, opponents=worlds.opponents, access=worlds.access,
                             max_worlds=worlds.max, truth=worlds.truth)
        import signal

        def stop(signum, frame):             # docker stop / the job's end: the open batches written, then exit
            try:
                worlds.journal.close_all("service_stop")
            finally:
                os._exit(0)
        signal.signal(signal.SIGTERM, stop)

    def reaper():
        n = 0
        while True:
            time.sleep(1)                    # the gate (devworld_access = preparation) every second, idle worlds every 30
            n += 1
            try:
                if worlds.journal is not None:
                    worlds.journal.tick()
                worlds.closed()
                if n % 30 == 0:
                    worlds.reap()
            except Exception:  # noqa: BLE001
                traceback.print_exc()

    threading.Thread(target=reaper, daemon=True).start()
    print(f"practice service for seat {seat} on :{port} ({cfg.sport} {cfg.format}), at most {worlds.max} worlds",
          flush=True)
    from .episode import load_plugin
    proto = getattr(load_plugin(plugin), "protocol", "realtime")
    make_server(worlds, help_text(decl, worlds, proto), port).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
