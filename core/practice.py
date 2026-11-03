"""The practice service (D1, the development world; spec: review-notes/handoff/pilot_d1_spec.md): copies of the
match world that a seat plays synchronously, as fast as its program runs, to develop and test its program at any time
(before ready, after ready, during the match). Not scored, never part of the match record.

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
    only), the same three kinds for every seat of every sport (Chi 10-30): `none` - the other side's robots are OFF THE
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
from .diaglog import view_steps
from .service import Views
from .sport import FINISHED, UNIT_OVER, Refused, check_body, parse_action

SEED_BASE = 1_000_000
N_MAX = 50
PP_TURNS_MAX = 1000                         # a bound on the practice player's turns in a row (turn sports)
BODY_MAX = spec_mod.REQUEST_KIB_DEFAULT << 10      # a sport without [limits] request_max_kib (core 0.5.20: Worlds.body_max)
LAG_WAIT_S = 60.0               # X1RT 11-03: a stepped world's wait for a frame being drawn (a render worker's start)
REPLAY_MAX = 512 << 20          # core 0.5.19: a replay file (POST /replay/new), gzip
REPLAY_OPS = ("info", "seek", "step", "observe", "spectator", "truth")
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
    lagged: dict = {}                            # X1RT 11-03 (init_lagged; read-only defaults: a replay world has none)
    lag_ring: dict = {}
    lag_unit0: dict = {}

    def __init__(self, plugin, cfg, seat, opponent="none", seed=0, scene=None, first=None):
        from .acts import ActionQueue
        from .realtime import RealtimeService
        from .service import Service
        from .turn import TurnService
        self.plugin = plugin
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
        if nd is not None and (self.protocol == "realtime" or opponent == nd["name"]):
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
            # for each drawing: a 9-robot sport's practice ran at 0.4x real time, 87 % of it drawing)
            self.pp_images_every = max(0, int(nd.get("images_every", self.pp_every)))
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
        self.lagged = self.init_lagged()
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

    def observe_seat(self, seat, body):
        """The match's observation of `seat` (any seat of the world: the practice player's too)."""
        query = body.get("query")
        if query is not None and (not isinstance(query, dict) or len(json.dumps(query)) > 4096):
            raise Refused("query must be a JSON object of at most 4 KiB")
        lagged = seat in self.lagged and bool(self.lag_unit0) and self.phase != "over"
        if seat in self.lag_ring:
            self.lag_seen.add(seat)
        try:
            now = self.state(seat, query)
            job, meta = (None, {}) if lagged else self.camera_job(seat, query)
        except Refused:
            raise
        except Exception as exc:  # noqa: BLE001
            if query is None:
                raise
            raise Refused("invalid observation query (see /spec)") from exc
        meta = dict(meta)
        if lagged:
            obs = self.observe_lagged(seat)
        elif self.protocol == "realtime":        # RealtimeService.observe's observation
            from .service import frame_stamps
            self.n_obs += 1
            steps = view_steps(meta, job, self.m.k)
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

    # X1RT 11-03: the match's frame timing in a stepped world -------------------------------------------------------
    def init_lagged(self) -> dict:
        """With the stream camera model (core/stream.py) and a declared latency L: {seat: FrameStream} for your seats
        and the practice player's seats that see images. Once the world has stepped, an observation at step k gets the
        frame of step k - L (none in a unit's first L steps), as in the match; a fresh world answers as the match's
        frozen world (drawn now). Frames are drawn in the background while the world steps: the one a /step will be
        observed at (when the seat observed after its previous /step) and the practice player's at its image steps."""
        from .realtime import _Inline
        from .service import camera_model
        from .stream import FrameStream
        self.lag_ring, self.lag_sent, self.lag_unit0, self.lag_seen, self.lag_want = {}, {}, {}, set(), {}
        if (self.protocol != "realtime" or self.obs_latency is None
                or camera_model(taskspec.load(), self.decl) != "stream"):
            return {}
        if not self.cameras:                     # a sport's own camera_job: a job of this step's frame only
            try:
                self.m.camera_model = "stream"
            except AttributeError:
                pass
        seats = self.mine + (self.pp_seats if self.pp is not None and self.pp_images_every > 0 else ())
        self.lag_ring = {s: {} for s in self.mine}
        self.lag_sent = {s: set() for s in seats}
        return {s: FrameStream((lambda i, s=s: _Inline(self, s)), 1, int(self.obs_latency), lambda: self.m.k)
                for s in seats}

    def lag_start(self, n: int):
        """At a /step of n steps: the first frame of a unit not yet running here; each seat that observed since its
        last /step will see the frame of (the step this one ends at) - L: sent now if taken, else when taken."""
        k, unit, L = int(self.m.k), self.m.unit(), int(self.obs_latency)
        if unit not in self.lag_unit0 and self.m.phase().state == "playing":
            self.lag_take()
        self.lag_want = {s: k + n - L for s in self.lag_seen}
        self.lag_seen = set()
        for s, t in self.lag_want.items():
            if t <= k:
                self.lag_send(s, t, unit)

    def lag_take(self):
        """After a step (and as a unit starts running here): this step's frame of each of your seats into its ring
        (the last L + 1 steps); sent to be drawn when a seat will observe it, and the practice player's when it will."""
        k, unit, L = int(self.m.k), self.m.unit(), int(self.obs_latency)
        self.lag_unit0.setdefault(unit, k)
        pp_due = (self.pp is not None and self.pp_images_every > 0 and (k + L) % self.pp_every == 0
                  and (k + L) % self.pp_images_every == 0)
        for s in self.lagged:
            ring = self.lag_ring.get(s)
            if ring is None and not pp_due:
                continue
            try:
                job, meta = self.camera_job(s)
            except Exception as exc:  # noqa: BLE001  (a sport's camera hook: never stop the world for a picture)
                self.errors.append({"where": "frame", "seat": s, "k": k, "error": repr(exc)[:200]})
                continue
            if job is None:
                continue
            if ring is None:
                self.lagged[s].submit(k, unit, job, meta)
                self.lag_sent[s].add(k)
                continue
            ring[k] = (unit, job, meta)
            for old in [x for x in ring if x < k - L]:
                del ring[old]
            if self.lag_want.get(s) == k:
                self.lag_send(s, k, unit)

    def lag_send(self, seat, k: int, unit) -> bool:
        """The frame of step k of `unit` to `seat`'s drawing (once) -> whether it is there to be drawn."""
        sent = self.lag_sent[seat]
        if k in sent:
            return True
        ring = self.lag_ring.get(seat) or {}
        if k not in ring or ring[k][0] != unit:
            return False
        _, job, meta = ring[k]
        self.lagged[seat].submit(k, unit, job, meta)
        sent.add(k)
        if len(sent) > 256:
            for old in sorted(sent)[:128]:
                sent.discard(old)
        return True

    def observe_lagged(self, seat) -> dict:
        """RealtimeService.observe_stream's observation in a stepped world: the frame of step k - L (waiting while it is
        drawn: the world does not step meanwhile), none in a unit's first L steps."""
        from .service import frame_stamps
        k, unit, L = int(self.m.k), self.m.unit(), int(self.obs_latency)
        self.n_obs += 1
        fs, target = self.lagged[seat], k - L
        k_f, out, waited, meta = None, {}, 0.0, {}
        if target >= self.lag_unit0.get(unit, k + 1) and self.lag_send(seat, target, unit):
            k_f, out, waited = fs.get(target, unit, timeout=LAG_WAIT_S)
            out = out or {}
            meta = fs.meta_of(k_f) if k_f is not None else {}
        meta.pop("wall_mono", None)
        obs = {**meta, "obs_id": self.n_obs, "step": k, "latency_steps": L, "delivered_step": k,
               "delivered_wall_s": round(time.time(), 3), "camera_model": "stream"}
        if k_f is None:
            obs.update(frames=[], note=f"no frame yet: the first frame of this unit is delivered {L} control steps "
                                       "after the unit starts")
            return obs
        obs.update(frames=frame_stamps(self.camera_ids, [k_f], L), render_wall_s=out.get("worker_s", 0.0),
                   wait_wall_s=round(waited, 4), **self.image_fields(out))
        if out.get("renderer"):
            obs["renderer"] = out["renderer"]
        return obs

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
        if self.lagged:
            self.lag_start(n)
        for _ in range(n):
            for item in self.sched.apply_due(self.m):
                self.settle(item, earlier)
            if self.pp is not None:
                self.pp_step()
            self.m.step()
            ph = self.m.phase()
            if self.lagged and ph.state == "playing":
                self.lag_take()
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
                        if self.lagged and self.m.phase().state == "playing":
                            self.lag_take()      # the new unit's first frame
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
        from .local import seat_spec
        cfg = dataclasses.replace(self.cfg, action_level=self.pp_level)
        sp = seat_spec(self.sport, cfg, seat, self.m, self.plugin)
        sp["action"] = {"layer_delay_steps": int(self.pp_sched.plan)}
        return json.loads(json.dumps(sp, default=float))

    def pp_begin(self, seed):
        """Each practice player seat's /begin (its variant by name); a failure refuses the world with the reason."""
        try:
            for s in self.pp_seats:
                if self.pp_name == PRACTICE_PLAYER:
                    self.pp.begin(self.pp_world, s, int(seed), self.pp_spec(s))
                else:
                    self.pp.begin(self.pp_world, s, int(seed), self.pp_spec(s), player=self.pp_name,
                                  timeout=self.pp_begin_timeout)
        except Exception as exc:  # noqa: BLE001  (its container's reason: e.g. not installed, busy)
            try:
                self.pp.end(self.pp_world)
            except Exception:  # noqa: BLE001
                pass
            raise Refused(f"the practice player {self.pp_name} could not begin: {str(exc)[:300]}", 409) from None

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
        observes (an act whose effect step is this boundary is no longer in flight) and after (L = 0)."""
        self.pp_sched.apply_due(self.m, tick=False)
        if self.m.k % self.pp_every == 0 and self.m.phase().state == "playing":
            for s in self.pp_seats:
                if self.pp_sched.waiting(s):
                    continue
                try:
                    images = self.pp_images_every > 0 and self.m.k % self.pp_images_every == 0
                    body = self.pp.act(self.pp_world, s, self.pp_view(s, images)).get("act")
                except Exception:  # noqa: BLE001  (the practice player failed or timed out: it acts nothing this time)
                    self.pp_info["faults"] += 1
                    continue
                if body is None:
                    continue
                try:
                    cmd = parse_action(self.pp_layer, s, body, self.m, {})
                except Refused:
                    self.pp_info["refused"] += 1
                    continue
                job = self.pp_layer.snapshot(s, cmd, self.m, self.pp_info["acts"] + 1)
                prepared = None
                if job is not None:
                    prepared = (self.workers["plan", s].call(job, wait=True) if self.pp_layer.worker
                                else self.pp_layer.prepare(job))
                self.pp_info["acts"] += 1
                self.pp_sched.submit([{"seat": s, "entity": cmd.get("entity"), "cmd": cmd, "prepared": prepared,
                                        "unit": self.m.unit(), "arrived": time.monotonic(), "entry": {},
                                        "seen": self.m.k, "now": False, "received": self.m.k}])
        lay_tick = getattr(self.pp_layer, "tick", None)
        if lay_tick is not None:
            for s in self.pp_seats:
                low = lay_tick(s, self.m)
                if low is not None:
                    self.apply_low(s, low, None, "tick")
        self.pp_sched.apply_due(self.m, tick=False)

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
        for fs in self.lagged.values():
            fs.close()
        for w in self.workers.values():
            w.close()


class _RTService:
    """A realtime practice world: the match's RealtimeService on the practice config, no replay check at the end."""

    @staticmethod
    def make(sport, plugin, cfg_p, data, images=True, stream_seats=None, **kw):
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
    port (the rate limits, act timing and images are the match's code), reviews answered at once."""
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
        if len(mine) != 1:
            raise Refused("a realtime practice world has one seat of yours (not opponent self)")
        nd = practice_player_decl(spec_mod.load(plugin), opponent)
        if nd is not None:
            raise Refused(f"the practice player ({nd['name']}) plays in synchronous worlds only (no realtime rehearsal "
                          "against it yet)", 409)
        fx = taskspec.fixture(cfg_p.seats, env)
        fx["modes"] = {s: "oracle" for s in cfg_p.seats}           # no metering in practice
        data = Path(tempfile.mkdtemp(prefix="rtworld-"))
        svc = _RTService.make(sport, plugin, cfg_p, data, ts=ts, fixture=fx, environ=env, stream_seats=mine,
                              images=speed.get("cameras", True))
        if scene:
            hk = getattr(sport, "practice_scene", None)
            if hk is not None:
                hk(svc.m, mine[0], scene)
        threading.Thread(target=svc.loop, daemon=True).start()
        for s2 in cfg_p.seats:                    # seats nobody drives in this world are started at once
            if s2 not in mine:
                svc.routes(True)["start"](s2, {})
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
        conn.send((200, {"seats": list(mine), "realtime": True, "port": srv.server_address[1],
                         "slowdown": svc.slowdown, "cameras": bool(svc.draw_images),
                         "camera_model": "stream" if svc.streams else ("request" if svc.draw_images else None),
                         "now": svc.state(mine[0])}))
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


def _replay_proc(conn, plugin, path):
    """A replay world's process (core/replayworld.py): build it from the uploaded file, then answer messages."""
    taskspec.process_default("OMP_NUM_THREADS", "1")
    try:
        from .replayworld import ReplayWorld
        w = ReplayWorld(plugin, path)
        conn.send((200, w.info({})))
    except Refused as exc:
        conn.send((exc.code, {"error": str(exc)}))
        return
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        conn.send((500, {"error": f"the replay world did not start: {type(exc).__name__}: {str(exc)[:300]}"}))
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
                if op not in REPLAY_OPS:
                    raise Refused(f"a replay world answers {', '.join(REPLAY_OPS)}", 404)
                conn.send((200, getattr(w, op)(body)))
            except Refused as exc:
                conn.send((exc.code, {"error": str(exc)}))
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                conn.send((500, {"error": f"replay world failed: {type(exc).__name__}: {str(exc)[:300]}"}))
    finally:
        w.close()
        try:
            os.unlink(path)
        except OSError:
            pass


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
                self.close(wid)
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
            dead = [i for i, x in self.w.items() if x["proc"] is not None and (
                (now - x["last"] > self.idle and not x["lock"].locked()) or not x["proc"].is_alive())]
        for i in dead:
            self.close(i)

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
            self.w[wid].update(proc=p, conn=a, port=out.pop("port", None))
        if rt:
            out["seat_api"] = f"/rt/{wid}/{out['seats'][0]}/"
        return 200, {"id": wid, **out}

    def forward(self, path, method, raw, headers):
        """/rt/<id>/<SEAT>/<endpoint>: a realtime world's seat API (its own core.http server on loopback)."""
        import urllib.error
        import urllib.request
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
        url = f"http://127.0.0.1:{x['port']}/{rest}"
        hdr = {k: v for k, v in headers.items() if k.lower().startswith("x-ro-") or k.lower() == "content-type"}
        req = urllib.request.Request(url, data=raw if method == "POST" else None, headers=hdr, method=method)
        self.count("rt_" + (rest.split("/")[1].split("?")[0] if "/" in rest else rest), {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except (urllib.error.URLError, OSError) as e:
            return 502, json.dumps({"error": f"the realtime practice world did not answer: {e}"}).encode()

    def replay_new(self, src) -> tuple:
        """core 0.5.19: POST /replay/new with a replay file as the body (the previous match of a persistent series,
        /app/series/prev/replay.jsonl.gz): a replay world (core/replayworld.py) in its own process -> its id. It plays
        the recording back only (no acts), so it shows ground truth in every task: the match is over."""
        import tempfile
        self.refuse_closed()
        self.reap()
        self.count("replay_new", {})
        with self.lock:
            if len(self.w) >= self.max:
                return 429, {"error": f"at most {self.max} practice worlds at a time (replay worlds count): close one "
                             "first", "open": list(self.w)}
            wid = secrets.token_hex(6)
            self.w[wid] = {"proc": None, "lock": threading.Lock(), "last": time.monotonic(), "opponent": "replay",
                           "seed": None, "realtime": False, "replay": True}
        fd, path = tempfile.mkstemp(prefix="replay-", suffix=".jsonl.gz")
        with os.fdopen(fd, "wb") as f:
            src(f)
        ctx = mp.get_context(taskspec.setting("PRACTICE_START_METHOD"))
        a, b = ctx.Pipe()
        p = ctx.Process(target=_replay_proc, daemon=True, args=(b, self.plugin, path))
        p.start()
        b.close()
        ok = a.poll(float(taskspec.setting("PRACTICE_START_S")) + 120.0)    # + the file's scan
        try:
            code, out = a.recv() if ok else (500, {"error": "the replay world did not start in time"})
        except (EOFError, OSError):
            code, out = 500, {"error": "the replay world's process ended while starting (see the service log)"}
        if code != 200:
            with self.lock:
                self.w.pop(wid, None)
            p.join(2)
            if p.is_alive():
                p.kill()
            try:
                os.unlink(path)
            except OSError:
                pass
            return code, out
        with self.lock:
            self.w[wid].update(proc=p, conn=a)
        return 200, {"id": wid, **out}

    def call(self, op, body):
        self.refuse_closed()
        wid = str(body.get("id"))
        with self.lock:
            x = self.w.get(wid)
        replay = bool(x and x.get("replay"))
        if x is not None and replay and op not in REPLAY_OPS:
            return 409, {"error": "a replay world plays back the recorded match: it answers /replay/info, seek, step, "
                                  "observe, spectator and truth"}
        if x is not None and not replay and op not in ("set", "step", "observe", "truth"):
            return 404, {"error": "/replay/... takes the id of a replay world (POST /replay/new)"}
        if (op == "truth" or body.get("truth")) and not self.truth and not replay:
            raise Refused("this task's practice service gives no ground truth (the observation is the match's)")
        self.count(("replay_" if replay else "") + op, body)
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
            self.close(wid)
        return code, out

    def close(self, wid):
        with self.lock:
            x = self.w.pop(wid, None)
        if x is None:
            return 404, {"error": "no such practice world"}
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
            return {"worlds": {i: {"opponent": x["opponent"], "seed": x["seed"],
                                   "idle_s": round(time.monotonic() - x["last"], 1)} for i, x in self.w.items()},
                    "max_worlds": self.max, "access": self.access, "now": closed or "open",
                    "realtime_worlds": [i for i, x in self.w.items() if x.get("realtime")],
                    "truth": self.truth, "calls": json.loads(json.dumps(self.calls))}


def help_text(decl, worlds, protocol="realtime") -> str:
    """GET /: the player-facing usage (operations, parameters and their ranges, limits); no internals (the user's
    decision of 2026-10-19: no developer text, paths or environment names)."""
    dw = decl.get("devworld") or {}
    turn = protocol == "turn"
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
           "programs of the platform's (not the official opponent) in their own container, synchronous worlds only"
           if any(x in worlds.opponents for x in practice_player_names(decl)) else "") + "; the official opponents are not available in practice).",
        f"Limits: at most {worlds.max} open worlds at a time (close one first, else 429); a world idle for "
        f"{worlds.idle / 60:g} minutes is closed; request bodies at most "
        f"{spec_mod.request_max_kib(decl)} KiB; seeds S in [0, {SEED_BASE}) "
        f"(the world seed is {SEED_BASE} + S, never a match's).",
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
                  f"Speed of a realtime world (choose it per world): \"slowdown\": S runs it at 1/S of real time (1 = "
                  f"real time, the match's pace; any number in [{SLOWDOWN_RANGE[0]:g}, {SLOWDOWN_RANGE[1]:g}], default "
                  "the match's); \"cameras\": false draws no images at all (observe returns the state only), so the "
                  "control loop can be rehearsed at real time on few CPUs. With cameras, every control step's frame "
                  "is drawn as in the match; when the CPUs cannot keep up the frames come late (`late` in the "
                  "observation's frames), so pick a larger slowdown. The fastest practice is the synchronous world "
                  "(/step, no wall clock, ground truth with /truth where the task gives it)."]
    lines += ["", "Replay worlds (a persistent series: your previous match, /app/series/prev/replay.jsonl.gz; `game "
              "replay open`): POST /replay/new with the replay file as the body -> {id, k_end, t_end, you, ...}; then "
              "POST /replay/<op> {\"id\", ...}: seek {\"t\": seconds | \"k\": step}, step {\"n\"}, observe (the "
              "cameras of the seat you played, as in the match), spectator (a still of the spectator camera), truth "
              "(the recorded world's full state), info; /replay/close {\"id\"}. The recording plays back as it was "
              "(no acts); seeking backwards replays from the start. A replay world counts as one of your open worlds."]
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

        def replay_upload(self):
            """POST /replay/new: the body is a replay file (gzip or plain JSON lines, at most REPLAY_MAX bytes)."""
            try:
                n = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                n = -1
            if not 0 < n <= REPLAY_MAX:
                return self.reply(400, {"error": f"POST /replay/new takes the replay file as its body (at most "
                                                 f"{REPLAY_MAX >> 20} MiB), e.g. `game replay open`"})

            def src(f):
                left = n
                while left > 0:
                    b = self.rfile.read(min(left, 1 << 20))
                    if not b:
                        break
                    f.write(b)
                    left -= len(b)
            try:
                code, out = worlds.replay_new(src)
            except Refused as exc:
                code, out = exc.code, {"error": str(exc)}
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                code, out = 500, {"error": f"practice service failed: {type(exc).__name__}"}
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
            if self.path.split("?")[0].rstrip("/") == "/replay/new":
                return self.replay_upload()
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 <= n <= body_max:
                    raise Refused(f"request too large (at most {kib} KiB)")
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise Refused("JSON object required")
                check_body(body)
            except Refused as exc:
                return self.reply(exc.code, {"error": str(exc)})
            except Exception:  # noqa: BLE001
                return self.reply(400, {"error": f"malformed request: a JSON object of at most {kib} KiB required"})
            ep = self.path.split("?")[0].strip("/")
            try:
                if ep == "new":
                    code, out = worlds.new(body)
                elif ep in ("set", "step", "observe", "truth"):
                    code, out = worlds.call(ep, body)
                elif ep.startswith("replay/") and ep[7:] in REPLAY_OPS:
                    code, out = worlds.call(ep[7:], body)
                elif ep == "replay/close":
                    code, out = worlds.close(str(body.get("id")))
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
                "awaiting_review", "clock_left_s", "opponent_clock_left_s", "won", "winner", "place",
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
        if not steps.get("error") and not last.get("done"):     # X1RT 11-03: the running world's frame timing
            for _ in range(2):                                     # (a unit that just started: 50 steps more)
                t0 = time.monotonic()
                c, ob = worlds.call("observe", {"id": new["id"]})
                ob = (ob.get("observation") or {}) if c == 200 else {"error": f"{c} {ob}"}
                steps["frame_timing"] = {**frame_timing(ob), "observe_s": round(time.monotonic() - t0, 3)}
                if ob.get("frames") or ob.get("error") or worlds.call("step", {"id": new["id"], "n": N_MAX})[0] != 200:
                    break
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
    out["ok"] = (not out["now"] and not out["observe"] and not steps.get("error") and not steps.get("now_shape")
                 and (steps.get("frame_timing") or {}).get("ok") is not False)
    return out


def frame_timing(ob: dict) -> dict:
    """X1RT 11-03: a running practice world's observation against the match's frame timing: with the stream camera
    model (core/stream.py) the frame of step k - L, delivered at step k (ok); the request model: information only."""
    k, L = ob.get("step"), ob.get("latency_steps")
    out = {"camera_model": ob.get("camera_model", "request"), "latency_steps": L, "step": k,
           "frame_steps": sorted({f.get("step") for f in ob.get("frames") or []}),
           "delivered_step": ob.get("delivered_step")}
    if ob.get("error"):
        out.update(ok=False, error=ob["error"])
    elif out["camera_model"] == "stream":
        out["ok"] = out["frame_steps"] == [k - L] and out["delivered_step"] == k
    return out


# ---------------------------------------------------------------------------------------------- numeric consistency
# framework_arch_zh.md "练习环境" (fw-v1): (a) the same practice world in the seat's image (its practice sandbox) and in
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

    def reaper():
        n = 0
        while True:
            time.sleep(1)                    # the gate (devworld_access = preparation) every second, idle worlds every 30
            n += 1
            try:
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
