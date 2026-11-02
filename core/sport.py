"""Contract ② (docs/framework_zh.md §4.2): the one interface between the core and a sport (sports/<sport>/).

A sport's plugin module exports SPORT. The core calls only the functions below and never names a sport; a sport never
imports another sport. A sport answers four questions, one group of functions each (10 required):

  world        Sport.build(cfg) -> Match   Match.step() -> events   Match.state_digest() -> hex
  actions      Match.schema(seat)          Match.apply(seat, low_cmd) -> info
               optional high-level plugin: Sport.action_layer(level) -> ActionLayer whose lower() turns a high-level
               command into a low-level one (the episode log holds LOW-LEVEL commands only)
  referee      Match.phase() -> Phase      Match.scores() -> {side: n}   Match.tiebreaks() -> [(name, rule)]
               optional: to_move(), forfeit(), resume(), retire(), ranking()
  observation  Match.observe(seat, query) -> dict (own body + referee information, whitelisted in sport.toml)
               Match.cameras(seat, query) -> [camera definitions] (drawn by the task's renderer, renderers/; a camera
               that moves with a body adds `mount`, where it sits on the body: /spec then gives no world pose,
               core 0.5.14 service.spec_cameras)

Optional hooks have defaults in MatchBase; none of them is required by every sport, and the core never branches on a
sport. Stage-0 hooks (all optional): sides != seats (MatchConfig.sides, Match.entities: one act in flight per entity),
N sides with a classification (Match.ranking) and in-match retirement (Match.retire), a delayed effect
(ActionLayer.delay_steps), observation parameters (the `query` of observe/cameras), a team channel (core/channel.py,
declared in sport.toml) and a scored single format without an opponent (tiebreaks() == []).

Reply images (core 0.2.8, optional): Match.reply_views(seat, cmd, info) names the cameras (and optionally a short
strip of frames) that show the result of an action; the core snapshots them under the lock right after the action
took effect, draws them off the lock with the task's renderer (the path of the observation images) and attaches them
to the action's reply as `observation` (image_png_b64 + tiles, as /observe). In the turn protocol the core also tells
the sport whose review is due (Match.awaiting_review), so that a sport serving images only on turn can hold them
back from the other seats while the actor reviews.

eo-world/1 (core 0.4.0, IMPL-CORE item 5; fwspec world-plugin.schema.yaml), all optional with defaults: MatchConfig
carries the Task's slots (robots: seat -> robot ids, platform: side -> controller, track; a gen-1 task: none, and the
plugin's Match.entities names the robots); Match.result() -> {final, decided_by, sides: {side: {status, score, rank,
metrics}}} (the default is built from scores / ranking / continuous_score / final_fields; the Host overlays its exits
and writes final.json `result`); Match.step()'s events in the referee vocabulary (EVENT_KINDS: unit_over, match_over,
side_retired; anything else is information; the Host acts on side_retired, and phase() stays the authority for the
unit and match ends); Match.failsafe(seat, mode) -> the low-level command of a side's safe exit (None: hold); layer
names skill / joint (layer_for: high / low). parse_action: the player's errors are Refused (400); any other exception
of a layer's parse is PluginFault (500, a fault of class plugin in final.json `faults`).

Planning off the world thread (core 0.4.1, all optional): the world thread only applies the boundary and steps the
world, so expensive planning never runs in ActionLayer.lower or Match.step. A layer that plans for the effect step has
the attribute `lead_steps` (the Host sets it to L): its snapshot at the receipt step r plans, in the seat's plan
worker, for r + lead_steps, and lower() then only installs the result (sport.toml [timing] layer_delay_steps declares L
from the planning's p99, core/spec.layer_delay). A platform side that plans (a scripted opponent inside the world) does
it in its own process from a snapshot and hands the result to the Host at its effect step: Match.platform_commands(k,
wait) -> [(side, low-level command)] at the boundary before step k, applied through Match.apply(side, low) and recorded
as command rows (the replay applies them and never plans); wait=True where there is no wall clock (wait for every
command due at k: deterministic), False in real time (return what is ready; a late command carries "late_steps", which
the Host counts as a plan miss).

Platform seats (core 0.5.6, Chi 10-31; core/platform_seat.py): a platform opponent plays as a player seat. A sport
that declares sport.toml [platform_seat] gets MatchConfig.platform_seat; its Match names the sides (platform_seats())
and gives each side's observation of every step (platform_observe(side, k), under the lock); its Sport builds the
side's program in a process of its own (platform_program(side, cfg).decide(job)), pinned to the seat budget of the
task's track; the program's commands are received like a seat's acts (r = the step the world is at when the reply
arrives, in effect at r + L), applied through apply(side, low) and recorded (the replay applies them, never runs the
program); without a wall clock the world waits for each reply (received at the observation's step).

Presentation (core 0.2.4, optional, spectators only): sports/<sport>/presentation/presentation.toml dresses the scene
of Sport.scene(cfg) for spectator renderers (renderers/presentation; e.g. fine visual meshes on a robot's bodies,
same kinematics). It is not part of the simulator directory and never reaches the players' images, unless the sport
declares `players` there (core 0.2.9): then the generator bundles it (and the models' files) into the simulator and
the players' images are drawn from it (core/observe.players_scene; a sport drawing its own images uses
renderers.players_model).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class MatchConfig:
    sport: str
    format: str                       # single | duel | team | multi (the sport declares which it supports)
    seats: tuple[str, ...]            # e.g. ("A", "B"); the HTTP addresses /<seat>/<endpoint>
    seed: int
    first: str | None = None          # the side that starts (serves / throws first; the rules say what that means)
    slowdown: float | None = None     # realtime only
    level: int | None = None          # scripted opponent level (single)
    action_level: str = "high"        # high | low
    play: str = "program"             # program | direct
    params: dict = field(default_factory=dict)
    sides: dict | None = None         # seat -> side; default: every seat is its own side
    renderer: str | None = None       # the renderer of the players' images (renderers/; None = the default)
    # core 0.4.0 (eo-world/1 slots, from the TaskSpec): seat -> its robots' ids (None: the plugin's own names,
    # Match.entities), side -> the platform controller of a platform side ({kind, level, robots, ...}), the track
    robots: dict | None = None
    platform: dict | None = None
    track: str | None = None          # athlete | engineer (the TaskSpec's declaration; None: a gen-1 task)
    # core 0.4.7 (core/parity.py): the seat's declared timing that a platform side plays under ({layer_delay_steps,
    # camera_latency_steps, state_latency_steps, protocol}; core 0.5.0: no reaction_delay_steps; set by the Host
    # before it builds the match, so a replay builds the same platform side; None: the sport's declarations,
    # parity.seat_timing)
    timing: dict | None = None
    # core 0.5.2 (core/outcome.py, draws): the last tiebreak that applies when the Run's fixture allows a draw (the
    # sport's sport.toml [tiebreaks] draw_after, e.g. "goals"); the world does not play the later ones (no shoot-out)
    # and a match level after it is a draw. None (the default): every match is decided. Set by the Host from the
    # fixture (outcome.with_draws), recorded in the episode header, so a replay builds the same world
    draws: str | None = None
    # core 0.5.6 (core/platform_seat.py, Chi 10-31): the platform side plays as a player seat ({cpus, mode}): its
    # program in its own process, its observation through Match.platform_observe, its commands through the act path.
    # Set by the Host from sport.toml [platform_seat] before it builds the match, recorded in the episode header, so a
    # replay builds the same match (it decides nothing inline; the recorded commands are applied). None: as before
    platform_seat: dict | None = None

    def side_of(self, seat: str) -> str:
        return (self.sides or {}).get(seat, seat)

    def side_list(self) -> list[str]:
        out: list[str] = []
        for s in self.seats:
            if self.side_of(s) not in out:
                out.append(self.side_of(s))
        return out

    def seats_of(self, side: str) -> list[str]:
        return [s for s in self.seats if self.side_of(s) == side]

    def to_json(self) -> dict:
        d = asdict(self)
        d["seats"] = list(self.seats)
        for k in ("robots", "platform", "track", "timing", "draws", "platform_seat"):   # core 0.4.0 / 0.4.7 / 0.5.2
            # / 0.5.6: only when set
            if d.get(k) is None:
                d.pop(k)
        if d.get("robots") is not None:
            d["robots"] = {s: list(r) for s, r in d["robots"].items()}
        return d

    def robots_of(self, seat: str) -> tuple:
        """The robots `seat` commands by the Task's slots (empty: not declared; Service.robots_of falls back on the
        plugin's own names, Match.entities)."""
        return tuple((self.robots or {}).get(seat) or ())

    @staticmethod
    def from_json(d: dict) -> "MatchConfig":
        known = {f.name for f in fields(MatchConfig)}
        return MatchConfig(**{**{k: v for k, v in d.items() if k in known}, "seats": tuple(d["seats"])})


PLAYING, UNIT_OVER, FINISHED = "playing", "unit_over", "finished"


@dataclass
class Phase:
    state: str                        # PLAYING | UNIT_OVER | FINISHED
    review: tuple[str, ...] = ()      # seats that review before play resumes (realtime: usually all seats)
    reason: str = ""


class Refused(Exception):
    """An action the core must refuse: HTTP `code` (400 bad body, 409 wrong time) with `message`."""

    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.code = code
        self.cause = ""                                       # parse_action: the hidden exception (logs only)


class PluginFault(Refused):
    """Core 0.4.0 (eo-world/1): the plugin failed on a request in a way that is not the player's error (parse_action:
    the action layer's parse raised something other than Refused or a bad-input error). The act is not executed (HTTP
    500); the Host records a fault of class plugin (final.json `faults`, code plugin_exception) for the Judge."""

    def __init__(self, where: str, cause: str):
        super().__init__("the task's action layer failed on this act: a fault of the task, recorded (the act is not "
                         "executed)", 500)
        self.where, self.cause = where, cause


# Core 0.4.0 (eo-world/1 Event): the referee events the Host acts on; every other event is information (kind info)
EVENT_KINDS = ("unit_over", "match_over", "side_retired")
BAD_INPUT = (ValueError, TypeError, KeyError, IndexError, OverflowError)   # parse: the player's error, as before


def referee_events(events) -> list[dict]:
    """Match.step()'s events in the eo-world/1 vocabulary: [{kind, ...}] with kind one of EVENT_KINDS or info (the
    event as the sport wrote it under `extra`)."""
    out = []
    for e in events or ():
        if isinstance(e, dict) and e.get("kind") in EVENT_KINDS:
            out.append({k: v for k, v in e.items() if k in ("kind", "unit", "side", "review", "why", "extra")})
        else:
            out.append({"kind": "info", "extra": e})
    return out


def layer_for(level: str | None) -> str:
    """The action layer by either name (eo-world/1 skill / joint; the plugins' high / low)."""
    return {"skill": "high", "joint": "low"}.get(str(level or "high"), str(level or "high"))


Tiebreak = tuple[str, Callable[["Match"], "str | None"]]      # (name, rule) -> winning side or None (undecided)


class Match(Protocol):
    k: int                                                    # [R] control steps (realtime) / actions (turn) so far
    dt: float                                                 # [R realtime] control step, seconds

    # world
    def step(self) -> list[dict]: ...                         # [R realtime] advance one control step; events
    def state_digest(self) -> str: ...                        # [R] hex digest of everything that affects the score
    # actions
    def schema(self, seat: str) -> dict: ...                  # [R] the low-level command types and ranges (/spec)
    def apply(self, seat: str, cmd: dict) -> dict: ...        # [R] a LOW-LEVEL command takes effect now; info
    # referee
    def phase(self) -> Phase: ...                             # [R]
    def scores(self) -> dict[str, float]: ...                 # [R] by side (informational: tiebreaks decide)
    def tiebreaks(self) -> list[Tiebreak]: ...                # [R] rulebook -> extra play -> last resort; [] = solo
    # observation
    def observe(self, seat: str, query: dict | None = None) -> dict: ...      # [R] own body + referee information
    def cameras(self, seat: str, query: dict | None = None) -> list[dict]: ...  # [R] camera definitions (renderers/)


class MatchBase:
    """Defaults of every optional hook (a sport subclasses this and overrides what it needs)."""
    k = 0
    dt = 0.0
    awaiting_review = None                                    # turn protocol, set by the core: the seat whose review
    #                                                           is due now (None: nobody's); never part of the digest

    # referee
    def resume(self) -> None:                                 # leaving a review: frozen-time work (next serve ...)
        pass

    def to_move(self):                                        # turn protocol: the seat whose turn it is
        return None

    def forfeit(self, seat, why) -> bool:                     # record a core decision inside the world (True)
        return False

    def retire(self, side, why) -> bool:                      # N sides: True = the match goes on without `side`
        return False

    def platform_commands(self, k: int, wait: bool = True) -> list:
        """Core 0.4.1 (module text, planning off the world thread): the platform side's low-level commands that take
        effect at the boundary before control step k, as [(side, command)], applied by the Host through
        apply(side, command) and recorded (replayed). wait: True without a wall clock (block until every command due
        at k is ready), False in real time (only what is ready; a late command names its "late_steps"). Default:
        none (a platform side that plans inside step(), or none at all)."""
        return []

    def platform_seats(self) -> list:
        """Core 0.5.6 (core/platform_seat.py): the sides of this match that a platform seat plays (its program in a
        process of its own; MatchConfig.platform_seat is set). Default: none."""
        return []

    def platform_observe(self, side: str, k: int):
        """Core 0.5.6: under the world's lock, right after step k (and when a unit starts running): what the platform
        seat of `side` observes at step k (plain, picklable data: its channel with the seat's latency), or None
        (nothing this step)."""
        return None

    def platform_report(self) -> dict:
        """Core 0.4.7 (core/parity.py): the measured timing of the platform sides that play inside the world, as
        {side: PlatformLink.report()} (a side planning through platform_commands is measured by the core). Default:
        none (a match without a platform side, or one that does not report: core/testkit t_parity fails it)."""
        return {}

    def failsafe(self, seat, mode: str = "hold"):
        """Core 0.4.0 (eo-world/1 safe_action): the low-level command that puts `seat`'s robots in the safe state
        `mode` (park | hold | stop: the TaskSpec's safe_action on_exit) when its side leaves a match that goes on, or
        None: nothing is applied (the command in force holds, the action layer's own rule). The Host applies and
        logs it (a cmd row, replayed)."""
        return None

    def result(self) -> dict:
        """Core 0.4.0 (eo-world/1 Result): {final, decided_by, sides: {side: {status, score, rank, metrics}}, detail}.
        The default is built from the older hooks (scores, ranking, continuous_score; the compatibility path; the
        sport's details stay final_fields()): a sport may return its own. The Host overlays its own decisions (a side that resigned, did not show
        or retired; the ranking of a decided match) in final.json `result`."""
        ph = self.phase()
        sc = self.scores() or {}
        cont = self.continuous_score() or {}
        rank = self.ranking()
        ranks = {side: i + 1 for i, side in enumerate(rank)} if rank else {}
        final = ph.state == FINISHED
        def num(v):                                           # a score the sport writes otherwise: None here
            try:
                return None if v is None or isinstance(v, bool) else float(v)
            except (TypeError, ValueError):
                return None
        sides = {str(side): {"status": "finished" if final else "playing", "score": num(v), "rank": ranks.get(side),
                             **({"metrics": {"continuous": num(cont[side])}} if side in cont else {})}
                 for side, v in sc.items()}
        return {"final": final, "decided_by": "ranking" if rank else "score", "sides": sides}
        # (no `detail`: the sport's own fields are final_fields(), which final.json already carries as sport_fields)

    def ranking(self):                                        # N sides: the classification, best first
        return None

    def unit(self) -> int:                                    # index of the current unit (acts of an old unit drop)
        return 0

    # actions
    def schema(self, seat) -> dict:
        return {}

    def entities(self, seat) -> tuple[str, ...]:              # what a seat commands; one act in flight per entity
        return ()

    # observation
    def cameras(self, seat, query=None) -> list[dict]:
        return []

    def render_state(self) -> dict:                           # what a renderer needs to draw the scene now
        return {}

    def camera_job(self, seat):                               # a sport that draws its own images: (job, meta)
        # compatibility path, to retire (core 0.4.0, eo-world/1): cameras() + render_state(), drawn by the Host's
        # renderer; meta `view_steps` (each frame's step) lets the Host stamp frames and hold them to c + L
        return None, {}

    def reply_views(self, seat, cmd, info) -> dict | None:
        """The images of an action's result for its reply (core 0.2.8), or None. Called under the lock right after
        Match.apply(seat, cmd) returned `info` (realtime: only for an act without a delayed effect); it must not change
        the match, and what it returns must follow from the match state and (seat, cmd, info) alone, so that a replay
        can draw the same images (python -m core.episode PLUGIN DIR --reply N).
          {"frames": [{"cameras": [camera definitions, as cameras()],
                       "state": render state (optional; default: render_state() now),
                       "label": short text (optional, e.g. "-200 ms"; shown in the tiles)}, ...],
           "order": "frame" (default: frame after frame) | "camera" (camera after camera: one strip per camera),
           "columns": tiles per row (default: sport.toml [observation] columns),
           "note": one line for the player (optional)}
        Drawn like the observation images: the task's renderer, the match scene (never a presentation scene),
        sport.toml [observation] frame_budget_ms for the whole reply image."""
        return None

    def final_fields(self) -> dict:                           # sport fields for final.json
        return {}

    def continuous_score(self):                               # sport.toml [score] from = "hook": {side: number},
        return None                                           # larger is better (core/score.py, core 0.2.14)

    def broadcast_frame(self):                                # spectator frame (never read back)
        return None


class ActionLayer(Protocol):
    level: str                                                # "high" | "low"
    worker: str | None                                        # Sport worker kind that runs prepare(), or None
    delay_steps: int                                          # realtime: the effect is delay_steps after lowering
    # optional (core 0.4.1): lead_steps: int, set by the Host's queue to L, the steps from an act's receipt to its
    # effect: a snapshot taken at the receipt step match.k plans for match.k + lead_steps (module text)

    def parse(self, seat: str, body: dict, match: Match, ctx: dict) -> dict: ...
    #   validate a request body (raise Refused); ctx = core facts at the request (e.g. both chess clocks), which the
    #   plugin may copy into the command so that replay sees them. Realtime: parse runs off the world lock and
    #   Match.apply later, at the effect step, where the core checks again only that the unit (Match.unit) is the same,
    #   so apply re-checks whatever else may have changed meanwhile (the phase, whose turn, a body's state) and returns
    #   {"rejected": why} (counted) for a command that no longer holds
    def snapshot(self, seat: str, cmd: dict, match: Match, ordinal: int) -> Any: ...   # under the lock, for prepare
    def prepare(self, job: Any) -> Any: ...                   # off the lock (in `worker` if set); expensive planning
    def lower(self, seat: str, cmd: dict, prepared: Any, match: Match) -> tuple[dict, dict]: ...
    #   at the effect boundary, cheap: -> (low-level command for Match.apply, info for the reply)
    def reply(self, seat: str, cmd: dict, info: dict, match: Match) -> dict: ...


class LowLayer:
    """The identity layer: the request body, validated by `validate(seat, body, match, ctx) -> cmd`, is the command."""
    level = "low"
    worker = None
    delay_steps = 0

    def __init__(self, validate):
        self._validate = validate

    def schema(self, match, seat):                            # what /spec shows of this layer's commands
        return match.schema(seat)

    def parse(self, seat, body, match, ctx):
        return self._validate(seat, body, match, ctx)

    def snapshot(self, seat, cmd, match, ordinal):
        return None

    def prepare(self, job):
        return None

    def lower(self, seat, cmd, prepared, match):
        return cmd, {}

    def reply(self, seat, cmd, info, match):
        return info


def check_command(schema: dict, body: dict) -> dict:
    """Validate a request body against a Match.schema() and return the clean command (raises Refused).

    schema = {TYPE: {FIELD: {"type": "number"|"integer"|"boolean"|"enum"|"vector", "min", "max", "values", "len",
                             "unit", "doc", "default"}}}; the command is {"type": TYPE, FIELD: value, ...}."""
    if not isinstance(body, dict):
        raise Refused("the action must be a JSON object")
    kind = body.get("type")
    if kind not in schema:
        raise Refused(f"unknown action type {kind!r}; one of {sorted(schema)}")
    out: dict = {"type": kind}
    spec = schema[kind]
    extra = sorted(set(body) - set(spec) - {"type", "entity"})
    if extra:
        raise Refused(f"unknown field(s) {extra} for {kind}")
    for name, f in spec.items():
        if name not in body:
            if "default" in f:
                out[name] = f["default"]
                continue
            raise Refused(f"{kind} needs {name}")
        out[name] = _value(name, f, body[name])
    if "entity" in body:
        out["entity"] = str(body["entity"])
    return out


def _value(name, f, v):
    t = f.get("type", "number")
    if t == "boolean":
        if not isinstance(v, bool):
            raise Refused(f"{name} must be true or false")
        return v
    if t == "enum":
        if v not in f["values"]:
            raise Refused(f"{name} must be one of {f['values']}")
        return v
    if t == "vector":
        if not isinstance(v, list) or len(v) != f["len"]:
            raise Refused(f"{name} must be a list of {f['len']} numbers")
        return [_number(f"{name}[{i}]", f, x) for i, x in enumerate(v)]
    x = _number(name, f, v)
    if t == "integer":
        if x != int(x):
            raise Refused(f"{name} must be an integer")
        return int(x)
    return x


def _number(name, f, v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, int) and v.bit_length() > 60) or \
            not math.isfinite(v):
        raise Refused(f"{name} must be a finite number")
    lo, hi = f.get("min", -math.inf), f.get("max", math.inf)
    if not lo <= v <= hi:
        raise Refused(f"{name} must be in [{lo}, {hi}]")
    return round(float(v), f.get("digits", 6))


# ------------------------------------------------------------------ request validation (core 0.2.11)
# Every request body is checked before an endpoint reads it (check_body), and every act body against the action
# layer's published schema before the layer parses it (check_action). A body that fails, or that makes the layer's
# parse raise ANY exception, is the player's own error: refused (HTTP 400, counted), never a technical failure.
BODY_MAX_DEPTH = 10            # nesting of lists / objects (the body object is depth 1)
BODY_MAX_ITEMS = 4096          # elements of one list, keys of one object
BODY_MAX_STR = 8192            # characters of one string (keys included)
BODY_MAX_ABS = 1e15            # |number|: no action of any sport needs more (and a huge integer overflows a float)
TYPE_MAX_STR = 64              # characters of the action type


def check_body(value, depth: int = 1) -> None:
    """Generic sanity of a decoded JSON request body (raises Refused): finite, bounded numbers; bounded strings, list
    lengths and nesting."""
    if depth > BODY_MAX_DEPTH:
        raise Refused(f"the request is nested deeper than {BODY_MAX_DEPTH} levels")
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        if len(value) > BODY_MAX_STR:
            raise Refused(f"strings are limited to {BODY_MAX_STR} characters")
        return
    if isinstance(value, int):
        if value.bit_length() > 60 or abs(value) > BODY_MAX_ABS:
            raise Refused(f"numbers are limited to +-{BODY_MAX_ABS:g}")
        return
    if isinstance(value, float):
        if not math.isfinite(value) or abs(value) > BODY_MAX_ABS:
            raise Refused(f"numbers must be finite and within +-{BODY_MAX_ABS:g}")
        return
    if isinstance(value, (list, dict)):
        if len(value) > BODY_MAX_ITEMS:
            raise Refused(f"lists and objects are limited to {BODY_MAX_ITEMS} items")
        if type(value) is list and depth < BODY_MAX_DEPTH and _plain_floats(value):   # core 0.5.11: a row of floats
            return                                                                 # at once (a refusal: below)
        for k in value if isinstance(value, dict) else ():
            if not isinstance(k, str) or len(k) > BODY_MAX_STR:
                raise Refused("object keys must be strings")
        for x in value.values() if isinstance(value, dict) else value:
            check_body(x, depth + 1)
        return
    raise Refused("unsupported JSON value")


def _is_num(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float))


_FLOAT, _NUMS = frozenset((float,)), frozenset((int, float))


def _plain_floats(xs) -> bool:
    """core 0.5.11 (LATEACT 11-01): True when every item of the non-empty list xs is a plain float, finite and within
    +-BODY_MAX_ABS, i.e. what check_body's item-by-item walk accepts without a refusal; False otherwise (the walk then
    runs as before and names the refusal). One pass in C instead of a Python call per number (a 50-row joint-target
    batch of three robots: 3 450 numbers)."""
    return bool(xs) and set(map(type, xs)) <= _FLOAT and all(map(math.isfinite, xs)) and \
        max(map(abs, xs)) <= BODY_MAX_ABS


def _all_num(xs) -> bool:
    """all(_is_num(x) for x in xs), one pass in C when the items are plain ints and floats (core 0.5.11)."""
    if set(map(type, xs)) <= _NUMS:
        return True
    return all(_is_num(x) for x in xs)


def _lens(spec_len) -> set | None:
    """A field's declared length: an int, or a text such as "1 or 2" (None: not declared)."""
    if isinstance(spec_len, int) and not isinstance(spec_len, bool):
        return {spec_len}
    if isinstance(spec_len, str):
        return {int(x) for x in spec_len.replace(",", " ").split() if x.isdigit()} or None
    return None


def _check_field(kind: str, name: str, f, v) -> None:
    """The shape of one declared field (ranges and meaning stay with the layer's parse)."""
    if not isinstance(f, dict):
        return
    t, where = f.get("type", "number"), f"{kind}.{name}"
    if t in ("number", "integer"):
        if not _is_num(v):
            raise Refused(f"{where} must be a number")
    elif t == "boolean":
        if not isinstance(v, bool):
            raise Refused(f"{where} must be true or false")
    elif t == "enum":
        if isinstance(v, (list, dict)):
            raise Refused(f"{where} must be one of {f.get('values')}")
    elif t == "vector":
        lens = _lens(f.get("len"))
        if not isinstance(v, list) or (lens and len(v) not in lens) or not _all_num(v):
            raise Refused(f"{where} must be a list of {f.get('len', 'some')} numbers")
    elif t == "rows":
        lens, top = _lens(f.get("len")), f.get("max_rows")
        if not isinstance(v, list) or (isinstance(top, int) and len(v) > top) or not all(
                isinstance(r, list) and (not lens or len(r) in lens) and _all_num(r) for r in v):
            raise Refused(f"{where} must be a list of rows of {f.get('len', 'some')} numbers"
                          + (f", at most {top} rows" if isinstance(top, int) else ""))
    elif t == "list":
        if not isinstance(v, list):
            raise Refused(f"{where} must be a list")
    elif t == "object":
        if not isinstance(v, dict):
            raise Refused(f"{where} must be an object")
        keys = f.get("keys")
        if isinstance(keys, (list, tuple)) and set(v) - set(keys):
            raise Refused(f"{where}: unknown key(s) {sorted(set(v) - set(keys))[:8]}; the keys are {list(keys)}")


def check_action(schema, body) -> None:
    """An act body against the action layer's published schema, before the layer parses it (raises Refused). The
    type, if given, must be a short string; for a type the schema names, each declared field that is present must
    have its shape (number, boolean, scalar enum value, vector / rows lengths, list, object keys). Unknown types and
    fields, ranges and defaults stay with the layer's parse (a layer may take an implicit type)."""
    if not isinstance(body, dict):
        raise Refused("the action must be a JSON object")
    kind = body.get("type")
    if kind is not None and (not isinstance(kind, str) or len(kind) > TYPE_MAX_STR):
        raise Refused(f"type must be a string of at most {TYPE_MAX_STR} characters")
    spec = schema.get(kind) if isinstance(schema, dict) and kind is not None else None
    if isinstance(spec, dict):
        for name, f in spec.items():
            if name in body:
                _check_field(kind, name, f, body[name])


def parse_action(layer, seat: str, body, match, ctx: dict):
    """What the core runs for every act (and core.local for built-in players): check_body, check_action against the
    layer's schema (what /spec shows), then layer.parse. The player's own error is Refused (HTTP 400): the core's
    input checks, the layer's Refused, and (core 0.4.0) a bad-input error of the layer's parse (BAD_INPUT: ValueError,
    TypeError, KeyError, IndexError, OverflowError). Any other exception of the layer's parse is the plugin's fault
    (core 0.4.0, eo-world/1): PluginFault (HTTP 500; the Host records a fault of class plugin). Neither ends a match.
    The exception's text is not shown to the player; the caller may log it (`Refused.cause`). A seat without entities
    (Match.entities) may not name one (core 0.2.13): realtime acts are one in flight per (seat, entity)."""
    try:
        check_body(body)
        check_action(layer.schema(match, seat) if hasattr(layer, "schema") else {}, body)
        if "entity" in body and not match.entities(seat):
            raise Refused("unknown field entity: this seat commands no entities")
    except Refused:
        raise
    except Exception as exc:  # noqa: BLE001  (the core's own input checks: the player's error)
        err = Refused("invalid action: the action layer could not read it (see /spec for the command schema)")
        err.cause = f"{type(exc).__name__}: {str(exc)[:200]}"
        raise err from exc
    try:
        return layer.parse(seat, body, match, ctx)
    except Refused:
        raise
    except BAD_INPUT as exc:   # a bad value the schema let through: the player's error, as before (core 0.4.0)
        err = Refused("invalid action: the action layer could not read it (see /spec for the command schema)")
        err.cause = f"{type(exc).__name__}: {str(exc)[:200]}"
        raise err from exc
    except Exception as exc:  # noqa: BLE001  (core 0.4.0: anything else is the plugin's fault, never the player's)
        raise PluginFault("parse_action", f"{type(exc).__name__}: {str(exc)[:200]}") from exc


class SchemaLayer(LowLayer):
    """The default low level: the body is checked against Match.schema(seat); `ctx_keys` copies core facts (e.g. the
    chess clocks) into the command so that the replay sees them."""

    def __init__(self, ctx_keys: tuple[str, ...] = ()):
        super().__init__(None)
        self.ctx_keys = ctx_keys

    def parse(self, seat, body, match, ctx):
        cmd = check_command(match.schema(seat), body)
        ents = tuple(match.entities(seat))
        if ents and cmd.get("entity", ents[0]) not in ents:
            raise Refused(f"entity must be one of {list(ents)}")
        if ents:
            cmd.setdefault("entity", ents[0])
        for k in self.ctx_keys:
            cmd[k] = ctx.get(k)
        return cmd


class Sport(Protocol):
    name: str
    protocol: str                     # "realtime" | "turn"
    revision: str                     # bump on any change that alters play
    source_dirs: list[str]            # whose files enter source_sha (the plugin dir; the core adds itself)

    def build(self, cfg: MatchConfig) -> Match: ...
    def action_layer(self, level: str) -> ActionLayer: ...
    def spec(self, cfg: MatchConfig, seat: str, match: Match) -> dict: ...
    # optional: the scene for renderers, worker processes (render / plan), built-in players
    def scene(self, cfg: MatchConfig): ...                    # renderers.base.Scene (needed when cameras() is used);
    #                                                           the MATCH scene: the base of the presentation scene
    #                                                           (sports/<s>/presentation) and the players' images
    #                                                           unless that declares `players`
    def worker_init(self, kind: str, seat: str, cfg: MatchConfig) -> Any: ...
    # core 0.5.6 (core/platform_seat.py): a platform seat's program, built in its own process: .decide(job) ->
    # {"commands": [low-level command, ...], "info_steps": {channel: step}?}, job = {"k", "unit", "obs"}
    def platform_program(self, side: str, cfg: MatchConfig) -> Any: ...
    def worker_call(self, obj: Any, kind: str, job: Any) -> dict: ...
    def players(self) -> dict: ...                            # {name: factory(spec, seat, seed) -> built-in player}


def sha_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=float).encode()).hexdigest()
