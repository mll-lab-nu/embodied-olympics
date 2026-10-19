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
  - the opponents are black boxes (scripted levels inside the practice world); nothing is slowed down or metered.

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
  GET  /worlds   the open worlds          GET /  this text

Development access window (core 0.2.38; a task option, tools/generate.py `devworld_access`): DEVWORLD_ACCESS =
"throughout" (default: open for the whole trial) | "preparation" (open until the match starts) | "preparation_review"
(open in the preparation and in every review, paused while the match plays). The sim writes its state ("running",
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
scene) -> MatchConfig, practice_seats(cfg_practice, seat) -> seats (practice_config may take first=: /new's "first", e.g. "opponent"), practice_set(match, seat, body) -> {"ok": True},
practice_scene(match, seat, scene) -> None.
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
from .diaglog import view_steps
from .service import Views
from .sport import FINISHED, UNIT_OVER, Refused, check_body, parse_action

SEED_BASE = 1_000_000
N_MAX = 50
BODY_MAX = 65536
HIDDEN_ENV = ("RO_SEED_SALT", "RO_SEED_INDEX", "RCB_SEED_SALT", "RCB_SEED", "RO_SEED", "DUEL_SEED")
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


# ---------------------------------------------------------------------------------------------- default sport hooks
def default_config(cfg, seat, opponent, seed, scene):
    """The practice world's cfg from the match cfg: the practice seed, and the level by opponent ("none" -> no
    scripted opponent, "L<n>" -> level n, "self" -> unchanged: the seat drives every seat); the format unchanged."""
    if opponent == "none":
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
        from .episode import load_plugin
        from .realtime import RealtimeService
        from .service import Service
        from .turn import TurnService
        self.plugin, self.sport = plugin, load_plugin(plugin)
        self.decl = spec_mod.load(plugin)
        self.allowed = spec_mod.whitelist(self.decl)
        hook = getattr(self.sport, "practice_config", None)
        if first is not None and hook is not None and takes_kw(hook, "first"):
            cfg_p = hook(cfg, seat, opponent, seed, scene, first=first)      # the sport reads `first` itself
        else:                                    # "you" / "opponent" / a side of the match
            if first is not None:
                if first not in cfg.side_list():
                    raise Refused(f"first must be one of {cfg.side_list()} in this sport")
                cfg = dataclasses.replace(cfg, first=first)
            cfg_p = (hook(cfg, seat, opponent, seed, scene) if hook is not None
                     else default_config(cfg, seat, opponent, seed, scene))
        self.cfg = dataclasses.replace(cfg_p, seed=SEED_BASE + int(seed))      # invariant 2, whatever the hook did
        self.protocol = self.sport.protocol
        self.proto = RealtimeService if self.protocol == "realtime" else TurnService
        self._outcome = Service.outcome
        self.errors, self.finalized, self.retired = [], False, []
        self.reason = self.forfeiting = None
        self.m = self.sport.build(self.cfg)
        self.layer = self.sport.action_layer(self.cfg.action_level)
        hs = getattr(self.sport, "practice_seats", None)
        self.mine = tuple(hs(self.cfg, seat) if hs is not None else default_seats(self.cfg, seat, opponent))
        clock = float(os.environ.get("CLOCK_S", "3600"))
        self.seats = {s: PracticeSeat(s, clock) for s in self.cfg.seats}
        self.seen: dict = {}
        self.react = spec_mod.reaction_delay(self.decl)
        self.delay = int(getattr(self.layer, "delay_steps", 0) or 0)
        self.pending: list = []                  # realtime acts waiting for their effect step
        self.scheduled: list = []                # lowered acts with a delayed effect (layer.delay_steps)
        self.attempts = {s: 0 for s in self.mine}
        self.n_obs = 0
        self.on_turn = self.review_due = None
        self.init_views(self.mine, lazy_render=True)   # the seats' plan workers now; a render worker on first use
        if scene:
            hk = getattr(self.sport, "practice_scene", None)
            if hk is None:
                raise Refused("this sport takes no scene in /new")
            hk(self.m, self.mine[0], scene)
        self.phase = "running" if self.protocol == "realtime" else "play"
        if self.protocol == "realtime" and self.m.phase().state == UNIT_OVER:
            self.m.resume()                      # as the match's start leaves a frozen first unit
        self.turn()

    # the protocol's own replies --------------------------------------------------------------------
    def outcome(self):
        return self._outcome(self)

    def turn(self):
        if self.protocol != "realtime":
            self.on_turn = None if self.phase == "over" else self.m.to_move()

    def state(self, seat, query=None):
        """The match's `now` (realtime: the status reply; turn: its `state`), by the protocol's own code."""
        self.turn()
        return self.proto.state(self, seat, query)

    def by_seat(self) -> dict:
        """Several seats under your control ("self"): {"now_by_seat": {seat: its `now`}} (no images), else {}."""
        if len(self.mine) < 2:
            return {}
        out = {s: self.state(s) for s in self.mine}
        for s in self.mine:
            self.seen[s] = self.m.k
        return {"now_by_seat": out}

    def now(self, query=None):
        """The `now` of your (first) seat; every seat you control has seen this state (the reaction delay)."""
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
            self.n_obs += 1
            view_steps(meta, job, self.m.k)
            out = self.draw(seat, job) or {}
            age = max(0.0, time.monotonic() - meta.pop("wall_mono", time.monotonic()))
            obs = {"obs_id": self.n_obs, **meta, "obs_age_wall_s": age, "render_wall_s": out.get("worker_s", 0.0),
                   **self.image_fields(out)}
        else:                                    # TurnService.observe_images
            out = self.draw(seat, job)
            obs = dict(meta)
            if out is not None:
                obs = {"image_png_b64": base64.b64encode(out["png"]).decode(), **meta}
                if out.get("tiles"):
                    obs["tiles"] = out["tiles"]
        return {"call": "observe", "now": now, "observation": obs}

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
            return self.step_realtime(acts, n)
        return self.step_turn(acts)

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
            entry = {"call": "act", "pending": True}
            item = {"seat": seat, "cmd": cmd, "prepared": prepared, "unit": self.m.unit(), "arrived": t0,
                    "entry": entry, "seen": self.seen.get(seat), "now": True}
            if self.react and item["seen"] is not None:
                item["earliest"] = item["seen"] + self.react
                entry["effect_step"] = max(self.m.k, item["earliest"])
            self.pending.append(item)
            results.append(entry)
            mine.append(entry)
        stoppages, earlier = [], []
        for item in self.pending:
            item["now"] = any(item["entry"] is e for e in mine)
        for _ in range(n):
            self.apply_pending(earlier)
            self.m.step()
            ph = self.m.phase()
            if ph.state != "playing":
                for item in self.pending:        # the match drops the acts of an ended unit
                    item["entry"].update(pending=False, dropped="unit_over")
                    if not item["now"]:
                        earlier.append(item["entry"])
                self.pending, self.scheduled = [], []
                if ph.state == FINISHED:
                    self.phase, self.reason = "over", "match_over"
                else:
                    stoppages.append({"k": self.m.k, "t_sim": self.m.k * self.m.dt, "unit": self.m.unit(),
                                      "reason": ph.reason, "scores": self.m.scores()})
                    if self.m.phase().state == UNIT_OVER:
                        self.m.resume()          # no reviews in practice: the next unit starts at once
                break
        for e in mine + earlier:                 # reply images, drawn after the world moved (as in the match)
            job = e.pop("_job", None)
            if job is not None:
                e["observation"] = self.images(e.pop("_seat"), job)
            e.pop("_seat", None)
        out = {"now": self.now(), **self.by_seat(), "results": results, "stoppages": stoppages,
               "done": self.phase == "over"}
        if earlier:
            out["earlier"] = earlier
        if self.phase == "over":
            out["result"] = self.result()
        return out

    def apply_pending(self, earlier):
        """RealtimeService.apply_pending, synchronously: at this control-step boundary."""
        tick = getattr(self.layer, "tick", None)       # a layer's per-step command (e.g. a high-level controller loop,
        if tick is not None:                            # a flight controller): applied every step, as in the match
            for seat in self.mine:
                try:
                    low = tick(seat, self.m)
                except Exception:  # noqa: BLE001     # e.g. a skill-in-the-loop layer without its socket here
                    low = None
                if low is not None:
                    self.m.apply(seat, low)
        due = [x for x in self.scheduled if x[0] <= self.m.k]
        self.scheduled = [x for x in self.scheduled if x[0] > self.m.k]
        for _, seat, low in due:
            self.m.apply(seat, low)
        keep = []
        for item in self.pending:
            e = item["entry"]
            if item["unit"] != self.m.unit():
                e.update(pending=False, dropped="unit_changed")
                if not item["now"]:
                    earlier.append(e)
                continue
            if item.get("earliest", 0) > self.m.k:
                keep.append(item)
                continue
            seat, cmd = item["seat"], item["cmd"]
            low, info = self.layer.lower(seat, cmd, item["prepared"], self.m)
            if self.delay:
                self.scheduled.append([self.m.k + self.delay, seat, low])
                info = {"effect_step": self.m.k + self.delay, **info}
            else:
                applied = self.m.apply(seat, low) or {}
                e["_job"], e["_seat"] = self.reply_job(seat, low, applied), seat
                info = {**applied, **info}
            e.pop("pending", None)
            e.pop("effect_step", None)
            e["took_effect"] = {"step": self.m.k, "t_sim": self.m.k * self.m.dt,
                                "wall_s_after_request": time.monotonic() - item["arrived"],
                                **({"seen_step": item["seen"], "reaction_delay_steps": self.react}
                                   if self.react and item["seen"] is not None else {}),
                                **self.layer.reply(seat, cmd, info, self.m)}
            if not item["now"]:
                earlier.append(e)
        self.pending = keep

    def step_turn(self, acts):
        if len(acts) != 1:
            raise Refused("turn-based: exactly one act per /step")
        seat, b = acts[0]
        if seat not in self.mine:
            raise Refused(f"you control seat(s) {list(self.mine)} in this world")
        self.turn()
        if self.on_turn != seat:
            return {"now": self.state(seat), "results": [{"error": "it is not your turn"}], "stoppages": [],
                    "done": False}
        try:
            cmd = parse_action(self.layer, seat, b, self.m,
                               {"clock_left_s": {s: x.clock_left() for s, x in self.seats.items()}})
        except Refused as exc:
            return {"now": self.state(seat), "results": [{"error": str(exc)}], "stoppages": [], "done": False}
        low, info = self.layer.lower(seat, cmd, None, self.m)
        applied = self.m.apply(seat, low) or {}
        job = self.reply_job(seat, low, applied)
        res = dict(self.layer.reply(seat, cmd, {**applied, **info}, self.m))
        if self.m.phase().state == FINISHED:
            self.phase, self.reason = "over", "match_over"
        if job is not None:
            res["observation"] = self.images(seat, job)
        out = {"now": self.state(seat), **self.by_seat(), "results": [res], "stoppages": [],
               "done": self.phase == "over"}
        self.turn()
        if self.phase != "over" and self.on_turn not in self.mine:
            out["waiting_for"] = self.on_turn    # a seat nobody drives in this world (the sport's practice_config)
        if self.phase == "over":
            out["result"] = self.result()
        return out

    def result(self):
        o = self.outcome()
        return {"scores": self.m.scores(), "winner": o.winner, "decided_by": o.decided_by, "ranking": o.ranking,
                "solo": o.solo, "reason": self.reason}

    def close(self):
        for w in self.workers.values():
            w.close()


def _world_proc(conn, plugin, cfg_json, seat, opponent, seed, scene, first):
    """One world's process: build it, then answer {"op", "body"} messages until None / EOF."""
    from .sport import MatchConfig
    os.environ.setdefault("OMP_NUM_THREADS", "1")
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
        self.max = int(os.environ.get("PRACTICE_WORLDS") or dw.get("max_worlds", 4))
        self.idle = float(os.environ.get("PRACTICE_IDLE_S", "1800"))
        self.lock = threading.Lock()
        self.w: dict = {}
        self.access = os.environ.get("DEVWORLD_ACCESS", "throughout") or "throughout"
        if self.access not in ACCESS:
            raise ValueError(f"DEVWORLD_ACCESS must be one of {ACCESS}")
        self.gate = os.environ.get("DEVWORLD_GATE", "")
        self.turn = os.environ.get("DEVWORLD_PROTOCOL", "") == "turn"     # turn sports: closed off your own turn
        if (self.access != "throughout" or self.turn) and not self.gate:
            raise ValueError(f"DEVWORLD_ACCESS={self.access} (protocol {'turn' if self.turn else 'realtime'}) needs "
                             "DEVWORLD_GATE (the file the sim writes)")
        self.shut = False                       # preparation: closed for good
        self.paused = None                      # why the worlds are paused now (None: open)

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

    def new(self, body):
        self.refuse_closed()
        seed, opp = body.get("seed", 0), body.get("opponent", "none")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < SEED_BASE:
            raise Refused(f"seed must be an integer in [0, {SEED_BASE})")
        if opp not in self.opponents:
            raise Refused(f"opponent must be one of {self.opponents}")
        scene, first = body.get("scene"), body.get("first")
        if scene is not None and not isinstance(scene, dict):
            raise Refused("scene must be a JSON object")
        if first is not None and (not isinstance(first, str) or not 0 < len(first) <= 32):
            raise Refused("first must be a short string: a side, or what the sport accepts (e.g. you / opponent)")
        self.reap()
        with self.lock:
            if len(self.w) >= self.max:
                return 429, {"error": f"at most {self.max} practice worlds at a time: close one first",
                             "open": list(self.w)}
            wid = secrets.token_hex(6)
            self.w[wid] = {"proc": None, "lock": threading.Lock(), "last": time.monotonic(), "opponent": opp,
                           "seed": seed}
        ctx = mp.get_context(os.environ.get("PRACTICE_START_METHOD", "spawn"))   # a fresh interpreter per world:
        a, b = ctx.Pipe()                        # never forked from a process with threads (renderers, BLAS pools)
        p = ctx.Process(target=_world_proc, daemon=True,
                        args=(b, self.plugin, self.cfg.to_json(), self.seat, opp, seed, scene, first))
        p.start()
        b.close()
        ok = a.poll(float(os.environ.get("PRACTICE_START_S", "300")))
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
            self.w[wid].update(proc=p, conn=a)
        return 200, {"id": wid, **out}

    def call(self, op, body):
        self.refuse_closed()
        wid = str(body.get("id"))
        with self.lock:
            x = self.w.get(wid)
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
                    "max_worlds": self.max, "access": self.access, "now": closed or "open"}


def help_text(decl, worlds) -> str:
    dw = decl.get("devworld") or {}
    lines = [__doc__.split("\n\nDevelopment access window")[0], "", f"This task: opponents {worlds.opponents}; at most "
             f"{worlds.max} worlds; worlds idle for {worlds.idle:g} s are closed; development access window: "
             + {"throughout": "the whole trial (throughout).",
                "preparation": "the preparation only: when the match starts this service closes every world and "
                               "refuses new ones.",
                "preparation_review": "the preparation and the reviews: while the match plays every call is refused "
                                      "(409) and your open worlds wait, unchanged, for the next review."}[worlds.access]]
    if dw.get("set"):
        lines.append(f"/set: {dw['set']}")
    if dw.get("note"):
        lines.append(str(dw["note"]))
    return "\n".join(lines) + "\n"


def make_server(worlds, text, port):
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

        def do_GET(self):
            if self.path.split("?")[0].rstrip("/") == "/worlds":
                return self.reply(200, worlds.list())
            why = worlds.closed()
            return self.reply(200, text + {"closed": "\nNOW CLOSED: " + CLOSED_MSG + "\n",
                                           "paused": "\nNOW PAUSED: " + PAUSED_MSG + "\n",
                                           "not_your_turn": "\nNOW CLOSED: " + TURN_MSG + "\n"}.get(why, ""))

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 <= n <= BODY_MAX:
                    raise Refused("request too large (at most 64 KiB)")
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise Refused("JSON object required")
                check_body(body)
            except Refused as exc:
                return self.reply(exc.code, {"error": str(exc)})
            except Exception:  # noqa: BLE001
                return self.reply(400, {"error": "malformed request: a JSON object of at most 64 KiB required"})
            ep = self.path.split("?")[0].strip("/")
            try:
                if ep == "new":
                    code, out = worlds.new(body)
                elif ep in ("set", "step", "observe"):
                    code, out = worlds.call(ep, body)
                elif ep == "close":
                    code, out = worlds.close(str(body.get("id")))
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
                return r[k]
        return r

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
    plugin = os.path.abspath(os.environ["RO_PLUGIN"])
    cfg = config_from_env()
    decl = spec_mod.load(plugin)
    seat = os.environ.get("PRACTICE_SEAT") or cfg.seats[0]
    for s in cfg.seats:
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    sport = load_plugin(plugin)
    t0 = time.monotonic()
    svc = (RealtimeService if sport.protocol == "realtime" else TurnService)(
        sport, plugin, cfg, Path(tempfile.mkdtemp(prefix="practice-check-")))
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


def main():
    from .serve import config_from_env
    for k in HIDDEN_ENV:                     # never read: dropped before any world starts
        os.environ.pop(k, None)
    if sys.argv[1:2] == ["--check"]:
        a = sys.argv[2:]
        res = check(a[0] if a else "none", int(a[1]) if len(a) > 1 else 0, json.loads(a[2]) if len(a) > 2 else None)
        print(json.dumps(res, indent=1), flush=True)
        return 0 if res.get("ok") else 1
    plugin = os.path.abspath(os.environ["RO_PLUGIN"])
    cfg = config_from_env()
    decl = spec_mod.load(plugin)
    seat = os.environ.get("PRACTICE_SEAT") or cfg.seats[0]
    if seat not in cfg.seats:
        raise ValueError(f"PRACTICE_SEAT {seat!r} is not a seat of {cfg.seats}")
    worlds = Worlds(plugin, cfg, seat, decl)
    port = int(os.environ.get("PRACTICE_PORT", "8100"))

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
    make_server(worlds, help_text(decl, worlds), port).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
