"""The practice player (decided 10-21; one framework mechanism for every sport since 10-30): a
program of the platform's own, not the official opponent, that a seat may practise against. It runs in its OWN
container (compose service practice_player[_<seat>], on a network shared only with that seat's practice service: the
seat can reach neither its container nor its files) and plays the robots of a practice world that are not the seat's
(opponent "practice_player") through the player's interface: the observation the practice service draws for each of its
robots (core/practice.py, the match's observation path: the whitelisted state fields and the camera images, no ground
truth) and its /spec; its acts go through the sport's action layer with the match's act timing. Its code and parameters
are never in the seat image, a seat mount or the practice sandbox (tools/sportlib.py NOT_IN_SIM; framework/task/
practice.py checks the release).

Every practice world offers the seat three kinds of opponent: none (the other side's robots are off the field), the
practice player (when the sport declares one) and the seat's own program (self: the seat drives every side).

A sport declares it in sport.toml; the framework builds and runs it (tools/generate.py), nothing per sport:

    [devworld.practice_player]
    official = false                # required: none of the official opponent's levels, not the reference player
    player = "module:Class"         # in sports/<sport>/practice_player/ (core/local.py's player interface:
                                    # Class(spec, seat, seed).act(view) -> an act body or None)
    level = "high"                  # its action level (default the task's)
    every = 5                       # it observes every N control steps when it has no act in flight (real time)
    looks = 16                      # turn sports: at most N extra views a turn (its act may be {"observe": [query, ...]}:
                                    # it is asked again with those head-camera views in view["observations"])
    timeout_s = 10                  # the deadline of one call (default PRACTICE_PLAYER_TIMEOUT_S)
    resources = {cpus = 1, memory = "1g", pids = 64}   # its container
    files = ["perception.py"]       # optional: public files of the sport its container also gets (/srv/<path>)
    toolkit = true                  # optional: the seat's toolkit at its level too ([seat.<level>] files under /opt/robot/,
                                    # the seat image's copies), as /srv/robot/<path>
    needs = ["rl/skills"]           # optional: the learned skills its robots run in the practice world ([package]
                                    # learned; the sidecar's practice world has them all, an Engineer seat only what
                                    # its toolkit declares)
    strength = "..."                # how its strength was measured (screening)
    images_every = 4                # optional (X1RT 11-03): control steps between the observations that carry the
                                    # images (default: every observation; 0: never; the others: the state only)
    [devworld.practice_player.variants.<name>]   # optional (core 0.5.17): more practice players of the sport
    player = "module:Class"         # served by the same container (same directory, network and isolation), each its own
    level = "low"                   # practice opponent <name>; a variant's keys override
    every = 2                       # the practice player's (player, level, every, begin_timeout_s, strength); the
    begin_timeout_s = 120           # container's resources and files are the practice player's, sized for them all

Its opponent name and its directory are always practice_player. The container (image = the sport's official image;
/srv = environment/practice_player: core/practice_player_server.py + sports/<sport>/practice_player/ + `files`):

    python3 /srv/practice_player_server.py serve   # PRACTICE_PLAYER_PORT (8200); PRACTICE_PLAYER_CLASS = module:Class

  POST /begin {"world", "seat", "seed", "spec", "player"?}  -> {"ok": true}   a new practice world's robot: Class(spec, seat,
                                                     seed) of `player` (a variant's name; default the practice player:
                                                     PRACTICE_PLAYER_CLASSES = {name: module:Class} of the variants)
  POST /act   {"world", "seat", "view"}          -> {"act": body | null}   view = {"state", "observation"}, as
                                                     core/local.py gives a built-in player
  POST /act_many {"world", "acts": [{"seat", "view"}, ...]} -> {"acts": [{"act": body | null} | {"error": why}, ...]}
                                                     core 0.5.39: the seats of one boundary in one call (a stepped
                                                     world with several practice player seats), answered in order
  POST /end   {"world"}                          -> {"ok": true}   (a player with close() is closed)
  GET  /                                          -> {"practice_player": PRACTICE_PLAYER_CLASS, "worlds": n}

The practice service's side: Client(url) (PRACTICE_PLAYER_URL, set by the generator) and, for tests and in-process
use, Local(player_class or {name: class}). Every call has a deadline ([devworld.practice_player] timeout_s, else
PRACTICE_PLAYER_TIMEOUT_S, default 10 s; /begin: the player's begin_timeout_s when it declares one, e.g. a program that
starts a JVM); a practice player that fails or times out acts nothing for that call (a real-time practice world goes
on; a turn sport's waits for it, asked again at the seat's next /step; the reply's `practice_player` field reports
it); a /begin that fails refuses the practice world (/new: 409 with the reason).
"""
from __future__ import annotations

import importlib
import json
import urllib.error
import urllib.request

from . import taskspec

PORT = 8200
PRACTICE_PLAYER = "practice_player"      # the practice player's own name (its variants have theirs)


class Local:
    """The practice player in the calling process (tests, in-process checks): the same three calls. cls: the practice
    player's class, or {name: class} with the practice player under PRACTICE_PLAYER and its variants under their names."""

    def __init__(self, cls):
        self.classes = dict(cls) if isinstance(cls, dict) else {PRACTICE_PLAYER: cls}
        self.cls, self.players = self.classes.get(PRACTICE_PLAYER), {}

    def begin(self, world, seat, seed, spec, player=None, timeout=None):
        name = player or PRACTICE_PLAYER
        if name not in self.classes:
            raise KeyError(f"no practice player {name!r} here (have {sorted(self.classes)})")
        self.players[(world, seat)] = self.classes[name](spec, seat, seed)
        return {"ok": True}

    def act(self, world, seat, view):
        p = self.players.get((world, seat))
        return {"act": None if p is None else p.act(view)}

    def act_many(self, world, seat_views):
        return {"acts": act_each(self, world, seat_views)}

    def end(self, world):
        for k in [k for k in self.players if k[0] == world]:
            p = self.players.pop(k, None)
            close = getattr(p, "close", None)
            if callable(close):
                close()
        return {"ok": True}


def act_each(pp, world, seat_views) -> list:
    """/act_many's answers: each seat's /act in order; a seat that fails answers {"error": reason} (the others still act)."""
    out = []
    for seat, view in seat_views:
        try:
            out.append(pp.act(world, seat, view))
        except Exception as exc:  # noqa: BLE001
            out.append({"error": f"{type(exc).__name__}: {exc}"})
    return out


class Client:
    """The practice service's client of a practice player container."""

    def __init__(self, url: str, timeout: float | None = None):
        self.url = url.rstrip("/")
        self.timeout = float(timeout if timeout is not None else taskspec.setting("PRACTICE_PLAYER_TIMEOUT_S"))

    def _post(self, path, body, timeout=None):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as exc:          # the container's own error (its reason in the body)
            try:
                why = json.loads(exc.read()).get("error")
            except Exception:  # noqa: BLE001
                why = None
            raise RuntimeError(why or f"HTTP {exc.code}") from None

    def begin(self, world, seat, seed, spec, player=None, timeout=None):
        body = {"world": world, "seat": seat, "seed": seed, "spec": spec}
        if player and player != PRACTICE_PLAYER:
            body["player"] = player
        return self._post("/begin", body, timeout=timeout)

    def act(self, world, seat, view):
        return self._post("/act", {"world": world, "seat": seat, "view": view})

    def act_many(self, world, seat_views):
        return self._post("/act_many", {"world": world, "acts": [{"seat": s, "view": v} for s, v in seat_views]})

    def end(self, world):
        return self._post("/end", {"world": world})


def connect(url: str | None = None, player: str | None = None, timeout: float | None = None):
    """The practice player the practice service talks to: PRACTICE_PLAYER_URL (its container), else None (no practice player in this task).
    PRACTICE_PLAYER_LOCAL / `player` (module:Class importable here) gives a Local one instead: tests and checks only."""
    url = url if url is not None else taskspec.setting("PRACTICE_PLAYER_URL")
    if url:
        return Client(url, timeout)
    player = player or taskspec.setting("PRACTICE_PLAYER_LOCAL")
    if player:                                     # module:Class, or JSON {name: module:Class} with the variants
        if player.lstrip().startswith("{"):
            return Local({k: load(v) for k, v in json.loads(player).items()})
        return Local(load(player))
    return None


def load(ref: str):
    mod, _, cls = ref.partition(":")
    return getattr(importlib.import_module(mod), cls)


