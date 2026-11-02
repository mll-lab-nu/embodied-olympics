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

Its opponent name and its directory are always practice_player. The container (image = the sport's official image;
/srv = environment/practice_player: core/practice_player_server.py + sports/<sport>/practice_player/ + `files`):

    python3 /srv/practice_player_server.py serve   # PRACTICE_PLAYER_PORT (8200); PRACTICE_PLAYER_CLASS = module:Class

  POST /begin {"world", "seat", "seed", "spec"}  -> {"ok": true}     a new practice world's robot: Class(spec, seat, seed)
  POST /act   {"world", "seat", "view"}          -> {"act": body | null}   view = {"state", "observation"}, as
                                                     core/local.py gives a built-in player
  POST /end   {"world"}                          -> {"ok": true}
  GET  /                                          -> {"practice_player": PRACTICE_PLAYER_CLASS, "worlds": n}

The practice service's side: Client(url) (PRACTICE_PLAYER_URL, set by the generator) and, for tests and in-process
use, Local(player_class). Every call has a deadline ([devworld.practice_player] timeout_s, else PRACTICE_PLAYER_TIMEOUT_S,
default 10 s); a practice player that fails or times out acts nothing for that call (a real-time practice world goes on;
a turn sport's waits for it, asked again at the seat's next /step; the reply's `practice_player` field reports it).
"""
from __future__ import annotations

import importlib
import json
import urllib.request

from . import taskspec

PORT = 8200


class Local:
    """The practice player in the calling process (tests, in-process checks): the same three calls."""

    def __init__(self, cls):
        self.cls, self.players = cls, {}

    def begin(self, world, seat, seed, spec):
        self.players[(world, seat)] = self.cls(spec, seat, seed)
        return {"ok": True}

    def act(self, world, seat, view):
        p = self.players.get((world, seat))
        return {"act": None if p is None else p.act(view)}

    def end(self, world):
        for k in [k for k in self.players if k[0] == world]:
            self.players.pop(k, None)
        return {"ok": True}


class Client:
    """The practice service's client of a practice player container."""

    def __init__(self, url: str, timeout: float | None = None):
        self.url = url.rstrip("/")
        self.timeout = float(timeout if timeout is not None else taskspec.setting("PRACTICE_PLAYER_TIMEOUT_S"))

    def _post(self, path, body):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def begin(self, world, seat, seed, spec):
        return self._post("/begin", {"world": world, "seat": seat, "seed": seed, "spec": spec})

    def act(self, world, seat, view):
        return self._post("/act", {"world": world, "seat": seat, "view": view})

    def end(self, world):
        return self._post("/end", {"world": world})


def connect(url: str | None = None, player: str | None = None, timeout: float | None = None):
    """The practice player the practice service talks to: PRACTICE_PLAYER_URL (its container), else None (no practice player in this task).
    PRACTICE_PLAYER_LOCAL / `player` (module:Class importable here) gives a Local one instead: tests and checks only."""
    url = url if url is not None else taskspec.setting("PRACTICE_PLAYER_URL")
    if url:
        return Client(url, timeout)
    player = player or taskspec.setting("PRACTICE_PLAYER_LOCAL")
    if player:
        return Local(load(player))
    return None


def load(ref: str):
    mod, _, cls = ref.partition(":")
    return getattr(importlib.import_module(mod), cls)


