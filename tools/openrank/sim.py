"""Simulator harness: drive the protocol on a history with an oracle that plays the matches it asks for.

    drive(h, oracle, params)     loop: ask the board for its next step, let the oracle play it, append the record
                                 (with decided_at / for, as an operator would), until nothing is pending
Oracles answer one decision with a list of records (the protocol's own decision is passed in):
    EpisodicWorld   Bradley-Terry world: board ratings for model-v-model matches, pool-scale levels for matches and
                    replays against pool programs; numpy PCG64 with a fixed seed
    ContinualWorld  learning-curve world for head-to-head series (see the class)
    TableWorld      reveals a real recorded match for a requested pair (back-tests on real tables)
Same history, same oracle seed -> the same run, record by record.
"""
from __future__ import annotations

import math

import numpy as np

from . import continual, episodic, protocol
from .history import History
from .rating import K


def _p(d_elo: float) -> float:
    return 1.0 / (1.0 + math.exp(-d_elo / K))


class EpisodicWorld:
    """board_elo: true board ratings of every entrant; pool_level: true pool-scale level of every entrant's programs
    (program_sd: spread of one developed program around it); pool: the Ladder (its ratings taken as true)."""

    def __init__(self, board_elo: dict, pool_level: dict, pool, seed: int, program_sd: float = 0.0,
                 replay_units: int = 6, draw: float = 0.0):
        self.elo, self.lvl, self.pool = dict(board_elo), dict(pool_level), pool
        self.rng = np.random.default_rng(seed)
        self.program_sd, self.units, self.draw = program_sd, replay_units, draw
        self.programs = {}

    def _res(self, p: float) -> float:
        if self.draw and float(self.rng.random()) < self.draw:
            return 0.5
        return 1.0 if float(self.rng.random()) < p else 0.0

    def play(self, d: dict, h: History) -> list:
        e = d["entrant"]
        if d["kind"] == "seeding":
            prog = self.lvl[e] + self.program_sd * float(self.rng.standard_normal())
            self.programs[d.get("program") or f"{e}#seed{len(self.programs) + 1}"] = prog
            s = self._res(_p(prog - self.pool.ratings[d["opponent"]][0]))
            return [{"type": "seeding", "entrant": e, "rung": d["opponent"], "score": s, "seat": d["seat"],
                     "decided_at": d["decided_at"]}]
        if d["kind"] in ("replay", "rungs"):          # one offline batch: per program, its opponents
            stage = "seeding" if d["kind"] == "replay" else "rung"
            out = []
            for pr in d["programs"]:
                pid = pr["program"]
                if pid not in self.programs:          # an Episodic final (rung addition)
                    self.programs[pid] = self.lvl[e] + self.program_sd * float(self.rng.standard_normal())
                prog = self.programs[pid]
                for o in pr["opponents"]:
                    for u in range(pr.get("games", self.units)):      # one game per seat
                        seat = "A" if u % 2 == 0 else "B"
                        s = self._res(_p(prog - self.pool.ratings[o][0]))
                        out.append({"type": "replay", "entrant": e, "program": pid, "opponent": o,
                                    "score": s, "seat": seat, "unit": f"c{u + 1}", "stage": stage})
            return out
        if d["kind"] == "confirm":
            return [{"type": "status", "entrant": e, "status": "confirmed", "why": d["why"],
                     "decided_at": d["decided_at"]}]
        if d["kind"] == "official":
            o = d["opponent"]
            s = self._res(_p(self.elo[e] - self.elo[o]))
            a, b, sa = (e, o, s) if d["seat"] == "A" else (o, e, 1.0 - s)
            return [{"type": "official", "a": a, "b": b, "score_a": sa, "seat_a": "A", "for": e,
                     "decided_at": d["decided_at"]}]
        raise ValueError(d["kind"])


class TableWorld:
    """Reveals real matches: `table` = {frozenset((x, y)): score of x for the earliest unused match of the pair}.
    When the requested pair has no match left, records a no_result (that opponent cannot be met again)."""

    def __init__(self, matches: list, fallback=None):
        self.left = {}
        for m in matches:
            self.left.setdefault(frozenset((m.a, m.b)), []).append(m)
        self.fallback = fallback

    def play(self, d: dict, h: History) -> list:
        if d["kind"] == "confirm":
            return [{"type": "status", "entrant": d["entrant"], "status": "confirmed", "why": d["why"],
                     "decided_at": d["decided_at"]}]
        if d["kind"] != "official":
            if self.fallback is None:
                raise ValueError(f"TableWorld cannot play {d['kind']}")
            return self.fallback.play(d, h)
        e, o = d["entrant"], d["opponent"]
        ms = self.left.get(frozenset((e, o)), [])
        if not ms:
            return [{"type": "official", "a": e, "b": o, "score_a": 0.5, "result": "no_result", "for": e,
                     "decided_at": d["decided_at"]}]
        m = ms.pop(0)
        s = m.score_of(e)
        a, b, sa = (e, o, s) if d["seat"] == "A" else (o, e, 1.0 - s)
        return [{"type": "official", "a": a, "b": b, "score_a": sa, "seat_a": "A", "for": e,
                 "decided_at": d["decided_at"]}]


class ContinualWorld:
    """Head-to-head series with learning on both sides. Entrant i has a start level s_i, a gain g_i and a time
    constant tau_i (matches): its level at match k of a series is L_i(k) = s_i + g_i (1 - exp(-(k - 1) / tau_i)).
    Every series starts from scratch (the protocol's fresh initial state). P(i wins match k against j) =
    logistic((L_i(k) - L_j(k)) / K) shifted by a per-series pair effect ~ N(0, pair_sd) (matchup-specific style,
    fixed within a series: the non-transitive part), plus independent match noise. The final programs of a series
    (level L_i(L)) are measured offline against the references and rungs (the transfer test)."""

    def __init__(self, start: dict, gain: dict, tau: dict, pool, seed: int, pair_sd: float = 0.0,
                 replay_units: int = 3, series_len: int = protocol.DEFAULT.continual.series_len):
        self.s, self.g, self.t, self.pool = dict(start), dict(gain), dict(tau), pool
        self.series_len = series_len
        self.rng = np.random.default_rng(seed)
        self.pair_sd, self.units = pair_sd, replay_units
        self.pair = {}

    def level(self, e: str, k: int) -> float:
        return self.s[e] + self.g[e] * (1.0 - math.exp(-(k - 1) / max(self.t[e], 1e-9)))

    def _r(self, p):
        return 1.0 if float(self.rng.random()) < p else 0.0

    def play(self, d: dict, h: History) -> list:
        e = d["entrant"]
        if d["kind"] == "confirm":
            return [{"type": "status", "entrant": e, "status": "confirmed", "why": d["why"],
                     "decided_at": d["decided_at"]}]
        if d["kind"] == "series":
            a, b, k = d["a"], d["b"], d["k"]
            if k == 1:
                self.pair[d["series"]] = self.pair_sd * float(self.rng.standard_normal())
            x = self.level(a, k) - self.level(b, k) + self.pair.get(d["series"], 0.0)
            rec = [{"type": "series", "series": d["series"], "a": a, "b": b, "k": k, "score_a": self._r(_p(x)),
                    "seat_a": d["seat_a"], "for": e, "decided_at": d["decided_at"]}]
            if k == self.series_len and self.pool is not None:      # offline: both sides' final programs v the ladder
                for side in (a, b):
                    lv = self.level(side, k)
                    for o in sorted(set(self.pool.references) | {r for r in self.pool.order()
                                                                  if self.pool.model_of(r) not in (a, b)}):
                        for u in range(self.units):
                            rec.append({"type": "replay", "entrant": side, "program": f"{side}@{d['series']}",
                                        "checkpoint": f"final:{k}", "stage": "series", "opponent": o,
                                        "score": self._r(_p(lv - self.pool.ratings[o][0])), "seat": "A", "unit": f"u{u}"})
            return rec
        raise ValueError(d["kind"])


def drive(h: History, world, params=protocol.DEFAULT, max_steps: int = 10000) -> History:
    mod = continual if h.board == "continual" else episodic
    for _ in range(max_steps):
        nb = mod.next_board(h, params)
        d = nb["next"]
        if d is None:
            return h
        h.records.extend(world.play(d, h))
    raise RuntimeError("max_steps reached")
