"""The program pool of one board (protocol v1.4, unchanged in v1.5): a LADDER of rungs sorted by level.

RUNGS. Every rung is a player whose position comes only from its games: 2 per board model (frozen Episodic final
programs) and the sport's references L1, L2, L3 and the practice player (PP) as ORDINARY rungs (no special role, no
pinned rating: future models will beat them all, so they sit at the bottom like any weak program). The scale is set by
the board: the option-A line over the shared models (seeding.fit_mapping). Ladder ratings stay internal.

RUNG CHOICE (select_rungs). A model's 3 rungs are Episodic finals of the sport: unqualified ones dropped (qualification:
broken = never acts / crashes / side-confused in its own official seat, or below the floor = a mean score share under
qual_min_share against the sport's weakest scripted level qual_reference), then the 2 whose mean score share against the references is
closest to the model's median, plus the model's own strongest remaining final (Program.best: it extends the ladder's
top as models improve), from EXISTING results (the Checkpoint Evaluation replays against the references). The
references serve here only to pick; selection plays no new game. A model's level for the board mapping is the mean of
its 3 rungs.

FOUNDING (founding_plan; once per sport revision, on the current revision; CPU only). A full ROUND ROBIN of the
rungs: every pair of rungs of different models plays `rung_games` games, one per seat (each reference counts as a
model of its own, so the references meet each other too; two rungs of one model never meet). 21 model rungs + 4
references: 279 pairs, 558 games. One joint Bradley-Terry fit of all ladder games on SCORE SHARE (regulation goals; level 0.5; a
shoot-out never counts), no rung pinned, with a weak per-rung prior (fit_prior = 0.05 of a game; build_v1). A model's
LADDER LEVEL is the mean of its rungs.

REFERENCES. L1, L2, L3 and PP are ordinary rungs: they meet every other rung (each other too) in the founding round robin and are
played afterwards only when they are among a program's nearest rungs or neighbours. Games against the practice player
(params.regulation_only) count the regulation result only: the job carries `regulation_only` (the runner's draws flag:
level at full time = 0.5, no shoot-out, no extra time).

DYNAMIC. When a model is confirmed, each of its Episodic finals first plays the rungs nearest its predicted level
(program_step, as a seeding program); the finals are ranked by the resulting ladder ratings and its rungs chosen
(select_rungs); the chosen rungs join with those games (with params.neighbours > 0 each also plays that many
neighbours on each side: neighbour_rungs, other models only, 2 games each), then ALL rung levels are refitted jointly on
all ladder games
(add_rungs: a new minor version; earlier versions stay published; every placement records the version it used and
stays valid, since it only picked live opponents). UPKEEP (retire_low): off by default (keep_below None); with a number,
rungs more than keep_below places below the lowest rung of every active board model are retired from scheduling and
stay on record and in the fit.

SEATS (pair_seats). Every pairing plays one game in each seat. With `mirror_colours` the runner mirrors colours for a
frozen program in its other seat (the job lists them); until then a SIDE-LOCKED program (side-confused in its other
seat) plays only its official seat, and two side-locked programs of the same seat never meet.

ENTRANTS (program_step). A seeding program plays `rung_games` games against each of the `entrant_rungs` rungs
nearest its predicted level (from the live seeding results), then up to `entrant_rounds` more rounds of the nearest
rungs it has not played (re-estimated from its games) until its nearest rungs are all played: about 12 games.
"""
from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field

from . import protocol, rating
from .protocol import LadderParams

Z95 = 1.959963984540054
BROKEN = ("never acts", "crashes", "side-confused in its official seat")
REFERENCE = "reference"                # checkpoint label of a reference rung


@dataclass(frozen=True)
class Program:
    id: str
    model: str                 # the entrant whose seat produced it
    source: str                # the official run (match id)
    checkpoint: str            # final:1 for an Episodic match
    board: str = ""
    code_sha256: str = ""      # sha256 of the frozen program (published while the version is in use)
    seat: str = ""             # its official seat ("A" / "B"); "" when it plays both
    side_locked: bool = False  # side-confused in its other seat: official seat only until colours are mirrored
    best: bool = False         # the model's own strongest Episodic final (its third rung)

    @property
    def is_reference(self) -> bool:
        return self.checkpoint == REFERENCE


def reference_rung(rid: str, board: str = "") -> Program:
    """A reference (L1, L2, L3, PP) as an ordinary rung: no model, both seats."""
    return Program(rid, "", REFERENCE, REFERENCE, board)


@dataclass(frozen=True)
class Game:
    """One ladder game: program (or reference) a against b, a's score share, a's seat, the public label of the
    calibration unit (which calibration seed, never its value)."""
    a: str
    b: str
    score_a: float
    seat_a: str = "A"
    unit: str = ""


def score_share(own: float, opp: float) -> float:
    """A game's score on the ladder scale: own / (own + opp) in regulation goals; 0:0 counts 0.5. A level regulation
    result is 0.5 whatever a shoot-out decided."""
    own, opp = float(own), float(opp)
    if own < 0 or opp < 0:
        raise ValueError(f"goals must be non-negative, got {own}:{opp}")
    return 0.5 if own + opp == 0 else own / (own + opp)


def _other(seat: str) -> str:
    return "B" if seat == "A" else "A"


# ------------------------------------------------------------------------------------------------------ seats
def can_take(prog: Program | None, seat: str, mirror: bool) -> bool:
    """May this program (None: a reference or a live seat) sit in `seat`?"""
    if prog is None or mirror or not prog.side_locked or not prog.seat:
        return True
    return seat == prog.seat


def pair_seats(pa: Program | None, pb: Program | None, n: int, mirror: bool) -> list | None:
    """a's seat in each of the n games of a pairing (one game per seat, A first), or None when the two cannot meet
    (both side-locked to the same seat while colours are not mirrored)."""
    out = []
    for i in range(n):
        want = "A" if i % 2 == 0 else "B"
        for s in (want, _other(want)):
            if can_take(pa, s, mirror) and can_take(pb, _other(s), mirror):
                out.append(s)
                break
        else:
            return None
    return out


def mirrored(prog: Program | None, seat: str, mirror: bool) -> bool:
    """Does the runner mirror colours for this program in this seat? (a frozen program outside its official seat)"""
    return bool(mirror and prog is not None and prog.seat and seat != prog.seat)


def pairing_jobs(a: str, b: str, pa: Program | None, pb: Program | None, n: int, params: LadderParams,
                 board: str = "", phase: str = "", units: list | None = None) -> list:
    """The n game jobs of one pairing (one calibration seed each, one game per seat). Empty when they cannot meet.
    Each job lists in `mirror` the frozen programs the runner must mirror (only when mirror_colours is on)."""
    seats = pair_seats(pa, pb, n, params.mirror_colours)
    if seats is None:
        return []
    units = units or [f"c{i + 1}" for i in range(n)]
    jobs = []
    for i, s in enumerate(seats):
        mir = [x.id for x, st in ((pa, s), (pb, _other(s))) if mirrored(x, st, params.mirror_colours)]
        u = units[i % len(units)]
        jobs.append({"board": board, "phase": phase, "a": a, "b": b, "seat_a": s, "unit": u, "mirror": mir,
                     "regulation_only": regulation_only(a, b, params),
                     "id": f"lad|{board}|{phase}|{a}|{b}|{u}"})
    return jobs


def regulation_only(a: str, b: str, params: LadderParams = LadderParams()) -> bool:
    """Does a game between a and b count the regulation result only (one side is the practice player): the runner
    plays it with its draws flag (level at full time = 0.5; no shoot-out, no extra time)."""
    return a in params.regulation_only or b in params.regulation_only


# ------------------------------------------------------------------------------------------- rung selection
def broken_reason(health: dict | None) -> str:
    """'' for a qualified program, else the reason. health: {"never_acts", "crashes", "side_confused"} booleans
    (side_confused = in its own official seat) or {"broken": reason}."""
    if not health:
        return ""
    if health.get("broken"):
        return str(health["broken"])
    for k, why in (("never_acts", BROKEN[0]), ("crashes", BROKEN[1]), ("side_confused", BROKEN[2])):
        if health.get(k):
            return why
    return ""


def qualification(health: dict | None, weakest_share: float | None, params: LadderParams = LadderParams()) -> str:
    """'' when a final qualifies as a rung candidate, else why not: broken (never acts / crashes / side-confused in
    its own seat) or below the floor (its mean score share against the sport's weakest scripted level,
    params.qual_reference, under params.qual_min_share). weakest_share None: not measured yet (no verdict here)."""
    why = broken_reason(health)
    if why:
        return why
    if weakest_share is not None and float(weakest_share) < params.qual_min_share - 1e-12:
        return f"below the floor: share v {params.qual_reference} {float(weakest_share):.2f} < {params.qual_min_share:.2f}"
    return ""


def reference_score(results: list, references: tuple) -> float | None:
    """Mean score share against the references. results: [(opponent, share)]."""
    xs = [float(s) for o, s in results if o in references]
    return sum(xs) / len(xs) if xs else None


def select_rungs(model: str, finals: list, scores: dict, broken: dict | None = None,
                 params: LadderParams = LadderParams(), board: str = "") -> dict:
    """A model's rungs among its Episodic finals (Program list). scores: {program id: mean score share against the
    references} from existing results; broken: {program id: reason}. The rungs are the rungs_per_model finals nearest
    the model's median plus its best_rungs strongest remaining qualified finals. Returns {"model", "rungs": [ids], "best",
    "median", "rows": [{id, score, broken, chosen, why}], "needs_games": [ids]}: when no qualified final has a
    score yet, needs_games lists the qualified finals that must first play the references (ref_games each)."""
    broken = broken or {}
    k = params.rungs_per_model
    ok = [p for p in finals if not broken.get(p.id)]
    bad = [p for p in finals if broken.get(p.id)]
    scored = [p for p in ok if scores.get(p.id) is not None]
    rows = {p.id: {"id": p.id, "score": None if scores.get(p.id) is None else round(float(scores[p.id]), 4),
                   "broken": broken.get(p.id, ""), "chosen": False, "why": ""} for p in finals}
    if not scored and ok:
        for p in ok:
            rows[p.id]["why"] = "needs its reference games first"
        return {"model": model, "rungs": [], "median": None, "rows": sorted(rows.values(), key=lambda r: r["id"]),
                "needs_games": [p.id for p in ok]}
    base = scored or [p for p in bad if scores.get(p.id) is not None]
    med = statistics.median(float(scores[p.id]) for p in base) if base else None

    def dist(p):
        return (round(abs(float(scores[p.id]) - med), 9), protocol.key(board, "rung", model, p.id))

    chosen = sorted(scored, key=dist)[:k] if med is not None else []
    for p in chosen:
        rows[p.id].update(chosen=True, why="nearest the model's median score")
    if len(chosen) < k and params.fill_broken and med is not None:
        extra = sorted((p for p in bad if scores.get(p.id) is not None), key=dist)[:k - len(chosen)]
        for p in extra:
            rows[p.id].update(chosen=True, why=f"fills up (broken: {broken[p.id]}): too few qualified finals")
        chosen += extra
    best = sorted((p for p in scored if p not in chosen),
                  key=lambda p: (-round(float(scores[p.id]), 9), protocol.key(board, "best", model, p.id)))[:params.best_rungs]
    for p in best:
        rows[p.id].update(chosen=True, why="its strongest remaining final (third rung)", best=True)
    for r in rows.values():
        if not r["why"]:
            r["why"] = (f"broken: {r['broken']}" if r["broken"] else
                        "no reference results" if r["score"] is None else "farther from the median")
    return {"model": model, "rungs": [p.id for p in chosen] + [p.id for p in best], "best": [p.id for p in best],
            "median": None if med is None else round(med, 4),
            "rows": sorted(rows.values(), key=lambda r: r["id"]), "needs_games": []}


# ------------------------------------------------------------------------------------------------- founding
def initial_levels(games: list, prior: float = LadderParams().fit_prior) -> dict:
    """An initial order from existing results (e.g. the Checkpoint Evaluation replays against the references): a
    joint score-share fit of those games, {id: level}. Under the round-robin founding it only orders the plan."""
    f = rating.fit_comparisons([(g.a, g.b, float(g.score_a), 1.0) for g in games], prior=prior)
    return {n: f.elo(n) for n in f.entrants}


def ladder_order(rungs: list, level: dict, board: str = "") -> list:
    """Rungs weakest first by `level`; ties by the key."""
    return sorted(rungs, key=lambda p: (round(float(level[p.id]), 9), protocol.key(board, "order", p.id)))


def _group(p: Program) -> str:
    """A rung's group for the round robin: its model; every reference is a group of its own."""
    return f"ref:{p.id}" if p.is_reference else f"model:{p.model}"


def founding_plan(rungs: list, levels: dict | None = None, params: LadderParams = LadderParams(),
                  board: str = "") -> dict:
    """Every founding job of the round robin: each pair of rungs of different groups (a model's rungs form one group,
    every reference its own, so two references meet as well) plays rung_games games, one per seat, under the seat rule.
    `levels` (existing results) only orders the plan, weakest first. Returns {"order", "pairs", "jobs", "games",
    "cannot_meet", "same_model", "reference_pairs"}."""
    order = ladder_order(rungs, levels or {p.id: 0.0 for p in rungs}, board)
    jobs, pairs, cannot, same, refs = [], [], [], 0, 0
    for i, p in enumerate(order):
        for q in order[i + 1:]:
            if p.is_reference and q.is_reference:
                refs += 1
            if _group(p) == _group(q):
                same += 1
                continue
            js = pairing_jobs(p.id, q.id, None if p.is_reference else p, None if q.is_reference else q,
                              params.rung_games, params, board, "founding")
            if not js:
                cannot.append((p.id, q.id))
                continue
            pairs.append((p.id, q.id))
            jobs += js
    return {"order": [p.id for p in order], "pairs": pairs, "jobs": jobs, "games": len(jobs),
            "cannot_meet": cannot, "same_model": same, "reference_pairs": refs}


def fit_joint(games: list, prior: float = LadderParams().fit_prior) -> dict:
    """Ladder ratings {name: (elo, sd)}: one joint score-share fit of all ladder games, no rung pinned (centred as the
    board convention; the board line sets the scale), with a per-rung half-win prior of `prior` games (v1.4: 0.05)."""
    f = rating.fit_comparisons([(g.a, g.b, float(g.score_a), 1.0) for g in games], prior=prior)
    return {n: (f.elo(n), f.sd_elo(n)) for n in f.entrants}


def rate_vs_fixed(results: list, fixed: dict, center: float | None = None) -> tuple:
    """(elo, sd) of a program from [(opponent, share)] against fixed ratings; prior centred on `center` (default: the
    median rating of the opponents met)."""
    pts = [(fixed[o][0], float(s), 1.0) for o, s in results if o in fixed]
    if not pts:
        raise ValueError("no result against a rated ladder member")
    if center is None:
        met = sorted(p[0] for p in pts)
        center = met[(len(met) - 1) // 2]
    return rating.rate_vs_fixed(pts, center)


def results_of(games: list, pid: str) -> list:
    """[(opponent, score of pid)] in game order."""
    out = []
    for g in games:
        if g.a == pid:
            out.append((g.b, float(g.score_a)))
        elif g.b == pid:
            out.append((g.a, 1.0 - float(g.score_a)))
    return out


def games_digest(games: list) -> str:
    return protocol.digest(sorted([g.a, g.b, float(g.score_a), g.seat_a, g.unit] for g in games))


@dataclass
class Ladder:
    board: str
    version: str                                   # "1", "1.1", ... (founding.minor)
    parent: str | None
    rungs: list                                    # Program objects, references included
    references: list                               # reference ids (ordinary rungs)
    ratings: dict                                  # id -> (elo, sd) for every rung
    games_digest: str = ""                         # sha256 of the canonical list of ALL ladder games
    params: dict = field(default_factory=dict)
    revision: str = ""                             # the sport revision the ladder games were played on
    selection: dict = field(default_factory=dict)  # model -> select_rungs result (published with the version)
    retired: list = field(default_factory=list)    # rung ids retired from scheduling (kept on record and in the fit)
    founding_slope: float | None = None            # option-A slope b at the founding (same design): the reference of
                                                   # the slope check (seeding.fit_mapping slope_ref)

    def as_dict(self) -> dict:
        d = {"protocol": protocol.PROTOCOL, "board": self.board, "version": self.version, "parent": self.parent,
             "revision": self.revision, "rungs": [asdict(p) for p in sorted(self.rungs, key=lambda p: p.id)],
             "references": sorted(self.references),
             "ratings": {k: [round(v[0], 3), round(v[1], 3)] for k, v in sorted(self.ratings.items())},
             "games_sha256": self.games_digest, "params": self.params, "selection": self.selection,
             "retired": sorted(self.retired), "founding_slope": self.founding_slope}
        d["sha256"] = protocol.digest(d)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Ladder":
        body = {k: v for k, v in d.items() if k != "sha256"}
        if "sha256" in d and protocol.digest(body) != d["sha256"]:
            raise ValueError(f"ladder {d.get('board')} v{d.get('version')}: sha256 does not match its content")
        if "rungs" not in d:
            raise ValueError("not a ladder (no rungs): a v1.2 pool cannot be used; found the ladder again")
        return cls(d["board"], str(d["version"]), d.get("parent"), [Program(**p) for p in d["rungs"]],
                   list(d["references"]), {k: (float(v[0]), float(v[1])) for k, v in d["ratings"].items()},
                   d.get("games_sha256", ""), d.get("params", {}), str(d.get("revision", "")), d.get("selection", {}),
                   list(d.get("retired", [])), d.get("founding_slope"))

    def program(self, pid: str) -> Program | None:
        return next((p for p in self.rungs if p.id == pid), None)

    def model_of(self, pid: str) -> str | None:
        p = self.program(pid)
        return None if p is None or p.is_reference else p.model

    def seat_of(self, pid: str) -> str:
        p = self.program(pid)
        return "" if p is None else p.seat

    def mirror(self) -> bool:
        return bool(self.params.get("mirror_colours", False))

    def rungs_for(self, entrant: str, program: Program | None = None) -> list:
        """Rung ids an entrant (or its frozen program) may meet, weakest first: never its own model's rungs, never a
        rung retired from scheduling, only rungs it can meet under the seat rule. References are ordinary rungs."""
        ok = [p for p in self.rungs if (p.is_reference or p.model != entrant) and p.id not in self.retired
              and pair_seats(program, p, 2, self.mirror()) is not None]
        return [p.id for p in ladder_order(ok, {p.id: self.ratings[p.id][0] for p in ok}, self.board)]

    def order(self) -> list:
        """Every rung id (references and retired rungs included), weakest first."""
        return [p.id for p in ladder_order(self.rungs, {p.id: self.ratings[p.id][0] for p in self.rungs}, self.board)]

    def model_level(self, model: str) -> float | None:
        """A model's ladder level: the mean rating of its rungs (2 median + its strongest)."""
        xs = [self.ratings[p.id][0] for p in self.rungs if not p.is_reference and p.model == model and p.id in self.ratings]
        return sum(xs) / len(xs) if xs else None

    def models(self) -> list:
        return sorted({p.model for p in self.rungs if not p.is_reference})


def build_v1(board: str, rungs: list, games: list, params: LadderParams = LadderParams(), revision: str = "",
             selection: dict | None = None, board_elo: dict | None = None) -> Ladder:
    """Ladder version 1 of a sport revision: `rungs` are the models' rungs and the top-range rungs (references are
    added as rungs when missing); one joint score-share fit of the founding games (prior params.fit_prior). With
    board_elo, the option-A slope at the founding is stored as the reference of the slope check."""
    rungs = list(rungs) + [reference_rung(r, board) for r in params.references if r not in {p.id for p in rungs}]
    ids = {p.id for p in rungs}
    use = [g for g in games if g.a in ids and g.b in ids]
    r = fit_joint(use, params.fit_prior)
    missing = [p.id for p in rungs if p.id not in r]
    if missing:
        raise ValueError(f"rungs without a ladder game: {missing}")
    lad = Ladder(board, "1", None, rungs, list(params.references), r, games_digest(use), asdict(params),
                 revision, dict(selection or {}))
    if board_elo:
        from . import seeding
        mp = seeding.fit_mapping({m: lad.model_level(m) for m in lad.models()}, board_elo)
        lad.founding_slope = mp["b"] if mp["mode"] == "line" else None
    return lad


def neighbour_rungs(ladder: Ladder, x: float, model: str, k: int, program: Program | None = None) -> list:
    """The k nearest rungs below level x and the k nearest above (fewer at an end). Never the model's own."""
    rs = ladder.rungs_for(model, program)
    below = sorted((r for r in rs if ladder.ratings[r][0] <= x), key=lambda r: -ladder.ratings[r][0])[:k]
    above = sorted((r for r in rs if ladder.ratings[r][0] > x), key=lambda r: ladder.ratings[r][0])[:k]
    return sorted(below + above, key=lambda r: (ladder.ratings[r][0], r))


def nearest_rungs(ladder: Ladder, x: float, model: str, k: int, program_id: str = "",
                  program: Program | None = None) -> list:
    """The k rungs nearest x (never the model's own); ties: key(board, program, "near", version, rung)."""
    return sorted(ladder.rungs_for(model, program),
                  key=lambda r: (round(abs(ladder.ratings[r][0] - x), 9),
                                 protocol.key(ladder.board, program_id, "near", ladder.version, r)))[:k]


def program_step(ladder: Ladder, model: str, program_id: str, results: list, predicted: float,
                 params: LadderParams = LadderParams(), program: Program | None = None) -> dict | None:
    """The next batch of a seeding, rung-selection or transfer-test program, or None when done. Round 0: rung_games
    against each of the entrant_rungs rungs nearest `predicted`; each later round (at most entrant_rounds): re-estimate
    from the program's games, then the nearest rungs not yet played. Deterministic given the results (their order does
    not matter). results: [(opponent, share)]."""
    met = {}
    for o, _ in results:
        met[o] = met.get(o, 0) + 1
    played = set()
    target = predicted
    for rnd in range(params.entrant_rounds + 1):
        near = nearest_rungs(ladder, target, model, params.entrant_rungs, program_id, program)
        todo = [r for r in near if r not in played]
        if not todo:
            return None
        left = [r for r in todo if met.get(r, 0) < params.rung_games]
        if left:
            left = sorted(left, key=lambda r: (ladder.ratings[r][0], r))
            return {"program": program_id, "phase": f"round-{rnd}", "opponents": left, "games": params.rung_games,
                    "regulation_only": [r for r in left if r in params.regulation_only], "target": round(target, 3)}
        played |= set(todo)
        target = rate_vs_fixed([(o, s) for o, s in results if o in played], ladder.ratings)[0]
    return None


def program_level(ladder: Ladder, results: list, predicted: float) -> float:
    """A program's ladder rating from its games against ladder members (prior centred on `predicted`)."""
    pts = [(o, s) for o, s in results if o in ladder.ratings]
    return rate_vs_fixed(pts, ladder.ratings, center=predicted)[0] if pts else predicted


def add_rungs(parent: Ladder, new_rungs: list, games: list, params: LadderParams = LadderParams(),
              selection: dict | None = None, active_models: list | None = None) -> Ladder:
    """A minor version: the new rungs join and ALL rung levels are refitted jointly on all ladder games (`games` = every
    ladder game so far, the new rungs' neighbour games included). With active_models, the upkeep rule retires low
    rungs from scheduling."""
    major, _, minor = parent.version.partition(".")
    rungs = list(parent.rungs) + list(new_rungs)
    ids = {p.id for p in rungs}
    use = [g for g in games if g.a in ids and g.b in ids]
    sel = dict(parent.selection)
    sel.update(selection or {})
    lad = Ladder(parent.board, f"{major}.{int(minor or 0) + 1}", parent.version, rungs, list(parent.references),
                 fit_joint(use, params.fit_prior), games_digest(use), parent.params, parent.revision, sel,
                 list(parent.retired), parent.founding_slope)
    if active_models is not None:
        lad.retired = sorted(set(lad.retired) | set(retire_low(lad, active_models, params)))
    return lad


def retire_low(ladder: Ladder, active_models: list, params: LadderParams = LadderParams()) -> list:
    """Upkeep: rung ids more than keep_below places below the lowest rung of every active board model (retired from
    scheduling; they stay on record and in the fit). keep_below None (the default): no rung is retired."""
    if params.keep_below is None:
        return []
    order = ladder.order()
    own = [i for i, r in enumerate(order) if ladder.model_of(r) in set(active_models)]
    if not own:
        return []
    return order[:max(0, min(own) - params.keep_below)]


def tiers(ratings: dict, ids: list) -> list:
    """Leader tiers, strongest first: a program joins the current tier while its 95 % interval overlaps the tier
    leader's; otherwise it starts the next tier."""
    order = sorted(ids, key=lambda p: (-round(ratings[p][0], 9), p))
    out = []
    for p in order:
        if out:
            lead = out[-1][0]
            if ratings[p][0] + Z95 * ratings[p][1] >= ratings[lead][0] - Z95 * ratings[lead][1]:
                out[-1].append(p)
                continue
        out.append([p])
    return out


def public_view(lad: Ladder) -> list:
    """What pages show of a ladder version: each rung's model (or reference), rank and tier (no rating)."""
    ids = [p.id for p in lad.rungs]
    tier_of = {p: i + 1 for i, t in enumerate(tiers(lad.ratings, ids)) for p in t}
    return [{"id": p, "model": lad.model_of(p) or "reference",
             "rank": 1 + sum(1 for q in ids if round(lad.ratings[q][0], 9) > round(lad.ratings[p][0], 9)),
             "tier": tier_of[p], "retired": p in lad.retired}
            for p in sorted(ids, key=lambda p: (-round(lad.ratings[p][0], 9), p))]
