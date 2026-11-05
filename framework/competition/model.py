"""What the Competition reads: its own definition (eo-competition/1), the Task releases it names (slot structure,
seeds, continuity, equivalence class) and the Entries of its entrants. Nothing here runs a match.

A Catalog resolves `{key, release}` Task references and `{entry, entry_digest}` Entry references. Three sources:
  RecordCatalog  eo-* records (files or directories: task spec + lock + release records, entry records); the dry run,
                 the tests and a competition's state directory use it;
  RepoCatalog    the repository: tasks/<key>/taskspec.json + release.json + manifest.lock.json written by the Task
                 package's generator, else the Runner's Task view (framework.run.tasks) when that package is present;
                 entries through the Runner's Entry view (framework.run.entries, players/players.toml);
  ChainCatalog   the first source that knows the reference.
"""
from __future__ import annotations

import importlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import canon, policies as policies_mod, records as records_mod, taxonomy as taxonomy_mod

COMPETITION_ID = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")
CODE = re.compile(r"^[A-Z0-9]{2,8}$")
ENTRY_ID = re.compile(r"^([a-z0-9][a-z0-9-]{1,47})@v([0-9]{1,4})$")
DIGEST = re.compile(r"^sha256:[0-9a-f]{8,64}$")
OPPONENT_CODE = re.compile(r"^Opponent-([1-9][0-9]{0,2})$")
FAULT_CLASSES = ("agent", "plugin", "platform", "external", "undetermined")
CONTROL_ROLES = ("same_prep", "cumulative_prep", "artifact_only")
REPO = Path(__file__).resolve().parents[2]


class CompetitionError(ValueError):
    pass


def digest_matches(recorded: str | None, computed: str) -> bool:
    """A recorded digest names this content: equal, or (the spec draft's examples) a truncated prefix of it."""
    return bool(recorded) and (recorded == computed or computed.startswith(recorded))


# ------------------------------------------------------------------ Task releases
@dataclass(frozen=True)
class SideSlot:
    id: str
    kind: str                               # entrant | platform
    seats: tuple = ()                       # entrant seats of this side, in order
    robots: tuple = ()
    controller: dict | None = None          # platform side: {ref, kind, level, category, params}

    @property
    def level(self) -> str | None:
        return (self.controller or {}).get("level")


@dataclass
class TaskInfo:
    """The Competition's view of one Task release."""
    key: str
    release: str
    status: str = "unknown"                 # candidate | frozen | withdrawn | unknown
    equivalence_class: str | None = None
    sides: list = field(default_factory=list)
    first_choices: list = field(default_factory=list)
    continuity: str | None = None           # fresh | persistent | None (not declared)
    seed_cell: str | None = None
    dev_seeds: list = field(default_factory=list)
    pool_size: int | None = None            # seeds in the hidden cell (the lock's commitment count)
    prepare_s: float | None = None
    scoring_result: str | None = None       # winner | ranking | score
    continuous_metric: str | None = None
    validity_unit: str | None = None        # match | side
    format: str | None = None
    track: str | None = None
    taskspec: dict | None = None
    lock: dict | None = None
    release_record: dict | None = None
    source: str = ""

    @property
    def ref(self) -> dict:
        return {"key": self.key, "release": self.release}

    @property
    def entrant_sides(self) -> list:
        return [s for s in self.sides if s.kind == "entrant"]

    @property
    def platform_sides(self) -> list:
        return [s for s in self.sides if s.kind == "platform"]

    @property
    def series_rule(self) -> str | None:
        """The ranking rule a persistent solo series of this Task uses (TaskSpec scoring.series_rule; None: the
        default mean_round@1, Chi 11-04 PM)."""
        return ((self.taskspec or {}).get("scoring") or {}).get("series_rule")

    @property
    def score_label(self) -> str | None:
        """What pages call the Task's continuous score (TaskSpec scoring.continuous.label, from sport.toml [score]
        label; e.g. "course progress", Chi 11-05), None when the sport names none."""
        return (((self.taskspec or {}).get("scoring") or {}).get("continuous") or {}).get("label")

    @property
    def draw_after(self) -> str | None:
        """The Task's draw point (TaskSpec scoring.draws.after, from sport.toml [tiebreaks] draw_after; core 0.5.2):
        a fixture may allow a draw only for such a Task. None: its matches are always decided."""
        return (((self.taskspec or {}).get("scoring") or {}).get("draws") or {}).get("after")

    @property
    def seats(self) -> list:
        """Every entrant seat, side by side, in the Task's order."""
        return [seat for s in self.entrant_sides for seat in s.seats]

    @property
    def seat_side(self) -> dict:
        return {seat: s.id for s in self.entrant_sides for seat in s.seats}

    @property
    def side_ids(self) -> list:
        return [s.id for s in self.sides]

    @property
    def first_default(self) -> str | None:
        return (self.first_choices or self.side_ids or [None])[0]

    @classmethod
    def from_records(cls, release: dict | None, taskspec: dict, lock: dict | None = None,
                     source: str = "") -> "TaskInfo":
        ts = taskspec
        sl = ts.get("slots") or {}
        sides = []
        for s in sl.get("sides") or []:
            sides.append(SideSlot(id=s["id"], kind=s.get("kind", "entrant"),
                                  seats=tuple(seat["id"] for seat in s.get("seats") or []),
                                  robots=tuple(s.get("robots") or []), controller=s.get("controller")))
        seeds = ts.get("seeds") or {}
        pool = None
        if lock:
            priv = (lock.get("private") or {}).get(seeds.get("official_pool") or "") or {}
            pool = (priv.get("commitment") or {}).get("count")
        scoring = ts.get("scoring") or {}
        rel = release or {}
        return cls(key=ts["task_key"], release=rel.get("release", ""), status=rel.get("status", "unknown"),
                   equivalence_class=(rel.get("equivalence") or {}).get("class"), sides=sides,
                   first_choices=list((sl.get("first") or {}).get("choices") or []),
                   continuity=ts.get("continuity"), seed_cell=seeds.get("cell"), dev_seeds=list(seeds.get("dev") or []),
                   pool_size=pool, prepare_s=(ts.get("timing") or {}).get("prepare_s"),
                   scoring_result=scoring.get("result"),
                   continuous_metric=(scoring.get("continuous") or {}).get("name"),
                   validity_unit=(ts.get("validity") or {}).get("unit"), format=ts.get("format"),
                   track=ts.get("track"), taskspec=ts, lock=lock, release_record=release, source=source)

    @classmethod
    def from_view(cls, view) -> "TaskInfo":
        """From the Runner's TaskView (framework.run.tasks), for packages that only have gen-1 task files."""
        ts = getattr(view, "taskspec", None) or {}
        if ts.get("schema") == "eo-taskspec/1":
            info = cls.from_records({"release": view.release, "status": view.status}, ts, view.lock or None,
                                    source=f"framework.run.tasks:{view.key}")
            return info
        by_side: dict = {}
        for seat in view.seats:
            by_side.setdefault(view.sides.get(seat, seat), []).append(seat)
        sides = [SideSlot(id=sd, kind="entrant", seats=tuple(seats)) for sd, seats in by_side.items()]
        sides += [SideSlot(id=p["side"], kind="platform",
                           controller={"category": p.get("category"), "level": p.get("level")})
                  for p in view.platform_sides]
        return cls(key=view.key, release=view.release, status=view.status, sides=sides,
                   first_choices=list(view.first_choices), continuity=None if len(view.continuity) != 1
                   else view.continuity[0], seed_cell=view.seed_cell, dev_seeds=list(view.dev_seeds),
                   prepare_s=view.prepare_s, format=view.format, taskspec=ts or None,
                   source=f"framework.run.tasks:{view.key}")


# ------------------------------------------------------------------ Entries
@dataclass
class EntryInfo:
    entry_id: str
    entrant: str
    version: int | None
    kind: str | None                        # agent | builtin | None (unknown)
    digest: str
    record: dict | None = None
    source: str = ""

    @property
    def ref(self) -> dict:
        return {"entry": self.entry_id, "entry_digest": self.digest}

    @classmethod
    def from_record(cls, rec: dict, source: str = "") -> "EntryInfo":
        return cls(entry_id=rec["entry_id"], entrant=rec["entrant"], version=rec.get("version"),
                   kind=rec.get("kind"), digest=rec.get("entry_digest", ""), record=rec, source=source)


def entrant_of(entry_id: str) -> str:
    m = ENTRY_ID.match(entry_id or "")
    return m.group(1) if m else entry_id


# ------------------------------------------------------------------ catalogs
class CatalogError(CompetitionError):
    pass


class Catalog:
    def task(self, ref: dict) -> TaskInfo | None:
        return None

    def entry(self, ref) -> EntryInfo | None:
        return None


class RecordCatalog(Catalog):
    def __init__(self, recordset: records_mod.RecordSet, source: str = "records"):
        self.rs = recordset
        self.source = source

    @classmethod
    def from_paths(cls, paths) -> "RecordCatalog":
        return cls(records_mod.RecordSet.from_paths(paths), source=",".join(str(p) for p in paths))

    def task(self, ref: dict) -> TaskInfo | None:
        rel = self.rs.releases.get(ref.get("release"))
        if rel is None:
            return None
        if rel["task_key"] != ref.get("key"):
            raise CatalogError(f"release {ref.get('release')} is task {rel['task_key']}, not {ref.get('key')}")
        cands = self.rs.taskspecs.get(rel["task_key"]) or []
        want = (rel.get("preimage") or {}).get("taskspec")
        ts = next((t for t in cands if digest_matches(want, canon.digest(t))), None)
        if ts is None:
            if len(cands) != 1:
                return None
            ts = cands[0]
        lock = next((lk for lk in self.rs.locks.get(rel["task_key"]) or []
                     if digest_matches((lk.get("taskspec") or {}).get("digest"), canon.digest(ts))), None)
        return TaskInfo.from_records(rel, ts, lock, source=self.source)

    def entry(self, ref) -> EntryInfo | None:
        eid = ref.get("entry") if isinstance(ref, dict) else ref
        rec = self.rs.entries.get(eid)
        return EntryInfo.from_record(rec, source=self.source) if rec else None


class RepoCatalog(Catalog):
    """Tasks of this repository and entries of players/players.toml. A Task release is looked up in the release
    registry first (releases/<task_key>/<release hex>.json, written by the Task package's freeze; $EO_RELEASES moves
    it), then as the candidate record the generator writes next to the Task (tasks/<key>/release.json); its TaskSpec
    and lock file are the Task directory's when their digests are the release's. Without the Task package's files the
    Runner's Task view (framework.run.tasks) answers; entries come from the Runner's Entry view. Optional packages are
    imported only when asked."""

    def __init__(self, root: Path | None = None, registry: Path | None = None):
        self.root = Path(root or REPO)
        self.registry = Path(registry or os.environ.get("EO_RELEASES") or self.root / "releases")

    def task(self, ref: dict) -> TaskInfo | None:
        key, release = str(ref.get("key")), str(ref.get("release", ""))
        d = self.root / "tasks" / key
        ts = canon.read_json(d / "taskspec.json")
        if isinstance(ts, dict) and ts.get("schema") == "eo-taskspec/1":
            hexd = release.split(":", 1)[-1]
            rel = canon.read_json(self.registry / key / f"{hexd}.json")
            if not (isinstance(rel, dict) and rel.get("release") == release):
                rel = canon.read_json(d / "release.json")
            if not (isinstance(rel, dict) and rel.get("release") == release):
                return None
            if not digest_matches((rel.get("preimage") or {}).get("taskspec"), canon.digest(ts)):
                return None                 # the Task directory has moved on from this release
            lock = canon.read_json(d / "manifest.lock.json")
            return TaskInfo.from_records(rel, ts, lock if isinstance(lock, dict) else None, source=str(d))
        try:
            tasks = importlib.import_module("framework.run.tasks")
            view = tasks.resolve(ref.get("key"))
        except (ImportError, FileNotFoundError, ValueError, KeyError):
            return None
        if view.release != ref.get("release"):
            return None
        return TaskInfo.from_view(view)

    def entry(self, ref) -> EntryInfo | None:
        eid = ref.get("entry") if isinstance(ref, dict) else ref
        try:
            entries = importlib.import_module("framework.run.entries")
            view = entries.resolve(eid)
        except (ImportError, FileNotFoundError, ValueError, KeyError):
            return None
        return EntryInfo(entry_id=view.entry_id, entrant=view.entrant,
                         version=view.record.get("version"), kind=view.kind, digest=view.digest, record=view.record,
                         source="framework.run.entries")


class ChainCatalog(Catalog):
    def __init__(self, *catalogs: Catalog):
        self.catalogs = [c for c in catalogs if c is not None]

    def task(self, ref: dict) -> TaskInfo | None:
        for c in self.catalogs:
            t = c.task(ref)
            if t is not None:
                return t
        return None

    def entry(self, ref) -> EntryInfo | None:
        for c in self.catalogs:
            e = c.entry(ref)
            if e is not None:
                return e
        return None


# ------------------------------------------------------------------ the competition definition
def derived_code(competition_id: str) -> str:
    """A fixture-id prefix for a definition without `code`: the initials of the id's parts, upper case."""
    parts = [p for p in competition_id.split("-") if p]
    code = "".join(p[0] for p in parts).upper()
    code = re.sub(r"[^A-Z0-9]", "", code)
    if len(code) < 2:
        code = re.sub(r"[^A-Z0-9]", "", competition_id.upper())[:8]
    return code[:8].ljust(2, "X")


class Competition:
    """A frozen eo-competition/1 definition and the policies it resolves to."""

    def __init__(self, rec: dict, source: str | None = None):
        if not isinstance(rec, dict) or rec.get("schema") != "eo-competition/1":
            raise CompetitionError(f"{source or 'record'}: not an eo-competition/1 record")
        # a new-style definition (a taxonomy block) gets its versioned ids filled in; an old-style one is kept as it
        # is (the same digest), its taxonomy derived (framework/competition/taxonomy.py)
        rec, self.taxonomy_problems = taxonomy_mod.normalize(rec)
        self.rec = rec
        self.source = source
        self.policies, self.policy_problems = policies_mod.resolve(rec)

    def taxonomy(self, tasks: dict | None = None) -> dict:
        """The layered taxonomy (context, continuity, format, control, structure, ranking, attempts): the declared
        fields, the rest derived from the ids and, for the format, the Tasks (key -> TaskInfo)."""
        return taxonomy_mod.describe(self.rec, tasks)

    # identity
    @property
    def id(self) -> str:
        return self.rec["competition_id"]

    @property
    def code(self) -> str:
        return self.rec.get("code") or derived_code(self.id)

    @property
    def digest(self) -> str:
        return canon.digest(self.rec)

    @property
    def official(self) -> bool:
        return bool(self.rec.get("official"))

    @property
    def season(self) -> str | None:
        return self.rec.get("season")

    # contents
    @property
    def tasks(self) -> list:
        return list(self.rec.get("tasks") or [])

    @property
    def task_refs(self) -> list:
        return [t["ref"] for t in self.tasks]

    def task_ref(self, key: str | None = None) -> dict:
        refs = self.task_refs
        if key is None:
            return refs[0]
        for r in refs:
            if r["key"] == key:
                return r
        raise CompetitionError(f"{self.id}: no task {key!r} among {[r['key'] for r in refs]}")

    def equivalence_class(self, key: str) -> str:
        for t in self.tasks:
            if t["ref"]["key"] == key:
                return t.get("equivalence_class") or key
        return key

    @property
    def entrants(self) -> list:
        return list(self.rec.get("entrants") or [])

    @property
    def entrant_names(self) -> list:
        return [e["entrant"] for e in self.entrants]

    @property
    def admission(self) -> dict | None:
        return self.rec.get("admission")

    @property
    def aliasing(self) -> dict:
        return self.rec.get("aliasing") or {}

    @property
    def continuity(self) -> dict:
        return self.rec.get("continuity") or {"mode": "fresh"}

    @property
    def mode(self) -> str:
        return self.continuity.get("mode", "fresh")

    @property
    def persistent(self) -> dict | None:
        return self.continuity.get("persistent") if self.mode == "persistent" else None

    @property
    def control(self) -> list:
        return list(self.continuity.get("control") or [])

    @property
    def schedule(self) -> dict:
        return self.rec.get("schedule") or {}

    @property
    def strategy(self) -> str:
        return self.schedule.get("strategy", "")

    @property
    def params(self) -> dict:
        return dict(self.schedule.get("params") or {})

    @property
    def concurrency(self) -> int:
        n = int(self.schedule.get("concurrency") or 1)
        if self.mode == "persistent" and self.policies.persistent_concurrency == "one":
            return 1
        return max(1, n)

    @property
    def rerun(self) -> dict:
        return dict(self.rec.get("rerun") or {"max_runs": 3,
                                              "on_faults": ["plugin", "platform", "external", "undetermined"]})

    @property
    def aggregate(self) -> dict:
        return dict(self.rec.get("aggregate") or {})


def load_competition(path: Path | str) -> tuple[Competition, list[dict]]:
    """The one eo-competition/1 record of a file and the file's other records (task, entry, season records may
    travel with it)."""
    recs = records_mod.load_file(path)
    comps = [r for r in recs if r.get("schema") == "eo-competition/1"]
    if len(comps) != 1:
        raise CompetitionError(f"{path}: {len(comps)} eo-competition/1 records (need exactly one)")
    return Competition(comps[0], source=str(path)), [r for r in recs if r is not comps[0]]
