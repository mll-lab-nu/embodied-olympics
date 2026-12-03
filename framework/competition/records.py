"""Reading eo-* records (JSON, JSON lines or YAML files and directories of them), indexing them, and checking them
against the framework spec's JSON Schemas (fwspec, draft-07 written in YAML).

The schemas are a snapshot of the spec draft kept next to this module (fwspec/; $EO_FWSPEC_DIR points at another copy).
Schema checks need PyYAML and jsonschema; without them `Validator.available` is False and only this package's own
structural checks run. YAML input needs PyYAML too; JSON always works.
"""
from __future__ import annotations

import json
import os
import warnings
from collections import defaultdict
from pathlib import Path

SPEC_DIR = Path(__file__).resolve().parent / "fwspec"
SUFFIXES = (".json", ".jsonl", ".yaml", ".yml")


class RecordError(ValueError):
    pass


def spec_dir() -> Path:
    """The fwspec directory (schemas + check_examples.py): $EO_FWSPEC_DIR, else the snapshot in this package."""
    env = os.environ.get("EO_FWSPEC_DIR")
    return Path(env) if env else SPEC_DIR


def _yaml():
    try:
        import yaml  # type: ignore
    except ImportError:
        return None
    return yaml


def load_file(path: Path | str) -> list[dict]:
    """The records in one file: a JSON object or array, JSON lines, or (PyYAML) one or more YAML documents."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        try:
            out = [json.loads(line) for line in text.splitlines() if line.strip()]
        except ValueError as e:
            raise RecordError(f"{p}: not valid JSON lines ({e})") from None
    elif p.suffix == ".json":
        try:
            data = json.loads(text)
        except ValueError as e:
            raise RecordError(f"{p}: not valid JSON ({e})") from None
        out = data if isinstance(data, list) else [data]
    elif p.suffix in (".yaml", ".yml"):
        yaml = _yaml()
        if yaml is None:
            raise RecordError(f"{p}: reading YAML needs PyYAML (or give the record as JSON)")
        try:
            out = [d for d in yaml.safe_load_all(text) if d is not None]
        except yaml.YAMLError as e:               # one line: where the YAML breaks
            mark = getattr(e, "problem_mark", None)
            at = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
            raise RecordError(f"{p}: not valid YAML{at} ({getattr(e, 'problem', None) or e})") from None
    else:
        raise RecordError(f"{p}: not a .json, .jsonl, .yaml or .yml file")
    for i, d in enumerate(out):
        if not isinstance(d, dict):
            raise RecordError(f"{p}#{i}: a record is a mapping")
        bad = _non_string_keys(d)
        if bad:
            raise RecordError(f"{p}#{i}: non-string key {bad[0]} (a YAML 1.1 boolean such as on / off / yes / no?)")
    return out


def _non_string_keys(x, path="") -> list[str]:
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            if not isinstance(k, str):
                out.append(f"{path}/{k!r}")
            out += _non_string_keys(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out += _non_string_keys(v, f"{path}[{i}]")
    return out


def load_paths(paths) -> list[tuple[str, dict]]:
    """(source, record) for every record in the given files and directories (recursively, sorted)."""
    out = []
    for raw in paths or []:
        p = Path(raw)
        files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix in SUFFIXES) if p.is_dir() else [p]
        for f in files:
            for i, rec in enumerate(load_file(f)):
                out.append((f"{f}#{i}", rec))
    return out


class Validator:
    """Draft-07 validation of eo-* records against the fwspec schemas (when PyYAML and jsonschema are installed)."""

    def __init__(self, directory: Path | None = None):
        self.directory = Path(directory or spec_dir())
        self.by_id: dict = {}
        self.by_title: dict = {}
        self.available = False
        self.reason = ""
        yaml = _yaml()
        try:
            import jsonschema  # type: ignore  # noqa: F401
        except ImportError:
            jsonschema = None
        if yaml is None or jsonschema is None:
            self.reason = "PyYAML and jsonschema are needed for the schema check"
            return
        files = sorted(self.directory.glob("*.schema.yaml"))
        if not files:
            self.reason = f"no *.schema.yaml in {self.directory}"
            return
        for f in files:
            s = yaml.safe_load(f.read_text(encoding="utf-8"))
            self.by_id[s["$id"]] = s
            if str(s.get("title", "")).startswith("eo-"):
                self.by_title[s["title"]] = s
        self.available = True

    def errors(self, rec: dict) -> list[str]:
        """Schema problems of one record ([] when valid or when the check is unavailable)."""
        if not self.available:
            return []
        import jsonschema  # type: ignore
        schema = self.by_title.get(rec.get("schema"))
        if schema is None:
            return [f"no schema named {rec.get('schema')!r} in {self.directory}"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            resolver = jsonschema.RefResolver(base_uri=schema["$id"], referrer=schema, store=self.by_id)
            v = jsonschema.Draft7Validator(schema, resolver=resolver)
            errs = sorted(v.iter_errors(rec), key=lambda e: [str(x) for x in e.absolute_path])
        return [f"{'/'.join(str(x) for x in e.absolute_path) or '(top)'}: {e.message[:300]}" for e in errs]


_VALIDATOR: Validator | None = None


def validator() -> Validator:
    global _VALIDATOR
    if _VALIDATOR is None or _VALIDATOR.directory != spec_dir():
        _VALIDATOR = Validator()
    return _VALIDATOR


class RecordSet:
    """eo-* records indexed by kind and identity (entries by entry_id, releases by digest, task specs and locks by
    task key, and so on)."""

    def __init__(self, records=()):
        self.all: list[dict] = []
        self.by_schema: dict[str, list[dict]] = defaultdict(list)
        self.entries: dict[str, dict] = {}
        self.taskspecs: dict[str, list[dict]] = defaultdict(list)
        self.locks: dict[str, list[dict]] = defaultdict(list)
        self.releases: dict[str, dict] = {}
        self.competitions: dict[str, dict] = {}
        self.seasons: dict[str, dict] = {}
        for r in records:
            self.add(r)

    def add(self, rec: dict) -> None:
        if isinstance(rec, tuple):
            rec = rec[1]
        kind = rec.get("schema")
        self.all.append(rec)
        self.by_schema[kind].append(rec)
        if kind == "eo-entry/1":
            self.entries[rec["entry_id"]] = rec
        elif kind == "eo-taskspec/1":
            self.taskspecs[rec["task_key"]].append(rec)
        elif kind == "eo-task-lock/1":
            self.locks[rec["task_key"]].append(rec)
        elif kind == "eo-task-release/1":
            self.releases[rec["release"]] = rec
        elif kind == "eo-competition/1":
            self.competitions[rec["competition_id"]] = rec
        elif kind == "eo-season/1":
            self.seasons[rec["season_id"]] = rec

    @classmethod
    def from_paths(cls, paths) -> "RecordSet":
        return cls(rec for _, rec in load_paths(paths))
