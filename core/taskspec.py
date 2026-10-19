"""TaskSpec: the one place the core reads a task's options from (core 0.3.0, fw-v1).

The generator (tools/generate.py) writes the task's TaskSpec to tasks/<id>/environment/sim/taskspec.json (the same file
as tests/taskspec.json; task.toml [metadata.taskspec] records its id, sha256 and options). The sim service's /srv is
that sim directory, so the default path is `taskspec.json` next to this package (the directory above core/);
RO_TASKSPEC names another file. Schema "ro-taskspec/1":

    {"schema": "ro-taskspec/1", "id", "variant_of", "arm", "sport", "revision", "core", "generator", "track",
     "format", "seats", "sides", "level", "protocol", "resource", "seed_cell",
     "timing": {"prepare_s", "review_s", "match_s", "clock_s"},
     "options": {OPTION: value, ...}, "practice": {...}}

Options (OPTIONS below; the generator applies --variant > the task entry's options > sport.toml [options] > DEFAULTS):

    practice.package   api | open                     the seat's practice package (the generator, the practice service)
    practice.access    throughout | preparation | preparation_review   when the platform's practice service is open
    timing.slowdown    a positive number               the wall length of a control step = dt x slowdown
    timing.t0          barrier | service_start         barrier: the preparation counts from the start barrier t0
                                                       (core/phases.py, POST /<seat>/session); service_start: from
                                                       the service start (tools that start no Harbor trial)
    timing.match_cap   void                            the wall-clock match limit: one side abandoned, more void
    review.source      shell | seat                    shell: a model seat's review must come from the agent's own
                                                       shell (core/sources.py); seat: any process of the seat
    final_program      optional | required             required: the instructions ask for /app/output/final/run.sh
    act.limits         derived | {"rate_per_s", "open_requests"}    the HTTP limits per seat (core/acts.py)
    api.outage_rule    unrecovered_or_cap              the verifier's rule for model-API failures

Runtime overrides: the runtime tools (live, offline_eval, the conformance tests) may still change a value through the
environment, the legacy names unchanged (LEGACY_ENV): RO_SLOWDOWN / RCB_SLOWDOWN -> timing.slowdown, DEVWORLD_ACCESS ->
practice.access, RO_READY_FROM_SHELL 1 / 0 -> review.source shell / seat, PREPARE_TIMEOUT_S (else START_TIMEOUT_S),
READY_TIMEOUT_S, MATCH_TIMEOUT_S, CLOCK_S -> timing, and the new RO_T0, RO_FINAL_PROGRAM, RO_ACT_LIMITS. A value
that differs from the file (and matters to the file's protocol) is recorded in `overrides`; final.json carries it and
the verifier then sets official_config = 0, so an experiment never mixes with official results.

Without a file (unit tests, in-process tools, older tasks) there is nothing to differ from: `id` and `sha256` are None,
`overrides` is {}, every value is the environment's or the default, and two defaults keep the earlier behaviour:
timing.t0 = service_start (no start barrier) and review.source from RO_READY_FROM_SHELL (unset: seat).

The core reads these names only here (core/metering/ is a byte-identical copy and keeps reading its own); a service
calls load() once when it starts and keeps the result. The file is parsed once per process (cached by path).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "ro-taskspec/1"
ROOT = Path(__file__).resolve().parent

DEFAULTS: dict = {
    "practice.package": "api",
    "practice.access": "throughout",
    "timing.slowdown": None,                 # None: the sport's [timing] slowdown (the generator fills it in)
    "timing.t0": "barrier",
    "timing.match_cap": "void",
    "review.source": "shell",
    "final_program": "optional",
    "act.limits": "derived",
    "api.outage_rule": "unrecovered_or_cap",
}
CHOICES: dict = {
    "practice.package": ("api", "open"),
    "practice.access": ("throughout", "preparation", "preparation_review"),
    "timing.t0": ("barrier", "service_start"),
    "timing.match_cap": ("void",),
    "review.source": ("shell", "seat"),
    "final_program": ("optional", "required"),
    "api.outage_rule": ("unrecovered_or_cap",),
}
OPTIONS = tuple(DEFAULTS)
LEGACY_VALUES = {("practice.package", "interface"): "api"}      # the generator's old name of the api package

# timing (seconds; None = not set / no limit). The file has prepare_s, review_s, match_s, clock_s; the last two keys
# are the core's own constants, settable only through the environment (tests, tools).
TIMING_DEFAULTS: dict = {
    "prepare_s": None,       # None: the protocol's fallback (realtime: review_s; turn: 1800), as before core 0.3.0
    "review_s": 60.0,        # READY_TIMEOUT_S: a realtime review's window from the freeze
    "match_s": None,         # MATCH_TIMEOUT_S: the match phase from the match start (None: no limit)
    "clock_s": 3600.0,       # CLOCK_S: a turn-based seat's chess clock
    "barrier_lead_s": 0.2,   # BARRIER_LEAD_S: the lead between the last ready and the run
    "t0_wait_s": 600.0,      # T0_WAIT_S: the start barrier opens this long after the first arrival at the latest
}
# environment -> timing key (the first name that is set wins)
TIMING_ENV: dict = {
    "prepare_s": ("PREPARE_TIMEOUT_S", "START_TIMEOUT_S"),
    "review_s": ("READY_TIMEOUT_S",),
    "match_s": ("MATCH_TIMEOUT_S",),
    "clock_s": ("CLOCK_S",),
    "barrier_lead_s": ("BARRIER_LEAD_S",),
    "t0_wait_s": ("T0_WAIT_S",),
}
# environment -> option (legacy names first)
OPTION_ENV: dict = {
    "timing.slowdown": ("RO_SLOWDOWN", "RCB_SLOWDOWN"),
    "practice.access": ("DEVWORLD_ACCESS",),
    "review.source": ("RO_READY_FROM_SHELL",),
    "timing.t0": ("RO_T0",),
    "final_program": ("RO_FINAL_PROGRAM",),
    "act.limits": ("RO_ACT_LIMITS",),
}
LEGACY_ENV = {**{n: f"options.{k}" for k, ns in OPTION_ENV.items() for n in ns},
              **{n: f"timing.{k}" for k, ns in TIMING_ENV.items() for n in ns}}
# deployment settings (no task option; read here so that core reads no environment name elsewhere)
RUNTIME_ENV: dict = {"act_rule": ("RCB_ACT_RULE", "per_response"), "devgate": ("RO_DEVWORLD_GATE", None)}
# what each protocol reads: an environment value outside it is not an override (e.g. CLOCK_S in a realtime task)
RELEVANT: dict = {
    "realtime": {"timing.prepare_s", "timing.review_s", "timing.match_s", "timing.barrier_lead_s",
                 "timing.t0_wait_s", *(f"options.{k}" for k in OPTIONS)},
    "turn": {"timing.prepare_s", "timing.match_s", "timing.clock_s", "timing.t0_wait_s",
             *(f"options.{k}" for k in OPTIONS if k != "timing.slowdown")},
}
REQUEST_LIMIT_KEYS = ("rate_per_s", "open_requests")


@dataclass(frozen=True)
class TaskSpec:
    """A task's options as the core uses them. `options` has every key of OPTIONS; `timing` every key of
    TIMING_DEFAULTS; `overrides` = {"options.<key>" | "timing.<key>": the value used} where the environment changed
    the file's value; `runtime` = deployment settings (act_rule, devgate); `data` = the file as read ({} without
    one); `path` = the file read (None without one)."""
    id: str | None
    sha256: str | None
    options: dict
    timing: dict
    overrides: dict
    runtime: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)
    path: str | None = None

    @property
    def protocol(self) -> str | None:
        """"realtime" / "turn" from the file's protocol id, None without a file."""
        p = str(self.data.get("protocol") or "")
        return "turn" if "turn" in p else "realtime" if p else None

    def record(self) -> dict:
        """final.json `taskspec`: {"id", "sha256", "options", "overrides"} (+ variant_of / arm when present)."""
        out = {"id": self.id, "sha256": self.sha256, "options": dict(self.options), "overrides": dict(self.overrides)}
        for k in ("variant_of", "arm"):
            if self.data.get(k):
                out[k] = self.data[k]
        return out


# ---------------------------------------------------------------------------------------------------- reading
_lock = threading.Lock()
_files: dict = {}                       # path -> (data, sha256) or None (no file)


def default_path(environ=os.environ) -> Path:
    p = environ.get("RO_TASKSPEC")
    return Path(p) if p else ROOT.parent / "taskspec.json"


def reset():
    """Forget the parsed files (tests that write another taskspec.json)."""
    with _lock:
        _files.clear()


def _read(path: Path):
    key = str(path)
    with _lock:
        if key in _files:
            return _files[key]
    got = None
    if path.is_file():
        raw = path.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: a TaskSpec is a JSON object")
        if data.get("schema") != SCHEMA:
            raise ValueError(f"{path}: schema must be {SCHEMA!r}, not {data.get('schema')!r}")
        got = (data, hashlib.sha256(raw).hexdigest())
    with _lock:
        _files[key] = got
    return got


def load(environ=os.environ) -> TaskSpec:
    """The task's TaskSpec: taskspec.json (default_path), then the legacy environment variables. Raises ValueError on
    a value outside an option's choices (a broken task must not start)."""
    path = default_path(environ)
    got = _read(path)
    data, sha = got if got else ({}, None)
    have = got is not None
    options = dict(DEFAULTS)
    if not have:                                     # no file: the behaviour before core 0.3.0 (module text)
        options["timing.t0"] = "service_start"
        options["review.source"] = "seat"
    for k, v in (data.get("options") or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f"unknown TaskSpec option {k!r}; the options are {list(OPTIONS)}")
        options[k] = check_option(k, v)
    timing = dict(TIMING_DEFAULTS)
    for k, v in (data.get("timing") or {}).items():
        if k in timing:
            timing[k] = _seconds(k, v)
    proto = "turn" if "turn" in str(data.get("protocol") or "") else "realtime"
    relevant = RELEVANT[proto]
    overrides: dict = {}
    for k, names in OPTION_ENV.items():
        raw = _first(environ, names)
        if raw is None:
            continue
        v = _option_env(k, raw)
        if have and v != options[k] and f"options.{k}" in relevant:
            overrides[f"options.{k}"] = v
        options[k] = v
    for k, names in TIMING_ENV.items():
        raw = _first(environ, names)
        if raw is None:
            continue
        v = _seconds(k, raw)
        if have and v != timing[k] and f"timing.{k}" in relevant:
            overrides[f"timing.{k}"] = v
        timing[k] = v
    runtime = {k: environ.get(name) or default for k, (name, default) in RUNTIME_ENV.items()}
    return TaskSpec(id=data.get("id"), sha256=sha, options=options, timing=timing, overrides=overrides,
                    runtime=runtime, data=data, path=str(path) if have else None)


def check_option(key: str, value):
    """A TaskSpec option's value, checked (ValueError otherwise); legacy names read as the new ones."""
    value = LEGACY_VALUES.get((key, value), value) if isinstance(value, str) else value
    if key in CHOICES:
        if value not in CHOICES[key]:
            raise ValueError(f"TaskSpec option {key} must be one of {CHOICES[key]}, not {value!r}")
        return value
    if key == "timing.slowdown":
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"TaskSpec option timing.slowdown must be a positive number, not {value!r}")
        return float(value)
    if key == "act.limits":
        if value == "derived":
            return value
        if (isinstance(value, dict) and set(value) == set(REQUEST_LIMIT_KEYS)
                and all(isinstance(value[x], int) and not isinstance(value[x], bool) and value[x] > 0
                        for x in REQUEST_LIMIT_KEYS)):
            return {x: int(value[x]) for x in REQUEST_LIMIT_KEYS}
        raise ValueError('TaskSpec option act.limits must be "derived" or {"rate_per_s": N, "open_requests": N} '
                         f"(positive integers), not {value!r}")
    raise ValueError(f"unknown TaskSpec option {key!r}")


def _first(environ, names):
    for n in names:
        v = environ.get(n)
        if v not in (None, ""):
            return v
    return None


def _option_env(key, raw: str):
    if key == "review.source":                       # RO_READY_FROM_SHELL: 1 = shell, anything else = seat
        return "shell" if raw.strip() == "1" else "seat"
    if key == "timing.slowdown":
        return check_option(key, float(raw))
    if key == "act.limits":
        raw = raw.strip()
        return check_option(key, raw if raw == "derived" else json.loads(raw))
    return check_option(key, raw.strip())


def _seconds(key, v):
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"TaskSpec timing {key} must be a number of seconds, not {v!r}") from None
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"TaskSpec timing {key} must be a finite number >= 0, not {v!r}")
    return x


REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")      # the act request id (core/acts.py), here for the tools


__all__ = ["TaskSpec", "load", "reset", "check_option", "default_path", "DEFAULTS", "OPTIONS", "CHOICES",
           "TIMING_DEFAULTS", "LEGACY_ENV", "SCHEMA"]
