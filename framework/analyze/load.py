"""Read a sealed Run directory into one RunData (no judging, no network; credential files are never opened)."""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# the world's high-volume rows: counted, not kept (an episode can hold millions of them)
HEAVY = {"observe", "act_received", "cmd", "effect", "slow_step", "reply_images", "broadcast", "frame", "render"}
_EV = re.compile(r'\{"ev":\s*"([^"]+)"')
# a file whose name suggests a credential is never opened (.env, auth / credential / token / secret / key files)
SECRET_NAME = re.compile(r"(^\.|env|auth|cred|token|secret|passw|\bkey|apikey)", re.I)
HARNESS_SUFFIXES = (".txt", ".jsonl", ".log")
HARNESS_MAX_BYTES = 256 * 1024 * 1024


class RunDirError(Exception):
    pass


@dataclass
class RunData:
    path: Path
    run: dict
    verdict: dict
    fixture: dict
    final: dict
    taskspec: dict
    header: dict
    rows: list                                   # every non-heavy episode row, in file order
    counts: Counter                              # rows per `ev`, heavy ones included
    calls: dict = field(default_factory=dict)    # seat -> proxy call records (think_calls)
    usage: dict = field(default_factory=dict)    # seat -> proxy usage summary (think_usage)
    harness: dict = field(default_factory=dict)  # seat -> what the seat's agent logs say (generic keys only)
    wakes: dict = field(default_factory=dict)    # seat -> the re-wake records (agent/harness_wakes.jsonl, wake.py)
    exits: dict = field(default_factory=dict)    # seat -> every harness exit the adapter noted (harness_exits.jsonl)
    stamped: dict = field(default_factory=dict)  # seat -> [(epoch, in, cached, out)] per model response (harness logs)
    outputs: dict = field(default_factory=dict)  # seat -> files in seats/<seat>/output (names and sizes)
    attempts: list = field(default_factory=list)  # the fixture's other attempts: [{run, valid, faults}]
    crashes: list = field(default_factory=list)   # crash artefacts left out of the collect: [{path, bytes, kind, seat}]

    @property
    def seats(self) -> list:
        s = self.fixture.get("seats") or {}
        if isinstance(s, dict) and s:
            return list(s)
        return list((self.header.get("cfg") or {}).get("seats") or [])

    def entry(self, seat) -> str:
        ref = (self.fixture.get("seats") or {}).get(seat)
        return str(ref.get("entry") if isinstance(ref, dict) else ref or "?")


def _json(p: Path) -> dict:
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def resolve(ref: str) -> Path:
    """A Run directory from a path (a Run directory, or a fixture directory: its last attempt) or a Run ID under
    $EO_RUNS_DIR / the Runner's runs root."""
    p = Path(ref)
    if (p / "run.json").is_file():
        return p
    if p.is_dir():
        runs = sorted((d for d in p.glob("run-*") if (d / "run.json").is_file()),
                      key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else 0)
        if runs:
            return runs[-1]
    try:
        from framework.run import runner  # noqa: PLC0415
        fx, _, n = ref.partition("/run-")
        q = runner.runs_root() / fx / f"run-{n or 1}"
        if (q / "run.json").is_file():
            return q
    except Exception:  # noqa: BLE001
        pass
    raise RunDirError(f"no Run at {ref} (expected a directory holding run.json)")


def _episode(path: Path):
    rows, counts, header = [], Counter(), {}
    turn = False
    if not path.is_file():
        return rows, counts, header
    with path.open(errors="replace") as fh:
        for line in fh:
            m = _EV.match(line)
            ev = m.group(1) if m else None
            if ev in HEAVY and not (turn and ev == "cmd"):
                counts[ev] += 1
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict):
                continue
            ev = r.get("ev")
            counts[ev] += 1
            if ev in HEAVY and ev == "cmd":
                r = {k: r.get(k) for k in ("ev", "ts", "wall", "seat", "k")}   # turn-based reviews need the cmds
            if ev == "header" and not header:
                header = r
                turn = r.get("protocol") == "turn"
            rows.append(r)
    return rows, counts, header


def _calls(path: Path) -> list:
    out = []
    if not path.is_file():
        return out
    with path.open(errors="replace") as fh:
        for line in fh:
            try:
                c = json.loads(line)
            except ValueError:
                continue
            if isinstance(c, dict):
                c.pop("excerpt", None)
                out.append(c)
    return out


def _harness(agent_dir: Path) -> dict:
    """Generic facts from the seat's agent logs (JSON lines): per-response usage of `assistant` messages (joined to
    the proxy's response_id), rate-limit utilization readings, end-of-turn usage totals, context compactions."""
    out = {"responses": {}, "limits": [], "totals": [], "compactions": 0, "files": [], "resume": None}
    if not agent_dir.is_dir():
        return out
    rj = agent_dir / "resume.json"
    if rj.is_file():
        r = _json(rj)
        out["resume"] = {"resumed": r.get("resumed"), "policy": r.get("policy")}
    for f in sorted(agent_dir.iterdir()):
        if not f.is_file() or SECRET_NAME.search(f.name) or f.suffix not in HARNESS_SUFFIXES:
            continue
        try:
            if f.stat().st_size > HARNESS_MAX_BYTES:
                continue
        except OSError:
            continue
        used = False
        with f.open(errors="replace") as fh:
            for line in fh:
                if not line.startswith("{"):
                    continue
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(o, dict):
                    continue
                t = o.get("type")
                msg = o.get("message")
                if t == "assistant" and isinstance(msg, dict) and isinstance(msg.get("usage"), dict) and msg.get("id"):
                    u = msg["usage"]
                    tin = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens",
                                                           "cache_creation_input_tokens"))
                    out["responses"][msg["id"]] = {"in": tin, "out": int(u.get("output_tokens") or 0)}
                    used = True
                elif t == "rate_limit_event" and isinstance(o.get("rate_limit_info"), dict):
                    info = o["rate_limit_info"]
                    wins = info.get("unifiedWindows") if isinstance(info.get("unifiedWindows"), dict) else {}
                    for name, w in wins.items():
                        if isinstance(w, dict) and w.get("utilization") is not None:
                            out["limits"].append({"window": name, "utilization": w["utilization"]})
                    if not wins and info.get("utilization") is not None:
                        out["limits"].append({"window": info.get("rateLimitType"), "utilization": info["utilization"]})
                    used = True
                elif t in ("turn.completed", "result") and isinstance(o.get("usage"), dict):
                    out["totals"].append(o["usage"])
                    used = True
                elif t == "system" and o.get("subtype") == "compact_boundary":
                    out["compactions"] += 1
                    used = True
        if used:
            out["files"].append(f.name)
    return out


def _wakes(agent_dir: Path, name: str = "harness_wakes.jsonl") -> list:
    """The seat's re-wake records (players/harnesses/wake.py: harness_wakes.jsonl, one JSON line per wake), or
    another JSON-lines record of the adapter's (harness_exits.jsonl: every harness exit)."""
    f = agent_dir / name
    out = []
    if f.is_file():
        for line in f.read_text(errors="replace").splitlines():
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if isinstance(o, dict):
                out.append(o)
    return out


def _epoch(s) -> float | None:
    from datetime import datetime  # noqa: PLC0415
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _stamped(agent_dir: Path) -> list:
    """Timestamped usage per model response from the harnesses' session files under agent/sessions: rollout records
    (event_msg token_count: last_token_usage) and project transcripts (assistant messages' usage, once per id), as
    [(epoch, input incl. cached, cached, output)] in time order; the per-wake tokens when a wake has no own usage."""
    out, seen = [], set()
    root = agent_dir / "sessions"
    if not root.is_dir():
        return out
    for f in sorted(root.rglob("*.jsonl")):
        if SECRET_NAME.search(f.name):
            continue
        try:
            fh = f.open(errors="replace")
        except OSError:
            continue
        with fh:
            for line in fh:
                if '"token_count"' not in line and '"usage"' not in line:
                    continue
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                p, t = o.get("payload") or {}, _epoch(o.get("timestamp"))
                if t is None:
                    continue
                if o.get("type") == "event_msg" and p.get("type") == "token_count" and isinstance(p.get("info"), dict):
                    u = p["info"].get("last_token_usage") or {}
                    out.append((t, int(u.get("input_tokens") or 0), int(u.get("cached_input_tokens") or 0),
                                int(u.get("output_tokens") or 0)))
                m = o.get("message") if o.get("type") == "assistant" else None
                if isinstance(m, dict) and isinstance(m.get("usage"), dict) and m.get("id") not in seen:
                    seen.add(m.get("id"))
                    u = m["usage"]
                    cached = int(u.get("cache_read_input_tokens") or 0)
                    out.append((t, int(u.get("input_tokens") or 0) + cached + int(u.get("cache_creation_input_tokens")
                                                                                 or 0), cached,
                                int(u.get("output_tokens") or 0)))
    return sorted(out)


def _outputs(d: Path) -> list:
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.iterdir()):
        if f.is_file() and not SECRET_NAME.search(f.name):
            try:
                out.append({"name": f.name, "bytes": f.stat().st_size})
            except OSError:
                pass
    return out


def _attempts(run_dir: Path, me: str) -> list:
    out = []
    for d in sorted(run_dir.parent.glob("run-*"), key=lambda d: int(d.name.split("-")[-1])
                    if d.name.split("-")[-1].isdigit() else 0):
        if d == run_dir or not (d / "run.json").is_file():
            continue
        r, v = _json(d / "run.json"), _json(d / "verdict.json")
        out.append({"run": r.get("run_id") or d.name, "state": r.get("state"), "valid": v.get("valid"),
                    "faults": [f"{f.get('class')}:{f.get('code')}" for f in v.get("faults") or []],
                    "before": int(d.name.split("-")[-1]) < int(run_dir.name.split("-")[-1])
                    if d.name.split("-")[-1].isdigit() and run_dir.name.split("-")[-1].isdigit() else None})
    return out


def _legacy_trial(ref) -> Path | None:
    """A legacy trial directory (matchrun.json, ro-matchrun/1: the world's files under verifier/), itself or its one
    trial below a job directory."""
    p = Path(ref)
    if (p / "matchrun.json").is_file():
        return p
    if p.is_dir() and not (p / "run.json").is_file():
        trials = [d for d in p.iterdir() if d.is_dir() and (d / "matchrun.json").is_file()]
        if len(trials) == 1:
            return trials[0]
    return None


def _load_legacy(p: Path) -> RunData:
    m = _json(p / "matchrun.json")
    files = m.get("files") or {}
    final = _json(p / files.get("final", "verifier/final.json"))
    v_old = _json(p / files.get("verdict", "verifier/verdict.json"))
    seats = list(m.get("sides") or (m.get("agents") or {}))
    res = m.get("result") or {}
    w = res.get("winner")
    winner = w if w in seats else (None if w in (None, "", "draw") else "opponent")
    fail = (m.get("failure") or {}).get("class")
    valid = v_old.get("valid_trial", res.get("valid_trial"))
    verdict = {"valid": valid, "termination": res.get("status"), "winner": winner,
               "faults": [] if fail in (None, "none") else [{"class": fail, "code": (m.get("failure") or {})
                                                             .get("reason")}],
               "diagnostics": {"world_end": {"scores": final.get("scores")}}}
    fixture = {"seats": {s: {"entry": ((m.get("agents") or {}).get(s) or {}).get("id")} for s in seats},
               "seed": {"value": (m.get("seed") or {}).get("value")}, "continuity": "fresh",
               "task": {"key": (m.get("taskspec") or {}).get("id")}}
    rows, counts, header = _episode(p / files.get("episode", "verifier/episode.jsonl"))
    run = {"run_id": f"{(m.get('harbor') or {}).get('job') or m.get('id')} (legacy trial)", "state": "legacy",
           "timeline": {}, "sessions": {}}
    d = RunData(path=p, run=run, verdict=verdict, fixture=fixture, final=final, taskspec={}, header=header,
                rows=rows, counts=counts)
    for s in seats:
        d.harness[s] = _harness(p / "agents" / s)
    return d


def load(ref) -> RunData:
    legacy = _legacy_trial(ref)
    if legacy is not None:
        return _load_legacy(legacy)
    path = resolve(str(ref))
    run = _json(path / "run.json")
    if not run:
        raise RunDirError(f"{path}: run.json is not readable")
    fixture = _json(path / "fixture.json") or _json(path.parent / "fixture.json")
    rows, counts, header = _episode(path / "world" / "episode.jsonl")
    d = RunData(path=path, run=run, verdict=_json(path / "verdict.json"), fixture=fixture,
                final=_json(path / "world" / "final.json"), taskspec=_json(path / "task" / "taskspec.json"),
                header=header, rows=rows, counts=counts)
    for s in d.seats:
        d.calls[s] = _calls(path / "world" / f"think_calls_{s}.jsonl")
        d.usage[s] = _json(path / "world" / f"think_usage_{s}.json")
        d.harness[s] = _harness(path / "seats" / s / "agent")
        d.wakes[s] = _wakes(path / "seats" / s / "agent")
        d.exits[s] = _wakes(path / "seats" / s / "agent", "harness_exits.jsonl")
        if d.wakes[s]:
            d.stamped[s] = _stamped(path / "seats" / s / "agent")
        d.outputs[s] = _outputs(path / "seats" / s / "output")
    d.attempts = _attempts(path, run.get("run_id"))
    d.crashes = list(_json(path / "platform" / "crash_artifacts.json").get("excluded") or [])
    return d
