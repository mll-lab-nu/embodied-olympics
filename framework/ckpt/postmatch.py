"""The post-match step (decided 10-24; review-notes/screening/packaging_ab_1024_zh.md): asking for a runnable final
program during the match changed how the agents played, so the instructions ask for nothing during the match (only
the sentence that every deployed program is saved and may be rerun offline). After the final whistle the world's
replies carry the TaskSpec's request (core 0.4.9, option final_program = post_match, deliverables.post_match): write
controller.toml (entry, cwd, deps: the program's own files and the packages it needs, env) for the program fielded
last, within window_s (inside the grace period the seats live after the match) and about token_budget output tokens.

After the Run is judged, the platform (the Runner, Runner option post_match_check) checks it per model seat:
    submission   the seat's collected /app/output/controller.toml: submitted (written after the whistle or kept from
                 the match: `written`) | invalid (unreadable, no entry) | missing (an agent that had already exited, or
                 one that did not answer)
    playable     replay.playable with that declaration over the match's last snapshot (its files restored, nothing
                 installed): joined and >= PLAYABLE_ACTS acts applied
    fallback     when the submission is missing, invalid or not playable: replay.playable with any controller.toml
                 ignored, i.e. the program process of the seat's last deploy row (#361), and that is recorded too
The result never touches the match: it is written after verdict.json, to controllers/postmatch.json (one record per
seat) and the seat's `post_match` in controllers/summary.json, outside the Run's evidence. Also recorded: whether the
harness was still running at the final whistle (`harness_at_end`), how the request reached the agent (`asked`:
in_session | woken | never) and the model calls after it (`usage_after_end`).

Where the check runs (Runner option post_match_check, else $EO_POST_MATCH_CHECK, else default_mode()): inline when
the match ran on this machine; record when a batch scheduler or a remote host ran it (the submission and the harness
record are written, `checked` false). The deferred checks then run later, in one batch, where the matches ran:
    eo post-match RUNS_DIR_OR_RUN [...] [--backend apptainer --site SITE.toml --scheduler slurm] [--list]
(every Run with an unchecked seat; or one Run: eo replay-controller RUN --seat S --post-match ...).

The wake hook: a seat adapter that re-wakes an exited harness (the review-window wake) treats the world's
`post_match` as a full-time wake point: it reads the request from the over state (text = the prompt, left_s = the
wall that is left, file, token_budget) and records the wake in /logs/agent/harness_wakes.jsonl with why = full_time;
this module then counts that agent as asked (`woken`), not as gone.

    settings(task) -> dict | None              the Task's post-match step (None: off)
    submission(run_dir, seat, file) -> dict
    diagnosis(run_dir, seat, file, end) -> dict   a persistent seat's DIAGNOSIS.md (mechanism B, record only)
    check(run_dir, seat, task=None, play=None, run_check=True, **kw) -> dict
    run(run_dir, seats, task, ...) -> dict     every model seat; writes controllers/postmatch.json
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from framework.run import canon

from . import link

SCHEMA = "eo-postmatch/1"
FILE = "postmatch.json"
DEFAULT_FILE = "/app/output/controller.toml"
MAX_BYTES = 64 << 10                     # a declaration, not a program: larger files are refused as invalid


def default_mode(backend) -> str:
    """The Runner's default post_match_check: inline when the match ran on this machine (backend.executes_here()),
    record when a batch scheduler or a remote host ran it: there each playable check is another scheduler job (7-19
    cores for a few minutes) and the Run would wait in the queue for it (pmpilot 10-25: 160-320 s, up to 1900 s on a
    busy cluster). The deferred checks run later with `eo post-match RUNS...` (pending(), run())."""
    try:
        here = bool(backend.executes_here())
    except Exception:  # noqa: BLE001  (a backend without the method runs here)
        here = True
    return "inline" if here else "record"


def pending(paths) -> list:
    """[(run_dir, [seat, ...])]: the Runs under `paths` (Run directories or directories holding them) whose
    controllers/postmatch.json has seats recorded but not checked (post_match_check = record)."""
    out, seen = [], set()
    for p in paths:
        p = Path(p)
        own = p / "controllers" / FILE
        files = [own] if own.is_file() else sorted(p.glob(f"**/controllers/{FILE}"))
        for f in files:
            rd = f.parent.parent.resolve()
            if rd in seen:
                continue
            seen.add(rd)
            d = canon.read_json(f, {}) or {}
            seats = [s for s, r in (d.get("seats") or {}).items() if isinstance(r, dict) and r.get("checked") is False]
            if seats:
                out.append((rd, seats))
    return out


def settings(task) -> dict | None:
    """The Task's post-match step from its TaskSpec (eo-taskspec/1 deliverables): {file, window_s, token_budget};
    None when the option final_program is not post_match (or the Task has no such TaskSpec)."""
    ts = getattr(task, "taskspec", None) if not isinstance(task, dict) else task
    d = ((ts or {}).get("deliverables") or {}) if isinstance(ts, dict) else {}
    if d.get("final_program") != "post_match":
        return None
    pm = d.get("post_match") or {}
    return {"file": str(pm.get("file") or DEFAULT_FILE), "window_s": pm.get("window_s"),
            "token_budget": pm.get("token_budget"), "diagnosis_file": pm.get("diagnosis_file")}


def _local(run_dir: Path, seat: str, file: str) -> Path:
    """Where the collected seat output keeps a seat path (run_dir/seats/<seat>/output = the seat's /app/output)."""
    rel = file[len("/app/output/"):] if file.startswith("/app/output/") else file.rsplit("/", 1)[-1]
    return Path(run_dir) / "seats" / seat / "output" / rel


def _first_seen(run_dir: Path, seat: str, file: str, sha: str) -> tuple:
    """(n, t, is_first_row) of the first controller snapshot of the seat that holds `file` with this content; (None,
    None, False) when none does (written after the last snapshot)."""
    ctl = Path(run_dir) / "controllers" / seat
    rows = link.rows_of(ctl)
    for i, r in enumerate(rows):
        hit = ((link.manifest(ctl, r["n"]) or {}).get("files") or {}).get(file)
        if hit and hit[0] == sha:
            return r["n"], r.get("t"), i == 0
    return None, None, False


def written_when(run_dir: Path, seat: str, file: str, sha: str, end: float | None) -> str:
    """post_match | during_match | carried: when the seat's file got this content. The snapshotter takes a snapshot
    whenever a program / config file changes (also during the post-match window), so the first snapshot holding it
    tells: none, or one taken at or after the final whistle -> post_match; the seat's first snapshot (its carried
    state in a persistent line) -> carried; else during_match."""
    n, t, first = _first_seen(run_dir, seat, file, sha)
    if n is None or (t is not None and end is not None and float(t) >= end):
        return "post_match"
    return "carried" if first else "during_match"


def submission(run_dir: Path, seat: str, file: str = DEFAULT_FILE) -> dict:
    """The seat's controller.toml as collected after the post-match window: {status: submitted | invalid | missing,
    path, sha256, entry, cwd, deps, env, written: post_match | during_match | carried (unchanged since the match
    started: a persistent line's earlier match), error}."""
    p = _local(run_dir, seat, file)
    out = {"path": file}
    if not p.is_file():
        return {**out, "status": "missing"}
    raw = p.read_bytes()
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    out["written"] = written_when(run_dir, seat, file, out["sha256"], end_time(run_dir))
    if len(raw) > MAX_BYTES:
        return {**out, "status": "invalid", "error": f"{len(raw)} bytes (at most {MAX_BYTES})"}
    try:
        import tomllib  # noqa: PLC0415
        d = tomllib.loads(raw.decode())
    except Exception as e:  # noqa: BLE001
        return {**out, "status": "invalid", "error": f"{type(e).__name__}: {e}"[:300]}
    entry = d.get("entry")
    if isinstance(entry, list):
        entry = [str(a) for a in entry] or None
    elif not (isinstance(entry, str) and entry.strip()):
        entry = None
    deps = d.get("deps")
    out.update(entry=entry, cwd=d.get("cwd") if isinstance(d.get("cwd"), str) else None,
               deps=deps if isinstance(deps, (str, list)) else None,
               env={str(k): str(v) for k, v in d["env"].items()} if isinstance(d.get("env"), dict) else None)
    if entry is None:
        return {**out, "status": "invalid", "error": "no entry (the command that starts the program)"}
    return {**out, "status": "submitted"}


def diagnosis(run_dir: Path, seat: str, file: str, end: float | None) -> dict:
    """A persistent seat's match diagnosis (PERSISTIMPL 11-02, mechanism B: deliverables.post_match.diagnosis_file),
    as collected after the post-match window: {path, status: written | missing, bytes, sha256, written: post_match |
    during_match | carried (the line's earlier file, unchanged)}. A record only: it never touches the match, the
    fielded program or the playable check; the file reaches the next match with the carried workspace."""
    p = _local(run_dir, seat, file)
    if not p.is_file():
        return {"path": file, "status": "missing"}
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    return {"path": file, "status": "written", "bytes": len(raw), "sha256": sha,
            "written": written_when(run_dir, seat, file, sha, end)}


def declaration(sub: dict) -> dict:
    """A submission as replay's declaration ({path, entry, cwd, deps, env}: what link.declared gives)."""
    return {k: sub.get(k) for k in ("path", "entry", "cwd", "deps", "env")}


def _events(run_dir: Path) -> list:
    out = []
    f = Path(run_dir) / "platform" / "events.jsonl"
    try:
        for line in f.read_text(errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return out


def end_time(run_dir: Path) -> float | None:
    """The final whistle: the world's episode `end` row (its ts), else the backend's match_end event."""
    w = Path(run_dir) / "world"
    for name in ("episode.jsonl", "episode.jsonl.gz"):
        f = w / name
        if not f.is_file():
            continue
        try:
            opener = gzip.open if name.endswith(".gz") else open
            with opener(f, "rt", errors="replace") as fh:
                ts = None
                for line in fh:
                    if '"ev": "end"' in line or '"ev":"end"' in line:
                        try:
                            ts = json.loads(line).get("ts")
                        except ValueError:
                            continue
                if ts is not None:
                    return float(ts)
        except OSError:
            continue
    for e in _events(run_dir):
        if e.get("ev") == "match_end" and e.get("t") is not None:
            return float(e["t"])
    return None


def harness_at_end(run_dir: Path, seat: str, end: float | None) -> str | None:
    """running | exited | None (unknown): whether the seat's harness was still running at the final whistle (the
    backend's harness_exit events). An agent whose harness had exited never saw the request."""
    if end is None:
        return None
    ex = [e for e in _events(run_dir) if e.get("ev") == "harness_exit" and e.get("seat") == seat and e.get("t")]
    if any(float(e["t"]) <= end for e in ex):
        return "exited"
    return "running"


WAKES = "harness_wakes.jsonl"          # a seat adapter's wake record (seats/<seat>/agent/): one row per wake


def woken_at_full_time(run_dir: Path, seat: str) -> dict | None:
    """The seat's full-time wake, when its adapter re-woke an exited harness for the post-match request (a row with
    why = full_time in /logs/agent/harness_wakes.jsonl, collected to seats/<seat>/agent/): {start, end, calls,
    stopped}; None when there was none."""
    f = Path(run_dir) / "seats" / seat / "agent" / WAKES
    try:
        lines = f.read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("why") == "full_time":
            return {k: r.get(k) for k in ("start", "end", "calls", "stopped")}
    return None


def asked(at_end: str | None, wake: dict | None) -> str:
    """How the request reached the agent: in_session (its harness still ran at the whistle and reads the world's
    replies) | woken (its harness had exited; the adapter woke it at full time with the request) | never."""
    if wake:
        return "woken"
    return "never" if at_end == "exited" else "in_session"


def usage_after_end(run_dir: Path, seat: str, end: float | None) -> dict | None:
    """The seat's model calls that started after the final whistle (world/think_calls_<seat>.jsonl): calls, output
    tokens and, when the meter recorded them, input tokens."""
    f = Path(run_dir) / "world" / f"think_calls_{seat}.jsonl"
    if end is None or not f.is_file():
        return None
    calls = out_tok = in_tok = 0
    seen_in = False
    for line in f.read_text(errors="replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not r.get("model_call") or float(r.get("t0") or 0) < end:
            continue
        calls += 1
        out_tok += int(r.get("output_tokens") or 0)
        for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            if r.get(k) is not None:
                seen_in = True
                in_tok += int(r[k] or 0)
    out = {"calls": calls, "output_tokens": out_tok}
    if seen_in:
        out["input_tokens"] = in_tok
    return out


def _short(row: dict) -> dict:
    return {k: row.get(k) for k in ("playable", "reason", "why_not", "launch", "snapshot", "deploy", "argv")}


def check(run_dir: Path, seat: str, task=None, play=None, run_check: bool = True, log=None, **kw) -> dict:
    """One seat's post-match record (see the module text). play: the playable check (default replay.playable; tests
    give their own); run_check False: only the submission (no replay match)."""
    from . import replay  # noqa: PLC0415
    run_dir = Path(run_dir)
    st = settings(task) if task is not None else None
    file = (st or {}).get("file") or DEFAULT_FILE
    end = end_time(run_dir)
    sub = submission(run_dir, seat, file)
    at_end = harness_at_end(run_dir, seat, end)
    wake = woken_at_full_time(run_dir, seat)
    how = asked(at_end, wake)
    if how == "never" and sub["status"] != "missing" and sub.get("written") != "post_match":
        # never asked (its harness had exited before the whistle, nobody woke it): no submission; the file is noted
        sub = {"path": file, "status": "missing", "why": "the harness had exited before the final whistle",
               "file_from_the_match": {k: sub.get(k) for k in ("sha256", "written", "entry")}}
    rec = {"seat": seat, "submitted": sub["status"], "controller_toml": sub, "affects_result": False,
           "harness_at_end": at_end, "asked": how, "wake": wake,
           "usage_after_end": usage_after_end(run_dir, seat, end),
           "window_s": (st or {}).get("window_s"), "token_budget": (st or {}).get("token_budget"),
           "playable": None, "reason": None, "fallback": None}
    if (st or {}).get("diagnosis_file"):
        rec["diagnosis"] = diagnosis(run_dir, seat, st["diagnosis_file"], end)
    if not run_check:
        rec["checked"] = False
        return rec
    rec["checked"] = True
    play = play or replay.playable
    if not (Path(run_dir) / "controllers" / seat / "index.jsonl").is_file():
        rec.update(playable="no", reason="no_snapshots", fallback={"used": False, "why": "no controller snapshots"})
        return rec
    if sub["status"] == "submitted":
        try:
            row = play(run_dir, seat, declare=declaration(sub), log=log, **kw)
        except Exception as e:  # noqa: BLE001  (a diagnostic: never raises into the Runner)
            row = {"playable": "no", "reason": "error", "why_not": f"{type(e).__name__}: {e}"[:300]}
        rec.update(playable=row.get("playable"), reason=row.get("reason"), check=_short(row))
        if row.get("playable") == "yes":
            rec["fallback"] = {"used": False}
            return rec
        why = "not_playable"
    else:
        rec.update(playable="no", reason=sub["status"])
        why = sub["status"]
    try:
        fb = play(run_dir, seat, declare=False, log=log, **kw)
    except Exception as e:  # noqa: BLE001
        fb = {"playable": "no", "reason": "error", "why_not": f"{type(e).__name__}: {e}"[:300]}
    rec["fallback"] = {"used": True, "why": why, "source": "last_deploy", **_short(fb)}
    return rec


def run(run_dir: Path, seats, task, play=None, run_check: bool = True, log=None, **kw) -> dict:
    """The post-match record of every given seat -> controllers/postmatch.json, and each seat's `post_match` in
    controllers/summary.json. Never raises."""
    run_dir = Path(run_dir)
    out = {"schema": SCHEMA, "settings": settings(task), "seats": {}}
    for s in seats:
        try:
            out["seats"][s] = check(run_dir, s, task, play=play, run_check=run_check, log=log, **kw)
        except Exception as e:  # noqa: BLE001
            out["seats"][s] = {"seat": s, "error": f"{type(e).__name__}: {e}"[:300], "affects_result": False}
    ctl = run_dir / "controllers"
    ctl.mkdir(parents=True, exist_ok=True)
    canon.write_json(ctl / FILE, out)
    summ = canon.read_json(ctl / "summary.json", {}) or {}
    if summ.get("seats"):
        for s, r in out["seats"].items():
            if s in summ["seats"]:
                summ["seats"][s]["post_match"] = {k: r.get(k) for k in ("submitted", "playable", "reason")} | {
                    "fallback": (r.get("fallback") or {}).get("used"),
                    "fallback_playable": (r.get("fallback") or {}).get("playable")}
        canon.write_json(ctl / "summary.json", summ)
    return out


__all__ = ["settings", "submission", "check", "run", "end_time", "default_mode", "pending", "SCHEMA", "FILE"]
