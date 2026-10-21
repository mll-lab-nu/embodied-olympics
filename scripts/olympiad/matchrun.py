#!/usr/bin/env python3
"""The MatchRun record of a match (fw-v1; framework_arch_zh.md "版本与身份", review-notes/handoff/fw_code_design_zh.md
"MatchRun 清单"): what this match was played with (TaskSpec, each seat's AgentEntry, seed, seats and first, host,
resource pools, Harbor job and trial, the start barrier t0), how it ended, and the failure class with the Harbor
layer's failures merged in. The run scripts call it when they exit (v02_run.sh matchrun_at_exit), also after a failed
Harbor run, so every attempt leaves one; it only reads files and writes jobs/<job>/<trial>/matchrun.json (or
jobs/<job>/matchrun.json when Harbor made no trial).

    python3 scripts/olympiad/matchrun.py --job-dir jobs/JOB --task TASK_DIR --seat A=opus [--seat B=astra ...]
        [--seed-tag 48213|h7] [--harbor-pin PIN] [--rerun-of MR_ID] [--rerun-reason TEXT] [--first A] [--print]
        [--no-harbor]      (a match without Harbor, e.g. tools/conformance.py's: no Harbor layer to merge)

    {"schema": "ro-matchrun/1", "id": "mr-<12 hex>",
     "taskspec": {"id", "sha256", "variant_of", "options", "overrides"} | null (a task without taskspec.json: tasks/STALE),
     "agents": {seat: {"id", "model", "harness", "harness_version", "config_version", "entry_sha256", "adapter"}},
     "sides": {seat: side}, "first": seat, "seed": {"kind": "hidden", "index", "commitment", "cell"} |
     {"kind": "plain", "value", "cell"}, "level", "host", "pool": {seat | "sim": {"cpus", "gpu"}},
     "harbor": {"job", "trial", "pin"}, "t0": final.json t0 | null, "rerun_of", "rerun_reason",
     "result": {"status", "reason", "winner", "valid_trial", "sides": side_records}, "failure": {"class", "reason",
     "evidence"},
     "seats": {seat: {"side", "status": final.json seat_status, "harbor_exception",
                      "session_ended_before_match_end_s"}},
     (one per-side result, result.sides: every side void when the match is void; FWINT2 10-20 dropped the second one,
     side_outcome, which a void two-side match could still read as a win),
     "files": {"final", "episode", "reward", "verdict", "snapshots", "audit"}}

id = "mr-" + sha256(taskspec sha256 | each seat's entry_sha256 in seat order | the seed's index or commitment (a plain
seed: its value) | first | the Harbor trial name)[:12]. A hidden seed is recorded by its index and commitment only (the
seed and its salt never: this script reads neither RCB_SEED nor DUEL_SEED nor RCB_SEED_SALT).

Failure classes (verdict.json of the verifier, core 0.3.0; for a task without one, the reward's flags): agent,
infrastructure, external_provider, none. The Harbor layer adds infrastructure: the environment did not start, an
agent's setup failed or timed out, the verifier timed out or wrote no reward. scripts/olympiad/run_round.py reruns a
match only for infrastructure and external_provider (RO_RERUN_OF / RO_RERUN_REASON: the new MatchRun points to the old).
Standard library only; python >= 3.10 (players.py reads players.toml without tomllib there).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "players"))
import players as player_list  # noqa: E402  (players/players.toml: the AgentEntry)

SCHEMA = "ro-matchrun/1"
INFRA_EXCEPTIONS = ("EnvironmentStartTimeoutError", "AgentSetupTimeoutError", "VerifierTimeoutError")
AGENT_EXCEPTIONS = ("AgentTimeoutError",)            # the agent's own session budget: the match decides, not a failure
FILES = {"final": "verifier/final.json", "episode": "verifier/episode.jsonl", "reward": "verifier/reward.json",
         "verdict": "verifier/verdict.json", "snapshots": "snapshots/", "audit": "audit/"}


EARLY_S = 60.0          # a seat's session that ended this long before the match: recorded in seats.<seat>


def parse_ts(v) -> float | None:
    """Harbor's ISO time (2026-10-20T06:52:04.397974Z) as epoch seconds, or None."""
    if not v:
        return None
    from datetime import datetime, timezone  # noqa: PLC0415
    try:
        return datetime.strptime(str(v).rstrip("Z")[:26], "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        try:
            return datetime.strptime(str(v).rstrip("Z")[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            return None


def match_end_ts(trial: Path) -> float | None:
    """The epoch of the episode's `end` row (the match ended), or None."""
    p = trial / FILES["episode"]
    try:
        with p.open() as f:
            for line in f:
                if '"ev": "end"' in line:
                    return float(json.loads(line).get("ts"))
    except (OSError, ValueError, TypeError):
        return None
    return None


def load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def taskspec_of(task: Path, final: dict | None) -> dict | None:
    """The TaskSpec record: the task's environment/sim/taskspec.json (its sha256 over the file's bytes) with the
    overrides final.json reports (core/taskspec.py); None for a task without one (generated before fw-v1)."""
    f = task / "environment" / "sim" / "taskspec.json"
    if not f.is_file():
        return None
    raw = f.read_bytes()
    spec = json.loads(raw)
    rec = (final or {}).get("taskspec") or {}
    return {"id": spec.get("id"), "sha256": hashlib.sha256(raw).hexdigest(), "variant_of": spec.get("variant_of"),
            "options": spec.get("options") or {}, "overrides": rec.get("overrides") or {}}


def seed_of(final: dict | None, seed_tag: str, fmt: str | None, level) -> dict:
    """The match's seed: a hidden one by its index and commitment (final.json seed_proof), a plain one by its value;
    the cell is the format (and level) the seed belongs to (the hidden seed set's cells: "duel", "match/L1")."""
    cell = f"{fmt}/L{level}" if fmt and level not in (None, "", -1) else fmt
    proof = (final or {}).get("seed_proof")
    if proof:
        return {"kind": "hidden", "index": proof.get("index"), "commitment": proof.get("commitment"), "cell": cell}
    m = re.fullmatch(r"h(\d+)", seed_tag or "")
    if m:                                    # a hidden seed without a final.json: its index only
        return {"kind": "hidden", "index": int(m.group(1)), "commitment": None, "cell": cell}
    value = (final or {}).get("seed")
    if value is None and re.fullmatch(r"-?\d+", seed_tag or ""):
        value = int(seed_tag)
    return {"kind": "plain", "value": value, "cell": cell}


def pool_of(job_dir: Path) -> dict:
    """jobs/<job>.pool (v02_run.sh pool_alloc_job): RCB_SIM_CPUS, RCB_POOL_CPUS_<seat>, RCB_POOL_GPU_<seat>."""
    f = job_dir.parent / (job_dir.name + ".pool")
    out: dict = {}
    if not f.is_file():
        return out
    for line in f.read_text().splitlines():
        k, _, v = line.partition("=")
        if k == "RCB_SIM_CPUS":
            out.setdefault("sim", {})["cpus"] = v
        elif k.startswith("RCB_POOL_CPUS_"):
            out.setdefault(k[len("RCB_POOL_CPUS_"):], {"gpu": None})["cpus"] = v
        elif k.startswith("RCB_POOL_GPU_"):
            out.setdefault(k[len("RCB_POOL_GPU_"):], {})["gpu"] = v
    return out


def legacy_failure(reward: dict, final: dict | None) -> dict:
    """The failure class of a task without verdict.json (core before 0.3.0), from the reward's numbers."""
    reason = str((final or {}).get("reason") or "")
    if reward.get("valid_trial") == 1:
        agent = reason in ("no_show", "ready_timeout", "clock", "abandoned") or reward.get("no_show") or \
            reward.get("abandoned")
        return {"class": "agent" if agent else "none", "reason": (reason or None) if agent else None,
                "evidence": ["reward.json"]}
    if reward.get("proxy_error"):
        return {"class": "external_provider", "reason": "proxy_error", "evidence": ["reward.json proxy_error"]}
    flags = [k for k in ("sim_error", "replay_error", "meter_error", "grader_error", "missing_log", "timing_invalid")
             if reward.get(k)]
    if flags:
        return {"class": "infrastructure", "reason": ",".join(flags), "evidence": [f"reward.json {k}" for k in flags]}
    if reason == "collected":
        return {"class": "none", "reason": "unfinished", "evidence": ["final.json reason collected"]}
    return {"class": "infrastructure", "reason": reason or "invalid trial", "evidence": ["reward.json valid_trial 0"]}


def harbor_failure(result: dict | None, trial: Path) -> dict | None:
    """The Harbor layer's failure of a trial, or None: the environment did not start, an agent's setup failed or timed
    out, the verifier timed out or wrote no reward (all infrastructure; an agent's own session timeout is not one)."""
    if result is None:
        return {"class": "infrastructure", "reason": "no Harbor result (the trial did not finish)",
                "evidence": [f"{trial.name}/result.json missing"]}
    ev = []
    exc = (result.get("exception_info") or {})
    if exc and exc.get("exception_type") not in AGENT_EXCEPTIONS:
        ev.append(f"trial exception {exc.get('exception_type')}: {str(exc.get('exception_message'))[:200]}")
    for seat, sr in (result.get("seats") or {}).items():
        sx = (sr or {}).get("exception_info") or {}
        if sx and sx.get("exception_type") not in AGENT_EXCEPTIONS:
            setup = (sr.get("agent_setup") or {}).get("finished_at") is None or \
                sx.get("exception_type") == "AgentSetupTimeoutError"
            if setup or sx.get("exception_type") in INFRA_EXCEPTIONS:
                ev.append(f"seat {seat} exception {sx.get('exception_type')}: {str(sx.get('exception_message'))[:200]}")
    if not (trial / "verifier" / "reward.json").is_file():
        ev.append("the verifier wrote no reward.json")
    if not ev:
        return None
    return {"class": "infrastructure", "reason": ev[0], "evidence": ev}


def side_records(final: dict | None, verdict: dict | None, result: dict | None, sides: dict, seats: dict) -> dict:
    """result.sides (FWRACE 10-20): each side's own outcome {side: {"result", "place", "status", "failure": {"class",
    "reason"}, "seats": {seat: final.json seat_status}}}: the verifier's verdict.json `sides` (more than two sides),
    else final.json side_outcome (status and class follow the trial's); a seat whose Harbor agent failed in its setup
    (or an infrastructure exception) makes its side void / infrastructure. {} without final.json side_outcome."""
    so = (final or {}).get("side_outcome") or {}
    vs = (verdict or {}).get("sides") or {}
    st = (final or {}).get("seat_status") or {}
    out = {}
    for side, o in so.items():
        x = vs.get(side) or {"result": o.get("result"), "place": o.get("place"),
                             "status": (verdict or {}).get("status"),
                             "failure": {k: ((verdict or {}).get("failure") or {}).get(k) for k in ("class", "reason")}}
        out[side] = {**x, "seats": {s: st.get(s) for s in seats if sides.get(s, s) == side}}
    for seat, sr in ((result or {}).get("seats") or {}).items():
        sx = (sr or {}).get("exception_info") or {}
        side = sides.get(seat, seat)
        if sx and side in out and (sx.get("exception_type") in INFRA_EXCEPTIONS
                                   or (sr.get("agent_setup") or {}).get("finished_at") is None):
            out[side].update(status="void", place=None,
                             failure={"class": "infrastructure", "reason": f"seat {seat} {sx.get('exception_type')}"})
    return out


def legacy_v0(verdict: dict) -> dict:
    """The core 0.3.0 verdict shape of an eo-verdict/1 record (framework/judge/project.py legacy_verdict)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from framework.judge.project import legacy_verdict  # noqa: PLC0415
    return legacy_verdict(verdict)


def record(trial: Path | None, job_dir: Path, task: Path, seats: dict, a) -> dict:
    final = load_json(trial / FILES["final"]) if trial else None
    reward = load_json(trial / FILES["reward"]) if trial else None
    verdict = load_json(trial / FILES["verdict"]) if trial else None
    if verdict and verdict.get("schema") == "eo-verdict/1":   # the Judge (framework/judge): read its core 0.3.0 shape
        verdict = load_json(trial / "verifier" / "verdict_v0.json") or legacy_v0(verdict)
    result = load_json(trial / "result.json") if trial else None
    ts = taskspec_of(task, final)
    spec = load_json(task / "environment" / "sim" / "taskspec.json") or {}
    roster = {p["id"]: p for p in player_list.load()}
    agents = {s: player_list.entry(roster[pid]) if pid in roster else {"id": pid, "entry_sha256": None}
              for s, pid in seats.items()}
    meta = {}
    try:
        import tomllib  # noqa: PLC0415
        meta = tomllib.loads((task / "task.toml").read_text())
    except Exception:  # noqa: BLE001  (python 3.10, or no task.toml: the seats' sides from the TaskSpec only)
        pass
    sides = spec.get("sides") or {s: s for s in seats}
    level = (final or {}).get("level")
    if level in (None, "") and os.environ.get("RCB_LEVEL"):
        level = int(os.environ["RCB_LEVEL"]) if os.environ["RCB_LEVEL"].isdigit() else os.environ["RCB_LEVEL"]
    fmt = spec.get("format") or (final or {}).get("format") or \
        str((meta.get("metadata") or {}).get("family", "")).split("_", 1)[-1] or None
    seed = seed_of(final, a.seed_tag, fmt, level)
    first = (final or {}).get("first") or a.first or os.environ.get("FIRST_PLAYER") or sorted(seats)[0]
    if a.no_harbor:
        fail_h = None
    elif trial:
        fail_h = harbor_failure(result, trial)
    else:
        fail_h = {"class": "infrastructure", "reason": "Harbor made no trial directory",
                  "evidence": [f"{job_dir}/ has no trial"]}
    if verdict:
        failure = verdict.get("failure") or {"class": "none", "reason": None, "evidence": []}
        status = verdict.get("status")
    elif reward:
        failure = legacy_failure(reward, final)
        status = "decided" if reward.get("valid_trial") == 1 else "void"
    else:                                          # no verifier output: the Harbor layer says why, if it can
        failure, status = fail_h or {"class": "infrastructure", "reason": "no verifier output", "evidence": []}, "void"
    decided = bool(reward and reward.get("valid_trial") == 1)
    if fail_h:                                     # the Harbor layer's failures (infrastructure)
        ev = list(failure.get("evidence") or []) + [e for e in fail_h["evidence"] if e not in (failure.get("evidence") or [])]
        if decided or failure.get("class") in ("infrastructure", "external_provider"):
            failure = {**failure, "evidence": ev}  # a decided match stays decided; a void one keeps its class
        else:
            failure = fail_h
        if not decided:
            status = "void"
    valid = decided and status == "decided"
    by_side = side_records(final, verdict, result, sides, seats)
    if status == "void":                           # a void match has no side result (FWMERGE / FWINT2 10-20)
        by_side = {d: {**x, "result": "void", "place": None, "status": "void"} for d, x in by_side.items()}
    winner = (final or {}).get("winner") or (final or {}).get("match_winner")
    if status != "decided":                        # FWTEAM 10-20: a void match has no winner (whatever final.json says)
        winner = None
    trial_name = trial.name if trial else None
    key = "|".join([str((ts or {}).get("sha256")), *[str(agents[s].get("entry_sha256")) for s in sorted(agents)],
                    str(seed.get("commitment") or seed.get("index") if seed["kind"] == "hidden" else seed.get("value")),
                    str(first), str(trial_name)])
    rel = {k: v for k, v in FILES.items() if trial and (trial / v.rstrip("/")).exists()}
    # FWTEAM 10-20: every seat's status and every side's result (final.json, core 0.3.0), next to the Harbor layer's
    # per-seat exception; a void match has no side result whatever the core wrote (e.g. no_session before the FWTEAM fix of 10-20)
    seat_status = (final or {}).get("seat_status") or None
    harbor_seats = (result or {}).get("seats") or {}
    seats_rec = {s: {"side": sides.get(s, s), "status": (seat_status or {}).get(s),
                     "harbor_exception": (((harbor_seats.get(s) or {}).get("exception_info") or {})
                                          .get("exception_type"))} for s in seats}
    # FWTEAM 10-20: a seat whose session ended (Harbor: its agent execution finished) while the match still ran, by
    # more than EARLY_S: evidence only (the result stands); the world sees it only at the seat's next review
    end_ts = match_end_ts(trial) if trial else None
    for s, rec in seats_rec.items():
        fin_at = parse_ts(((harbor_seats.get(s) or {}).get("agent_execution") or {}).get("finished_at"))
        rec["session_ended_before_match_end_s"] = (round(end_ts - fin_at, 1) if end_ts and fin_at
                                                   and end_ts - fin_at > EARLY_S else None)
    return {"schema": SCHEMA, "id": "mr-" + hashlib.sha256(key.encode()).hexdigest()[:12], "taskspec": ts,
            "agents": agents, "sides": {s: sides.get(s, s) for s in seats}, "first": first, "seed": seed,
            "level": level, "host": socket.gethostname(), "pool": pool_of(job_dir),
            "harbor": None if a.no_harbor else {"job": job_dir.name, "trial": trial_name, "pin": a.harbor_pin or None},
            "t0": (final or {}).get("t0"), "rerun_of": a.rerun_of or os.environ.get("RO_RERUN_OF") or None,
            "rerun_reason": a.rerun_reason or os.environ.get("RO_RERUN_REASON") or None,
            "result": {"status": status, "reason": (final or {}).get("reason"), "winner": winner, "valid_trial": valid,
                       "sides": by_side},
            "failure": {"class": failure.get("class"), "reason": failure.get("reason"),
                        "evidence": list(failure.get("evidence") or [])},
            "seats": seats_rec,
            "files": rel}


def trials(job_dir: Path) -> list[Path]:
    """The job's trial directories (Harbor: <job>/<trial>/ with result.json, config.json or trial.log)."""
    if not job_dir.is_dir():
        return []
    return sorted(d for d in job_dir.iterdir() if d.is_dir() and any((d / f).exists() for f in
                                                                       ("result.json", "config.json", "trial.log")))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seat", action="append", default=[], help="SEAT=PLAYER (players/players.toml id)")
    ap.add_argument("--seed-tag", default="", help="the run script's seed_tag: the plain seed, or hI for hidden:I")
    ap.add_argument("--harbor-pin", default="")
    ap.add_argument("--first", default=None)
    ap.add_argument("--rerun-of", default=None)
    ap.add_argument("--rerun-reason", default=None)
    ap.add_argument("--print", action="store_true", help="also print the records")
    ap.add_argument("--no-harbor", action="store_true", help="no Harbor layer (a conformance or live match)")
    a = ap.parse_args(argv)
    seats = dict(x.split("=", 1) for x in a.seat if "=" in x)
    job_dir, task = Path(a.job_dir), Path(a.task)
    ts = trials(job_dir)
    out = []
    for trial in ts or [None]:
        rec = record(trial, job_dir, task, seats, a)
        dst = (trial or job_dir) / "matchrun.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        out.append(rec)
        print(f"{dst}: {rec['id']} {rec['result']['status']} {rec['failure']['class']}"
              + (f" ({rec['failure']['reason']})" if rec["failure"].get("reason") else ""))
    if a.print:
        print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
