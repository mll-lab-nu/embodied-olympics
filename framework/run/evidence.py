"""The sealed evidence of a Run (evidence belongs to the Run; fwspec evidence.schema.yaml, eo-evidence/1).

After the backend has collected, the Runner seals the evidence: every file under the Run's evidence directories gets an
item with its sha256 and size, who produced it (host, replay, gateway, backend, runner) and how far to trust it
(observed by the platform, sampled, a claim of the agent, metadata the seat declared). Evidence that should be there and
is not is listed under `missing` with the reason, so the Judge can rule "cause undetermined" instead of guessing.
evidence_digest = sha256(JCS({"items", "missing"})); the verdict is added after sealing and never enters this digest.

Run directory layout (relative paths in the items):
    world/      the official world's files: final.json, episode.jsonl, replay_check.json, server.log;
                the per-seat gateway logs think_calls_<seat>.jsonl / think_usage_<seat>.json, the raw traffic
                think_raw_<seat>.jsonl.zst and the practice journal practice_<seat>.jsonl (fullsave, 11-05)
    seats/<S>/  output/ (the seat's /app/output), agent/ (the harness's logs, e.g. oracle.txt), fs_capture/ (its /tmp
                and home: framework/run/fscapture.py)
    platform/   events.jsonl (backend events), delivered.json (resources actually delivered), video.json (the match's
                video, or why it has none and its render job: framework/run/video.py), backend files
    carry/      <seat>.in.json / <seat>.out.json (+ the snapshot manifests) of a persistent match
    series/     <seat>/ prev/ (video.mp4, events.jsonl, you.jsonl.gz, stats.*), library/ + feed.json: each seat's feed (a
                persistent match from the second on; framework/run/series_feed.py)
    task/       the Task release's files the match ran under (taskspec.json, instruction.md, manifest.lock.json,
                release.json; contract.json and sport_grade.py of the legacy verifier)
    fixture.json (the fixture this Run executed), admission.json, preflight.json, fingerprint.json (Runner / backend
                records)
"""
from __future__ import annotations

import re
from pathlib import Path

from . import canon, ids

SCHEMA = "eo-evidence/1"
FILE = "evidence.json"
# (pattern on the relative path, item name, producer, trust); the first match wins
RULES = [
    (r"world/final\.json", "world_report", "host", "observed"),
    (r"world/episode\.jsonl", "episode", "host", "observed"),
    (r"world/replay_check\.json", "replay_check", "replay", "observed"),
    (r"world/think_calls_(?P<seat>[A-Z0-9]+)\.jsonl", "gateway.{seat}", "gateway", "observed"),
    (r"world/think_usage_(?P<seat>[A-Z0-9]+)\.json", "gateway.{seat}.usage", "gateway", "observed"),
    (r"world/think_raw_(?P<seat>[A-Z0-9]+)\.(?P<rest>.+)", "gateway.{seat}.raw", "gateway", "observed"),
    (r"world/practice_(?P<seat>[A-Z0-9]+)\.jsonl", "practice.{seat}", "backend", "observed"),
    (r"world/(?P<rest>.+)", "world:{rest}", "host", "observed"),
    (r"platform/events\.jsonl", "platform_events", "backend", "observed"),
    (r"platform/delivered\.json", "delivered", "backend", "observed"),
    (r"platform/(?P<rest>.+)", "backend:{rest}", "backend", "observed"),
    (r"carry/(?P<seat>[A-Z0-9]+)\.(?P<rest>in|out)\.json", "carry.{seat}.{rest}", "backend", "observed"),
    (r"carry/(?P<rest>.+)", "carry:{rest}", "backend", "observed"),
    (r"seats/(?P<seat>[A-Z0-9]+)/output/(?P<rest>.+)", "snapshots.{seat}:{rest}", "backend", "claim"),
    (r"seats/(?P<seat>[A-Z0-9]+)/agent/(?P<rest>.+)", "seat.{seat}.agent:{rest}", "backend", "declared"),
    (r"seats/(?P<seat>[A-Z0-9]+)/fs_capture/(?P<rest>.+)", "seat.{seat}.fs_capture:{rest}", "backend", "observed"),
    (r"seats/(?P<rest>.+)", "seat:{rest}", "backend", "declared"),
    (r"series/(?P<rest>.+)", "series:{rest}", "runner", "observed"),   # the previous-match feed (series_feed.py)
    (r"task/taskspec\.json", "task.taskspec", "runner", "observed"),
    (r"task/instruction\.md", "task.instruction", "runner", "observed"),
    (r"task/manifest\.lock\.json", "task.lock", "runner", "observed"),
    (r"task/release\.json", "task.release", "runner", "observed"),
    (r"task/contract\.json", "task.contract", "runner", "observed"),
    (r"task/sport_grade\.py", "task.scoring_hook", "runner", "observed"),
    (r"task/(?P<rest>.+)", "task:{rest}", "runner", "observed"),
    (r"fixture\.json", "fixture", "runner", "observed"),
    (r"admission\.json", "admission", "runner", "observed"),
    (r"preflight\.json", "preflight", "backend", "observed"),
    (r"fingerprint\.json", "fingerprint", "runner", "observed"),
    (r"integrity\.json", "integrity", "host", "observed"),
]
DIRS = ("task", "world", "platform", "carry", "seats", "series")
TOP = ("fixture.json", "admission.json", "preflight.json", "fingerprint.json", "integrity.json")
EXPECTED = ("world_report", "episode", "replay_check", "platform_events", "delivered", "fingerprint")


def classify(rel: str) -> tuple[str, str, str]:
    """(item name, producer, trust) of a file at relative path `rel`."""
    for pat, name, producer, trust in RULES:
        m = re.fullmatch(pat, rel)
        if m:
            return name.format(**{k: v or "" for k, v in m.groupdict().items()}), producer, trust
    return f"file:{rel}", "runner", "observed"


def collect_items(run_dir: Path) -> list[dict]:
    run_dir = Path(run_dir)
    files = [run_dir / t for t in TOP if (run_dir / t).is_file()]
    for d in DIRS:
        if (run_dir / d).is_dir():
            files += sorted(p for p in (run_dir / d).rglob("*") if p.is_file() and not p.is_symlink())
    items = []
    for p in files:
        rel = p.relative_to(run_dir).as_posix()
        name, producer, trust = classify(rel)
        items.append({"name": name, "path": rel, "digest": canon.file_digest(p), "bytes": p.stat().st_size,
                      "producer": producer, "trust": trust})
    return items


def seal(run_dir: Path, run_id: str, fixture_id: str, task_release: str, missing: list | None = None,
         seats=(), carry: bool = False) -> dict:
    """Write evidence.json for the Run directory and return it. `missing` adds reasons the caller knows (e.g. a world
    that never wrote final.json); expected items absent from the directory are added as missing too."""
    items = collect_items(run_dir)
    names = {i["name"] for i in items}
    miss = {m["name"]: m["reason"] for m in (missing or [])}
    for name in EXPECTED:
        if name not in names and name not in miss:
            miss[name] = "not collected"
    for s in seats:
        if f"gateway.{s}" not in names and f"gateway.{s}" not in miss:
            miss[f"gateway.{s}"] = "no gateway log for this seat"
        if carry and f"carry.{s}.out" not in names and f"carry.{s}.out" not in miss:
            miss[f"carry.{s}.out"] = "no carry-out snapshot"
    missing_rows = [{"name": k, "reason": v} for k, v in sorted(miss.items())]
    ev = {"schema": SCHEMA, "run_id": run_id, "fixture_id": fixture_id, "task_release": task_release,
          "items": items, "missing": missing_rows, "sealed_at": ids.utc_now()}
    ev["evidence_digest"] = canon.digest({"items": items, "missing": missing_rows})
    canon.write_json(Path(run_dir) / FILE, ev)
    return ev


def verify(run_dir: Path) -> list[str]:
    """Problems: a sealed file changed or vanished, or the digest does not match the items (empty: intact)."""
    ev = canon.read_json(Path(run_dir) / FILE)
    if not isinstance(ev, dict):
        return ["no evidence.json"]
    bad = []
    for it in ev.get("items", []):
        p = Path(run_dir) / it["path"]
        if not p.is_file():
            bad.append(f"{it['path']}: gone")
        elif canon.file_digest(p) != it["digest"]:
            bad.append(f"{it['path']}: changed after sealing")
    if canon.digest({"items": ev.get("items", []), "missing": ev.get("missing", [])}) != ev.get("evidence_digest"):
        bad.append("evidence_digest does not match the items")
    return bad
