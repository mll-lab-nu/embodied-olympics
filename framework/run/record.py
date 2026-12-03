"""The Run record (fwspec run.schema.yaml, eo-run/1): one execution of one Fixture, written by the Runner.

It records what was actually delivered, never the plan: the execution fingerprint (backend, image digests, host, CPU
model, numeric-library threads, model routes read from the gateway logs), each seat's delivered resources, the timing
and integrity the Host measured, the sessions (a harness exit is an event, not a withdrawal), the carry-in / carry-out
snapshot digests, and the links to the sealed evidence and the verdict. Planned values stay in the Fixture and the
TaskSpec. Once the state reaches `judged` the record is final.

States: created -> provisioning -> running -> sealing -> sealed -> judged, or refused (the pre-start check failed) /
aborted (provisioning failed midway; it is still sealed, judged and cleaned up).
"""
from __future__ import annotations

from pathlib import Path

from . import canon, ids

SCHEMA = "eo-run/1"
FILE = "run.json"
STATES = ("created", "refused", "provisioning", "running", "sealing", "sealed", "judged", "aborted")
NEXT = {"created": {"refused", "provisioning", "aborted"},
        "provisioning": {"running", "aborted", "refused", "sealing"},
        "running": {"sealing", "aborted"},
        "aborted": {"sealing", "judged"},
        "refused": {"judged"},
        "sealing": {"sealed"},
        "sealed": {"judged"},
        "judged": set()}
RUNNER = {"name": "eo-runner", "version": "0.1.0"}


class StateError(RuntimeError):
    pass


class RunRecord:
    def __init__(self, run_dir: Path, data: dict):
        self.dir = Path(run_dir)
        self.data = data

    # -- construction
    @classmethod
    def create(cls, run_dir: Path, run_id: str, fixture: dict, attempt: int, rerun_of: str | None,
               rerun_reason: str | None, backend: dict) -> "RunRecord":
        seats = list((fixture.get("seats") or {}).keys())
        carry_in = fixture.get("carry_in") or {}

        def carry_of(s):
            c = carry_in.get(s, "none")
            return "none" if c == "none" else (c.get("snapshot") if isinstance(c, dict) else c)
        data = {
            "schema": SCHEMA, "run_id": run_id,
            "fixture": {"id": fixture["fixture_id"], "digest": fixture["fixture_digest"]},
            "attempt": attempt, "rerun_of": rerun_of, "rerun_reason": rerun_reason,
            "task_release": fixture["task"]["release"], "runner": dict(RUNNER),
            "backend": {"id": backend.get("id"), "kind": backend.get("kind"), "version": backend.get("version"),
                        "certification": backend.get("certification")},
            "state": "created",
            "timeline": {"created": ids.utc_now()},
            "admission": {"host": "", "decision": "refuse"},
            "preflight": {"ref": "preflight.json", "result": "refuse"},
            "execution_fingerprint": {"backend": f"{backend.get('kind')} {backend.get('version')}",
                                      "host": {"name": "", "cpu_model": "", "kernel": ""},
                                      "images": {"official_runtime": None, "seat_runtime": None},
                                      "host_runtime": "", "numeric": {}, "model_routes": {}},
            "delivered": {"world": {}, "seats": {},
                          "timing": {"t0_source": None, "slowdown_measured": None, "world_lag_max_s": None,
                                     "world_lag_p99_s": None, "late_step_p99_s": None, "render_miss_fraction": None,
                                     "plan_miss_fraction": None}},
            "sessions": {s: {"arrived": None, "harness_exits": []} for s in seats},
            "carry": {s: {"in": carry_of(s), "out_candidate": None} for s in seats},
            "evidence": {"ref": "evidence.json", "digest": None},
            "verdict": None,
            "outcome": {"valid": False, "rerun": "none", "next_run": None},
        }
        run_dir = Path(run_dir)
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir()                            # exclusive: FileExistsError when another Runner has claimed it
        rec = cls(run_dir, data)
        rec.save()
        return rec

    @classmethod
    def load(cls, run_dir: Path) -> "RunRecord":
        data = canon.read_json(Path(run_dir) / FILE)
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise ValueError(f"{run_dir}: no {SCHEMA} record")
        return cls(run_dir, data)

    # -- state
    @property
    def state(self) -> str:
        return self.data["state"]

    @property
    def run_id(self) -> str:
        return self.data["run_id"]

    def to(self, state: str, **timeline) -> None:
        if state not in NEXT.get(self.state, set()):
            raise StateError(f"{self.run_id}: {self.state} -> {state} is not a transition of a Run")
        self.data["state"] = state
        for k, v in timeline.items():
            if v is not None:
                self.data["timeline"][k] = v
        self.save()

    def stamp(self, **timeline) -> None:
        for k, v in timeline.items():
            if v is not None:
                self.data["timeline"][k] = v
        self.save()

    def update(self, **fields) -> None:
        if self.state == "judged":
            raise StateError(f"{self.run_id}: a judged Run is final")
        for k, v in fields.items():
            self.data[k] = v
        self.save()

    def save(self) -> None:
        canon.write_json(self.dir / FILE, self.data)


def validate(data: dict) -> list[str]:
    """Structural problems of a Run record (the required fields of eo-run/1 and their basic shapes)."""
    req = ("schema", "run_id", "fixture", "attempt", "rerun_of", "rerun_reason", "task_release", "runner", "backend",
           "state", "timeline", "admission", "preflight", "execution_fingerprint", "delivered", "sessions", "carry",
           "evidence", "verdict", "outcome")
    bad = [f"missing {k}" for k in req if k not in data]
    if data.get("schema") != SCHEMA:
        bad.append("schema")
    try:
        fx, n = ids.parse_run_id(data.get("run_id", ""))
        if fx != (data.get("fixture") or {}).get("id"):
            bad.append("run_id does not belong to its fixture")
        if n != data.get("attempt"):
            bad.append("run_id number != attempt")
    except ValueError as e:
        bad.append(str(e))
    if data.get("state") not in STATES:
        bad.append(f"state {data.get('state')!r}")
    fp = data.get("execution_fingerprint") or {}
    for k in ("backend", "host", "images", "host_runtime", "numeric", "model_routes"):
        if k not in fp:
            bad.append(f"execution_fingerprint.{k} missing")
    for s, c in (data.get("carry") or {}).items():
        if "in" not in c or "out_candidate" not in c:
            bad.append(f"carry.{s} needs in and out_candidate")
    if data.get("state") == "judged":
        if not data.get("verdict"):
            bad.append("a judged Run links its verdict")
        if not (data.get("evidence") or {}).get("digest"):
            bad.append("a judged Run links its sealed evidence")
    return bad
