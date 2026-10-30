"""How the Runner calls the Judge (fw_pattern_1020.md §3.0 ⑦, §3.1 Judge; fwspec verdict.schema.yaml, eo-verdict/1).

The Judge is a pure function of the sealed evidence, the frozen rules and its own configuration: it runs offline and
reads nothing of the current machine. The Runner calls it once per Run, after sealing:

    verdict = judge(run_dir, fixture=..., run=..., evidence=..., task=...)       -> an eo-verdict/1 dict

When the Judge package (IMPL-JUDGE) is merged and exposes framework.judge.judge_run with that signature, it is used.
Until then LegacyJudge stands in: it runs the task's own verifier (tests/grade.py, the core 0.3.0 grader) offline in a
network-less container over the sealed world files, and translates its reward.json / verdict.json and final.json into
an eo-verdict/1 record, adding the checks the Runner can make itself (fixture and release identity, evidence
completeness, image digests against the lock, carry-in digests). Failure classes: infrastructure -> platform,
external_provider -> external, agent -> agent.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import canon, evidence as evmod, ids

STUB_NAME = "eo-judge-legacy-stub"
STUB_VERSION = "0.1.0"
CLASS = {"none": None, "agent": "agent", "infrastructure": "platform", "external_provider": "external"}
VERIFIER_IMAGE = "docker.io/library/python:3.12.14-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f"
TERMINATION = {"match_over": "completed", "no_show": "no_show", "resigned": "resigned", "resign": "resigned",
               "time_up": "wall_cap", "technical_error": "aborted", "collected": "aborted", "incomplete": "not_started",
               "abandoned": "aborted"}


def judge(run_dir: Path, *, fixture: dict, run: dict, evidence: dict, task) -> dict:
    """The Runner's one entry point to the Judge."""
    try:
        from framework.judge import judge_run  # type: ignore  # noqa: PLC0415  (IMPL-JUDGE, when merged)
    except ImportError:
        judge_run = None
    if judge_run is not None:
        return judge_run(Path(run_dir), fixture=fixture, run=run, evidence=evidence, task=task)
    return LegacyJudge().judge(Path(run_dir), fixture=fixture, run=run, evidence=evidence, task=task)


class LegacyJudge:
    def run_grader(self, run_dir: Path, task) -> dict:
        """tests/grade.py over world/ (read-only) into judge/legacy/; offline: docker --network none when docker is
        here, else the host's python in a subprocess (the grader is standard library only)."""
        tests = Path(task.path) / "tests"
        out = Path(run_dir) / "judge" / "legacy"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        world = Path(run_dir) / "world"
        world.mkdir(exist_ok=True)
        how = "none"
        if (tests / "grade.py").is_file():
            if shutil.which("docker") and os.environ.get("EO_JUDGE_LOCAL") != "1" and _image_present(VERIFIER_IMAGE):
                how = "docker"
                cmd = ["docker", "run", "--rm", "--network", "none", "--pids-limit", "64", "--memory", "2g",
                       "--cpus", "1", "--user", f"{os.getuid()}:{os.getgid()}",
                       "-v", f"{world.resolve()}:/data:ro", "-v", f"{tests.resolve()}:/tests:ro",
                       "-v", f"{out.resolve()}:/logs/verifier", "-e", "RCB_DATA=/data", "-e", "RCB_LOG=/logs/verifier",
                       VERIFIER_IMAGE, "python", "/tests/grade.py"]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            else:
                how = "local"
                with tempfile.TemporaryDirectory() as tmp:
                    t2 = Path(tmp) / "tests"
                    shutil.copytree(tests, t2)
                    r = subprocess.run([sys.executable, "-I", str(t2 / "grade.py")], capture_output=True, text=True,
                                       timeout=900, cwd=tmp,
                                       env={"PATH": os.environ.get("PATH", ""), "RCB_DATA": str(world),
                                            "RCB_LOG": str(out)})
            (out / "grade.log").write_text((r.stdout or "") + (r.stderr or ""))
        return {"how": how, "reward": canon.read_json(out / "reward.json"),
                "verdict": canon.read_json(out / "verdict.json")}

    def judge(self, run_dir: Path, *, fixture: dict, run: dict, evidence: dict, task) -> dict:
        t_start = time.time()
        g = self.run_grader(run_dir, task)
        final = canon.read_json(Path(run_dir) / "world" / "final.json") or {}
        old = g["verdict"] or {}
        reward = g["reward"] or {}
        aborted = (Path(run_dir) / "platform" / "abort.json").is_file()   # provisioning or the match failed
        status = old.get("status") or ("decided" if reward.get("valid_trial") == 1 else "void")
        if aborted:
            status = "void"
        f_old = old.get("failure") or {}
        cls = CLASS.get(f_old.get("class") or "none", "undetermined")
        reason = f_old.get("reason")
        if not old and not reward:
            cls, reason, status = "undetermined", "no verifier output", "void"
        if aborted:                              # the backend failed: the platform's, whatever the grader saw
            abort = canon.read_json(Path(run_dir) / "platform" / "abort.json", {}) or {}
            cls, reason = "platform", abort.get("reason") or "provision_failed"
        elif status != "decided" and self.world_died(run_dir):
            cls, reason = "platform", "world_exited"      # the official world stopped before the match was over
        elif status != "decided" and not final and any(e.get("ev") == "backend_error" for e in self._events(run_dir)):
            cls, reason = "platform", "backend_error"     # the backend failed before the world reported anything
        checks = self.checks(run_dir, fixture=fixture, run=run, evidence=evidence, task=task, final=final)
        valid = status == "decided" and checks["fixture_matches"] != "fail" and checks["release_matches"] != "fail" \
            and checks["images_match_lock"] != "fail" and checks["carry_matches"] != "fail"
        faults = []
        if cls:
            faults.append({"class": cls, "code": str(reason or "unknown"), "scope": "match",
                           "effect": "void_match" if not valid else "recorded",
                           "evidence": [str(x)[:200] for x in (f_old.get("evidence") or [])][:20] or ["judge/legacy"],
                           "note": f"legacy verifier: {f_old.get('class')}"})
        if status == "decided" and not valid:
            bad = [k for k, v in checks.items() if v == "fail"]
            faults.append({"class": "platform", "code": "check_failed:" + ",".join(bad), "scope": "match",
                           "effect": "void_match", "evidence": bad})
        sides = self.sides(task, fixture, final, valid)
        ranking = [s for s, _ in sorted(((s, v["rank"]) for s, v in sides.items() if v["rank"] is not None),
                                        key=lambda x: x[1])] if valid else []
        winner = final.get("winner") if valid and final.get("winner") in sides else None
        term = "aborted" if aborted else TERMINATION.get(str(final.get("reason")), "aborted" if not valid else "completed")
        if valid and term == "aborted":
            term = "completed"
        blockers = []
        if fixture.get("kind") == "adhoc":
            blockers.append("adhoc_fixture")
        if (fixture.get("seed") or {}).get("kind") == "dev":
            blockers.append("dev_seed")
        if task.status != "frozen":
            blockers.append("candidate_release")
        if not (run.get("backend") or {}).get("certification"):
            blockers.append("uncertified_backend")
        pre = canon.read_json(Path(run_dir) / "preflight.json", {}) or {}
        if any(r.get("waived") for r in pre.get("checks") or []):
            blockers.append("waived_requirements")
        if (final.get("taskspec") or {}).get("overrides") or old.get("overrides") or fixture.get("overrides"):
            blockers.append("runtime_override")
        if not valid:
            blockers.append("invalid")
        on = set((fixture.get("rerun") or {}).get("on_faults") or [])
        void_classes = [f["class"] for f in faults if f["effect"] == "void_match"]
        rerun_rec = (not valid) and any(c in on for c in void_classes)
        rules = canon.tree_digest(Path(task.path) / "tests") if (Path(task.path) / "tests").is_dir() else None
        verdict = {
            "schema": "eo-verdict/1", "fixture_id": fixture["fixture_id"], "run_id": run["run_id"],
            "task_release": run["task_release"], "valid": valid,
            "official": {"eligible": not blockers, "blockers": blockers},
            "termination": term, "sides": sides, "winner": winner, "ranking": ranking, "faults": faults,
            "checks": checks,
            "diagnostics": {"legacy_verifier": {"status": old.get("status"), "failure": f_old, "how": g["how"]},
                            "reviews": final.get("reviews") if isinstance(final.get("reviews"), (list, dict)) else None},
            "rerun": {"recommended": rerun_rec,
                      "reason": (f"{void_classes[0]}:{faults[0]['code']}" if void_classes else None)},
            "evidence_digest": evidence.get("evidence_digest"),
            "judge": {"name": STUB_NAME, "version": STUB_VERSION, "rules": rules,
                      "digest": canon.digest({"rules": rules, "code": canon.file_digest(__file__)}), "offline": True},
            "meta": {"judged_at": ids.utc_now(), "wall_s": round(time.time() - t_start, 2)}}
        return verdict

    def checks(self, run_dir, *, fixture, run, evidence, task, final) -> dict:
        from . import fixture as fxmod  # noqa: PLC0415
        lock_imgs = (task.lock.get("artifacts") or {}) if isinstance(task.lock, dict) else {}
        fp_imgs = (run.get("execution_fingerprint") or {}).get("images") or {}
        img = "n/a"
        wanted = {k: (lock_imgs.get(k) or {}).get("digest") for k in ("official_runtime", "seat_runtime")}
        if not task.lock.get("stub") and any(wanted.values()):
            img = "pass" if all(not w or fp_imgs.get(k) == w for k, w in wanted.items()) else "fail"
        missing = [m["name"] for m in evidence.get("missing", [])]
        carry = "n/a"
        if fixture.get("continuity") == "persistent":
            ok = True
            for s, c in (run.get("carry") or {}).items():
                want = fixture["carry_in"].get(s)
                want = want.get("snapshot") if isinstance(want, dict) else want
                loaded = canon.read_json(Path(run_dir) / "carry" / f"{s}.in.json", {}) or {}
                if c.get("in") != want:
                    ok = False
                if want not in (None, "none", "empty") and loaded.get("loaded") != want:
                    ok = False                      # the seat did not start from the snapshot the fixture names
            carry = "pass" if ok else "fail"
        replay = final.get("deterministic")
        routes = "n/a"
        rr = (run.get("execution_fingerprint") or {}).get("model_routes") or {}
        if any(v.get("calls") for v in rr.values()):
            routes = "pass"
        return {"fixture_matches": "pass" if (run.get("fixture") or {}).get("digest") == fxmod.digest_of(fixture)
                else "fail",
                "release_matches": "pass" if run.get("task_release") == fixture["task"]["release"] == task.release
                else "fail",
                "images_match_lock": img,
                "fingerprint_meets_requirements": "n/a",
                "evidence_complete": "pass" if not missing else "fail",
                "delivered_resources": "pass" if (run.get("delivered") or {}).get("seats") else "n/a",
                "integrity": "n/a",
                "replay": "pass" if replay is True else ("fail" if replay is False else "n/a"),
                "routes_match_entries": routes,
                "carry_matches": carry,
                "platform_services": self.platform_services(run_dir)}

    @staticmethod
    def _events(run_dir) -> list:
        f = Path(run_dir) / "platform" / "events.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []

    def world_died(self, run_dir) -> bool:
        evs = self._events(run_dir)
        end = next((e["t"] for e in evs if e.get("ev") == "match_end" and e.get("reason") != "world_exited"), None)
        return any(e.get("ev") == "fault_injected" for e in evs) or any(
            e.get("ev") in ("container_exit", "oom_kill", "container_kill") and e.get("service") == "sim"
            and (end is None or e["t"] < end) for e in evs)

    def platform_services(self, run_dir) -> str:
        """The platform's own services stayed up: no world or gateway container died before the match end (pass),
        one did (fail); n/a without platform events."""
        evs = self._events(run_dir)
        if not evs:
            return "n/a"
        end = next((e["t"] for e in evs if e.get("ev") == "match_end"), None)
        died = [e for e in evs if e.get("ev") in ("container_exit", "oom_kill", "container_kill") and
                e.get("service") == "sim" and (end is None or e["t"] < end)]
        injected = [e for e in evs if e.get("ev") == "fault_injected"]
        return "fail" if died or injected else "pass"

    def sides(self, task, fixture, final: dict, valid: bool) -> dict:
        so = final.get("side_outcome") or {}
        scores = final.get("scores") or {}
        seat_side = task.sides
        out = {}
        for side in task.side_ids:
            seats = [s for s, x in seat_side.items() if x == side]
            o = so.get(side) or {}
            res = o.get("result")
            status = {"won": "finished", "lost": "finished", "drew": "finished", "ranked": "finished",
                      "solo": "finished",
                      "forfeit": "retired", "dnf": "dnf", "void": "void"}.get(res, "finished" if valid else "void")
            if not valid:
                status = "void"
            score = scores.get(side)
            if score is None and seats:
                vals = [scores.get(s) for s in seats if isinstance(scores.get(s), (int, float))]
                score = vals[0] if vals else None
            place = o.get("place")
            if place is None and valid and final.get("winner"):
                place = 1 if final.get("winner") == side else 2
            exit_ = None
            if res == "forfeit":
                exit_ = "no_show" if "no_show" in str(o.get("why")) else "resigned"
            rec = {"kind": "entrant" if seats else "platform", "status": status, "exit": exit_,
                   "score": score if isinstance(score, (int, float)) else None,
                   "rank": place if valid else None, "metrics": {}, "valid": valid}
            if seats:
                rec["entries"] = {s: (fixture["seats"].get(s) or {}).get("entry") for s in seats}
            out[side] = rec
        return out


def _image_present(ref: str) -> bool:
    try:
        return subprocess.run(["docker", "image", "inspect", ref], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def verdict_view(verdict: dict, path: str = "verdict.json") -> dict:
    """eo-run/1's `verdict` link."""
    return {"ref": path, "digest": canon.digest(canon.without(verdict, "meta")), "valid": bool(verdict.get("valid"))}


def evidence_ok(run_dir: Path) -> list[str]:
    return evmod.verify(run_dir)
