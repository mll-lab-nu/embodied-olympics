#!/usr/bin/env python3
"""framework/growth: the team format's post-match re-test (retest.toml [retest.team]): the duel re-test as
template, each side's seats' frozen programs forming one team against the other side's.

  - the configuration: config.team_view() (the duel's seeds, score, seat size, metrics; the team task; full-time
    checkpoints) and its check;
  - the plan: side lines of single team matches (plan.runs_lines) and of a persistent series, one job per match x
    checkpoint x seed covering both sides, every seat of the team re-test task with its own match seat's program;
  - the re-test fixture built from three seats' final deployment records per side (fake controller records: deploy
    rows, snapshots, the blob store), through runjob.py's seat_entries() / fixture_of(): six controller entries,
    each seat's model gateway cut, each entry's /solution (files.tar, launch.json) built by the replay path the duel
    re-test uses (framework/ckpt/replay.py), and the Runner plays the fixture (an in-process fake backend);
  - the collection: one row per side line with the duel's score share, features and capability tree (the nodes
    limited to a platform tier not examined).

    python3 framework/growth/tests/test_team_retest.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.growth import collect, config as C, plan as P, runjob  # noqa: E402

SPORT = "soccer_hsl"                       # a package test may name the repository's sports (core purity exempts it)
SIDES = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2", "B3"]}
MATCH_TASK = "soccer_hsl-team-engineer-persistent-standard"


def _cfg():
    return C.load(SPORT)


def _taskspec(task: str = MATCH_TASK) -> dict:
    return json.loads((REPO / "tasks" / task / "taskspec.json").read_text())


class FakeTeamRun:
    """A team match's Run as the platform leaves it: per seat controllers/<seat>/ (index.jsonl, snap_NNN.json), the
    blob store, controllers/deploys.json with each seat's deploy rows, world/final.json, the Run's task/taskspec.json
    and fixture.json (side A one entrant, side B another)."""

    def __init__(self, root: Path, name: str = "FX-M1", entries=("model-x@v1", "model-y@v1"), team_copy=False):
        self.rd = root / name / "run-1"
        self.store = root / "_controllers"
        (self.rd / "world").mkdir(parents=True)
        (self.rd / "task").mkdir()
        (self.rd / "task" / "taskspec.json").write_text(json.dumps(_taskspec()))
        seats = {s: {"entry": entries[0] if s.startswith("A") else entries[1]} for ss in SIDES.values() for s in ss}
        (self.rd / "fixture.json").write_text(json.dumps({"seats": seats}))
        (self.rd / "controllers").mkdir()
        (self.rd / "controllers" / "summary.json").write_text(json.dumps({"store": str(self.store),
                                                                          "seats": {s: {} for s in seats}}))
        self.deploys, self.final_rows = [], []
        for s in seats:
            self.seat(s)
        (self.rd / "controllers" / "deploys.json").write_text(json.dumps({"deploys": self.deploys}))
        if team_copy:                              # each seat's /team copy kept at the end, as the backends keep it
            from framework.ckpt import snap
            for s in seats:
                vol = root / "_vol" / name / f"team_{s.lower()}"
                (vol / "lib").mkdir(parents=True)
                (vol / "lib" / "walk.py").write_text(f"SIDE = {s[0]!r}\n")
                (vol / f"note_{s[0].lower()}.json").write_text("{}")
                (vol / ".teamspace").mkdir()
                snap.team_copy(s, snap.LocalReader([("/team", str(vol))], snap.Rules(["/team"])),
                               snap.Store(str(self.store)), str(self.rd / "controllers"), "/team")
        (self.rd / "world" / "final.json").write_text(json.dumps({"deploys": self.final_rows}))

    def blob(self, text: str) -> list:
        b = text.encode()
        sha = hashlib.sha256(b).hexdigest()
        f = self.store / "blobs" / sha[:2] / sha
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)
        return [sha, len(b), 0o644, "small"]

    def seat(self, s: str) -> None:
        """start; the program deployed (snapshot 2, deploy row 1); full time (snapshot 3, the program running)."""
        d = self.rd / "controllers" / s
        d.mkdir()
        prog = {f"/app/output/play_{s.lower()}.py": f"# the program of seat {s}\nprint('{s}')\n",
                "/app/output/gains.json": json.dumps({"seat": s})}
        proc = {"pid": 9000, "nspid": 70, "ppid": 1, "start": 2000, "cwd": "/app/output",
                "argv": ["python3", f"/app/output/play_{s.lower()}.py"], "env": {"SEAT": s, "MY_MODE": "match"}}
        rows = []
        shape = ((["start"], {}, []), (["files", "proc"], prog, [proc]), (["end"], prog, [proc]))
        for n, (why, files, procs) in enumerate(shape, 1):
            fl = {p: self.blob(t) for p, t in files.items()}
            out_sha = hashlib.sha256(json.dumps(sorted((p, v[0]) for p, v in fl.items())).encode()).hexdigest()[:16]
            man = {"n": n, "why": why, "digest": f"sha256:{s}{n}", "output_sha": out_sha, "files": fl, "links": {},
                   "unstored": {}, "procs": procs, "config_files": ["/app/output/gains.json"] if files else [],
                   "reads": [], "read_evidence": {"open": True, "atime": False}}
            (d / f"snap_{n:03d}.json").write_text(json.dumps(man))
            rows.append({"n": n, "why": why, "digest": man["digest"], "output_sha": out_sha, "k": n * 100,
                         "procs": [{k: p[k] for k in ("nspid", "pid", "start", "argv")} for p in procs],
                         "manifest": f"snap_{n:03d}.json"})
            if n == 2:
                self.deploys.append({"seat": s, "deploy_n": 1, "actor": "program", "program_sha": out_sha,
                                     "by": "proc+sha", "snapshot": 2})
                self.final_rows.append({"seat": s, "n": 1, "actor": "program", "program_sha": out_sha,
                                        "proc": {"pid": proc["nspid"], "start": proc["start"], "argv": proc["argv"],
                                                 "via": "client"}})
        (d / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _in_tar(sol: Path, name: str) -> bool:
    with tarfile.open(sol / "files.tar") as tf:
        return name in tf.getnames()


# ------------------------------------------------------------------------------------------------- configuration
def test_team_view_from_the_duel_template():
    cfg = _cfg()
    assert C.check(cfg) == []
    tv = C.team_view(cfg)
    r, d = tv["retest"], cfg["retest"]
    assert tv["kind"] == "duel" and tv["format"] == "team"
    for k in ("seeds", "score", "seat", "world_cpus", "wall_min"):          # the duel's conditions
        assert r[k] == d[k], k
    assert r["task"] == d["team"]["task"] != d["task"]
    assert r["checkpoints"] == [c for c in d["checkpoints"] if c.startswith("final:")]
    assert r["plays_as"] is None and r["platform_cpus"] is None
    ts = _taskspec(r["task"])                                               # the team task: one seat per robot
    assert ts["format"] == "team"
    assert {sd["id"]: [x["id"] for x in sd["seats"]] for sd in ts["slots"]["sides"]} == SIDES
    assert ts.get("continuity") == "fresh"
    card = C.card_view(cfg)
    assert card["team"]["task"] == r["task"] and card["team"]["opponent"] == C.PEER
    # a solo template has no team re-test; a team table without its task is reported
    solo = json.loads(json.dumps({k: v for k, v in cfg.items() if k != "_path"}))
    solo["kind"] = "solo"
    assert C.team_view(solo) is None
    assert any("team" in e for e in C.check(solo))
    bad = json.loads(json.dumps({k: v for k, v in cfg.items() if k != "_path"}))
    del bad["retest"]["team"]["task"]
    assert "retest.team.task missing" in C.check(bad)
    # the other sports' cards are unchanged (no team key)
    for s, c in C.all_configs().items():
        if s != SPORT:
            assert "team" not in C.card_view(c), s


# ---------------------------------------------------------------------------------------------------------- plan
def test_side_lines_and_plan_of_a_single_match():
    with tempfile.TemporaryDirectory() as td:
        run = FakeTeamRun(Path(td))
        lines = P.runs_lines([run.rd], SPORT, td)
        assert [(ln["id"], ln["side"], ln["seats"]) for ln in lines["lines"]] == \
            [("FX-M1-A", "A", SIDES["A"]), ("FX-M1-B", "B", SIDES["B"])]
        assert [ln["entrant"] for ln in lines["lines"]] == ["model-x", "model-y"]
        jobs = P.plan(lines, _cfg())
        seeds = _cfg()["retest"]["seeds"]
        assert len(jobs) == len(seeds) and [j["seed"] for j in jobs] == seeds     # the duel's games: one per seed
        for j in jobs:
            assert j["kind"] == "team" and j["task"] == C.team_view(_cfg())["retest"]["task"]
            assert j["level"] is None and j["platform_cpus"] is None and j["seat_cpus"] == 8
            assert set(j["sides"]) == {"A", "B"}
            for side, sp in j["sides"].items():
                assert sp["cp"] == "final:1" and sp["line"] == f"FX-M1-{side}"
                assert sp["seats"] == {s: {"run": str(run.rd), "seat": s, "which": "final"} for s in SIDES[side]}
        assert len({j["id"] for j in jobs}) == len(jobs)


def test_plan_of_a_persistent_series_pairs_each_match_once():
    with tempfile.TemporaryDirectory() as td:
        runs = [FakeTeamRun(Path(td), f"FX-M{m}").rd for m in range(1, 7)]
        side = P.side_lines("cell", runs[0], [str(r) for r in runs])
        lines = {"tree": td, "lines": side}
        jobs = P.plan(lines, _cfg(), seeds=[9101, 9102])
        # final:1, final:3, final:5, final:last (= 6): both side lines name the same matches -> one job each
        assert sorted({(j["run"], j["sides"]["A"]["cp"], j["sides"]["B"]["cp"]) for j in jobs}) == sorted(
            (str(runs[m - 1]), f"final:{m}", f"final:{m}") for m in (1, 3, 5, 6))
        assert len(jobs) == 4 * 2
        # a side that is no line keeps its match: a model side its own frozen programs of that match (never its live
        # entry: a re-test calls no model), a built-in side its entry
        one = P.plan({"tree": td, "lines": [side[0]]}, _cfg(), seeds=[9101])
        assert one[0]["sides"]["B"]["line"] is None
        assert one[0]["sides"]["B"]["seats"] == {s: {"run": str(runs[0]), "seat": s, "which": "final"}
                                                 for s in SIDES["B"]}


# ------------------------------------------------------------------------------- the fixture and the runner
def test_team_fixture_from_final_deployments_plays_on_the_replay_path():
    from framework.backends.fake import FakeBackend
    from framework.ckpt import replay
    from framework.run import canon, entries, judging, runner, tasks
    tmp = Path(tempfile.mkdtemp(prefix="eo-teamretest-"))
    env0 = dict(os.environ)
    try:
        run = FakeTeamRun(tmp / "match", team_copy=True)
        os.environ.update(EO_RUNS_DIR=str(tmp / "runs"), RCB_POOL_LEDGER=str(tmp / "ledger.json"),
                          EO_MAX_LOAD="1000000", EO_OFFICIAL_HOSTS="")
        job = P.plan(P.runs_lines([run.rd], SPORT, str(REPO)), _cfg(), seeds=[9101])[0]
        tv = tasks.resolve(job["task"])
        rec = {"seats": {}}
        ents = runjob.seat_entries(job, tv, str(tmp / "entries"), rec)
        assert sorted(ents) == sorted(tv.seats) == sorted(SIDES["A"] + SIDES["B"])
        for s, ev in ents.items():                       # each seat: its own match seat's final program, frozen
            assert replay.is_controller(ev), s
            c = ev.record["harness"]["args"]["controller"]
            assert (c["seat"], c["gateway"], c["state"]) == (s, "cut", "fresh")
            assert c["argv"] == [["python3", f"/app/output/play_{s.lower()}.py"]]
            assert rec["seats"][s]["from"] == f"{run.rd}:{s}" and rec["seats"][s]["side"] == s[0]
            sol = replay.solution_dir(ev, tv)            # the /solution the backends upload into the seat
            with tarfile.open(sol / "files.tar") as tf:
                assert f"app/output/play_{s.lower()}.py" in tf.getnames()
            la = json.loads((sol / "launch.json").read_text())
            assert [p["argv"] for p in la["procs"]] == [c["argv"][0]]
            # the seat's /team copy as of the match end is restored at /team (files.tar, extracted at /)
            assert _in_tar(sol, "team/lib/walk.py"), s
            assert _in_tar(sol, f"team/note_{s[0].lower()}.json") and not _in_tar(sol, "team/.teamspace"), s
            assert la["team_copy"]["path"] == "/team" and la["team_copy"]["files"] == 2, la.get("team_copy")
            assert rec["seats"][s]["team_copy"]["files"] == 2
        cut = replay.gateway_seat_env(ents)
        assert cut == {s: {f"THINK_MODEL_{s}": replay.GATEWAY_CUT} for s in ents}
        fixture = runjob.fixture_of(job, tv, ents, rec)
        assert rec["overrides"] == {"DUEL_SEED": "9101", "RCB_SEED": "9101"}    # the duel's re-test seed
        assert "RCB_LEVEL" not in rec["overrides"]                                # no platform opponent
        assert {s: v["entry"] for s, v in fixture["seats"].items()} == {s: ev.entry_id for s, ev in ents.items()}
        for ev in ents.values():
            entries.keep(ev, runner.runs_root() / "_entries")

        seen = {}

        class Seats(FakeBackend):
            def provision(self, plan):
                seen.update(plan.seat_env)
                return super().provision(plan)

        def grade(self_, d, t):
            f = canon.read_json(Path(d) / "world" / "final.json") or {}
            ok = bool(f.get("finalized"))
            return {"how": "test", "reward": {"valid_trial": int(ok)},
                    "verdict": {"status": "decided" if ok else "void",
                                "failure": {"class": "none" if ok else "infrastructure", "reason": None,
                                            "evidence": []}}}
        with mock.patch.object(judging.LegacyJudge, "run_grader", grade):
            r = runner.Runner(Seats(), runs_dir=tmp / "runs", refused_wait_s=0, log=lambda *a: None,
                              options={"grace_s": 0, "series_feed": "off", "seat_env": cut})
            last = r.run(fixture, hooks={})[-1]
        assert last["state"] == "judged" and last["outcome"]["valid"], last["outcome"]
        for s in ents:                                   # the Runner gave every replayed seat its cut gateway
            assert seen[s].get(f"THINK_MODEL_{s}") == replay.GATEWAY_CUT, s
        rd = tmp / "runs" / last["fixture"]["id"] / f"run-{last['attempt']}"
        fin = canon.read_json(rd / "world" / "final.json")
        assert set(fin["scores"]) == {"A", "B"}
        # the result's flags as runjob records them (applied acts per seat, each seat's own gateway log)
        for s in ents:
            rec["seats"][s].update(applied=10 if s.startswith("A") else 0,
                                   gateway_requests={"requests": 2, "model_calls": 0, "refused": 2})
        runjob.team_flags(job, rec, cut)
        assert rec["sides_acted"] == {"A": True, "B": False} and rec["gateway_cut_ok"]
        assert rec["program_acted"] is False             # a side never acted: retried as a duel program would be
        rec["seats"]["B2"]["gateway_requests"]["model_calls"] = 1
        runjob.team_flags(job, rec, cut)
        assert rec["gateway_cut_ok"] is False
        # the restored copies against the re-test world's kick-off manifest (world/team_space.json)
        assert {v["state"] for v in runjob.team_copy_check(rd, job, rec).values()} == {"no_manifest"}
        sha = {}
        for s in ents:
            kept = json.loads((run.rd / "controllers" / s / "team_copy.json").read_text())
            sha[s] = {p[len("/team/"):]: v[0] for p, v in kept["files"].items()}
        man = {"sides": {sd: {"seats": {s: {"entries": dict(sha[s], lib="dir")} for s in SIDES[sd]}} for sd in SIDES}}
        man["sides"]["B"]["seats"]["B3"]["entries"]["lib/walk.py"] = "0" * 64
        (rd / "world" / "team_space.json").write_text(json.dumps(man))
        chk = runjob.team_copy_check(rd, job, rec)
        assert {s: v["state"] for s, v in chk.items()} == {**{s: "match" for s in ents}, "B3": "differs"}
        assert chk["B3"]["changed"] == ["lib/walk.py"]
    finally:
        os.environ.clear()
        os.environ.update(env0)
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------- collect
def test_collect_gives_each_side_the_duel_rows():
    cfg = _cfg()
    with tempfile.TemporaryDirectory() as td:
        run = FakeTeamRun(Path(td) / "match")
        jobs = P.plan(P.runs_lines([run.rd], SPORT, td), cfg)
        work = Path(td) / "work"
        (work / "res").mkdir(parents=True)
        goals = {9101: (3, 0), 9102: (1, 1), 9103: (0, 0), 9104: (2, 1)}
        for j in jobs:
            rd = Path(td) / "rt" / j["id"]
            (rd / "world").mkdir(parents=True)
            a, b = goals[j["seed"]]
            stats = {f"{t}{i}": {"distance_m": 60.0 if t == "A" else 10.0, "falls": 1, "get_ups": 1, "touches": 9,
                                 "incapable": 0} for t in "AB" for i in (1, 2, 3)}
            (rd / "world" / "final.json").write_text(json.dumps({"steps": 60000, "scores": {"A": a, "B": b},
                                                                 "summary": {"stats": stats, "goals": []}}))
            seats = {s: {"from": f"{run.rd}:{s}", "applied": 100,
                         "gateway_requests": {"requests": 1, "model_calls": 0, "refused": 1}}
                     for ss in SIDES.values() for s in ss}
            (work / "res" / f"{j['id']}.json").write_text(json.dumps(
                {"job": j, "valid": True, "state": "judged", "wscores": {"A": a, "B": b}, "run_dir": str(rd),
                 "sides": {s: s[0] for s in seats}, "seats": seats, "sides_acted": {"A": True, "B": True},
                 "program_acted": True, "gateway_cut_ok": True}))
        jf = Path(td) / "jobs.jsonl"
        jf.write_text("".join(json.dumps(j) + "\n" for j in jobs))
        res = collect.collect([jf], work, cfg, events=False)
        assert res["format"] == "team" and res["task"] == C.team_view(cfg)["retest"]["task"]
        assert res["excluded"] == {}
        assert sorted(res["scores"]) == ["FX-M1-A", "FX-M1-B"]
        a = res["scores"]["FX-M1-A"]["final:1"]
        b = res["scores"]["FX-M1-B"]["final:1"]
        want = (1.0 + 0.5 + 0.5 + 2 / 3) / 4                       # the goals share per seed, 0.5 at 0:0
        assert abs(a["per_opponent"]["FX-M1-B"]["mean"] - want) < 1e-9 and a["per_opponent"]["FX-M1-B"]["n"] == 4
        assert abs(b["per_opponent"]["FX-M1-A"]["mean"] - (1 - want)) < 1e-9
        assert a["tiers"] == {"FX-M1-B": C.PEER}
        rows = {r["id"]: r for r in res["rows"]}
        ra = next(r for r in rows.values() if r["line"] == "FX-M1-A")
        assert ra["features"]["robots_walked_50m"] == 3 and ra["gateway"] == {"requests": 3, "model_calls": 0,
                                                                              "refused": 3}
        rb = next(r for r in rows.values() if r["line"] == "FX-M1-B")
        assert rb["features"]["robots_walked_50m"] == 0
        assert res["gateway"]["model_calls"] == 0 and res["gateway"]["replayed_jobs_with_log"] == 8
        nodes = res["tree"]["FX-M1-A"]["final:1"]["nodes"]
        assert nodes["moves"]["status"] == "pass"
        for n in ("holds_ball", "scores", "even_middle", "even_strongest"):     # limited to a platform tier
            assert nodes[n]["status"] == "untested", (n, nodes[n])
        assert res["tree"]["FX-M1-B"]["final:1"]["nodes"]["moves"]["status"] == "fail"
        # a side whose programs never acted is left out; the other side's row stands
        f = work / "res" / f"{jobs[0]['id']}.json"
        r = json.loads(f.read_text())
        r.update(sides_acted={"A": True, "B": False}, program_acted=False)
        f.write_text(json.dumps(r))
        res = collect.collect([jf], work, cfg, events=False)
        assert res["excluded"] == {"never_acted": [f"{jobs[0]['id']}:B"]}
        assert res["scores"]["FX-M1-A"]["final:1"]["per_opponent"]["FX-M1-B"]["n"] == 4
        assert res["scores"]["FX-M1-B"]["final:1"]["per_opponent"]["FX-M1-A"]["n"] == 3


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
