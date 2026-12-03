#!/usr/bin/env python3
"""framework/growth: re-test lines of a release competition and the configuration of the tree a line ran on.

  - plan.competition_lines(): one line per entrant from the collected fixtures of a competition (round robin with
    the seats alternating, a knock-out match after it), ordered by fixture.json carry_in position, each match with
    the seat the entrant sat in; the run a later fixture carried from is the one taken; built-in seats are no line;
  - plan.plan(): every job replays the entrant's own seat of that match (the seat changes from match to match);
  - a team format: one line per entrant with its side and seats per match; plan_team() plays each side's frozen
    programs, a model side without a checkpoint at that match with its own programs of the match (never its live
    entry);
  - config.for_tree(): the tree's own retest.toml when it fits the tree's tasks and levels, else the tool's shipped
    correction from a config directory (a template naming a task id the tree renamed; `dir` = the sport directory of a
    second event), else an error; check_tree() names what does not fit; find() takes a card id.

    python3 framework/growth/tests/test_release_lines.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.growth import config as C, plan as P  # noqa: E402


def _run(comp: Path, fid: str, k: int, seats: dict, carry: dict, labels: dict, valid=True) -> Path:
    rd = comp / fid / f"run-{k}"
    (rd / "world").mkdir(parents=True)
    (rd / "world" / "final.json").write_text(json.dumps({"scores": {s: 1 for s in seats}}))
    (rd / "verdict.json").write_text(json.dumps({"valid": valid}))
    (rd / "fixture.json").write_text(json.dumps({"fixture_id": fid, "labels": labels, "carry_in": carry,
                                                 "seats": {s: {"entry": e} for s, e in seats.items()}}))
    return rd


def _duel_comp(root: Path) -> Path:
    comp = root / "rel-x-champ"
    # round 1: a (A) vs b (B); round 2: b (A) vs a (B), played twice (run-1 void, run-2 taken by round 3's carry);
    # round 3 (knock-out): a (A) vs oracle (B)
    _run(comp, "F01", 1, {"A": "a@v1", "B": "b@v1"},
         {"A": {"line": "L-a", "position": 1}, "B": {"line": "L-b", "position": 1}}, {"round": 1})
    _run(comp, "F02", 1, {"A": "b@v1", "B": "a@v1"},
         {"A": {"line": "L-b", "position": 2, "from_run": "F01/run-1"},
          "B": {"line": "L-a", "position": 2, "from_run": "F01/run-1"}}, {"round": 2}, valid=False)
    _run(comp, "F02", 2, {"A": "b@v1", "B": "a@v1"},
         {"A": {"line": "L-b", "position": 2, "from_run": "F01/run-1"},
          "B": {"line": "L-a", "position": 2, "from_run": "F01/run-1"}}, {"round": 2})
    _run(comp, "F03", 1, {"A": "a@v1", "B": "oracle@v1"},
         {"A": {"line": "L-a", "position": 3, "from_run": "F02/run-1"}}, {"round": 3})
    (comp / "_controllers").mkdir()
    (comp / "ADHOC-1" / "run-1" / "world").mkdir(parents=True)        # a playable check: never a line
    return comp


def _duel_cfg() -> dict:
    return {"sport": "x", "kind": "duel", "retest": {
        "task": "x-match", "plays_as": "A", "seeds": [9101, 9102],
        "checkpoints": ["kickoff:1", "final:1", "final:2", "final:last"],
        "opponent": [{"tier": "middle", "id": "L2", "level": 2}, {"tier": "strong", "id": "L3", "level": 3},
                     {"tier": "strongest", "id": "PP", "level": 21}]}}


def test_competition_lines_follow_the_entrant():
    with tempfile.TemporaryDirectory() as td:
        comp = _duel_comp(Path(td))
        d = P.competition_lines(comp, "x", td)
        lines = {ln["entrant"]: ln for ln in d["lines"]}
        assert sorted(lines) == ["a", "b"], lines
        a = lines["a"]
        assert [(Path(m["run"]).parent.name, Path(m["run"]).name, m["seat"]) for m in a["matches"]] == \
            [("F01", "run-1", "A"), ("F02", "run-1", "B"), ("F03", "run-1", "A")], a["matches"]
        assert a["persistent_line"] == "L-a" and a["id"] == "rel-x-champ-a"
        b = lines["b"]
        assert [m["seat"] for m in b["matches"]] == ["B", "A"]
        jobs = P.plan(d, _duel_cfg(), tiers=["middle", "strongest"])
        ja = [j for j in jobs if j["line"] == "rel-x-champ-a"]
        # a: F01 (seat A; no deploy rows, so kick-off = full time: planned once), F02 (seat B), F03 (seat A; final:3
        # = final:last, planned once)
        got = sorted({(j["cp"], Path(j["run"]).parent.name, j["seat"]) for j in ja})
        assert got == [("final:2", "F02", "B"), ("final:3", "F03", "A"), ("kickoff:1", "F01", "A")], got
        assert len(ja) == 3 * 2 * 2 and {j["opponent"] for j in ja} == {"L2", "PP"}
        assert all(j["plays_as"] == "A" for j in jobs)


def test_fresh_fixtures_order_by_labels():
    with tempfile.TemporaryDirectory() as td:
        comp = Path(td) / "rel-x-arena"
        _run(comp, "F02", 1, {"A": "b@v1", "B": "a@v1"}, {"A": "none", "B": "none"}, {"order": 2})
        _run(comp, "F01", 1, {"A": "a@v1", "B": "b@v1"}, {"A": "none", "B": "none"}, {"order": 1})
        d = P.competition_lines(comp, "x", td)
        a = next(ln for ln in d["lines"] if ln["entrant"] == "a")
        assert [(Path(m["run"]).parent.name, m["seat"]) for m in a["matches"]] == [("F01", "A"), ("F02", "B")]


def test_team_competition_lines():
    with tempfile.TemporaryDirectory() as td:
        comp = Path(td) / "rel-team-champ"
        sides = {"A": ["A1", "A2"], "B": ["B1", "B2"]}

        def team_run(fid, a, b, pos_a, pos_b, rnd):
            seats = {"A1": a, "A2": a, "B1": b, "B2": b}
            carry = {s: {"line": f"L-{seats[s].split('@')[0]}", "position": (pos_a if s[0] == "A" else pos_b)}
                     for s in seats}
            rd = _run(comp, fid, 1, seats, carry, {"round": rnd})
            (rd / "task").mkdir()
            (rd / "task" / "taskspec.json").write_text(json.dumps({"slots": {"sides": [
                {"id": sd, "seats": [{"id": s} for s in ss]} for sd, ss in sides.items()]}}))
        team_run("F01", "a@v1", "b@v1", 1, 1, 1)
        team_run("F02", "c@v1", "a@v1", 1, 2, 2)
        d = P.competition_lines(comp, "x", td)
        a = next(ln for ln in d["lines"] if ln["entrant"] == "a")
        assert [(m["side"], m["seats"]) for m in a["matches"]] == [("A", ["A1", "A2"]), ("B", ["B1", "B2"])]
        cfg = {"sport": "x", "kind": "duel", "retest": {"task": "x-match", "seeds": [1, 2], "checkpoints": ["final:1"],
                                                        "team": {"task": "x-team", "en": "t"}}}
        cfg["retest"].setdefault("opponent", [])
        jobs = P.plan(d, cfg)
        assert jobs and all(j["kind"] == "team" for j in jobs)
        f02 = [j for j in jobs if Path(j["run"]).parent.name == "F02"]
        # F02: c's final:1 (side A); a is at its match 2 there (no checkpoint): its own frozen programs play side B
        assert f02, jobs
        sb = f02[0]["sides"]["B"]
        assert sb["line"] is None and all(v.get("run") and v["which"] == "final" for v in sb["seats"].values()), sb
        assert not any("entry" in v for v in sb["seats"].values())


def _tree(root: Path, tasks: list, sport_dir: str, levels: list, retest: str | None = None) -> Path:
    t = root / "tree"
    for k in tasks:
        (t / "tasks" / k).mkdir(parents=True)
    (t / "sports" / sport_dir).mkdir(parents=True)
    (t / "sports" / sport_dir / "sport.toml").write_text(
        f"[formats.match]\nlevels = {levels}\n[devworld.practice_player]\nplatform_levels = [21]\n")
    if retest:
        (t / "sports" / sport_dir / "retest.toml").write_text(retest)
    return t


RT = """schema = "eo-retest/1"
sport = "x"
kind = "duel"
status = "filled"
[retest]
task = "x-match"
seeds = [1]
[[retest.opponent]]
tier = "middle"
id = "L2"
level = {mid}
[[retest.opponent]]
tier = "strongest"
id = "PP"
level = 21
"""


def test_for_tree_takes_the_trees_own_file():
    with tempfile.TemporaryDirectory() as td:
        t = _tree(Path(td), ["x-match"], "x", [1, 2, 3], RT.format(mid=2))
        cfg, notes = C.for_tree("x", t)
        assert cfg["_path"] == str(t / "sports" / "x" / "retest.toml") and not notes
        bad = _tree(Path(td) / "b", ["x-match"], "x", [1, 2, 3], RT.format(mid=4))
        errs = C.check_tree(C.load(bad / "sports" / "x" / "retest.toml"), bad)
        assert errs and "level 4" in errs[0], errs
        try:
            C.for_tree("x", bad)
            raise AssertionError("a file naming an undeclared level must not be taken")
        except ValueError as e:
            assert "level 4" in str(e)


def test_corrected_file_from_a_config_dir():
    with tempfile.TemporaryDirectory() as td:
        good = (RT.format(mid=2).replace('sport = "x"', 'sport = "x_second"\ndir = "x"')
                .replace('task = "x-match"', 'task = "x-second"'))
        t = _tree(Path(td), ["x-second"], "x", [1, 2])
        (t / "sports" / "_retest_templates").mkdir()
        (t / "sports" / "_retest_templates" / "x_second.toml").write_text(good.replace('"x-second"', '"x-old-id"'))
        fixes = Path(td) / "fixes"
        fixes.mkdir()
        (fixes / "x_second.toml").write_text(good)
        try:
            C.for_tree("x_second", t)
            raise AssertionError("the tree's stale copy must not be taken")
        except ValueError as e:
            assert "x-old-id" in str(e)
        cfg, notes = C.for_tree("x_second", t, fixes=fixes)
        assert cfg["_path"] == str(fixes / "x_second.toml"), (cfg["_path"], notes)
        assert any("x-old-id" in n for n in notes), notes
        assert C.dir_of(cfg) == "x" and cfg["retest"]["task"] == "x-second"


def test_find_by_card():
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "sports"
        (sp / "y").mkdir(parents=True)
        (sp / "_retest_templates").mkdir()
        (sp / "y" / "retest.toml").write_text('sport = "y"\ncard = "y_card"\nstatus = "filled"\n')
        (sp / "_retest_templates" / "y_card.toml").write_text('sport = "y_card"\nstatus = "template"\n')
        assert C.find("y_card", sp) == sp / "y" / "retest.toml"          # the filled file before the template
        assert C.find("nothing", sp) is None


def test_series_lines_from_an_eo_series_state():
    """`eo checkpoint lines STATE_DIR --series`: one line per model entrant of a series run with `eo series`, its
    valid matches in order with the seat it sat in (the seats alternate); built-in seats and void matches are none;
    a state directory without --series is recognised; a team-format error and an empty result are one line."""
    import contextlib  # noqa: PLC0415
    import io  # noqa: PLC0415
    from framework.growth import cli  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        matches = {}
        for k, (a, b, status) in enumerate((("m@v1", "oracle@v1", "valid"), ("oracle@v1", "m@v1", "void"),
                                           ("m@v1", "oracle@v1", "valid")), start=1):
            rd = d / "runs" / f"ADHOC-{k}" / "run-1"
            rd.mkdir(parents=True)
            (rd.parent / "fixture.json").write_text(json.dumps({"seats": {"A": {"entry": a}, "B": {"entry": b}}}))
            matches[str(k)] = {"status": status, "run_dir": str(rd)}
        (d / "st").mkdir()
        (d / "st" / "state.json").write_text(json.dumps({"series": "S1", "matches": matches}))
        got = P.series_lines(d / "st", "drone", str(REPO))
        assert [ln["entrant"] for ln in got["lines"]] == ["m"], got
        assert [(Path(m["run"]).parent.name, m["seat"]) for m in got["lines"][0]["matches"]] == \
            [("ADHOC-1", "A"), ("ADHOC-3", "A")], got
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            assert cli.main(["checkpoint", "lines", str(d / "st"), "--sport", "drone", "--tree", str(REPO),
                             "--out", str(d / "L.json")]) == 0, err.getvalue()
            assert cli.main(["checkpoint", "lines", str(d / "runs" / "ADHOC-1" / "run-1"), "--runs", "--sport", "drone",
                             "--tree", str(REPO), "--out", str(d / "L2.json")]) == 2
        assert "S1-m" in out.getvalue()
        assert len(err.getvalue().strip().splitlines()) == 1, err.getvalue()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
