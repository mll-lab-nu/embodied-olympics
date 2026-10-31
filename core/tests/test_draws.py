"""Draws by fixture and review windows by unit end reason (core 0.5.2; Chi 10-28 / 10-30: a level football
round-robin match ends as a draw, playoffs and the open board go to the shoot-out; the half-time review is 600 s).

  - outcome.decide: with a draw point a level match is a draw (winner None, decided_by "draw"), a match decided before
    it keeps its winner, without one the last tiebreak decides (unchanged);
  - outcome.with_draws: a fixture that allows a draw for a sport without a draw point is refused, a point outside the
    sport's order too; a fixture that allows none leaves the config decided;
  - taskspec.fixture: RO_DRAWS and the fixture file's `draws`;
  - the realtime service: a level duel of a sport with a draw point ends as a draw when the fixture allows it (final.json
    decided_by draw, side_outcome drew / place 1, result ranks 1 and 1, the fresh replay agrees, the grader counts it
    complete and valid, reward draw 1, /spec result.draws) and goes to its last tiebreak when it does not;
  - review.windows_s: a unit ending for a declared reason takes its own window, the others review.window_s.
Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_draws.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_core as tc  # noqa: E402  (READY_TIMEOUT_S=1.5, START_TIMEOUT_S=5, BARRIER_LEAD_S=0.05)

from core import episode, local, outcome, taskspec  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.grading import grade  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import FINISHED, MatchConfig, Phase  # noqa: E402

DECL = {"sport": {"name": "fixture"}, "tiebreaks": {"order": ["score", "first_side"], "draw_after": "score"}}


def fixture_with_draws(point="score"):
    """A copy of the realtime fixture whose sport.toml declares [tiebreaks] with a draw point (None: none)."""
    d = Path(tempfile.mkdtemp(prefix="core-test-draws-")) / "fixture"
    shutil.copytree(Path(tc.PLUGIN).parent, d, ignore=shutil.ignore_patterns("__pycache__"))
    text = '\n[tiebreaks]\norder = ["score", "first_side"]\ntext = "more score wins, else side A"\n'
    if point:
        text += f'draw_after = "{point}"\n'
    (d / "sport.toml").write_text((d / "sport.toml").read_text() + text)
    return str(d / "plugin.py")


class Level:
    """A finished two-side match whose sides are level (scores 1 : 1)."""

    def __init__(self, a=1.0, b=1.0):
        self.sc = {"A": a, "B": b}

    def phase(self):
        return Phase(FINISHED, reason="match_over")

    def scores(self):
        return dict(self.sc)

    def tiebreaks(self):
        return [("score", lambda m: None if m.sc["A"] == m.sc["B"] else max(m.sc, key=m.sc.get)),
                ("first_side", lambda m: "A")]


def test_decide_with_and_without_a_draw_point():
    o = outcome.decide(Level(), draw_after="score")
    assert o.winner is None and o.decided_by == outcome.DRAW and o.draw and o.ranking == [], o
    o = outcome.decide(Level(), draw_after=None)
    assert o.winner == "A" and o.decided_by == "first_side" and not o.draw, o
    o = outcome.decide(Level(2.0, 1.0), draw_after="score")
    assert o.winner == "A" and o.decided_by == "score" and not o.draw, o
    o = outcome.decide(Level(), "B", "no_show", draw_after="score")          # a forfeit is never a draw
    assert o.winner == "A" and o.decided_by == "forfeit:no_show", o
    try:
        outcome.decide(Level(), draw_after="extra_time")
        raise AssertionError("a draw point the tiebreaks do not name was accepted")
    except RuntimeError as exc:
        assert "extra_time" in str(exc)


def test_with_draws():
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1)
    assert outcome.with_draws(cfg, DECL, False).draws is None
    assert outcome.with_draws(cfg, DECL, True).draws == "score"
    for decl in ({"sport": {"name": "x"}, "tiebreaks": {"order": ["score"]}},
                 {"sport": {"name": "x"}, "tiebreaks": {"order": ["score"], "draw_after": "goals"}}):
        try:
            outcome.with_draws(cfg, decl, True)
            raise AssertionError(f"{decl}: a fixture allowing a draw was accepted")
        except outcome.DrawError:
            pass
    assert outcome.with_draws(cfg, {"tiebreaks": {}}, False) is cfg
    d = cfg.__class__.from_json(outcome.with_draws(cfg, DECL, True).to_json())
    assert d.draws == "score" and "draws" not in cfg.to_json()              # recorded only when set


def test_fixture_binding():
    assert taskspec.fixture(("A", "B"), environ={})["draws"] is False
    assert taskspec.fixture(("A", "B"), environ={"RO_DRAWS": "1"})["draws"] is True
    f = Path(tempfile.mkdtemp(prefix="core-test-fx-")) / "fixture.json"
    f.write_text(json.dumps({"fixture_id": "X-1", "draws": False}))
    assert taskspec.fixture(("A", "B"), environ={"RO_DRAWS": "1", "RO_FIXTURE": str(f)})["draws"] is False
    f.write_text(json.dumps({"fixture_id": "X-1", "draws": True}))
    assert taskspec.fixture(("A", "B"), environ={"RO_FIXTURE": str(f)})["draws"] is True
    assert taskspec.declared("RO_DRAWS").kind == "fixture"


def duel(plugin, draws: bool, **env):
    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update({k: str(v) for k, v in env.items()})
    taskspec.reset()
    try:
        fx = {**taskspec.fixture(("A", "B")), "draws": draws}
        svc = RealtimeService(load_plugin(plugin), plugin, cfg, Path(tempfile.mkdtemp(prefix="core-test-")),
                              fixture=fx)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        taskspec.reset()
    threading.Thread(target=svc.loop, daemon=True).start()
    return svc, svc.routes(True)


def test_service_level_duel_is_a_draw_only_when_the_fixture_allows_it():
    plugin = fixture_with_draws()
    svc, post = duel(plugin, True)
    spec = post["spec"]("A", {})[1] if "spec" in post else svc.spec("A")[1]
    assert spec["result"]["draws"] is True and spec["result"]["draw_after"] == "score", spec["result"]
    fin = tc.run_all(svc, post, ["A", "B"])                   # nobody moves: 0 : 0
    assert fin["reason"] == "match_over" and fin["valid_trial"], fin["errors"]
    assert fin["match_winner"] is None and fin["decided_by"] == "draw" and fin["cfg"]["draws"] == "score", fin
    assert fin["side_outcome"] == {"A": {"result": "drew", "place": 1, "why": "draw"},
                                   "B": {"result": "drew", "place": 1, "why": "draw"}}, fin["side_outcome"]
    assert {s: v["rank"] for s, v in fin["result"]["sides"].items()} == {"A": 1, "B": 1}, fin["result"]
    rc = json.loads((svc.data / "replay_check.json").read_text())
    assert rc["decided_by"] == "draw" and rc["winner"] is None and fin["deterministic"], rc
    out = grade(fin, rc, {}, lambda d: {})
    assert out["valid_trial"] == 1 and out["draw"] == 1 and out["A_won"] == 0 and out["B_won"] == 0, out
    again = episode.replay(load_plugin(plugin), episode.read_rows(svc.data / "episode.jsonl"))
    assert again["decided_by"] == "draw", again
    # the same Task, a fixture that allows no draw (a playoff, the open board): decided by the last tiebreak
    svc, post = duel(plugin, False)
    assert svc.spec("A")[1]["result"]["draws"] is False
    fin = tc.run_all(svc, post, ["A", "B"])
    assert fin["match_winner"] == "A" and fin["decided_by"] == "first_side" and "draws" not in fin["cfg"], fin
    out = grade(fin, json.loads((svc.data / "replay_check.json").read_text()), {}, lambda d: {})
    assert out["valid_trial"] == 1 and out["draw"] == 0 and out["A_won"] == 1, out


def test_a_draw_for_a_sport_without_a_draw_point_is_refused():
    plugin = fixture_with_draws(None)
    try:
        duel(plugin, True)
        raise AssertionError("a fixture allowing a draw started a sport that declares no draw point")
    except outcome.DrawError as exc:
        assert "draw_after" in str(exc)


def test_local_play_and_testkit_draws():
    plugin = fixture_with_draws()
    sport = load_plugin(plugin)
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, draws="score")
    still = type("Still", (), {"act": lambda self, view: {"entity": "e0", "v": 0.0}})
    r = local.play(sport, cfg, {"A": still(), "B": still()}, render=False, plugin=plugin)
    assert r["winner"] is None and r["decided_by"] == "draw" and r.get("draw") is True, r


def test_review_window_by_reason():
    from types import SimpleNamespace
    ts = SimpleNamespace(timing={"review_s": 120.0}, review={"windows_s": {"half_time": 600.0}})
    svc = SimpleNamespace(ts=ts)
    rw = RealtimeService.review_window
    assert rw(svc) == 120.0 and rw(svc, "goal") == 120.0 and rw(svc, "half_time") == 600.0
    assert rw(SimpleNamespace(ts=SimpleNamespace(timing={"review_s": 60}, review={})), "half_time") == 60.0
    data = {"schema": "eo-taskspec/1", "review": {"window_s": 120, "windows_s": {"half_time": 600}}}
    assert taskspec.read_eo(data)["review"]["windows_s"] == {"half_time": 600}
    try:
        taskspec.read_eo({"schema": "eo-taskspec/1", "review": {"window_s": 120, "windows_s": {"half_time": -1}}})
        raise AssertionError("a negative review window was accepted")
    except ValueError:
        pass


def test_review_window_by_reason_in_a_match():
    """The fixture's units end for reason `unit`: a window declared for it (review.windows_s) sets the review's
    deadline at the freeze; /spec lists it."""
    import dataclasses
    svc, post = duel(tc.PLUGIN, False)
    svc.ts = dataclasses.replace(svc.ts, review={**svc.ts.review, "windows_s": {"unit": 4.0}})
    assert svc.review_window("unit") == 4.0 and svc.review_window("goal") == 1.5          # (test_core: 1.5)
    assert svc.spec("A")[1]["ready"]["review_timeout_by_reason_s"] == {"unit": 4.0}
    for s in ("A", "B"):
        threading.Thread(target=tc.play, args=(svc, post, s), kwargs={"review": False}, daemon=True).start()
    t = time.time()
    while svc.phase != "review" and time.time() - t < 30:
        time.sleep(0.002)
    assert svc.phase == "review", svc.phase
    left = svc.ready_deadline - time.monotonic()
    assert 3.5 <= left <= 4.0, left
    t = time.time()
    while svc.phase == "review" and time.time() - t < 10:
        time.sleep(0.005)
    assert 3.3 <= time.time() - t <= 5.0, time.time() - t           # nobody reviews: the window holds it
    tc.finish(svc)


def main():
    fails = 0
    for name, fn in [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]:
        try:
            fn()
            print("ok  ", name)
        except Exception:  # noqa: BLE001
            fails += 1
            print("FAIL", name)
            traceback.print_exc()
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
