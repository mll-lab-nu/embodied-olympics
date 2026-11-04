"""soccer_hsl's retest-only platform level (soccer-rc-24, GROWTH2 11-04; sport.toml [devworld.practice_player]
platform_levels = [21], plugin.py PP_PLATFORM_LEVELS / SoccerMatch.pp_view / PracticePlayerProgram): at level 21 of
format match the platform seat's program is the practice player at its default mode, playing team B.

  - in process: a match at level 21 stepped with the program fed each view (platform_observe) and its commands
    applied (apply(OPP, ...)), as core/platform_seat.py does without a clock: the practice player issues commands, team
    B's robots move, it reads the declared true state and its mode is the default;
  - the Host (core/local.py, the platform seat in its own process): a short match plays, the episode's platform rows replay to the
    same state;
  - the level is refused for a duel, team_match, a practice world and a match without its platform seat, and it is
    in no format's levels, the official levels or anything /spec tells a seat.
Run in the sim image from the sport directory: PYTHONPATH=.:<repo> python3 tests/test_pp_platform_level.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("SOCCER_HALF_S", "10")
LEVEL = 21


def _sport():
    from core.episode import load_plugin
    return load_plugin(os.path.join(HERE, "plugin.py"))


def _cfg(**kw):
    from core.sport import MatchConfig
    base = dict(sport="soccer_hsl", format="match", seats=("A",), seed=7, level=LEVEL, track="athlete",
                platform_seat={"cpus": 4, "mode": "inline"})
    base.update(kw)
    return MatchConfig(**base)


def test_level_21_is_declared_retest_only():
    sport = _sport()
    import plugin
    decl = plugin.DECL
    assert plugin.PP_PLATFORM_LEVELS == (LEVEL,), plugin.PP_PLATFORM_LEVELS
    for name, f in decl["formats"].items():
        assert LEVEL not in (f.get("levels") or []), name
    assert LEVEL not in decl["official"]["levels"]
    assert "practice_player" in decl["package"]["private_official"]
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import sportlib
    assert sportlib.retest_levels(decl) == [LEVEL]
    from core.local import seat_spec
    sp = json.dumps(seat_spec(sport, _cfg(level=2, platform_seat=None), "A", plugin=os.path.join(HERE, "plugin.py")),
                    default=str)
    assert "practice_player" not in sp and "practice_truth" not in sp


def test_level_21_refused_outside_its_place():
    sport = _sport()
    for kw in (dict(format="duel", seats=("A", "B")),                       # a duel
               dict(format="team_match", seats=("A1", "A2", "A3")),         # one seat per robot
               dict(platform_seat=None),                                    # the world's own coach
               dict(params={"practice": {"opponent": "none", "seat": "A"}})):   # a practice world
        try:
            sport.build(_cfg(**kw))
        except ValueError as e:
            assert "level 21" in str(e), (kw, e)
        else:
            raise AssertionError(f"level {LEVEL} accepted with {kw}")


def test_level_21_practice_player_plays_team_b():
    import plugin
    sport = _sport()
    cfg = _cfg()
    m = sport.build(cfg)
    assert m.pp_mode == plugin.PRACTICE_DEFAULT and not m.w.coaches and m.platform_seats() == [plugin.OPP]
    prog = sport.platform_program(plugin.OPP, cfg)
    w = m.w
    start = {r: w.rob[r].xy(w.d).copy() for r in plugin.robots_of("B")}
    views = sent = applied = 0
    import time
    t_prog = 0.0
    for _ in range(750):                                   # 15 s of game time (kick-off included)
        m.step()
        obs = m.platform_observe(plugin.OPP, m.k)
        if obs is None:
            continue
        if views == 0:
            assert obs["spec"]["practice_player"]["mode"] == plugin.PRACTICE_DEFAULT
            assert obs["spec"]["action_level"] == "high" and obs["spec"]["team"] == "B"
        assert "practice_truth" in obs["state"]["referee"]
        views += 1
        t0 = time.perf_counter()
        res = prog.decide({"k": m.k, "unit": m.unit(), "obs": obs})
        t_prog += time.perf_counter() - t0
        for c in res["commands"]:
            sent += 1
            applied += "rejected" not in (m.apply(plugin.OPP, c) or {})
    moved = {r: float(((w.rob[r].xy(w.d) - start[r]) ** 2).sum() ** 0.5) for r in start}
    stats = prog.p.stats or {}
    print(f"  views {views} commands {sent} applied {applied} stats {stats} moved {moved} score {w.score} "
          f"program {1e3 * t_prog / max(1, views):.2f} ms per view", flush=True)
    assert views >= 100 and sent >= 50 and applied >= 0.5 * sent, (views, sent, applied)
    assert (stats.get("truth") or 0) > 0 and not stats.get("camera"), stats
    assert max(moved.values()) > 1.0, moved                # its field robots go for the ball
    assert "B" not in m.refused                            # team B is no seat of the match


def test_level_21_host_plays_and_replays():
    from core import local
    from core.episode import read_rows, replay
    import plugin
    sport = _sport()
    data = Path(tempfile.mkdtemp(prefix="hsl-pp21-"))
    cfg = _cfg(platform_seat=None, draws="goals")         # the Host sets it from sport.toml ([platform_seat]); a
                                                          # level full time ends it (no shoot-out: a short test)
    players = {"A": sport.players()["random"]({"your_robots": ["1", "2", "3"]}, "A", 7)}
    fin = local.play(sport, cfg, players, data=data, render=False, plugin=os.path.join(HERE, "plugin.py"))
    ps = fin["platform_seat"]["opponent"]
    assert ps["mode"] == "process" and not ps["failed"], ps    # its own process, as in a deployment
    rows = read_rows(data / "episode.jsonl")
    n = sum(1 for x in rows if x["ev"] == "cmd" and x["seat"] == plugin.OPP)
    print(f"  k {fin['k']} scores {fin['scores']} platform commands {ps['commands']} rows {n} program p99 "
          f"{(ps.get('program_s') or {}).get('p99')} s", flush=True)
    assert ps["commands"] > 50 and n > 0, (ps, n)
    rp = replay(_sport(), rows)
    assert rp["state_sha"] == fin["digest"], (rp["state_sha"], fin["digest"])


def main():
    import traceback
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f) and (len(sys.argv) < 2 or name in sys.argv[1:]):
            try:
                f()
                print("ok  ", name, flush=True)
            except Exception:  # noqa: BLE001
                bad += 1
                print("FAIL", name, flush=True)
                traceback.print_exc()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
