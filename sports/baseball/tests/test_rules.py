"""rules.py (the 5-a-side game's rules engine: LL Majors / OBR 2026): pure unit tests, no simulator, one or more per
rule, plus whole half-innings and games. Run alone: python3 -m pytest sports/baseball/tests/test_rules.py -q."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import rules as R  # noqa: E402


def raises(exc, fn, *args, **kw) -> bool:
    """fn(*args) raises exc (no pytest: framework/skilleval/runtest.py imports test files in the sport's image)."""
    try:
        fn(*args, **kw)
    except exc:
        return True
    return False


def ev(g, name, *args, **kw):
    """Event `name` 0.1 s after the last one; its decisions."""
    return getattr(g, name)(g.t + 0.1, *args, **kw)


def pitch(g, kind, caught=True, bunt=False):
    """One pitch and its result (a strike also reports the catcher's catch); the play stays open."""
    d = ev(g, "pitch_released") + ev(g, "pitch_reached_batter") + ev(g, "pitch_result", kind, bunt=bunt)
    if kind in ("called_strike", "swinging_strike"):
        d += ev(g, "catcher_caught", caught)
    return d


def call(g, kind, **kw):
    """A pitch not put in play, then the ball back to the pitcher."""
    return pitch(g, kind, **kw) + ev(g, "time")


def walk(g):
    return sum((call(g, "ball") for _ in range(4)), [])


def strikeout(g):
    return sum((call(g, "called_strike") for _ in range(3)), [])


def kinds(ds, kind):
    return [d for d in ds if d["kind"] == kind]


def runner(g, rid):
    return next((r for r in g.runners() if r["rid"] == rid), None)


def run(g, rid, n):
    """Runner rid leaves its base (if on it) and touches the next n bases."""
    d = []
    for _ in range(n):
        r = runner(g, rid)
        if r is None or r["scored"]:
            break
        if r["base"] >= 1 and r["on_base"]:
            d += ev(g, "runner_left_base", rid, r["base"])
        d += ev(g, "base_touched", rid, r["base"] + 1)
    return d


def batted(g, bunt=False):
    """A pitch put in play (fair/foul not yet judged); the batter-runner's id."""
    b = g.batter
    pitch(g, "in_play", bunt=bunt)
    return b


def hit(g, n, infield=False):
    """A fair ball: every runner (the lead one first) and the batter-runner advance n bases, then time."""
    batted(g)
    d = ev(g, "fair", infield)
    for r in sorted(g.runners(), key=lambda r: -r["start"]):
        d += run(g, r["rid"], n)
    return d + ev(g, "time")


def to_the_end(g):
    while not g.over:
        strikeout(g)
    return g


# ---------------------------------------------------------------------- start, count, batter's awards
def test_start_and_the_lot():
    g = R.Game(seed=7)
    assert (g.phase, g.batting(), g.fielding(), g.batter, g.count(), g.inning, g.top) == \
           ("pitch", "A", "B", 0, (0, 0, 0), 1, True)
    assert g.lot == R.draw_lot(7) == R.Game(seed=7).lot
    assert {R.draw_lot(s) for s in range(20)} == {"A", "B"}
    assert R.Game(lot="B").lot == "B"


def test_count_and_strikeout():
    g = R.Game()
    call(g, "ball")
    call(g, "called_strike")
    call(g, "swinging_strike")
    assert g.count() == (1, 2, 0) and g.batter == 0
    d = call(g, "called_strike")
    assert kinds(d, "out")[0]["rule"] == "OBR 5.09(a)(2)"
    assert (g.count(), g.batter, g.pa["A"]) == ((0, 0, 1), 1, 1)


def test_foul_is_a_strike_until_two_strikes():
    g = R.Game()
    pitch(g, "foul")
    assert (g.phase, g.strikes) == ("dead", 1)       # a foul is a dead ball (5.06(c)(5))
    ev(g, "time")
    call(g, "foul")
    for _ in range(3):
        d = call(g, "foul")
    assert g.count() == (0, 2, 0) and "no strike" in kinds(d, "count")[0]["text"]
    batted(g)                                         # a batted ball judged foul later: the same
    ev(g, "foul")
    ev(g, "time")
    assert g.count() == (0, 2, 0) and g.runners() == [] and g.batter == 0


def test_foul_returns_runners():
    g = R.Game()
    walk(g)
    ev(g, "pitch_released")
    ev(g, "pitch_reached_batter")
    run(g, 0, 1)                                      # steals 2nd on the pitch
    assert g.bases() == [None, 0, None]
    d = ev(g, "pitch_result", "foul")
    assert g.bases() == [0, None, None] and kinds(d, "return")[0]["rule"] == "OBR 5.06(c)(5)"


def test_foul_tip_is_a_strike_and_the_ball_stays_live():
    g = R.Game()
    walk(g)
    call(g, "foul_tip")
    assert g.strikes == 1
    call(g, "called_strike")
    ev(g, "pitch_released")
    ev(g, "pitch_reached_batter")
    d = ev(g, "pitch_result", "foul_tip")            # caught by definition: strike three
    assert g.outs == 1 and kinds(d, "out")[0]["rule"] == "OBR 5.09(a)(2)" and g.phase == "live"
    run(g, 0, 1)                                      # the runner steals on it
    ev(g, "time")
    assert g.bases() == [None, 0, None]


def test_bunted_foul_with_two_strikes_is_a_strikeout():
    g = R.Game()
    call(g, "foul", bunt=True)
    assert g.strikes == 1
    call(g, "called_strike")
    d = call(g, "foul", bunt=True)
    assert g.outs == 1 and kinds(d, "out")[0]["rule"] == "OBR 5.09(a)(4)"
    call(g, "called_strike")
    call(g, "called_strike")
    batted(g, bunt=True)
    d = ev(g, "foul")
    assert g.outs == 2 and kinds(d, "out")[0]["rule"] == "OBR 5.09(a)(4)"


def test_walk_moves_only_forced_runners():
    g = R.Game()
    hit(g, 2)                                         # 0 on 2nd
    d = walk(g)                                       # 1 walks: 2nd is not forced
    assert g.bases() == [1, 0, None] and kinds(d, "award")[0]["rule"] == "OBR 5.05(b)(1)"
    walk(g)                                           # loaded: 2, 1, 0
    assert g.bases() == [2, 1, 0] and g.runs["A"] == 0


def test_bases_loaded_walk_scores():
    g = R.Game()
    for _ in range(3):
        walk(g)
    d = walk(g)
    assert g.bases() == [3, 2, 1] and g.runs["A"] == 1 and kinds(d, "run")[0]["who"] == 0
    assert (g.hits["A"], g.outs) == (0, 0)


def test_hit_by_pitch_is_dead_and_moves_only_forced_runners():
    g = R.Game()
    hit(g, 2)                                         # 0 on 2nd
    ev(g, "pitch_released")
    ev(g, "pitch_reached_batter")
    run(g, 0, 1)                                      # steals 3rd on the pitch
    d = ev(g, "pitch_result", "hbp")
    assert g.phase == "dead" and g.bases() == [1, 0, None]   # back to 2nd: not forced
    assert kinds(d, "award")[0]["who"] == 1
    ev(g, "time")
    assert (g.hits["A"], g.pa["A"], g.batter) == (1, 2, 2)



def test_pitch_touching_the_batter_unawarded_is_dead():
    """5.05(b)(2), 5.06(c)(1): a pitch touching the batter called a ball or a strike is dead: no award, the runners back
    to their bases at the pitch; a third strike so is held (no dropped third strike: the batter out)."""
    g = R.Game()
    hit(g, 2)                                         # 0 on 2nd
    ev(g, "pitch_released")
    ev(g, "pitch_reached_batter")
    run(g, 0, 1)                                      # steals 3rd on the pitch
    d = ev(g, "pitch_result", "ball", touched=True)
    assert g.phase == "dead" and g.bases() == [None, 0, None] and not kinds(d, "award") and g.balls == 1
    ev(g, "time")
    for _ in range(2):
        call(g, "called_strike")
    ev(g, "pitch_released")
    ev(g, "pitch_reached_batter")
    d = ev(g, "pitch_result", "called_strike", touched=True)
    assert g.phase == "dead" and g.outs == 1 and kinds(d, "out"), d
    g = R.Game()
    ev(g, "pitch_released")
    assert raises(ValueError, ev, g, "pitch_result", "foul", touched=True)

# ---------------------------------------------------------------------- dropped third strike (LL 6.09(b))
def test_dropped_third_strike_first_occupied_fewer_than_two_out_batter_out():
    g = R.Game()
    walk(g)
    call(g, "called_strike")
    call(g, "called_strike")
    d = pitch(g, "swinging_strike", caught=False)
    assert g.outs == 1 and kinds(d, "out")[0]["rule"].startswith("OBR 5.09(a)(3)")
    assert runner(g, 1) is None and g.bases() == [0, None, None]


def test_dropped_third_strike_with_two_out_batter_may_run():
    g = R.Game()
    strikeout(g)
    strikeout(g)
    walk(g)                                           # 2 on 1st, 2 out
    call(g, "called_strike")
    call(g, "called_strike")
    d = pitch(g, "swinging_strike", caught=False)    # 3
    assert kinds(d, "batter_runner")[0]["rule"].startswith("LL 6.09(b)") and g.outs == 2
    assert g.forced() == [2, 3]
    run(g, 3, 1)
    run(g, 2, 1)
    ev(g, "time")
    assert (g.bases(), g.outs, g.hits["A"]) == ([3, 2, None], 2, 0)


def test_dropped_third_strike_first_empty_batter_thrown_out():
    g = R.Game()
    call(g, "called_strike")
    call(g, "called_strike")
    d = pitch(g, "swinging_strike", caught=False)
    assert kinds(d, "batter_runner") and g.outs == 0
    d = ev(g, "force_base", "1B", 1)
    assert g.outs == 1 and kinds(d, "out")[0]["rule"] == "OBR 5.09(a)(10)"


# ---------------------------------------------------------------------- force, tag, tag-up, overtaking, overrun
def test_three_up_three_down():
    g = R.Game()
    strikeout(g)                                      # 0
    batted(g)
    ev(g, "fly_caught", "CF")                         # 1
    ev(g, "time")
    batted(g)
    ev(g, "fair")
    d = ev(g, "force_base", "1B", 1)                  # 2: ground out
    assert kinds(d, "half_over")[0]["rule"] == "OBR 5.09(e)"
    assert (g.inning, g.top, g.batting(), g.outs, g.phase) == (1, False, "B", 0, "dead")
    assert ev(g, "base_touched", 2, 1) == []          # the play is over
    ev(g, "time")
    assert (g.phase, g.batter, g.order["A"], g.runs) == ("pitch", 0, 3, {"A": 0, "B": 0})


def test_double_play_force_at_second_then_first():
    g = R.Game()
    walk(g)
    batted(g)
    ev(g, "fair")
    ev(g, "runner_left_base", 0, 1)
    assert g.forced() == [0, 1]
    d = ev(g, "force_base", "SS", 2) + ev(g, "force_base", "1B", 1)
    assert [x["who"] for x in kinds(d, "out")] == [0, 1] and g.outs == 2
    assert [x["rule"] for x in kinds(d, "out")] == ["OBR 5.09(b)(6)", "OBR 5.09(a)(10)"]
    ev(g, "time")
    assert g.bases() == [None] * 3 and g.hits["A"] == 0


def test_force_removed_when_the_following_runner_is_out():
    g = R.Game()
    walk(g)
    batted(g)
    ev(g, "fair")
    ev(g, "runner_left_base", 0, 1)
    ev(g, "force_base", "1B", 1)                      # the batter-runner out first
    assert g.forced() == []
    assert not kinds(ev(g, "force_base", "SS", 2), "out")   # no force any more: a tag is needed
    d = ev(g, "tag", "SS", 0)
    assert kinds(d, "out")[0]["rule"] == "OBR 5.09(b)(4)" and g.outs == 2


def test_tag_off_base_is_out_on_base_safe():
    g = R.Game()
    walk(g)
    ev(g, "pitch_released")
    ev(g, "pitch_reached_batter")
    ev(g, "runner_left_base", 0, 1)
    ev(g, "base_touched", 0, 1)
    assert ev(g, "tag", "1B", 0) == []
    ev(g, "runner_left_base", 0, 1)
    d = ev(g, "tag", "1B", 0)
    assert g.outs == 1 and kinds(d, "out")[0]["rule"] == "OBR 5.09(b)(4)"


def test_caught_fly_tag_up_scores_and_a_runner_is_doubled_off():
    g = R.Game()
    hit(g, 3)                                         # 0 on 3rd
    walk(g)                                           # 1 on 1st
    batted(g)                                         # 2
    ev(g, "runner_left_base", 1, 1)                   # the runner on 1st runs, 0 stays on 3rd
    ev(g, "fly_caught", "CF")
    assert g.outs == 1 and g.must_retouch() == [1] and runner(g, 1)["base"] == 1
    d = run(g, 0, 1)                                  # tags up and scores (a sacrifice fly)
    assert g.runs["A"] == 1 and kinds(d, "run")
    d = ev(g, "force_base", "1B", 1)                  # the appeal: doubled off
    assert [(x["who"], x["rule"]) for x in kinds(d, "out")] == [(1, "OBR 5.09(c)(1)")] and g.outs == 2
    ev(g, "time")
    assert g.bases() == [None] * 3 and g.runs["A"] == 1


def test_retouch_then_safe_and_may_advance():
    g = R.Game()
    walk(g)
    batted(g)
    ev(g, "runner_left_base", 0, 1)
    ev(g, "fly_caught", "LF")
    assert g.must_retouch() == [0]
    ev(g, "base_touched", 0, 2)                       # not credited before the retouch
    assert runner(g, 0)["base"] == 1
    d = ev(g, "base_touched", 0, 1)
    assert kinds(d, "retouch") and g.must_retouch() == []
    assert ev(g, "force_base", "1B", 1) == []
    run(g, 0, 1)                                      # tag-up advance
    ev(g, "time")
    assert (g.bases(), g.outs) == ([None, 0, None], 1)


def test_tagged_before_retouching_is_out():
    g = R.Game()
    walk(g)
    batted(g)
    ev(g, "runner_left_base", 0, 1)
    ev(g, "fly_caught", "LF")
    d = ev(g, "tag", "SS", 0)
    assert kinds(d, "out")[0]["rule"] == "OBR 5.09(b)(5)" and g.outs == 2


def test_overtaking_a_preceding_runner_is_out():
    g = R.Game()
    hit(g, 2)                                         # 0 on 2nd
    batted(g)
    ev(g, "fair")                                     # 1
    run(g, 1, 2)                                      # the batter-runner reaches 2nd too: not past 0 yet
    assert g.outs == 0
    d = run(g, 1, 1)                                  # to 3rd, ahead of 0
    assert [(x["who"], x["rule"]) for x in kinds(d, "out")] == [(1, "OBR 5.09(b)(9)")]


def test_overrunning_first_and_returning_is_safe():
    g = R.Game()
    batted(g)
    ev(g, "fair")
    ev(g, "base_touched", 0, 1)
    ev(g, "runner_left_base", 0, 1, overrun=True)
    assert runner(g, 0)["protected"] and ev(g, "tag", "1B", 0) == []
    ev(g, "base_touched", 0, 1)
    ev(g, "time")
    assert (g.bases(), g.outs, g.hits["A"]) == ([0, None, None], 0, 1)


def test_overrun_then_turning_to_second_is_liable():
    g = R.Game()
    batted(g)
    ev(g, "fair")
    ev(g, "base_touched", 0, 1)
    ev(g, "runner_left_base", 0, 1, overrun=True)
    ev(g, "runner_left_base", 0, 1)                   # the world: it attempts 2nd
    d = ev(g, "tag", "1B", 0)
    assert [x["who"] for x in kinds(d, "out")] == [0] and g.outs == 1


def test_two_runners_on_a_base():
    g = R.Game()
    walk(g)
    walk(g)                                           # 1 on 1st, 0 on 2nd
    batted(g)
    ev(g, "fair")                                     # 2
    run(g, 0, 1)
    run(g, 1, 1)
    ev(g, "runner_left_base", 0, 3)
    ev(g, "base_touched", 0, 2)                       # 0 retreats to 2nd: the force is reinstated
    assert 0 in g.forced()
    assert ev(g, "tag", "SS", 1) == []                # 1 holds 2nd: the forced runner lost it
    d = ev(g, "tag", "SS", 0)
    assert kinds(d, "out")[0]["rule"] == "OBR 5.09(b)(6)"
    g = R.Game()
    hit(g, 2)                                         # 0 on 2nd, not forced
    batted(g)
    ev(g, "fair")
    run(g, 1, 2)                                      # the batter-runner reaches 2nd as well
    d = ev(g, "tag", "SS", 1)                         # the preceding runner is entitled to it
    assert kinds(d, "out")[0]["rule"] == "OBR 5.06(a)(2)" and runner(g, 0)["base"] == 2


def test_abandoning_at_time():
    g = R.Game()
    walk(g)
    batted(g)
    ev(g, "fair")                                     # 1 never runs
    ev(g, "runner_left_base", 0, 1)                   # 0 stops between 1st and 2nd
    d = ev(g, "time")
    assert [x["who"] for x in kinds(d, "out")] == [1] and "D6" in kinds(d, "out")[0]["rule"]
    assert kinds(d, "return")[0]["who"] == 0 and g.bases() == [0, None, None] and g.outs == 1


# ---------------------------------------------------------------------- infield fly, awards, obstruction
def test_infield_fly_dropped_fair():
    g = R.Game()
    walk(g)
    walk(g)
    strikeout(g)                                      # 1 on 1st, 0 on 2nd, 1 out
    batted(g)
    assert g.infield_fly_possible()
    assert kinds(ev(g, "infield_fly"), "infield_fly")
    d = ev(g, "fair")                                 # dropped: the batter is out all the same
    assert g.outs == 2 and kinds(d, "out")[0]["rule"] == "OBR 5.09(a)(5)"
    assert g.forced() == [] and ev(g, "force_base", "SS", 2) == []
    ev(g, "time")
    assert g.bases() == [1, 0, None]
    batted(g)                                         # 2 out: no infield fly
    assert not g.infield_fly_possible() and raises(ValueError, g.infield_fly, g.t + 0.1)


def test_infield_fly_caught_and_infield_fly_foul():
    g = R.Game()
    walk(g)
    walk(g)
    batted(g)
    ev(g, "infield_fly")
    ev(g, "runner_left_base", 0, 2)
    d = ev(g, "fly_caught", "SS")
    assert g.outs == 1 and g.must_retouch() == [0] and "infield fly" in kinds(d, "out")[0]["rule"]
    ev(g, "base_touched", 0, 2)
    ev(g, "time")
    batted(g)
    ev(g, "infield_fly")
    d = ev(g, "foul")                                 # a declared infield fly that falls foul: a foul ball
    assert g.outs == 1 and g.strikes == 1 and kinds(d, "count")
    assert raises(ValueError, R.Game().infield_fly, 1.0)


def test_overthrow_out_of_play_awards_two_bases_from_the_throw():
    g = R.Game()
    hit(g, 2)                                         # 0 on 2nd
    batted(g)
    ev(g, "fair")                                     # 1
    run(g, 0, 1)                                      # 0 on 3rd when the throw is made
    t_throw = g.t
    ev(g, "runner_left_base", 0, 3)
    d = ev(g, "out_of_play", "thrown", t_throw=t_throw)
    assert g.phase == "dead" and runner(g, 1)["base"] == 2 and g.runs["A"] == 1
    assert {x["rule"] for x in kinds(d, "award")} == {"OBR 5.06(b)(4)(G)"}
    ev(g, "time")
    assert (g.bases(), g.hits["A"]) == ([None, 1, None], 1)   # reached on the throw: not a hit


def test_ground_rule_double_and_home_run():
    g = R.Game()
    walk(g)
    batted(g)
    ev(g, "out_of_play", "ground_rule_double")
    assert g.bases() == [None, 1, 0] and g.phase == "dead"
    ev(g, "time")
    batted(g)
    d = ev(g, "out_of_play", "home_run")
    assert [x["who"] for x in kinds(d, "run")] == [0, 1, 2] and g.bases() == [None] * 3
    ev(g, "time")
    assert (g.runs["A"], g.hits["A"]) == (3, 2)


def test_obstruction_awards_and_catchers_interference():
    g = R.Game()
    walk(g)
    batted(g)
    ev(g, "fair")
    ev(g, "runner_left_base", 0, 1)
    d = ev(g, "obstruction", 0, 2)
    assert g.phase == "dead" and g.bases() == [1, 0, None]   # the batter-runner gets 1st (D8)
    assert kinds(d, "award")[0]["rule"] == "OBR 6.01(h)"
    g = R.Game()
    walk(g)
    ev(g, "pitch_released")
    ev(g, "pitch_reached_batter")
    d = ev(g, "obstruction", 1, 1)                    # the batter: catcher's interference
    assert g.bases() == [1, 0, None] and "6.01(c)" in kinds(d, "award")[0]["rule"]


def test_interference_is_out_and_dead():
    g = R.Game()
    walk(g)
    batted(g)
    ev(g, "fair")
    ev(g, "runner_left_base", 0, 1)
    d = ev(g, "interference", 0)
    assert g.outs == 1 and g.phase == "dead" and g.bases() == [1, None, None]
    assert kinds(d, "out")[0]["rule"] == "OBR 6.01(a)"
    g = R.Game()
    walk(g)
    ev(g, "pitch_released")
    ev(g, "pitch_reached_batter")
    run(g, 0, 1)
    d = ev(g, "interference", 1)                      # the batter interferes with the catcher
    assert g.outs == 1 and g.bases() == [0, None, None] and kinds(d, "out")[0]["rule"] == "OBR 6.03(a)(3)"


# ---------------------------------------------------------------------- the time play (OBR 5.08(a))
def test_no_run_when_the_third_out_is_the_batter_runner_before_first():
    g = R.Game()
    hit(g, 3)
    strikeout(g)
    strikeout(g)                                      # 0 on 3rd, 2 out
    batted(g)
    ev(g, "fair")                                     # 3
    run(g, 0, 1)                                      # crosses the plate before the out at 1st
    assert g.runs["A"] == 0                           # pending
    d = ev(g, "force_base", "1B", 1)
    assert g.runs["A"] == 0 and kinds(d, "run_void")[0]["rule"] == "OBR 5.08(a)" and kinds(d, "half_over")


def test_no_run_when_the_third_out_is_a_force():
    g = R.Game()
    hit(g, 3)
    walk(g)
    strikeout(g)
    strikeout(g)                                      # 0 on 3rd, 1 on 1st, 2 out
    batted(g)
    ev(g, "fair")
    run(g, 0, 1)
    d = ev(g, "runner_left_base", 1, 1) + ev(g, "force_base", "SS", 2)
    assert g.runs["A"] == 0 and kinds(d, "run_void") and kinds(d, "half_over")


def test_run_counts_when_it_crosses_before_a_tag_third_out():
    g = R.Game()
    hit(g, 2)
    strikeout(g)
    strikeout(g)                                      # 0 on 2nd, 2 out
    batted(g)
    ev(g, "fair")                                     # 3
    ev(g, "base_touched", 3, 1)
    run(g, 0, 2)
    assert g.runs["A"] == 1
    ev(g, "runner_left_base", 3, 1)
    d = ev(g, "tag", "SS", 3)                         # thrown out stretching: a tag, not a force
    assert g.runs["A"] == 1 and kinds(d, "half_over") and g.hits["A"] == 2


def test_run_counts_when_a_runner_is_doubled_off_for_the_third_out():
    g = R.Game()
    strikeout(g)
    hit(g, 3)
    walk(g)                                           # 1 out, 1 on 3rd, 2 on 1st
    batted(g)
    ev(g, "runner_left_base", 2, 1)
    ev(g, "fly_caught", "CF")                         # 2 out
    run(g, 1, 1)                                      # tags up and scores first
    assert g.runs["A"] == 1
    d = ev(g, "force_base", "1B", 1)                  # the appeal is the third out: a time play
    assert g.runs["A"] == 1 and kinds(d, "half_over")


# ---------------------------------------------------------------------- the run cap (D1)
def test_run_cap_stops_the_play_at_the_fifth_run():
    g = R.Game()
    for _ in range(5):
        walk(g)                                       # 2 runs, bases loaded
    hit(g, 2)                                         # 2 more; runners on 2nd and 3rd
    assert (g.runs["A"], g.bases()) == (4, [None, 0, 4])
    batted(g)
    ev(g, "fair")
    d = run(g, 4, 1)                                  # the 5th run: the half is over at once
    assert g.runs["A"] == 5 and kinds(d, "half_over")[0]["rule"] == "D1" and g.batting() == "B"
    assert run(g, 0, 2) == [] and g.runs["A"] == 5    # the runner behind does not score


def test_run_cap_voids_the_later_runs_of_a_home_run():
    g = R.Game()
    for _ in range(5):
        walk(g)                                       # 2 runs, bases loaded
    batted(g)
    d = ev(g, "out_of_play", "home_run")
    assert g.runs["A"] == 5 and len(kinds(d, "run")) == 3 and [x["who"] for x in kinds(d, "run_void")] == [0]
    assert (g.top, g.hits["A"]) == (False, 1)


# ---------------------------------------------------------------------- LL 7.13: leaving early
def test_runner_may_not_leave_before_the_pitch_reaches_the_batter():
    g = R.Game()
    walk(g)
    assert not g.may_leave(0)
    ev(g, "pitch_released")
    assert not g.may_leave(0)
    ev(g, "pitch_reached_batter")
    assert g.may_leave(0) and not g.may_leave(3)


def test_left_early_steal_is_returned_without_an_out():
    g = R.Game()
    walk(g)
    ev(g, "pitch_released")
    d = ev(g, "runner_left_base", 0, 1)
    assert kinds(d, "left_early")[0]["rule"] == "LL 7.13" and runner(g, 0)["left_early"]
    ev(g, "base_touched", 0, 2)
    ev(g, "pitch_reached_batter")
    ev(g, "pitch_result", "ball")
    assert g.bases() == [None, 0, None]
    d = ev(g, "time")
    assert g.bases() == [0, None, None] and g.outs == 0 and kinds(d, "return")[0]["rule"] == "LL 7.13"


def test_left_early_out_stands():
    g = R.Game()
    walk(g)
    assert kinds(ev(g, "runner_left_base", 0, 1), "left_early")   # before the pitch
    ev(g, "tag", "P", 0)
    assert g.outs == 1 and g.bases() == [None] * 3


def test_left_early_on_a_single_examples_3_and_8():
    g = R.Game()
    hit(g, 3)                                         # 0 on 3rd
    ev(g, "pitch_released")
    ev(g, "runner_left_base", 0, 3)
    ev(g, "pitch_reached_batter")
    ev(g, "pitch_result", "in_play")
    ev(g, "fair")
    run(g, 0, 1)                                      # crosses the plate
    run(g, 1, 1)
    assert g.runs["A"] == 0                           # the flagged play's runs wait for its end
    d = ev(g, "time")
    assert (g.runs["A"], g.bases(), g.hits["A"]) == (0, [1, None, 0], 2) and kinds(d, "return")
    g = R.Game()
    walk(g)
    walk(g)                                           # 1 on 1st, 0 on 2nd
    ev(g, "pitch_released")
    ev(g, "runner_left_base", 1, 1)
    ev(g, "pitch_reached_batter")
    ev(g, "pitch_result", "in_play")
    ev(g, "fair")
    run(g, 0, 2)                                      # 0 scores, 1 to 3rd, the batter to 1st
    run(g, 1, 2)
    run(g, 2, 1)
    ev(g, "time")
    assert (g.runs["A"], g.bases()) == (0, [2, 1, 0])  # LL 7.13 Example 8: 2nd and 3rd


def test_left_early_infield_hit_with_bases_loaded_no_run():
    g = R.Game()
    for _ in range(3):
        walk(g)                                       # 2 on 1st, 1 on 2nd, 0 on 3rd
    ev(g, "pitch_released")
    ev(g, "runner_left_base", 2, 1)
    ev(g, "pitch_reached_batter")
    ev(g, "pitch_result", "in_play", bunt=True)
    ev(g, "fair", True)
    for rid in (0, 1, 2, 3):
        run(g, rid, 1)
    d = ev(g, "time")
    assert (g.runs["A"], g.outs, g.bases()) == (0, 0, [3, 2, 1])
    assert kinds(d, "run_void")[0]["rule"] == "LL 7.13(c)" and runner(g, 0) is None


def test_left_early_walk_with_bases_loaded_scores():
    g = R.Game()
    for _ in range(3):
        walk(g)
    for _ in range(3):
        call(g, "ball")
    ev(g, "pitch_released")
    ev(g, "runner_left_base", 0, 3)
    ev(g, "pitch_reached_batter")
    ev(g, "pitch_result", "ball")
    d = ev(g, "time")
    assert (g.runs["A"], g.bases()) == (1, [3, 2, 1]) and kinds(d, "run")   # LL 7.13 Example 16


# ---------------------------------------------------------------------- innings, the end of the game
def test_batter_due_on_base_is_skipped():
    g = R.Game()
    hit(g, 3)                                         # 0 on 3rd
    strikeout(g)
    strikeout(g)
    walk(g)
    walk(g)                                           # 4 on 1st, 3 on 2nd, 0 on 3rd: 0 is due
    assert g.bases() == [4, 3, 0] and g.batter == 1 == g.next_batter()


def test_home_leading_after_the_top_of_the_last_inning_skips_the_bottom():
    g = R.Game()
    for _ in range(3):
        strikeout(g)
    hit(g, 2)
    hit(g, 2)                                         # B scores in the 1st: not a walk-off
    assert g.runs == {"A": 0, "B": 1} and not g.over
    for _ in range(6):
        strikeout(g)
    assert (g.over, g.winner(), g.tiebreak, g.inning, g.top) == (True, "B", "runs", 2, True)


def test_walk_off_ends_the_game():
    g = R.Game()
    for _ in range(9):
        strikeout(g)
    assert (g.inning, g.top) == (2, False)
    hit(g, 2)
    d = hit(g, 2)
    assert (g.over, g.winner(), g.runs) == (True, "B", {"A": 0, "B": 1})
    assert kinds(d, "game_over")[0]["rule"] == "OBR 7.01(g)(3)"
    assert raises(RuntimeError, g.pitch_released, g.t + 1) and ev(g, "base_touched", 0, 1) == []


def test_level_after_the_extra_innings_more_hits_wins():
    g = R.Game()
    hit(g, 1)                                         # A's single, stranded
    to_the_end(g)                                     # 0-0: two extra innings, each half with a runner on 2nd
    assert (g.runs, g.hits, g.inning, g.top) == ({"A": 0, "B": 0}, {"A": 1, "B": 0}, 2 + R.EXTRA_INNINGS, False)
    assert len(kinds(g.log, "placed_runner")) == 2 * R.EXTRA_INNINGS and len(kinds(g.log, "half_over")) == 8
    assert (g.winner(), g.tiebreak) == ("A", "hits")
    assert kinds(g.log, "game_over")[0]["tiebreak"] == "hits"


def test_level_in_runs_and_hits_goes_to_the_lot():
    for lot in "AB":
        seed = next(s for s in range(100) if R.draw_lot(s) == lot)
        g = to_the_end(R.Game(seed=seed))
        assert (g.winner(), g.tiebreak, g.inning, g.runs) == (lot, "lot", 4, {"A": 0, "B": 0})


def level_after_two(g):
    """1-1 after the two innings (2 hits each): the first extra inning's top half begins."""
    hit(g, 2)
    hit(g, 2)                                         # A 1-0
    for _ in range(3):
        strikeout(g)
    hit(g, 2)
    hit(g, 2)                                         # B ties in the 1st: not a walk-off
    for _ in range(9):
        strikeout(g)                                  # the rest of the 1st and the whole 2nd
    return g


def test_extra_innings_begin_with_the_last_due_batter_on_second():
    g = level_after_two(R.Game())
    assert (g.over, g.inning, g.top, g.runs) == (False, 3, True, {"A": 1, "B": 1})
    p = kinds(g.log, "placed_runner")
    assert len(p) == 1 and p[0]["rule"] == "LL Tournament Rule 14 (D3)" and p[0]["base"] == 2
    assert p[0]["who"] == (g.batter - 1) % g.lineup and g.bases() == [None, p[0]["who"], None]
    hit(g, 2)                                         # the placed runner scores (no hit for it): A 2-1
    assert (g.runs["A"], g.hits["A"]) == (2, 3)
    for _ in range(3):
        strikeout(g)
    assert (g.inning, g.top, g.bases()[1]) == (3, False, kinds(g.log, "placed_runner")[1]["who"])
    to_the_end(g)
    assert (g.winner(), g.tiebreak, g.inning) == ("A", "runs", 3)
    assert kinds(g.log, "game_over")[0]["rule"] == "OBR 7.01(g)"


def test_extra_inning_walk_off_and_the_last_extra_inning():
    g = level_after_two(R.Game())
    for _ in range(3):
        strikeout(g)                                  # the top of the 3rd: nothing
    assert g.bases()[1] is not None and not g.top
    d = hit(g, 2)                                     # the placed runner scores: B wins at once
    assert (g.over, g.winner(), g.tiebreak, g.runs) == (True, "B", "runs", {"A": 1, "B": 2})
    assert kinds(d, "game_over")[0]["rule"] == "OBR 7.01(g)(3)"
    g = to_the_end(level_after_two(R.Game()))        # level after both extra innings: no third one
    assert (g.inning, g.top, g.runs, g.hits) == (4, False, {"A": 1, "B": 1}, {"A": 2, "B": 2})
    assert (g.winner(), g.tiebreak) == (g.lot, "lot") and kinds(g.log, "game_over")[0]["rule"] == "D3"
    assert len(kinds(g.log, "half_over")) == 8 and len(kinds(g.log, "placed_runner")) == 4


# ---------------------------------------------------------------------- the time limit of a half-inning (D13)
def test_time_limit_between_pitches_ends_the_half():
    g = R.Game()
    walk(g)                                           # 0 on 1st
    strikeout(g)                                      # 1 out
    call(g, "ball")                                   # 2 at bat, 1-0
    d = ev(g, "time_limit")
    assert [(x["kind"], x["who"], x["rule"], x["text"]) for x in d] == [("half_over", "A", "D13", "time limit")]
    assert (g.inning, g.top, g.batting(), g.count(), g.phase, g.runs["A"]) == (1, False, "B", (0, 0, 0), "dead", 0)
    assert (g.pa["A"], g.order["A"]) == (2, 2)        # 2's plate appearance is abandoned
    assert ev(g, "time_limit") == []                  # the half already ended
    ev(g, "time")
    assert (g.phase, g.batter, g.runners()) == ("pitch", 0, [])
    strikeout(g)
    strikeout(g)
    call(g, "called_strike")
    call(g, "called_strike")
    pitch(g, "called_strike")                         # the 3rd out
    assert g.time_limit(g.t) == []                    # in the same instant: nothing more
    assert (g.inning, g.top, g.outs, g.batter) == (2, True, 0, 2)   # 2 leads off (OBR 5.04(b)(2))


def test_time_limit_in_a_live_play_counts_the_runs_across():
    g = R.Game()
    hit(g, 3)                                         # 0 on 3rd
    walk(g)                                           # 1 on 1st
    strikeout(g)
    strikeout(g)                                      # 2 out
    batted(g)
    ev(g, "fair")                                     # 4 runs to 1st
    run(g, 0, 1)                                      # crosses the plate: pending (a force could void it)
    ev(g, "runner_left_base", 1, 1)                   # 1 forced, off its base
    assert g.runs["A"] == 0
    d = ev(g, "time_limit")
    assert g.runs["A"] == 1 and [x["who"] for x in kinds(d, "run")] == [0]
    assert not kinds(d, "out") and not kinds(d, "run_void") and not kinds(d, "return")
    assert [(x["who"], x["rule"]) for x in kinds(d, "hit")] == [(4, "D11")] and g.hits["A"] == 2
    assert d[-1]["kind"] == "half_over" and d[-1]["rule"] == "D13" and (g.batting(), g.order["A"]) == ("B", 0)
    g = R.Game()
    hit(g, 3)                                         # 0 on 3rd
    ev(g, "pitch_released")
    ev(g, "runner_left_base", 0, 3)                   # leaves early (LL 7.13)
    ev(g, "pitch_reached_batter")
    ev(g, "pitch_result", "in_play")
    ev(g, "fair")
    run(g, 0, 1)
    run(g, 1, 1)
    d = ev(g, "time_limit")                           # resolved as at the play's end: 0 back to 3rd, no run
    assert (g.runs["A"], g.hits["A"]) == (0, 2) and kinds(d, "return")[0]["rule"] == "LL 7.13"
    assert d[-1]["rule"] == "D13"


def test_time_limit_in_a_dead_ball_credits_the_hit():
    g = R.Game()
    walk(g)
    batted(g)
    ev(g, "out_of_play", "ground_rule_double")       # dead: 1 on 2nd, 0 on 3rd
    assert g.phase == "dead"
    d = ev(g, "time_limit")
    assert [x["kind"] for x in d] == ["hit", "half_over"] and (g.runs["A"], g.hits["A"]) == (0, 1)


def test_time_limit_on_a_pending_third_strike_decides_nothing():
    g = R.Game()
    walk(g)                                           # 0 on 1st
    call(g, "called_strike")
    call(g, "called_strike")
    ev(g, "pitch_released")
    ev(g, "pitch_reached_batter")
    ev(g, "runner_left_base", 0, 1)                   # 0 steals
    ev(g, "pitch_result", "swinging_strike")          # strike three, the catch not yet reported
    d = ev(g, "time_limit")
    assert [(x["kind"], x["rule"]) for x in d] == [("half_over", "D13")]   # no out, no count
    assert (g.pa["A"], g.order["A"]) == (1, 1)
    ev(g, "time")
    for _ in range(3):
        strikeout(g)
    assert (g.inning, g.top, g.batter, g.count()) == (2, True, 1, (0, 0, 0))


def test_time_limit_run_cap():
    g = R.Game()
    for _ in range(5):
        walk(g)                                       # 2 runs, bases loaded
    hit(g, 2)                                         # 4 runs; 0 on 2nd, 4 on 3rd
    strikeout(g)
    strikeout(g)                                      # 2 out
    b = batted(g)
    ev(g, "fair")                                     # b runs to 1st
    run(g, 4, 1)                                      # the 5th run crosses: pending
    run(g, 0, 1)
    assert g.runs["A"] == 4
    d = ev(g, "time_limit")
    assert g.runs["A"] == 5 and [x["rule"] for x in kinds(d, "half_over")] == ["D1"] and g.batting() == "B"
    assert [x["who"] for x in kinds(d, "hit")] == [b]


def test_time_limit_walk_off_and_a_tie_at_the_end():
    g = R.Game()
    for _ in range(9):
        strikeout(g)                                  # the bottom of the 2nd, 0-0
    hit(g, 3)                                         # B's 3 on 3rd
    strikeout(g)
    strikeout(g)                                      # 2 out
    batted(g)
    ev(g, "fair")                                     # 1 runs to 1st
    run(g, 3, 1)                                      # the winning run crosses: pending
    d = ev(g, "time_limit")
    assert (g.over, g.winner(), g.tiebreak, g.runs, g.hits["B"]) == (True, "B", "runs", {"A": 0, "B": 1}, 2)
    assert kinds(d, "game_over")[0]["rule"] == "OBR 7.01(g)(3)" and not kinds(d, "half_over")
    g = R.Game()
    hit(g, 2)
    hit(g, 2)                                         # A 1-0, 2 hits
    for _ in range(3):
        strikeout(g)
    hit(g, 1)                                         # B's single, stranded
    for _ in range(6):
        strikeout(g)                                  # the bottom of the 2nd
    hit(g, 3)                                         # 4 on 3rd
    strikeout(g)
    strikeout(g)
    batted(g)
    ev(g, "fair")
    run(g, 4, 1)                                      # the tying run crosses: pending
    d = ev(g, "time_limit")                           # 1-1: no walk-off; extra innings (D3), then B on hits
    assert [x["rule"] for x in kinds(d, "half_over")] == ["D13"] and not kinds(d, "game_over")
    assert (g.over, g.inning, g.top) == (False, 3, True) and kinds(d, "placed_runner")
    ev(g, "time")                                     # the ball back with the pitcher: the 3rd's first pitch
    to_the_end(g)
    assert kinds(g.log, "game_over")[0]["rule"] == "D3"
    assert (g.over, g.runs, g.hits, g.winner(), g.tiebreak) == \
           (True, {"A": 1, "B": 1}, {"A": 2, "B": 3}, "B", "hits")



# ---------------------------------------------------------------------- a slipped ball, delay of game
def test_slipped_ball_is_no_pitch_or_a_balk():
    """D12 (OBR 6.02(b) Comment, 6.02(a)(11)): the bases empty, no pitch (dead, the count and the batter unchanged); a
    runner on base, a balk: each runner one base from its base at the pitch (from 3rd it scores), the count unchanged."""
    g = R.Game()
    call(g, "ball")
    b = g.batter
    d = ev(g, "no_pitch")
    assert kinds(d, "no_pitch") and g.phase == R.DEAD
    ev(g, "time")
    assert (g.phase, g.count(), g.batter, g.bases()) == (R.PITCH, (1, 0, 0), b, [None, None, None])
    g = R.Game()
    hit(g, 3)                                         # 0 on 3rd
    walk(g)                                           # 1 on 1st
    call(g, "ball")
    d = ev(g, "balk")
    assert kinds(d, "balk") and g.phase == R.DEAD and not raises(ValueError, ev, g, "time")
    assert (g.runs["A"], g.bases(), g.count()) == (1, [None, 1, None], (1, 0, 0))
    pitch(g, "ball")
    assert raises(ValueError, ev, g, "no_pitch") and raises(ValueError, ev, g, "balk")   # only before a release


def test_delay_of_game_is_warned_then_awards_the_batter():
    """D14 (OBR 7.03(a)(2), its forfeit replaced): the fielding side's delays in a row (the timer run out, the ball
    dropped): a warning at DELAY_WARN, from DELAY_AWARD on each one the batter to first (forced runners one base,
    dead); a pitch released in time ends the run; a new half-inning starts it again."""
    def timer(g):
        return ev(g, "delay", "the pitch timer ran out") + call(g, "ball")
    g = R.Game()
    assert not kinds(timer(g), "warning") and g.delays == 1
    w = kinds(timer(g), "warning")
    assert g.delays == R.DELAY_WARN == 2 and [x["who"] for x in w] == ["B"]
    call(g, "called_strike")                          # in time: the run ends
    assert g.delays == 0
    timer(g)
    assert kinds(timer(g), "warning")                 # a warning again: 3-1
    timer(g)                                          # ball four: a walk, the run goes on
    hit(g, 3)                                         # a triple: the walked runner scores, A leads 1-0
    assert g.runs["A"] == 1 and g.delays == 0
    for _ in range(R.DELAY_AWARD - 1):
        timer(g)                                      # 3-0
    b = g.batter
    d = ev(g, "delay", "the ball dropped")
    assert not g.over and g.phase == R.DEAD and [x["who"] for x in kinds(d, "award")] == [b] and g.count()[:2] == (0, 0)
    assert raises(ValueError, ev, g, "pitch_released")                  # no pitch follows the award
    ev(g, "time")
    d = ev(g, "delay", "the pitch timer ran out")     # the 5th in a row: the next batter to first, the runner forced
    assert g.delays == R.DELAY_AWARD + 1 and len(kinds(d, "award")) == 2 and g.bases()[:2] == [g.bases()[0], b]
    g = R.Game()
    timer(g)
    ev(g, "time_limit")                               # the half over: its run of delays with it
    ev(g, "time")
    assert g.batting() == "B" and g.delays == 0
    ev(g, "delay", "the pitch timer ran out")
    assert g.delays == 1 and R.Game.restore(g.state()).delays == 1

def test_time_limit_after_the_game_is_ignored():
    g = to_the_end(R.Game())
    s = g.state()
    assert ev(g, "time_limit") == [] and g.state() == s


def test_time_limit_state_round_trip():
    g = R.Game(seed=5)
    hit(g, 3)
    strikeout(g)
    strikeout(g)
    batted(g)
    ev(g, "fair")
    run(g, 0, 1)                                      # a pending run
    h = R.Game.restore(json.loads(json.dumps(g.state())))
    assert ev(g, "time_limit") == ev(h, "time_limit") and g.state() == h.state()
    h = R.Game.restore(json.loads(json.dumps(g.state())))   # between the halves
    assert ev(h, "time_limit") == [] == ev(g, "time_limit") and g.state() == h.state()
    for x in (g, h):
        ev(x, "time")
        to_the_end(x)
    assert g.state() == h.state() and (g.runs, g.winner()) == ({"A": 1, "B": 0}, "A")
    assert json.loads(json.dumps(g.state())) == g.state()


# ---------------------------------------------------------------------- determinism, state, bad events
def opening(g):
    walk(g)
    hit(g, 2)
    call(g, "foul")
    call(g, "ball")
    batted(g)
    ev(g, "fly_caught", "CF")
    ev(g, "time")
    return g


def finish(g):
    hit(g, 1)
    ev(g, "pitch_released")
    ev(g, "runner_left_base", 1, 3)
    ev(g, "pitch_reached_batter")
    ev(g, "pitch_result", "ball")
    ev(g, "time")
    return to_the_end(g)


def test_same_events_same_state_json():
    s1, s2 = finish(opening(R.Game(seed=3))).state(), finish(opening(R.Game(seed=3))).state()
    text = json.dumps(s1, sort_keys=True)
    assert text == json.dumps(s2, sort_keys=True) and json.loads(text) == s1
    assert s1["over"] and s1["win"] == "A" and s1["runs"] == {"A": 1, "B": 0}
    g = opening(R.Game(seed=3))
    h = R.Game.restore(json.loads(json.dumps(g.state())))
    assert h.state() == g.state()
    assert finish(g).state() == finish(h).state()
    st = g.state()
    st["runs"]["A"] = 99
    st["on_field"].clear()
    assert g.runs["A"] == 1 and "log" not in g.state(log=False)


def test_bad_events_are_refused():
    g = R.Game()
    assert raises(ValueError, g.pitch_result, 1.0, "ball")   # no pitch yet
    assert raises(ValueError, g.fair, 1.0)
    ev(g, "pitch_released")
    assert raises(ValueError, g.pitch_released, g.t + 1)
    assert raises(ValueError, g.pitch_result, g.t + 1, "swing")
    assert raises(ValueError, g.pitch_reached_batter, g.t - 0.05)   # time goes backwards
    assert raises(ValueError, g.force_base, g.t + 1, "SS", 5)
    assert raises(ValueError, R.Game, first="C")
    assert g.phase == "live" and g.count() == (0, 0, 0)


# ---------------------------------------------------------------------- the pitch cap (D15), walks in a tie (D3)
def test_pitch_cap_ends_the_half_after_its_32nd_pitch():
    assert R.PITCH_CAP == 32 == 4 * (R.RUN_CAP + 3)
    g = R.Game()
    for _ in range(7):
        walk(g)                                       # 28 pitches: bases loaded, 4 runs forced in
    assert (g.half_runs, g.half_pitches, g.top) == (4, 28, True)
    for _ in range(3):
        call(g, "ball")
    assert g.top and g.count() == (3, 0, 0)
    d = call(g, "ball")                               # the 32nd: the 8th walk forces in the cap's 5th run (D1)
    assert g.runs["A"] == 5 and not g.top and kinds(d, "half_over")[0]["rule"] == "D1"
    g = R.Game()
    for _ in range(31):
        call(g, "foul") if g.strikes < 2 else call(g, "ball") if g.balls < 3 else call(g, "foul")
    d = call(g, "foul")                               # the 32nd pitch's play over: the half too
    h = kinds(d, "half_over")
    assert h and h[0]["rule"] == "D15" and not g.top and g.half_pitches == 0
    assert g.batter == 0 and g.pa["A"] == 0          # A's at-bat abandoned: it leads off A's next half


def test_a_tie_goes_to_fewer_walks_issued_before_the_lot():
    g = R.Game(seed=next(s for s in range(100) if R.draw_lot(s) == "B"))   # the lot would favour B
    walk(g)                                           # A draws a walk: B issued 1
    to_the_end(g)
    assert (g.runs, g.hits, g.walks) == ({"A": 0, "B": 0}, {"A": 0, "B": 0}, {"A": 1, "B": 0})
    assert (g.winner(), g.tiebreak) == ("A", "walks")
    assert "walks issued 0-1" in kinds(g.log, "game_over")[0]["text"]   # issued by A, by B


# ---------------------------------------------------------------------- the power cap (D16)
def test_power_fielding_before_the_pitch_is_a_ball_and_a_base_each():
    g = R.Game()
    walk(g)                                           # a runner on 1st
    d = ev(g, "power", "fielder1", "fielding")        # before the release: the pitch counts, a ball
    assert g.phase == R.DEAD and g.count() == (1, 0, 0) and runner(g, 0)["base"] == 2
    assert kinds(d, "power")[0]["rule"] == "D16" and g.half_pitches == 5
    ev(g, "time")
    for _ in range(3):
        call(g, "ball")                               # ball four: the batter to 1st, 2nd not forced
    assert sorted(r["base"] for r in g.runners()) == [1, 2] and g.walks["A"] == 2


def test_power_fielding_in_a_play_gives_every_runner_a_base():
    g = R.Game()
    hit(g, 1)                                         # a runner on 1st
    b = batted(g)
    ev(g, "fair")
    run(g, 0, 1)                                      # the lead runner on 2nd, the batter-runner short of 1st
    ev(g, "power", "short", "fielding")
    assert g.phase == R.DEAD and runner(g, 0)["base"] == 3 and runner(g, b)["base"] == 1


def test_power_batter_is_a_strike_dead_even_on_contact():
    g = R.Game()
    walk(g)
    b = g.batter
    ev(g, "pitch_released")
    ev(g, "pitch_reached_batter")
    ev(g, "pitch_result", "in_play")
    ev(g, "power", b, "batter")                       # the bat met the ball: nullified, a strike
    assert g.phase == R.DEAD and g.count() == (0, 1, 0) and runner(g, b) is None and runner(g, 0)["base"] == 1
    ev(g, "time")
    call(g, "called_strike")
    ev(g, "power", b, "batter")                       # before the release, two strikes: a strikeout
    assert g.count() == (0, 0, 1) and g.batter != b


def test_power_runner_is_out_and_a_dead_ball_ignores_it():
    g = R.Game()
    hit(g, 1)
    ev(g, "power", 0, "runner")                       # between pitches (phase pitch): not a runner's play, ignored
    assert g.count()[2] == 0
    batted(g)
    ev(g, "fair")
    d = ev(g, "power", 0, "runner")
    assert runner(g, 0) is None and g.count()[2] == 1 and kinds(d, "out")[0]["rule"] == "D16"
    assert raises(ValueError, ev, g, "power", 0, "umpire")
