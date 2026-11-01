"""javelin's own tests, the slow ones: the scripted athletes (the field as a platform seat, levels 1-3) and the BOSS
(level 4), and the B9 bar (the event's techniques under match conditions, every hidden API-test request feasible). Split
from test_javelin.py (its fixtures and helpers) so that each file stays under the CI runner's limit per file
(tools/ci/runner/sport_tests.sh SPORT_TEST_TIMEOUT). tools/check runs both through core/testkit.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # test_javelin, as the CI runner loads it (core/testkit.py
                                                             # loads the tests without their directory on the path)
from test_javelin import (  # noqa: E402
    BACKWARD, dataclasses, field, HERE, library, LOW, MatchConfig, np, on_turn, PLAN, players,
    PLAYING, PLUGIN, pose, SINGLE, SPORT, STANCE, throw, throwing_sport, world)
from core.sport import UNIT_OVER  # noqa: E402
from kit.throwing.lowlevel import Evaluation  # noqa: E402
from skilleval import cases as skilleval_cases  # noqa: E402


def test_kit_a_boss_reads_the_players_commands():
    """What a BOSS may read of the player (kit.throwing.field: rival): the commands its robot took in its last trial
    (World.sent), which replayed in another world under the same wind and timing error throw the same trial, its best
    mark and its timing error of the round (the field in the world's process, to see what it is given)."""
    bp, m = players(), SPORT.match(SPORT.ev, SINGLE)
    seat = on_turn(m)
    bib, got, real = m.bib[seat], [], m.field.throw
    m.field.throw = lambda *a: (got.append(a[-1]), real(*a))[1]
    rec = throw(m, STANCE, *bp.plans(SPORT.spec(SINGLE, seat, m), 1.0, m.k))
    full = [t for t in m.trials if t["bib"] == bib][-1]
    r = world.World(SPORT.ev).replay(m.sent[bib], *m.conditions(rec["round"], bib))
    assert throwing_sport.judge(SPORT.ev, r)[0] == rec["mark"] is not None
    assert [round(x, 3) for x in r["landing"]["pos"][:2]] == full["landing"]
    assert got and all(g["sent"] is m.sent[bib] and g["best"] == rec["mark"] and g["trials"] == 1
                       and g["jitter_s"] in m.jitters[bib] for g in got)


def test_b9_valid_marks_and_every_request_feasible():
    """Robot and mode rule 2 (B9) for javelin x the G1: an upper-bound player (the platform: it knows the true state)
    does the event's basic action under the real limits. (1) Its safest technique of the event's library, thrown from
    its stance in library.MATCH_ROUNDS rounds' conditions drawn as a match draws them (wind, the gripper's timing error),
    gives a valid mark at least library.B9_VALID of the time. (2) The platform delivers every hidden API-test request within the
    contract's tolerances. A run-up or a turn is no part of the bar, and nothing stops one
    (test_nothing_pins_the_robot)."""
    w = world.World(SPORT.ev)
    rates = {n: library.match_validity(SPORT.ev, t, world=w) for n, t in SPORT.ev.techniques.items()}
    assert max(rates.values()) >= library.B9_VALID, rates
    ev = Evaluation(HERE)
    for case in skilleval_cases.load(HERE / "lowlevel" / "cases" / "hidden.jsonl"):
        got = ev.api_case(case, ev.platform_skill())
        assert SPORT.ev.contract.judge(got)["success"], (case["id"], got)


def test_scripted_athletes_react_to_the_standings():
    """From round 4 (kit.throwing.field BOLD_FROM) a scripted athlete that does not lead the final throws its level's
    bold technique (techniques.json <level>_bold), the leader keeps its own: here the player falls every trial, so a
    scripted athlete leads and the others behind it switch; every switch follows the standings at that throw."""
    assert {"level1_bold", "level2_bold", "level3_bold"} & set(SPORT.ev.techniques)
    m = SPORT.build(SINGLE)
    for _ in range(SPORT.ev.rounds):
        throw(m, STANCE, pose(**BACKWARD))
    best, switched = {}, 0
    for t in m.trials:
        if m.who[t["bib"]] == throwing_sport.FIELD and t["round"] >= field.BOLD_FROM:
            behind = best.get(t["bib"], 0.0) < max(best.values(), default=0.0)
            assert t.get("bold", False) == behind, t
            switched += behind
        else:
            assert not t.get("bold")
        best[t["bib"]] = max(best.get(t["bib"], 0.0), t["mark"] or 0.0)
    assert switched > 0


def test_scripted_athletes_throw_during_the_review():
    """Core 0.4 times the world's steps: the step that ends a player's trial records only that trial; the scripted
    athletes after it throw in a thread while the world is frozen for the review (kit.throwing.sport.Throws.later),
    and resume() records them in the final's order before the player's next trial starts."""
    m = SPORT.build(SINGLE)
    seat_ = on_turn(m)
    m.apply(seat_, LOW.parse(seat_, STANCE, m, {}))
    assert "rejected" not in m.apply(seat_, LOW.parse(seat_, PLAN, m, {}))
    n = len(m.trials)
    while m.phase().state == PLAYING:
        m.step()
    assert len(m.trials) == n + 1 and m.pending is not None and m.phase().state == UNIT_OVER
    m.resume()
    field = m.trials[n + 1:]
    assert m.pending is None and all(t["bib"] != m.bib["A"] for t in field)
    assert m.current == m.series.next() and m.who[m.current[1]] == "A" and m.on_turn("A")


def seated(level, seed=1, rounds=None):
    """A final with its scripted athletes as the platform seat (sport.toml [platform_seat]; inline: the program in this
    process, as core/platform_seat.py runs it), the reference on seat A, through core/local.py play; `rounds`: a
    shorter final (the event's rounds otherwise)."""
    import copy
    from core import local
    sp = SPORT
    if rounds is not None:
        sp = copy.copy(SPORT)
        sp.ev = dataclasses.replace(SPORT.ev, rounds=rounds)
    cfg = MatchConfig(**{**SINGLE.__dict__, "level": level, "seed": seed, "platform_seat": {"cpus": 8, "mode": "inline"}})
    return sp, cfg, local.play(sp, cfg, local.make_players(sp, cfg, {"A": "reference"}, plugin=PLUGIN), render=False,
                               plugin=PLUGIN)


def test_field_plays_as_a_platform_seat():
    """v0.1 1.4 (core 0.5.6): the scripted athletes are a platform seat: every trial is a unit of the match in its one
    world, the field's program answers each of its 42 trials once (a stance and a plan, through the act path), and from
    round 4 it throws the bold technique exactly while behind the leader (what it sees: Throws.field_view)."""
    _, _, r = seated(1)
    ff, rep = r["final_fields"], r["platform_seat"][throwing_sport.FIELD]
    n = SPORT.ev.rounds * (field.SIZE - 1)
    assert len(ff["trials"]) == SPORT.ev.rounds * field.SIZE, len(ff["trials"])
    assert rep["observations"] == rep["replies"] == n and rep["commands"] == 2 * n and rep["dropped_replies"] == 0, rep
    best, switched = {}, 0
    for t in ff["trials"]:
        if t["bib"] != ff["bibs"]["A"]:
            behind = t["round"] >= field.BOLD_FROM and best.get(t["bib"], 0.0) < max(best.values(), default=0.0)
            assert t.get("bold", False) == behind, t
            switched += behind
        best[t["bib"]] = max(best.get(t["bib"], 0.0), t["mark"] or 0.0)
    assert switched > 0


def test_boss_seated_trial_is_its_rehearsal():
    """Level 4 as the platform seat: each BOSS robot's trial in the match's world is exactly the rehearsal it chose
    (fieldseat: stance and plan in effect at one step, as World.throw with react 0; the world's state reset at the
    stance), under the round's wind and its own timing error."""
    import boss                                   # the sport's own (private_official)
    sp, cfg, r = seated(4, seed=5, rounds=1)
    plain = sp.match(sp.ev, MatchConfig(**{**cfg.__dict__, "platform_seat": None}))   # the same draws
    b, w = boss.Boss(sp.ev), world.World(sp.ev)
    picked = [t for t in r["final_fields"]["trials"] if t.get("boss")]
    assert len(picked) == field.SIZE - 1, picked
    for t in picked:
        stance, plan = next(c[2] for c in b.cands if (c[0], c[1]) == (t["boss"]["technique"], t["boss"]["shift_ms"]))
        wind, jitter = plain.conditions(t["round"], t["bib"])
        mark, foul = throwing_sport.judge(sp.ev, boss.trial(w, stance, plan, wind, jitter))
        assert (mark, foul) == (t["mark"], t["foul"]), (t, mark, foul)


def test_kit_field_process_throws_the_same_trials():
    """kit.throwing.fieldproc: the scripted athletes thrown ahead in their own process (SPORT.build attaches it)
    throw the same trials as one by one in the world's process (the match without it)."""
    out = []
    for m in (SPORT.build(SINGLE), SPORT.match(SPORT.ev, SINGLE)):
        out.append(m.ahead is not None)
        seat_ = on_turn(m)
        m.apply(seat_, LOW.parse(seat_, STANCE, m, {}))
        m.apply(seat_, LOW.parse(seat_, PLAN, m, {}))
        while m.phase().state == PLAYING:
            m.step()
        m.resume()
        out.append([(t["round"], t["bib"], t["mark"], t["foul"], t.get("bold")) for t in m.trials])
    assert out[0] and not out[2] and len(out[1]) > 1 and out[1] == out[3]


def test_boss_reads_the_wind_and_beats_level_3_in_tail_wind():
    """Level 4, the BOSS (sport.toml D11, boss.py): each scripted robot knows the round's true wind and its own
    gripper timing error and throws the farthest valid of the candidates it rehearses for them. So it picks by the wind
    (other throws in other winds), is valid in every tail wind and throws farther than level 3 there (since rule D10
    level 3's technique also stays valid in these tail winds)."""
    f3, f4, w = field.Field(SPORT.ev, 3), field.Field(SPORT.ev, 4), world.World(SPORT.ev)
    tail = [(np.array([wx, 0.0, 0.0]), j) for wx, j in ((1.5, 0.0), (3.0, 0.002), (4.5, -0.002))]
    marks3 = [throwing_sport.judge(SPORT.ev, f3.throw(w, 0, False, wind, j)[0])[0] for wind, j in tail]
    thrown = [f4.throw(w, 0, False, wind, j) for wind, j in tail + [(np.array([-2.0, 0.0, 0.0]), 0.0),
                                                                    (np.zeros(3), 0.0)]]
    marks4 = [throwing_sport.judge(SPORT.ev, r)[0] for r, _ in thrown[:len(tail)]]
    assert None not in marks4 and all(m4 > (m3 or 0.0) for m3, m4 in zip(marks3, marks4)), (marks3, marks4)
    picks = {(how["boss"]["technique"], how["boss"]["shift_ms"]) for _, how in thrown}
    assert len(picks) > 1, picks


def test_boss_reads_the_players_commands():
    """Level 4 against the player (D11 (4)): a BOSS robot after the player in a round replays the player's trial just
    thrown (its commands, the round's wind, the player's timing error), so its target is that trial's mark; a target
    out of reach makes it rehearse MORE further candidates of its share."""
    import boss                                   # the sport's own (private_official)
    bp, m = players(), SPORT.build(MatchConfig(**{**SINGLE.__dict__, "level": 4, "seed": 5}))
    seat = on_turn(m)
    rec = throw(m, STANCE, *bp.plans(SPORT.spec(m.cfg, seat, m), 1.0, m.k))
    i = next(k for k, t in enumerate(m.trials) if t["bib"] == m.bib[seat])
    after = [t for t in m.trials[i + 1:] if t["round"] == 1]
    assert rec["mark"] and after and all(t["boss"]["target"] == rec["mark"] for t in after), (rec, after)
    b, w = boss.Boss(SPORT.ev), world.World(SPORT.ev)
    far = {"best": 99.0, "trials": 1, "sent": None, "jitter_s": 0.0}
    assert [b.throw(w, 0, 7, np.zeros(3), 0.0, r)[1]["boss"]["rehearsed"] for r in (None, far)] == \
        [boss.REHEARSE, boss.REHEARSE + boss.MORE]
