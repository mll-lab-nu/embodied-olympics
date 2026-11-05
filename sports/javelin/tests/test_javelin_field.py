"""javelin's own tests: the final without a field (Chi 11-05, the review of #382): the seat throws its 6 trials alone,
no scripted robot, no level, no place and no winner. The file keeps its name: tools/ci/runner/sport_tests.sh lists it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))     # as test_javelin_b9.py: the runner loads the tests
                                                             # without their directory on the path
from core.local import play, seat_spec  # noqa: E402
from test_javelin import PLUGIN, Refused, S, SINGLE, SPORT, players  # noqa: E402


def test_kit_solo_and_practice_hooks():
    """The official final and practice_config's opponent none are the kit's final alone (no field, no platform side,
    no tiebreak, no field level on record); any other opponent is refused."""
    def fails(exc, fn, *args):
        try:
            fn(*args)
        except exc:
            return True
        return False

    alone = SPORT.practice_config(SINGLE, "A", "none", 3, None)
    assert alone.seats == ("A",) and alone.platform is None and alone.level is None
    for cfg in (alone, SINGLE):
        m = SPORT.build(cfg)
        assert m.who == {1: "A"} and m.field is None and m.F is None and not m.scripted and not m.single
        assert m.tiebreaks() == [] and len(m.observe("A")["standings"]) == 1 and m.on_turn("A")
        assert "field_level" not in m.final_fields()
    assert all(fails(Refused, SPORT.practice_config, SINGLE, "A", opp, 3, None) for opp in ("L1", "self"))


def test_final_alone_six_trials_no_winner():
    """Chi 11-05 (the review of #382): the seat throws 6 trials alone, one a round; its score is its best valid mark;
    there is no winner and the units are the 6 trials ([termination] max_units)."""
    m = SPORT.build(SINGLE)
    assert [m.current[0]] == [1] and SPORT.decl["termination"]["max_units"] == SPORT.ev.rounds == 6
    assert SPORT.decl["formats"]["single"]["opponent"] is False and "levels" not in SPORT.decl["formats"]["single"]
    assert "platform_seat" not in SPORT.decl and "field_levels" not in S


def test_reference_plays_a_final_alone():
    """A whole final: 6 trials of the reference, all its own, nobody to compare with, no winner."""
    ref = players().Reference(seat_spec(SPORT, SINGLE, "A", plugin=PLUGIN), "A", 1)
    r = play(SPORT, SINGLE, {"A": ref}, render=False, plugin=PLUGIN)
    f = r["final_fields"]
    assert r["winner"] is None and len(f["trials"]) == 6 and {t["bib"] for t in f["trials"]} == {f["bibs"]["A"]}
    assert r["scores"]["A"] == max(t["mark"] or 0.0 for t in f["trials"]) > 10.0
