"""javelin's own tests: the B9 bar ([modes] b9_test). Split from the other test files so that each file stays under
the CI runner's limit per file (tools/ci/runner/sport_tests.sh SPORT_TEST_TIMEOUT): on a loaded CI host it took 910 s
of that file's 1197 s."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # test_javelin, as the CI runner loads it (core/testkit.py
                                                             # loads the tests without their directory on the path)
from test_javelin import HERE, library, SPORT, world  # noqa: E402
from kit.throwing.lowlevel import Evaluation  # noqa: E402
from skilleval import cases as skilleval_cases  # noqa: E402


def test_b9_valid_marks_and_every_request_feasible():
    """Robot and mode rule 2 (B9) for javelin x the G1: an upper-bound player (the platform: it knows the true state)
    does the event's basic action under the real limits. (1) Its safest technique of the event's library, thrown from
    its stance in library.MATCH_ROUNDS rounds' conditions drawn as a match draws them (wind, the gripper's timing
    error), gives a valid mark at least library.B9_VALID of the time (the first technique that does ends the search; a
    failure reports every rate). (2) The platform delivers every hidden API-test request within the contract's
    tolerances. A run-up or a turn is no part of the bar, and nothing stops one (test_nothing_pins_the_robot)."""
    w = world.World(SPORT.ev)
    if not any(library.match_validity(SPORT.ev, t, world=w) >= library.B9_VALID for t in SPORT.ev.techniques.values()):
        raise AssertionError({n: library.match_validity(SPORT.ev, t, world=w) for n, t in SPORT.ev.techniques.items()})
    ev = Evaluation(HERE)
    hidden = HERE / "lowlevel" / "cases" / "hidden.jsonl"      # withheld from the public release: its public cases
    for case in skilleval_cases.load(hidden if hidden.is_file() else hidden.with_name("public.jsonl")):
        got = ev.api_case(case, ev.platform_skill())
        assert SPORT.ev.contract.judge(got)["success"], (case["id"], got)
