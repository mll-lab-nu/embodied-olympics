"""billiards_g1's low level (the skill API, sport.toml [modes]): the B9 feasibility test, which tools/check stage 6
runs in the sport's image (framework/skilleval/runtest.py). Not an exploit test (core/testkit.py runs only those); the
evaluator's hooks (lowlevel/evaluator.py) are loaded by the test itself."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def evaluator():
    spec = importlib.util.spec_from_file_location("billiards_g1_lowlevel_evaluator", HERE / "lowlevel" / "evaluator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_b9_every_hidden_request_feasible():
    """Robot and mode rule 2 (B9) for billiards_g1 x the G1: an upper-bound player (the platform's stroke skill: it
    knows the true table) makes the sport's basic action under the real limits: every hidden API-test request (shots
    drawn as the matches draw them) is delivered within the contract's tolerances, with no touch, fall or refusal."""
    from skilleval import cases
    from skilleval.sandbox import InProcessSkill
    ev = evaluator()
    contract = ev.CONTRACTS["shoot"]
    for case in cases.load(HERE / "lowlevel" / "cases" / "hidden.jsonl"):
        got = ev.api_case(case, InProcessSkill(ev.platform(), context={"spec": ev.skill_spec()}))
        assert contract.judge(got)["success"], (case["id"], got)
