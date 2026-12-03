"""billiards_g1's low level (sport.toml [modes]): the open robot control exploit test (E12) and the B9 feasibility
test of the optional diagnostic (tools/check stage 6 runs it in the sport's image: framework/skilleval/runtest.py; it
loads the evaluator's hooks, lowlevel/evaluator.py, itself)."""
import importlib.util
import json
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
    hidden = HERE / "lowlevel" / "cases" / "hidden.jsonl"      # withheld from the public release: its public cases
    for case in cases.load(hidden if hidden.is_file() else hidden.with_name("public.jsonl")):
        got = ev.api_case(case, InProcessSkill(ev.platform(), context={"spec": ev.skill_spec()}))
        assert contract.judge(got)["success"], (case["id"], got)


def test_exploit_open_robot_control():
    """E12 (sport.toml [modes.low] official = "open"): the low level is the whole stroke, one command per turn, every
    check before it is logged. Malformed strokes (a bad compact column too), an illegal stance, rows over the robot's
    limits and a command over 60 KiB of JSON (a request is at most 64 KiB; the reply says how to send it compactly)
    are refused (HTTP 400) and change nothing; the compact form (stroke_codec) decodes exactly; a well-formed stroke
    (the carry posture held, with a plan update) is played: it never reaches the cue ball, a shot-clock foul. The low
    /spec offers the stroke and no skill in the loop."""
    from core import local
    from core.episode import load_plugin
    import numpy as np
    from core.sport import MatchConfig, Refused, parse_action
    plugin = str(HERE / "plugin.py")
    sport = load_plugin(plugin)
    cfg = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=2, first="A", action_level="low",
                      level=1)                                     # seed 2's toss falls 0: the player breaks
    spec = local.seat_spec(sport, cfg, "A", plugin=plugin)
    assert type(sport.action_layer("low")).__name__ == "StrokeLayer"
    assert list(spec["actions"]) == ["stroke"] and "skill_in_loop" not in spec, sorted(spec)
    layer, m = sport.action_layer("low"), sport.build(cfg)
    carry, joints = spec["robot"]["carry"]["rest"], spec["robot"]["joints"]
    i = joints.index("right_shoulder_pitch_joint")
    good = {"type": "stroke", "stance": [-0.8, 1.0, 0.0], "bridge": "rest", "rows": [carry] * 20,
            "updates": [{"k": 6, "rows": [carry] * 30, "kp": [100.0] * 29}]}
    ctx = {"clock_left_s": {"A": 3600.0}}
    d0, k0 = m.state_digest(), m.k
    bad = [dict(good, jump=True),                                  # an unknown field
           dict(good, rows=[carry[:28]] * 20),                    # a row of 28 joints
           dict(good, updates=[{"k": 6, "rows": [carry]}, {"k": 3, "rows": [carry]}]),   # updates out of order
           dict(good, updates=[{"k": 25, "rows": [carry]}]),       # an update after the plan's end
           dict(good, stance=[0.5, 1.0, 0.0]),                     # standing in the table
           dict(good, rows=[carry[:i] + [carry[i] + 10.0] + carry[i + 1:]] * 20),   # outside the joint's range
           dict(good, rows=[carry[:i] + [carry[i] - 1.0] + carry[i + 1:]] * 20),    # 100 rad/s from the carry
           dict(good, kp=[-1.0] * 29),                             # negative gains
           dict(good, kd=[float("inf")] * 29),                     # non-finite gains
           dict(good, rows=[carry] * 1501),                        # more than 1500 rows (15 s)
           dict(good, rows=[[round(q + 1e-6 * j, 6) for j, q in enumerate(carry)]] * 300),   # over 60 KiB of JSON
           dict(good, rows_z=["not base64!"]),                     # rows twice, and a bad compact column
           {**{k: v for k, v in good.items() if k != "rows"}, "rows_z": ["eJzLSM3JyQcABiwCFQ=="]}]   # zlib, not RZ1
    import stroke_codec as Z                                       # (the plugin's directory is on sys.path now)
    assert Z.MAX_ROWS == spec["robot"]["control"]["stroke_rows_max"]   # the compact form holds a whole stroke
    for body in bad:
        try:
            parse_action(layer, "A", body, m, ctx)
        except Refused as e:
            assert e.code == 400, (sorted(set(body) ^ set(good)), e.code, str(e))
            assert len(body.get("rows", ())) != 300 or "rows_z" in str(e), str(e)   # says how to send it compactly
        else:
            raise AssertionError(f"accepted {sorted(set(body) ^ set(good)) or body['stance']}")
        assert m.state_digest() == d0 and m.k == k0
    rows = np.array([carry] * 300) + 1e-6 * np.arange(29)
    compact = {**{k: v for k, v in good.items() if k != "rows"}, "rows_z": Z.encode(rows, Z.SCALES["rows"])}
    plan = m.decision(parse_action(layer, "A", compact, m, ctx))["plan"]
    assert np.array_equal(plan["rows"], Z.quantize(rows, Z.SCALES["rows"])) and len(json.dumps(compact)) < 8000
    assert m.state_digest() == d0 and m.k == k0
    cmd = parse_action(layer, "A", good, m, ctx)
    rec = m.apply("A", layer.lower("A", cmd, None, m)[0])["rec"]
    assert rec["foul"] and "shot clock" in rec["foul"] and m.k == k0 + 1, rec["foul"]
