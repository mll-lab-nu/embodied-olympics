"""billiards_g1's hooks for the post-match evaluator of the low level (framework/skilleval/evaluate.py; sport.toml
[modes.low] evaluator), and the commands that build the low level's data. The official engineer task is open robot
control ([modes.low] official = "open"): this skill contract is an OPTIONAL diagnostic (not scored), kept as the open
sports keep theirs (framework/skilleval/declare.py asks for it in this tree):

skill_spec()                  what every call of the skill gets as `spec`: the low-level seat's game spec
platform()                    our implementation of shoot (the high level's: skill.plan on the true table, then its
                              closed loop StrokeController) as a low-level skill: the reference row of the API test
                              (in process; the evaluator hands it the true table, as the high level has it)
api_case(case, skill)         one hidden request: the shot played as a ball-in-hand shot on the case's table, the
                              skill's shoot() (it sees the table only in the cameras' tiles: shot_state) read by the
                              low level (plugin.stroke_command), then the stroke stage with the skill's step() every
                              30 ms as its closed loop (plugin.Loop), measured at the tip-ball contact (skill_api.py)

  python3 sports/billiards_g1/lowlevel/evaluator.py make-reference   copy the platform's skill and its data into
                                                                     lowlevel/reference/ (after the skill changed)
  python3 sports/billiards_g1/lowlevel/evaluator.py make-cases [OUT] (the sport's image, repo root) rebuild the
                                                                     API-test requests (lowlevel/cases/ or OUT/)
  python3 sports/billiards_g1/lowlevel/evaluator.py make-facts       rewrite robot_facts.json: the platform's stroke
                                                                     skill's public facts (after the skill changed)
  python3 sports/billiards_g1/lowlevel/evaluator.py toolkit DIR      the seat's toolkit ([seat.low] files) under DIR,
                                                                     for a local run (RO_TOOLKIT=DIR/toolkit.toml)

A local run (not in the image) finds the toolkit through $RO_TOOLKIT (skill_spec's `toolkit`; in the seat and the
evaluation container it is /opt/robot/toolkit.toml).
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import shutil
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
for p in (SPORT_DIR, *(q for q in (HERE.parents[1], HERE.parents[2]) if (q / "core").is_dir())):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig, Refused  # noqa: E402
from skilleval import cases as C  # noqa: E402
from skilleval.sandbox import InProcessSkill, SkillError  # noqa: E402

PLUGIN = str(SPORT_DIR / "plugin.py")
SPORT = load_plugin(PLUGIN)
P = type(SPORT).build.__globals__                     # the loaded plugin module's namespace (stroke_command, ...)
import eightball as E8  # noqa: E402  (the plugin's directory is on sys.path now)
import skill as SK  # noqa: E402
import skill_api  # noqa: E402
import stage as ST  # noqa: E402

CONTRACTS = skill_api.CONTRACTS
CASE_SEED = 11                        # the draws of the API-test requests
N_CASES, MAX_TRIED = 60, 100          # requests kept (hidden + public), drawn at most
SPIN_DRAW = 0.4                       # spins drawn uniform in [-0.4, 0.4] (within the miscue limit)
REFERENCE_FILES = ("skill.py", "reach_cloth.npz", "reach_hand.npz", "reach_rest.npz", "stroke_calibration.json")


# ------------------------------------------------------------------ the hooks
def skill_spec() -> dict:
    cfg = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=1, first="A", action_level="low",
                      level=1)
    spec = local.seat_spec(SPORT, cfg, "A", plugin=PLUGIN)
    if os.environ.get("RO_TOOLKIT"):                     # a local run: the seat's toolkit elsewhere than /opt/robot
        spec["toolkit"] = os.environ["RO_TOOLKIT"]
    return spec


class Platform:
    """Our implementation as a low-level skill: the high level's stroke skill (skill.plan for the shot on the true
    table, `truth`, which the evaluator sets before each shot; None where it cannot play it) as a stroke command, then
    its closed loop (the plan's StrokeController) as step()."""

    def __init__(self):
        self.ctl, self.truth = None, None

    def shoot(self, aim_deg, speed, spin_x, spin_y, bridge, cue_x, cue_y, call, *, state=None, spec=None):
        self.ctl = None
        try:
            p = SK.plan(dict(self.truth), aim_deg % 360.0, speed, spin_x, spin_y, bridge)
        except SK.Infeasible:
            return None
        self.ctl = p["controller"]
        return command(p, bridge)

    def step(self, *, state=None, spec=None):
        new = self.ctl.step(state) if self.ctl is not None else None
        return None if new is None else {k: rounded(v) for k, v in new.items()}


def rounded(v) -> list:
    return np.round(np.asarray(v, float), 6).tolist()


def command(p: dict, bridge: str) -> dict:
    """A plan of skill.plan as the low level's stroke command (the stance's facing in degrees)."""
    x, y, yaw = p["stance"]
    return {"type": "stroke", "stance": [x, y, math.degrees(yaw)], "bridge": bridge, "grip_m": p["grip_m"],
            "ext_m": p["ext_m"], **{k: rounded(p[k]) for k in ("rows", "qd", "tau", "kp", "kd")}}


def platform():
    return Platform()


def answers(skill):
    """call(fn, *args, state=...) of an evaluator's skill (SkillProcess / InProcessSkill): an error or a time-out
    answers None (the skill's counters keep them)."""
    def call(fn, *args, state):
        try:
            return skill.call(fn, *args, state=state)
        except SkillError:
            return None
    return call


def skill_stroke(call, req: dict, pos: dict, state: dict, closed: bool):
    """The stroke a skill makes of the shot `req` (the contract's fields) on the table `pos`: shoot(...) with `state`
    (what the player sees: never the table's coordinates), its command read by the low level (plugin.stroke_command;
    the request's bridge, placement and call), then the stroke run on the true table with the skill's step() as its
    closed loop (closed: the skill has one; every 30 ms, the robot's own sensors). Returns (command, the stage's result,
    the Loop); raises Refused if the skill gives no command the low level takes."""
    ret = call("shoot", *[req.get(k) for k in skill_api.SHOOT.args], state=state)
    if ret is None:
        raise Refused("the skill gave no stroke")
    if not isinstance(ret, dict) or ret.get("type", "stroke") != "stroke":
        raise Refused("the skill's answer is not a stroke command (game spec: the low level)")
    if ret.get("bridge", "hand") != req["bridge"]:
        raise Refused(f"the skill's stroke uses the {ret.get('bridge', 'hand')} bridge, the shot the {req['bridge']}")
    body = {k: v for k, v in ret.items() if k not in ("cue_x", "cue_y", "call", "updates", "clock_left_s")}
    body.update({k: req[k] for k in ("cue_x", "cue_y", "call") if req.get(k) is not None})
    cmd = P["stroke_command"](body)
    plan = P["plan_of"](cmd)
    loop = P["Loop"](plan, step=(lambda s: call("step", state=s)) if closed else None)
    st = P["run_stroke"](pos, cmd["bridge"], dict(plan, stance=P["stance_rad"](cmd["stance"])), loop)
    return cmd, st, loop


def shot_looks(pos: dict) -> list:
    """The head camera's four looks of a table as the stroke finds it (the detector's LOOKS: plugin.view_job, drawn
    by Billiards.worker_call), each with its camera and tiles, as /observe gives them for those looks."""
    import builtin_players as bp              # the detector's LOOKS (the reference library's perceive.py)
    key = hashlib.sha256(repr(sorted((k, tuple(v)) for k, v in pos.items())).encode()).hexdigest()
    out = []
    for look in bp.detector().LOOKS.values():
        job, meta = P["view_job"](dict(pos), dict(look, bridge="rest"), key)
        out.append({"image_png_b64": base64.b64encode(SPORT.worker_call(None, "render", job)["png"]).decode(),
                    **meta})
    return out


def table_of(case: dict) -> dict:
    """A case's true table: a hidden case's `table`, a public one's reference.table."""
    t = case.get("table") or case["reference"]["table"]
    return {k: (float(v[0]), float(v[1])) for k, v in t.items()}


def shot_state(pos: dict, req: dict, looks: bool = True) -> dict:
    """What a skill gets at a case's shot (a ball-in-hand shot): the observation state a player has there and the
    head camera's four looks of the table (shot_looks; looks=False: without them, a public request), never its
    coordinates."""
    out = {"balls_on_table": [b for b in E8.OBJ_IDS if b in pos], "cue_ball_on_table": True,
           "ball_in_hand": "anywhere", "step": 0}
    if looks:
        out["looks"] = shot_looks(pos)
    return out


def truthful(skill, pos: dict) -> None:
    """Our in-process implementation (Platform) is the high level's: it gets the true table."""
    impl = getattr(skill, "impl", None)
    if isinstance(impl, Platform):
        impl.truth = pos


def api_case(case: dict, skill) -> dict:
    req = dict(case["request"])
    pos = table_of(case)
    truthful(skill, pos)
    try:
        _, st, loop = skill_stroke(answers(skill), req, pos, shot_state(pos, req), skill.has("step"))
    except Refused as e:
        return {"measured": False, "refused": 1, "fouls": 0, "speed": req["speed"], "why": str(e)[:300]}
    return measure(req, st, bool(st["refused"]) + len(loop.bad))


def measure(req: dict, st: dict, refused: int) -> dict:
    """The contract's measurement of a stroke (stage.run's result) against the request."""
    m = {"measured": True, "refused": int(refused), "speed": req["speed"],
         "fouls": int(not st["contact"] or bool(st["touched"]) or st["fell"] is not None),
         "stroke": {k: (round(st[k], 4) if isinstance(st[k], float) else st[k])
                    for k in ("contact", "V0", "phi", "a", "b", "fell", "refused")}}
    if st["touched"]:
        m["stroke"]["touched"] = st["touched"][:2]
    if st["contact"]:
        m.update(speed_err_rel=round(abs(st["V0"] - req["speed"]) / req["speed"], 5),
                 phi_err_deg=round(abs((st["phi"] - req["aim_deg"] + 180.0) % 360.0 - 180.0), 5),
                 spin_x_err=round(abs(st["a"] - req["spin_x"]), 5), spin_y_err=round(abs(st["b"] - req["spin_y"]), 5),
                 t_contact_s=round(st["t_contact_s"], 3))
    return m


# ------------------------------------------------------------------ the data
def scatter(rng, n: int, avoid) -> dict:
    """n balls at uniform random places on the cloth, none overlapping (2.2 R apart) another or `avoid`."""
    out = []
    while len(out) < n:
        p = (float(rng.uniform(ST.R, ST.W - ST.R)), float(rng.uniform(ST.R, ST.L - ST.R)))
        if all(math.dist(p, q) > 2.2 * ST.R for q in out + [avoid]):
            out.append(p)
    return {str(i + 1): p for i, p in enumerate(out)}


def draw(rng):
    """A shot drawn as the matches draw them (as screen/measure_stroke.py draws): the cue ball and the direction
    uniform, 15 scattered balls, the first bridge that reaches it (the cloth, the rest, then the hand), the speed
    uniform up to
    the shot's cap (skill.max_speed), spins uniform within SPIN_DRAW; None if no bridge reaches it or the tip's offset
    is a miscue. Rounded as a request is sent."""
    cue = (round(float(rng.uniform(ST.R, ST.W - ST.R)), 5), round(float(rng.uniform(ST.R, ST.L - ST.R)), 5))
    phi = round(float(rng.uniform(0.0, 360.0)), 4)
    pos = {k: (round(v[0], 5), round(v[1], 5)) for k, v in scatter(rng, 15, cue).items()}
    pos["cue"] = cue
    u, a, b = float(rng.uniform()), *(round(float(v), 4) for v in rng.uniform(-SPIN_DRAW, SPIN_DRAW, 2))
    if math.hypot(a, b) > E8.SPIN_MAX:                 # a miscue: the shot's parse refuses it
        return None
    br = next((x for x in ("cloth", "rest", "hand") if SK.feasible(pos, phi, x)), None)
    cap = SK.max_speed(pos, phi, br) if br is not None else 0.0
    if cap < 0.5:
        return None
    speed = round(0.5 + u * (cap - 0.5), 4)
    req = {"aim_deg": phi, "speed": speed, "spin_x": a, "spin_y": b, "bridge": br, "cue_x": cue[0], "cue_y": cue[1],
           "call": "safety"}
    return req, {k: list(v) for k, v in sorted(pos.items())}


def make_cases(out: Path | None = None, share: float = 0.3) -> tuple[int, int]:
    """The API-test requests: draws (CASE_SEED) the platform's skill delivers within the contract's tolerances,
    N_CASES of them at most (MAX_TRIED drawn); public by the id's hash (framework/skilleval/cases.py)."""
    rng = np.random.default_rng([CASE_SEED, 1])
    contract = CONTRACTS["shoot"]
    rows, tried = [], 0
    while len(rows) < N_CASES and tried < MAX_TRIED:
        d = draw(rng)
        if d is None:
            continue
        tried += 1
        req, table = d
        case = {"id": f"s{tried:03d}-{req['bridge']}", "request": req, "table": table}
        got = api_case(case, InProcessSkill(Platform(), context={"spec": {}}))
        ok = contract.judge(got)["success"]
        print(f"  {case['id']}: {'kept' if ok else 'dropped'} {got.get('stroke')}", flush=True)
        if ok:
            case["reference"] = {k: got[k] for k in ("speed_err_rel", "phi_err_deg", "spin_x_err", "spin_y_err")}
            rows.append(case)
    public, hidden = C.split(rows, share)
    where = Path(out) if out else HERE / "cases"
    C.write(where / "hidden.jsonl", hidden)
    C.write(where / "public.jsonl", [practice(r) for r in public])
    return len(hidden), len(public)


def practice(case: dict) -> dict:
    """A public case as the seat has it: the request, the skill's state at the shot without its looks (shot_state:
    four images a case would make the file tens of MB) and, for rehearsing, the true table and our platform's errors
    under `reference`."""
    pos = table_of(case)
    return C.practice_view({"id": case["id"], "request": case["request"],
                            "state": shot_state(pos, case["request"], looks=False),
                            "reference": {**case["reference"], "table": case["table"]}})


def facts() -> dict:
    """The platform's stroke skill's public facts (skill.py, its reach models and calibration are private: [package]):
    the bridges, each one's speed cap and where each reaches on the empty table (/spec robot.bridges); the plugin and
    skill_api.py read them from robot_facts.json."""
    return {"bridges": list(SK.BRIDGES), "speed_cap_m_s": {b: SK.speed_cap(b) for b in SK.BRIDGES},
            "break": {"bridge": "cloth", "speed_cap_m_s": SK.BREAK_V}, "reach": SK.reach_table()}


def make_facts() -> Path:
    p = SPORT_DIR / "robot_facts.json"
    p.write_text(json.dumps(facts(), sort_keys=True, separators=(",", ":")) + "\n")
    return p


def make_reference() -> list[str]:
    """lowlevel/reference/: the platform's skill (skill.py) and its data, copied as they are (the reference runs them
    on the toolkit alone: stroke.py)."""
    for f in REFERENCE_FILES:
        shutil.copy2(SPORT_DIR / f, HERE / "reference" / f)
    return list(REFERENCE_FILES)


def toolkit(out: Path) -> Path:
    """The seat's toolkit ([seat.low] files: /opt/robot/X -> out/X) for a local run."""
    decl = tomllib.loads((SPORT_DIR / "sport.toml").read_text())
    for dst, src in decl["seat"]["low"]["files"].items():
        s, d = SPORT_DIR / src, Path(out) / Path(dst).relative_to("/opt/robot")
        d.parent.mkdir(parents=True, exist_ok=True)
        if not s.exists():
            continue
        if s.is_dir():
            shutil.copytree(s, d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(s, d)
    return Path(out) / "toolkit.toml"


def main(argv) -> None:
    if argv[:1] == ["make-reference"]:
        print("copied:", make_reference())
    elif argv[:1] == ["make-facts"]:
        print("wrote", make_facts())
    elif argv[:1] == ["make-cases"]:
        print("hidden, public:", make_cases(Path(argv[1]) if len(argv) > 1 else None))
    elif argv[:1] == ["toolkit"] and len(argv) > 1:
        print("RO_TOOLKIT =", toolkit(Path(argv[1])))
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
