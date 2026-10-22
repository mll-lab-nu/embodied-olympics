"""baseball: robot baseball by Unitree G1 humanoids, real time. The four groups of contract ② (core/sport.py):
  world        world.py: five G1s (robots.py; their control g1team.py), the bat, the gloves (hands.py), the ball
               (ball.py) in MuJoCo on a field scaled to the G1 (field.py, scene.py)
  actions      low: open robot control (sport.toml [modes.low] official = "open", the user's decision of 2026-10-18):
               the arbiter's commands, walk_plan and joints (lowcmd.py) for robots on the library's OpenArbiter (the
               platform's fixed gains, no feed-forward, AGILE an optional walking service), no skill; the skill in the
               loop (inloop_layer: the pitches and swings by the player's own pitch.py) only as a diagnostic, not
               wired; high: the skills (skills.py), lowered to the arbiter's commands
  referee      referee.py rules each pitch and its play; innings.py keeps the count, the outs, the runners, the score;
               match.py runs the stages (placing, the pitch, the result, the reviews between half-innings)
  observation  the referee's information and the seat's own robots (match.observe); each own robot's head camera
"""
from __future__ import annotations

import os


import lowcmd
import skills
from core.spec import load
from core.sport import LowLayer, check_command
from match import ROBOT, Baseball
from renderers.base import Scene
from scene import scene_xml
from skill_api import CONTRACTS
from world import DT

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = load(HERE)
REVISION = DECL["sport"]["revision"]
PITCH_ON = ("ready", "pitch")           # the stages of a pitch: the pitcher set with the ball, the ball on its way
SKILL_ROBOT = {"pitch": "pitcher", "swing": "batter"}


class HighLayer(LowLayer):
    """The high level: the skills' acts (skills.py), each lowered to the low level's commands at the step boundary
    (the glove's and scoop's IK runs in the world: fielding.Reacher)."""
    level = "high"

    def __init__(self):
        super().__init__(None)

    def schema(self, match, seat):
        return skills.schema(match.entities(seat))

    def parse(self, seat, body, match, ctx):
        return check_command(self.schema(match, seat), body)

    def lower(self, seat, cmd, prepared, match):
        return skills.lower(match, match.side_of_seat(seat), cmd, prepared)


class BaseballSport:
    name, protocol, revision, source_dirs = "baseball", "realtime", REVISION, [HERE]
    workers = ("render",)

    def build(self, cfg):
        return Baseball(cfg)

    def action_layer(self, level):
        return HighLayer() if level == "high" else lowcmd.PlanLayer()    # fw-v1: the skill in the loop not wired

    def worker_init(self, kind, seat, cfg):
        return None

    def worker_call(self, obj, kind, job):
        return {}

    def scene(self, cfg):
        return Scene(xml=scene_xml(), assets={})

    def spec(self, cfg, seat, match):
        if cfg.action_level == "high":
            return {"skill_contract": {k: CONTRACTS[k].describe() for k in DECL["modes"]["high"]["skills"]}}
        out = {"skill_contract": skill_spec()["skill_contract"]}
        lo = DECL["modes"]["low"]
        out["toolkit"] = {"manifest": lo["toolkit_path"], "practice_requests": lo["cases"]["practice_path"],
                          "tools": lo["tools"], "forbidden": lo["forbidden"]}
        arb = match.W.team.arbs[ROBOT[match.entities(seat)[0]]] if getattr(match, "open", False) else None
        if hasattr(arb, "spec"):                        # open robot control (OpenArbiter): the interface's numbers
            out["open_control"] = {
                **arb.spec(), "action": "joints: " + lowcmd.JOINTS_DOC,
                "observation": "observation robots[R] also has targets (the 29 in force), owners (legs / waist / arms: "
                               "walk = the walker, plan = yours, hold = the body holds them), walker (name, active: it "
                               "has the legs, targets: its latest 12 leg targets, computed in the shadow while you "
                               "have the legs) and saturated (the joints whose targets were saturated this step)",
                "placing": "at every pitch your robots are placed in their role's stance with the legs on the walker "
                           "(AGILE standing) and the waist and arms held by the body at the role's ready pose (the "
                           "pitcher's set position) until you command them",
                "walker_usage": "whether you used the walking policy for the legs is recorded per side and role (the "
                                "match record, final.json walker_usage); it is not scored",
                "skills": "none: no pitch, swing, throw or reach (the platform's IK); the walker is an optional "
                          "service; the hand's own actuators: open (the hand lets the ball go) and drop_bat"}
        return out

    def players(self):
        import builtin_players as BP
        return {"reference": BP.Reference, "random": BP.Random, "skill_reference": BP.SkillReference,
                "open_reference": BP.OpenReference}


SPORT = BaseballSport()


def skill_spec() -> dict:
    """The `spec` every call of the player's pitch and swing gets, in the API test (lowlevel/evaluator.py) and in the
    match (the skill in the loop, which adds `timing`): the rule constants (sport.toml [spec]), the skill contract
    and the toolkit's manifest."""
    lo = DECL["modes"]["low"]
    return {**DECL["spec"], "toolkit": lo["toolkit_path"],
            "skill_contract": {**{k: CONTRACTS[k].describe(lo["deliverable"]) for k in lo["implements"]},
                               "practice_requests": lo["cases"]["practice_path"]}}


def skill_state(seat, match, cmd=None) -> dict:
    """A call's `state`, as in the API test: its robot's observed state (the pitcher's for pitch, the batter's for
    swing; the seat's first robot when that one is not its) with t (s) and k (the control step a plan's k0 counts in)."""
    ents = match.entities(seat)
    role = SKILL_ROBOT.get((cmd or {}).get("type"))
    role = role if role in ents else ents[0]
    return match.W.robot_state(ROBOT[role]) | {"t": round(match.k * DT, 3), "k": int(match.k)}


def raw_allowed(seat, match, cmd) -> bool:
    """While a pitch is on, the pitcher and the batter move only by the player's pitch and swing (their low-level
    commands are refused); the other robots, and every robot between pitches, take them."""
    if match.stage not in PITCH_ON:
        return True
    return not any(c.get("entity") in SKILL_ROBOT.values() for c in (cmd["cmds"] if cmd["type"] == "batch" else [cmd]))


_INLOOP: dict = {}


def inloop_layer():
    """The skill in the loop, a diagnostic (not wired into action_layer since open robot control, fw-v1): the low level
    with pitch and swing lowered by the player's own /app/output/skill/pitch.py (framework/skilleval/inloop.py,
    sport.toml [modes.low.inloop]) when the environment names a seat's skill (RCB_SKILL_INLOOP_<seat>: a skill
    container's socket, or a directory; RCB_SKILL_INLOOP_LOG, RCB_SKILL_INLOOP_TIMING), else None. One layer per
    process."""
    if "layer" not in _INLOOP:
        from skilleval.inloop import layer_from_env
        _INLOOP["layer"] = layer_from_env(lowcmd.PlanLayer(), CONTRACTS, DECL, spec=skill_spec, control_dt=DT,
                                          raw_allowed=raw_allowed, state_of=skill_state)
    return _INLOOP["layer"]
