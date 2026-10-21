"""baseball: robot baseball by Unitree G1 humanoids, real time. The four groups of contract ② (core/sport.py):
  world        world.py: five G1s (robots.py; their control g1team.py), the bat, the gloves (hands.py), the ball
               (ball.py) in MuJoCo on a field scaled to the G1 (field.py, scene.py)
  actions      low: the arbiter's commands and walk_plan (lowcmd.py), the pitches and swings by the player's own
               pitch.py when the task puts the skill in the loop (inloop_layer); high: the skills (skills.py), lowered
               to them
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
        return HighLayer() if level == "high" else inloop_layer() or lowcmd.PlanLayer()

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
        layer = inloop_layer()
        if layer is not None and seat in layer.loops:     # the skill in the loop (sport.toml [modes.low.inloop])
            lo = DECL["modes"]["low"]
            out["skill_in_loop"] = {
                "skills": list(lo["inloop"]["skills"]), "deliverable": lo["deliverable"]["path"],
                "low_level_commands": lo["inloop"]["raw_rule"],
                "timing": "your skill's compute counts: the world runs on while it computes; its command takes effect "
                          "at the first control step after it returns (swing's t is the match time of the contact, "
                          "as state['t'], not counted from state['step']); the reply's skill field has the call's "
                          "sha256, wall_s, k_call, ok / error and status (loaded version, load error)",
                "reload": "at the start of every pitch, if the skill's files changed"}
        return out

    def players(self):
        import builtin_players as BP
        return {"reference": BP.Reference, "random": BP.Random, "skill_reference": BP.SkillReference}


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
    """The low level with pitch and swing lowered by the player's own /app/output/skill/pitch.py (framework/skilleval/inloop.py,
    sport.toml [modes.low.inloop]) when the environment names a seat's skill (RCB_SKILL_INLOOP_<seat>: the seat's
    skill container's socket in a generated task, or a directory; RCB_SKILL_INLOOP_LOG, RCB_SKILL_INLOOP_TIMING), else
    None. One layer per process."""
    if "layer" not in _INLOOP:
        from skilleval.inloop import layer_from_env
        _INLOOP["layer"] = layer_from_env(lowcmd.PlanLayer(), CONTRACTS, DECL, spec=skill_spec, control_dt=DT,
                                          raw_allowed=raw_allowed, state_of=skill_state)
    return _INLOOP["layer"]
