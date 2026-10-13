"""baseball: robot baseball by Unitree G1 humanoids, real time. The four groups of contract ② (core/sport.py):
  world        world.py: five G1s (robots.py; their control g1team.py), the bat, the gloves (hands.py), the ball
               (ball.py) in MuJoCo on a field scaled to the G1 (field.py, scene.py)
  actions      low: the arbiter's commands and walk_plan (lowcmd.py); high: the skills (skills.py), lowered to them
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
from match import Baseball
from renderers.base import Scene
from scene import scene_xml

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = load(HERE)
REVISION = DECL["sport"]["revision"]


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
        return HighLayer() if level == "high" else lowcmd.PlanLayer()

    def worker_init(self, kind, seat, cfg):
        return None

    def worker_call(self, obj, kind, job):
        return {}

    def scene(self, cfg):
        return Scene(xml=scene_xml(), assets={})

    def spec(self, cfg, seat, match):
        return {}

    def players(self):
        import builtin_players as BP
        return {"reference": BP.Reference, "random": BP.Random}


SPORT = BaseballSport()
