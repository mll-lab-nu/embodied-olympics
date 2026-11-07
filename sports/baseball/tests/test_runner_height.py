"""The scripted team's runner (v2) has a pelvis height input, held until changed (runner.Runner.set_height): a scoop's
lower (scripted.LOWER_H) left in force crouched the robot at once from a standing stance, 2.7 kW at 2 ms physics, over
the power cap (robots.POWER_PEAK_W) at every pitch's placing and when the legs went back to it after a plan (11-02: 134
audits over 2 kW in 8 L2 matches, all the opponent's fielders; the same placing at its nominal height: 30 W). A placing
puts its walkers' heights back at their nominal (g1team.Players.place); the team gives the runner its walking height
before it takes the legs back (scripted.Team.do). Run alone: PYTHONPATH=framework:. python -m pytest
sports/baseball/tests/test_runner_height.py."""
import math
from pathlib import Path

from core.episode import load_plugin
from core.sport import MatchConfig

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))

import robots as R  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
import scripted  # noqa: E402
from world import World  # noqa: E402

CALM_W = 300.0                  # W: a placed robot's first control step at its nominal height (30 W measured)


def test_a_placing_puts_the_runner_back_at_its_walking_height():
    w = World(looks=False)
    i = scripted.R_OF["centre"]
    w.set_control(i, True, scripted.runner_legs(2), plain_hold=True)
    for j in range(R.N):
        w.place(j, -6.0, 6.0 + 1.5 * j, 0.0)
    pol = w.team.arbs[i].rig.policy
    assert pol.set_height(scripted.LOWER_H) < pol.height_nominal           # a scoop's lower, left in force
    w.place(i, 18.6, 0.0, math.pi)                                         # the next pitch's placing
    w.settle()
    assert pol.height == pol.height_nominal
    w.step()
    assert w.power[i] < CALM_W, w.power[i]


def test_the_runner_takes_the_legs_back_at_its_walking_height():
    m = SPORT.build(MatchConfig(sport="baseball", format="match", seats=("A",), seed=1, level=2,
                                action_level="low", first="A"))
    team, role = m.scripted, "centre"
    assert team.side == m.fielding()
    pol = m.W.team.arbs[scripted.R_OF[role]].rig.policy
    pol.set_height(scripted.LOWER_H)
    team.do({"type": "release", "group": "legs", "entity": role, "k0": m.k + 1})
    for _ in range(10):                                                    # its link's latency
        if pol.height == pol.height_nominal:
            break
        m.step()
    assert pol.height == pol.height_nominal


def test_the_runner_swapped_back_from_falcon_at_its_walking_height():
    """A scoop's lower on the runner, FALCON squaring the stance (swap to "stand") and the crouch and stand on it, then
    the stand's release swapping the runner back (g1team.Players.swap): its height at its nominal, its first steps
    calm (11-03, the top level's fielders: 2.3-3.0 kW at the runner's first step, the lower still in force)."""
    w = World(looks=False)
    i = scripted.R_OF["short"]
    w.set_control(i, True, scripted.runner_legs(scripted.TOP), plain_hold=True)
    for j in range(R.N):
        w.place(j, -6.0, 6.0 + 1.5 * j, 0.0)
    w.place(i, 12.0, 6.0, math.pi)
    w.settle()
    run = w.team.walkers[i]["run"]["policy"]
    assert run.set_height(scripted.LOWER_H) < run.height_nominal           # the scoop's lower, left in force
    w.team.hold_legs(i)
    w.step()
    assert w.team.swap(i, "stand") is None                                 # FALCON squares, crouches, stands
    w.team.hold_legs(i)
    w.step()
    assert w.team.swap(i, "run") is None                                   # the stand's release
    assert run.height == run.height_nominal
    w.team.command(i, {"type": "release", "group": "legs"})
    peak = 0.0
    for _ in range(30):
        w.step()
        peak = max(peak, float(w.power[i]))
    assert peak < 2 * CALM_W, peak
