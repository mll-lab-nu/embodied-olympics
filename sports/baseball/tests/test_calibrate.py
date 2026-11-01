"""The calibration's worlds (calibrate.py): a peer level's robot (peer_world) is on the open-control arbiter, placed
held as the platform's, with its joint sensing seeded as asked or off; the Thrower runs a stance per seed in it. Run
alone: pytest with framework on the path."""
from pathlib import Path

from core.episode import load_plugin

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))
import calibrate  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
import robots as R  # noqa: E402


def test_peer_world_is_a_peer_levels_robot():
    on, off = calibrate.peer_world(2, 3), calibrate.peer_world(2, "exact")
    for w in (on, off):
        arb = w.team.arbs[R.PITCHER]
        assert type(arb).__name__ == "OpenArbiter" and R.PITCHER in w.team.held_plain
        assert type(w.team.arbs[R.BATTER]).__name__ == "Arbiter"         # the other robots as the platform's
    assert on.team.arbs[R.PITCHER].sense is not None and off.team.arbs[R.PITCHER].sense is None
    assert on.team.sense_seed == 3
    bat = calibrate.peer_world(1, "exact", (R.BATTER,))
    assert type(bat.team.arbs[R.BATTER]).__name__ == "OpenArbiter"


def test_thrower_runs_a_stance_per_seed():
    T = calibrate.Thrower("hand", (1, 2))
    assert len(T.bases) == 2 * len(calibrate.SIDES["hand"]["at"])
    assert [b.team.sense_seed for b in T.bases] == [1, 2] * len(calibrate.SIDES["hand"]["at"])
