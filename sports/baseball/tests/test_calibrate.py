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


def test_a_throw_let_go_as_a_match():
    """Thrower._run's release (throws-stand): the ball let go at a release's physics step, sampled no further."""
    import throwing
    T, table = calibrate.Thrower("hand"), throwing.TABLES["hand"]
    c = table["cells"][len(table["cells"]) // 2]
    rows = throwing.motion(table["base"], table["swing_row"], c["scale"], c["tilt"], c["yaw"])
    n = int(c["samples"][0][0])
    r = T._run(T.bases[0], rows, table["swing_row"], table["lead_s"], release=n)
    assert r["samples"] and max(s[0] for s in r["samples"]) <= n and abs(r["lost"] - n) <= 1, (n, r["lost"])


def test_reference_batter_seeded():
    """RefBase(role, seed) (the reference's swings handed over under REF_SEEDS): the player's robot made anew with its
    joint sensing seeded, on OwnLegs (no walking policy) as a low-level player's."""
    B = calibrate.RefBase("batter", 3)
    arb = B.sim.w.team.arbs[B.sim.you]
    assert type(arb).__name__ == "OwnLegs" and arb.sense is not None and B.sim.w.team.sense_seed == 3
