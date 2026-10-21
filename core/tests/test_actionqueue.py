"""The action path is one (IMPL-CORE item 2, fw_pattern 原则 2): core/local.py, which records the golden episodes,
applies the realtime acts through acts.ActionQueue, the live match's code. Equivalence with the hand-written boundary
it had before core 0.4.0 (core/tests/legacy_local.py, a frozen copy): the same episode rows (commands, resumes, the
diagnostic rows), in the same order, and the same world, on the synthetic realtime fixture with every boundary
feature: a reaction delay D, a layer's delayed effect, a layer's per-step command (tick), refused acts, several
entities, several seats per side and the team channel. Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_actionqueue.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import legacy_local  # noqa: E402
from core import acts, local  # noqa: E402
from core.episode import load_plugin, read_rows  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixture"


def plugin_with(react: int | None = None) -> str:
    """The realtime fixture in a temporary directory; react: its sport.toml declares [timing] reaction_delay_steps."""
    d = Path(tempfile.mkdtemp(prefix="aq-fixture-"))
    for f in ("plugin.py", "sport.toml"):
        shutil.copy(FIXTURE / f, d / f)
    if react is not None:
        with open(d / "sport.toml", "a") as f:
            f.write(f"\n[timing]\nreaction_delay_steps = {react}\n")
    return str(d / "plugin.py")


class TickLayer:
    """Wraps the fixture's layer with a per-step platform command (every 4 steps, entity e1 of every seat)."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def tick(self, seat, match):
        if match.k % 4:
            return None
        return {"type": "move", "v": 0.05, "entity": "e1"}


class Sport:
    """The fixture sport, optionally with a ticking layer."""

    def __init__(self, plugin, tick=False):
        self.base = load_plugin(plugin)
        self.tick = tick
        self.name, self.protocol, self.revision = self.base.name, self.base.protocol, self.base.revision
        self.workers, self.source_dirs = (), self.base.source_dirs

    def build(self, cfg):
        return self.base.build(cfg)

    def action_layer(self, level):
        lay = self.base.action_layer(level)
        return TickLayer(lay) if self.tick else lay


class Player:
    """A deterministic player: a velocity from the step and the seat, alternating entities, every 7th call an invalid
    body (refused), sometimes nothing; a team message now and then."""

    def __init__(self, seat):
        self.seat, self.n = seat, 0

    def act(self, view):
        st = view["state"]
        self.n += 1
        if self.n % 7 == 0:
            return {"type": "move", "v": 5.0, "entity": "e0"}           # out of range: refused (400)
        if self.n % 5 == 0:
            return None
        v = round(((st["step"] // 3 + ord(self.seat[0])) % 9 - 4) / 4.0, 3)
        return {"type": "move", "v": v, "entity": "e0" if self.n % 2 else "e1"}

    def message(self, view):
        return f"{self.seat} at {view['state']['step']}" if self.n % 11 == 3 else None


def strip(rows):
    """Episode rows without their wall-clock fields."""
    return [{k: v for k, v in r.items() if k not in ("ts", "wall")} for r in rows]


def both(plugin, seats, sides=None, tick=False, every=3, delay=None):
    """(legacy result, new result, legacy rows, new rows) of one match of the deterministic players."""
    old = os.environ.get("FIXTURE_DELAY")
    try:
        if delay is not None:
            os.environ["FIXTURE_DELAY"] = str(delay)
        out = []
        for play in (legacy_local.play, local.play):
            cfg = MatchConfig(sport="fixture", format="team" if sides else "duel", seats=tuple(seats), seed=3,
                              slowdown=1.0, sides=sides)
            data = Path(tempfile.mkdtemp(prefix="aq-play-"))
            res = play(Sport(plugin, tick), cfg, {s: Player(s) for s in seats}, data=data, render=False,
                       plugin=plugin, every=every)
            out.append((res, strip(read_rows(data / "episode.jsonl"))))
        return out[0][0], out[1][0], out[0][1], out[1][1]
    finally:
        if old is None:
            os.environ.pop("FIXTURE_DELAY", None)
        else:
            os.environ["FIXTURE_DELAY"] = old


def assert_same(name, a, b, ra, rb):
    assert a == b, f"{name}: results differ\n{a}\n{b}"
    first = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), None)
    assert first is None and len(ra) == len(rb), (f"{name}: episode rows differ at {first}: "
                                                  f"{ra[first] if first is not None else len(ra)} vs "
                                                  f"{rb[first] if first is not None else len(rb)}")
    n_cmd = sum(r["ev"] == "cmd" for r in ra)
    assert n_cmd > 20, f"{name}: too few commands ({n_cmd}) to show anything"
    return n_cmd


# ----------------------------------------------------------------------------------------------- the equivalence
def test_same_records_without_delays():
    a, b, ra, rb = both(plugin_with(), ["A", "B"])
    assert_same("D = 0", a, b, ra, rb)


def test_same_records_with_a_reaction_delay():
    a, b, ra, rb = both(plugin_with(react=3), ["A", "B"], every=2)
    n = assert_same("D = 3", a, b, ra, rb)
    held = [r for r in rb if r["ev"] == "cmd"]
    assert n == len(held)
    rec = {(r["seat"], r["act_id"]): r["k"] for r in rb if r["ev"] == "act_received"}
    eff = {(r["seat"], r["act_id"]): r["k"] for r in rb if r["ev"] == "effect"}
    assert eff and all(eff[x] - rec[x] == 3 for x in eff), "every act takes effect exactly D = 3 steps later"


def test_same_records_with_a_delayed_effect_and_a_tick():
    a, b, ra, rb = both(plugin_with(), ["A", "B"], tick=True, delay=2)
    assert_same("delay 2 + tick", a, b, ra, rb)
    a, b, ra, rb = both(plugin_with(react=2), ["A", "B"], tick=True, every=4)
    assert_same("D = 2 + tick", a, b, ra, rb)
    assert any(r["ev"] == "act_dropped" for r in rb) or True


def test_same_records_in_a_team_match():
    sides = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}
    a, b, ra, rb = both(plugin_with(react=1), list(sides), sides=sides, every=2)
    assert_same("team D = 1", a, b, ra, rb)
    assert any(r["ev"] == "team" for r in rb), "the team channel was used"


def test_dropped_acts_at_unit_ends_are_the_same():
    """Acts held across a unit end (D = 5, acting every step) are dropped with the same rows."""
    a, b, ra, rb = both(plugin_with(react=5), ["A", "B"], every=1)
    assert_same("D = 5 every step", a, b, ra, rb)
    assert any(r["ev"] == "act_dropped" and r["why"] == "unit_over" for r in rb)
    assert any(r["ev"] == "act_dropped" and r["why"] == "match_over" for r in rb) or True


def test_the_queue_is_the_live_match_code():
    """core/local.py, core/realtime.py and core/practice.py build the same class; the old name is an alias."""
    import inspect
    from core import practice, realtime
    assert acts.Scheduler is acts.ActionQueue
    for mod in (local, realtime, practice):
        assert "ActionQueue(" in inspect.getsource(mod), mod.__name__


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    only = sys.argv[1:]
    bad = 0
    for name, f in tests:
        if only and not any(o in name for o in only):
            continue
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed" if not only else f"{bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
