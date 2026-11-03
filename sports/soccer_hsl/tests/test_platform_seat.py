"""soccer_hsl's scripted levels as player seats (core 0.5.6, SCRIPTSEAT 10-31; core/platform_seat.py, coach.snapshot /
WorldView / CoachProgram, plugin.py platform_seats / platform_observe / platform_program):

  - world level (screen/ladder.py --remote-b): the coach fed the world's snapshot after every step, its commands applied
    at the next boundary, plays the match the coach inside the world played, bit for bit (state digest and every one
    of team B's commands, with its step), for L1-L4;
  - the Host (core/local.py): the platform seat's program in its own process (and inline) plays the same match as the
    coach inside the world (the old path: MatchConfig.platform_seat unset), the episode records team B's commands as the
    platform side's command rows, and the replay, which runs no coach, reaches the same state.
Short halves (SOCCER_HALF_S, default 20 s of game time) keep it to minutes. Run in the sim image from the sport
directory: PYTHONPATH=.:<repo> python3 tests/test_platform_seat.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import json
from pathlib import Path

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)
HALF = os.environ.get("SOCCER_HALF_S", "20")
SEEDS = [int(x) for x in os.environ.get("PSEAT_SEEDS", "3").split(",")]
LEVELS = [int(x) for x in os.environ.get("PSEAT_LEVELS", "1,2,3,4").split(",")]


def _ladder(level, seed, *extra):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([HERE, REPO]))
    out = subprocess.run([sys.executable, os.path.join(HERE, "screen", "ladder.py"), "--a", "reference", "--b",
                          str(level), "--seed", str(seed), "--half-s", HALF, *extra], cwd=HERE, env=env,
                         capture_output=True, text=True, timeout=3600, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_world_level_remote_coach_is_the_inline_coach():
    for lv in LEVELS:
        for seed in SEEDS:
            a, b = _ladder(lv, seed), _ladder(lv, seed, "--remote-b")
            keys = ("state_sha", "b_cmd_sha", "b_cmds", "scores", "k")
            assert all(a[k] == b[k] for k in keys), (lv, seed, {k: (a[k], b[k]) for k in keys})
            print(f"  L{lv} s{seed}: k {a['k']} B commands {a['b_cmds']} identical", flush=True)


def _local(platform_seat, seed, level, data=None, mode=None):
    os.environ["SOCCER_HALF_S"] = HALF
    from core import local
    from core.episode import load_plugin
    from core.sport import MatchConfig
    plugin = os.path.join(HERE, "plugin.py")
    sport = load_plugin(plugin)
    cfg = MatchConfig(sport="soccer_hsl", format="match", seats=("A",), seed=seed, level=level, track="athlete",
                      platform_seat=platform_seat)
    players = {"A": sport.players()["random"]({"your_robots": ["1", "2", "3"]}, "A", seed)}
    if mode:
        os.environ["RO_PLATFORM_SEAT"] = mode
    try:
        return local.play(sport, cfg, players, data=data, render=False, plugin=plugin)
    finally:
        os.environ.pop("RO_PLATFORM_SEAT", None)


def test_host_platform_seat_is_the_inline_coach_and_replays():
    from core.episode import load_plugin, read_rows, replay
    for lv in LEVELS:
        seed = SEEDS[0]
        old = _local({}, seed, lv)                                 # {}: no platform seat (the coach in the world)
        data = Path(tempfile.mkdtemp(prefix="hsl-pseat-"))
        new = _local(None, seed, lv, data=data)                    # None: the Host sets it from sport.toml
        inl = _local(None, seed, lv, mode="inline")
        assert "platform_seat" not in old and new["platform_seat"]["opponent"]["mode"] == "process", new.keys()
        assert new["digest"] == old["digest"] == inl["digest"] and new["scores"] == old["scores"], \
            (lv, old["digest"], new["digest"], inl["digest"])
        rows = read_rows(data / "episode.jsonl")
        assert rows[0]["cfg"]["platform_seat"]["mode"] == "process"
        n = sum(1 for x in rows if x["ev"] == "cmd" and x["seat"] == "opponent")
        assert n > 0, "no platform rows"
        rp = replay(load_plugin(os.path.join(HERE, "plugin.py")), rows)
        assert rp["state_sha"] == new["digest"], (rp["state_sha"], new["digest"])
        ps = new["platform_seat"]["opponent"]
        print(f"  L{lv} s{seed}: k {new['k']} platform rows {n} identical, replay identical; program p99 "
              f"{ps['program_s'].get('p99')} s, observe p99 {ps['observe_s'].get('p99')} s", flush=True)


def main():
    import traceback
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f) and (len(sys.argv) < 2 or name in sys.argv[1:]):
            try:
                f()
                print("ok  ", name, flush=True)
            except Exception:  # noqa: BLE001
                bad += 1
                print("FAIL", name, flush=True)
                traceback.print_exc()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
