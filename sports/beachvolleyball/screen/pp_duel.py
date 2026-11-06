#!/usr/bin/env python3
"""Task 45: one in-process practice game, the camera reference (open_reference, side A, observing every 10 steps)
against the default practice player (side B, every step, its side's truth), format duel, the low level, with
episode.jsonl; optionally the broadcast (core.spectator).
Run from a checkout's root:  python3 sports/beachvolleyball/screen/pp_duel.py OUT SEED [A|B first] [practice_player|camera_partner] [render]
(camera_partner: the weaker mode, both sides every 10 steps)"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "screen")]
import batch  # noqa: E402
import docker_limits  # noqa: E402
import sportlib  # noqa: E402

SPORT = "beachvolleyball"
out, seed = Path(sys.argv[1]).resolve(), sys.argv[2]
first = sys.argv[3] if len(sys.argv) > 3 else "A"
opp = next((a for a in sys.argv[4:] if a in ("practice_player", "camera_partner")), "practice_player")
render = "render" in sys.argv[4:]
out.mkdir(parents=True, exist_ok=True)
batch.stage(SPORT, out, False)
import shutil  # noqa: E402  (the practice player's declared files, as its container mounts them: /srv/seat/...)
(out / "code" / "seat").mkdir(exist_ok=True)
for f in ("g1_robot_only.xml", "g1_twin.xml"):
    shutil.copy2(ROOT / "sports" / SPORT / "seat" / f, out / "code" / "seat" / f)
image = sportlib.image(SPORT)
run = out / "run"
run.mkdir(exist_ok=True)
uid = f"{os.getuid()}:{os.getgid()}"
gl = os.environ.get("RO_GL", "osmesa")
env = ["-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", f"MUJOCO_GL={gl}", "-e", f"PYOPENGL_PLATFORM={gl}"]
play = ["docker", "run", "--rm", "--network", "none", *docker_limits.args(SPORT), "--user", uid, *env,
        "-e", "OMP_NUM_THREADS=1", "-e", "LP_NUM_THREADS=1", "-v", f"{out / 'sim'}:/srv:ro",
        "-v", f"{out / 'code'}:/code:ro", "-v", f"{run}:/out", "-w", "/srv", image, "python3", "/code/play.py",
        "--hooks", "/code/hooks/practice_player_hooks.py",
        "--variant", "open_reference", "--format", "duel", "--opp-variant", opp, "--first", first, "--seed", seed,
        *(["--every", "1", "--opt", "seat_every=10"] if opp == "practice_player" else ["--every", "10"]),
        "--action-level", "low", "--episode", "--out", "/out",
        *(["--max-steps", os.environ["RO_MAX_STEPS"]] if os.environ.get("RO_MAX_STEPS") else [])]
print(" ".join(play), flush=True)
t0 = time.monotonic()
subprocess.run(play, check=True)
print("play_wall_s", round(time.monotonic() - t0, 1), flush=True)
if render:
    lp = os.environ.get("RO_CORES", "4")
    rend = ["docker", "run", "--rm", "--network", "none", "--user", uid, *env, "-e", f"LP_NUM_THREADS={lp}",
            "-e", "PYTHONPATH=/srv", "-v", f"{out / 'sim'}:/srv:ro", "-v", f"{run}:/out", "-w", "/srv", image]
    subprocess.run(rend + ["python3", "-m", "core.spectator", "/srv/sport/plugin.py", "/out"], check=True)
print("done", flush=True)
