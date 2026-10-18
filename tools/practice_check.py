#!/usr/bin/env python3
"""D1 conformance check of a generated task with a development world (sport.toml [devworld]): in the task's sim image
(one container, no network, limited), a headless match service of the task and its practice service answer the same
seat; the practice `now` and `/observe` must have the match's shape (core/practice.compare_shapes: the same keys of
`now` and `observation`, nothing outside the whitelist, the same image and tile sizes).

    python3.12 tools/practice_check.py TASK_DIR [OPPONENT [SEED]] [--seat S]
exit 0 = the same shape. Prints the report (JSON) of `python3 -m core.practice --check`.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docker_limits  # noqa: E402


def practice_env(compose: str, seat: str | None) -> tuple[str, dict]:
    """(image, environment) of the task's practice service of `seat` (default: the first), ${X:-d} -> d."""
    blocks = re.split(r"\n  (?=[a-z_]+:\n)", compose)
    for b in blocks:
        name = b.split(":", 1)[0].strip()
        if not (name == "practice" or name.startswith("practice_")):
            continue
        env, image, inside = {}, None, False
        for line in b.splitlines():
            if line.startswith("    image: "):
                image = line.split(": ", 1)[1].strip()
            if line.startswith("    environment:"):
                inside = True
                continue
            if inside:
                m = re.match(r"^      ([A-Z_0-9]+): (.*)$", line)
                if not m:
                    inside = False
                    continue
                v = m.group(2).strip().strip('"')
                v = re.sub(r"\$\{[A-Z_0-9]+:-([^}]*)\}", r"\1", v)
                env[m.group(1)] = v
        if seat is None or env.get("PRACTICE_SEAT") == seat:
            return image, env
    raise SystemExit("no practice service in this task (sport.toml [devworld])")


def main(argv):
    seat = None
    if "--seat" in argv:
        i = argv.index("--seat")
        seat, argv = argv[i + 1], argv[:i] + argv[i + 2:]
    task = Path(argv[0]).resolve()
    image, env = practice_env((task / "environment" / "docker-compose.yaml").read_text(), seat)
    sport = env.get("RO_SPORT")
    cmd = ["docker", "run", "--rm", "--name", f"practice-check-{os.getpid()}", "--network", "none", "--cpus", "4",
           *docker_limits.args(sport, pids=512, memory="8g"), "-v", f"{task / 'environment' / 'sim'}:/srv:ro",
           "-w", "/srv", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [image, "python3", "-m", "core.practice", "--check", *argv[1:]]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
