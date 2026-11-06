#!/usr/bin/env python3
"""D1 conformance check of a generated task with a development world (sport.toml [devworld]): in the task's sim image
(one container, no network, limited), a headless match service of the task and its practice service answer the same
seat; the practice `now` and `/observe` must have the match's shape (core/practice.compare_shapes: the same keys of
`now` and `observation`, nothing outside the whitelist, the same image and tile sizes).

    python3.12 tools/practice_check.py TASK_DIR [OPPONENT [SEED]] [--seat S]
exit 0 = the same shape. OPPONENT = the sport's practice player (sport.toml [devworld.practice_player] name): the task's
environment/practice_player tree is mounted apart (/practice_player) and the practice player runs in the checking container (core/practice_player.py Local). Prints the report (JSON) of `python3 -m core.practice --check`.

The numeric consistency tests of the fully open practice (fw-v1):

    python3.12 tools/practice_check.py TASK_DIR --numeric [--seat S] [--seat-image IMAGE | --build-seat | --no-seat]
                                       [--probe PROBE.json]

One practice world (sport.toml [devworld.numeric]: its seed, opponent none, the calls), run by core/practice.py
numeric_run in containers of its own (no network, limited):
  full     the official world's image (the sim image) on the task's full simulator directory (environment/sim)
  sandbox  the sim image on the practice sandbox tree (the task's environment[/seat]/practice_sandbox; a task without
           one: tools/gen_package.build_sandbox of its sim directory, in a temporary directory)
  seat     the seat's image with its sandbox at /opt/practice, as the agent imports it (--build-seat: built from the
           task's player directory; --seat-image: a built one; --no-seat: skipped), run by the sandbox's interpreter
           (sport.toml [devworld.sandbox] python, else python3)
--probe PROBE.json: the probe ({"seed", "opponent", "calls"}) instead of sport.toml [devworld.numeric]
(a) seat vs sandbox: the same code in the two images; every number of the world's ground truth after every call (the
    ball, the joints, k, the scores) within 1e-9 (seat vs full is reported too);
(b) sandbox vs full: the same image, the public-only tree against the full code; the state hash (Match.state_digest,
    the golden replays' hash) after every call identical. A transitional cut ([package] transitional_cut) may make them
    differ: the report names the first call that differs; such a gap is recorded for the file's split, never fixed in
    the physics. An Engineer seat's sandbox also lacks the learned weights its toolkit does not declare (weights
    isolation); opponent none takes the other side off the field, so its robots need none of them and the
    hashes still agree.
exit 0 = (a) and (b) hold. Prints one JSON report.

The realtime rehearsal check (core 0.5.23):

    python3.12 tools/practice_check.py TASK_DIR --realtime [OPPONENT [SEED]] [--seat S] [--seconds N]
                                       [--slowdown S] [--no-cameras] [--cpus N] [--cpuset CPUS] [--observe]

One realtime practice world against OPPONENT (default practice_player; a variant, self or none), as the task's
practice service runs it: one container (no network, limited) of the practice service's image (the practice player's
own image where it declares one) with the practice tree at /srv (environment/practice_world, else environment/sim),
the practice player's server (environment/practice_player) started in it on loopback, `python3 -m core.practice
--rt-check`. --cpus, the memory and pids limits: the practice service's plus the practice player's (compose; --cpus
overrides); --cpuset: the container's CPUs (e.g. the seat's L3 domain, as the official machine places practice and
practice player). Your seats start and act nothing for N wall seconds (default 20); --observe: your first seat
observes back to back meanwhile, as a program does (the memory a seat's observations cost). Prints the world's pace (control steps per wall second against the
period's), lag, the practice player's counts (decisions, acts, refused, faults, late decisions) and CPU per wall second
(the world's process tree; the whole container, practice player included). exit 0 = pace >= 90 % and a practice player
that acted without faults.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docker_limits  # noqa: E402


def service_image(compose: str, prefix: str) -> str | None:
    """The image of the compose file's first service named `prefix` or `prefix`_<seat>, else None."""
    for blk in re.split(r"\n  (?=[a-z_]+:\n)", compose):
        name = blk.split(":", 1)[0].strip()
        if name == prefix or name.startswith(prefix + "_") and not name.endswith("_net"):
            for line in blk.splitlines():
                if line.startswith("    image: "):
                    return line.split(": ", 1)[1].split("#", 1)[0].strip()
    return None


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


def service_fields(compose: str, prefix: str, seat: str | None = None) -> dict:
    """{"name", "image", "cpus", "env"} of the compose service `prefix` or `prefix`_<x> (practice: never a
    practice_player service); with `seat` the practice service whose PRACTICE_SEAT is the seat, the practice player
    service named for it (practice_player_<seat>); else the first. ${X:-d} -> d; {} if none."""
    for b in re.split(r"\n  (?=[a-z_]+:\n)", compose):
        name = b.split(":", 1)[0].strip()
        if name != prefix and not (name.startswith(prefix + "_") and not name.endswith("_net")):
            continue
        if prefix == "practice" and name.startswith("practice_player"):
            continue
        out, inside = {"name": name, "env": {}}, False
        for line in b.splitlines():
            if line.startswith("    image: "):
                out["image"] = line.split(": ", 1)[1].split("#", 1)[0].strip()
            if line.startswith("    cpus: "):
                out["cpus"] = float(line.split(": ", 1)[1].split("#", 1)[0].strip().strip('"'))
            for key in ("mem_limit", "pids_limit"):
                if line.startswith(f"    {key}: "):
                    out[key] = line.split(": ", 1)[1].split("#", 1)[0].strip().strip('"')
            if line.startswith("    environment:"):
                inside = True
                continue
            if inside:
                m = re.match(r"^      ([A-Z_0-9]+): (.*)$", line)
                if not m:
                    inside = False
                    continue
                raw = m.group(2).strip()
                try:                                  # a double-quoted YAML scalar: JSON's escapes (\")
                    v = json.loads(raw) if raw.startswith('"') else raw
                except ValueError:
                    v = raw.strip('"')
                out["env"][m.group(1)] = re.sub(r"\$\{[A-Z_0-9]+:-([^}]*)\}", r"\1", str(v))
        if seat is None or (prefix == "practice" and out["env"].get("PRACTICE_SEAT") == seat) or \
                (prefix != "practice" and name in (prefix, f"{prefix}_{seat.lower()}")):
            return out
    return {}


def mem_sum(vals) -> str:
    """The sum of docker memory sizes ("4g", "512m", ...) as megabytes ("4608m")."""
    unit = {"k": 1 / 1024, "m": 1, "g": 1024, "t": 1024 * 1024}
    total = 0.0
    for v in vals:
        v = str(v).strip().lower().rstrip("b")
        total += float(v[:-1]) * unit[v[-1]] if v[-1] in unit else float(v) / (1 << 20)
    return f"{int(round(total))}m"


def realtime(task: Path, seat: str | None, argv: list) -> int:
    """--realtime (module text): one realtime practice world against the opponent, in one container."""
    opts = {}
    for flag in ("--seconds", "--slowdown", "--cpus", "--cpuset"):
        if flag in argv:
            i = argv.index(flag)
            opts[flag], argv = argv[i + 1], argv[:i] + argv[i + 2:]
    cams, observe = "--no-cameras" not in argv, "--observe" in argv
    argv = [x for x in argv if not x.startswith("--")]
    opponent = argv[0] if argv else "practice_player"
    compose = (task / "environment" / "docker-compose.yaml").read_text()
    svc = service_fields(compose, "practice", seat)
    if not svc:
        raise SystemExit("no practice service in this task (sport.toml [devworld])")
    env, image, sport = dict(svc["env"]), svc.get("image"), svc["env"].get("RO_SPORT")
    tree = task / "environment" / "practice_world"
    if not tree.is_dir():
        tree = task / "environment" / "sim"
    cpus = float(svc.get("cpus") or 4)
    mem = [svc.get("mem_limit") or "8g"]
    pids = int(svc.get("pids_limit") or 512)
    script = ""
    mounts = [(tree, "/srv")]
    ppd = task / "environment" / "practice_player"
    pp = service_fields(compose, "practice_player", svc["env"].get("PRACTICE_SEAT"))
    decl = (tomllib.loads((tree / "sport" / "sport.toml").read_text()).get("devworld") or {}).get("practice_player") or {}
    names = ["practice_player", *(decl.get("variants") or {})] if decl else []
    if opponent in names and pp and ppd.is_dir():
        env.update(PRACTICE_PLAYER_URL="http://127.0.0.1:8200", PRACTICE_PLAYER_LOCAL="",
                   **{k: v for k, v in pp["env"].items() if k.startswith("PRACTICE_PLAYER_")})
        env["PRACTICE_PLAYER_PORT"] = "8200"
        mounts.append((ppd, "/practice_player"))
        cpus += float(pp.get("cpus") or 1)
        mem.append(pp.get("mem_limit") or "1g")
        pids += int(pp.get("pids_limit") or 64)
        image = pp.get("image") or image
        script = ("(cd /practice_player && exec python3 practice_player_server.py serve > /tmp/practice_player.log 2>&1) & "
                  "for i in $(seq 300); do python3 -c 'import urllib.request as u; u.urlopen(\"http://127.0.0.1:8200/\", "
                  "timeout=1)' 2>/dev/null && break; sleep 0.2; done; ")
    cpus = float(opts.get("--cpus") or cpus)
    args = ["--rt-check", opponent, *argv[1:2]]
    if "--seconds" in opts:
        args += ["--seconds", opts["--seconds"]]
    if "--slowdown" in opts:
        args += ["--slowdown", opts["--slowdown"]]
    if not cams:
        args.append("--no-cameras")
    if observe:
        args.append("--observe")
    script += "cd /srv && python3 -m core.practice " + " ".join(args) + "; rc=$?; " \
        "[ -f /tmp/practice_player.log ] && tail -5 /tmp/practice_player.log >&2; exit $rc"
    cmd = ["docker", "run", "--rm", "--name", f"practice-rt-{os.getpid()}", "--network", "none", "--cpus", f"{cpus:g}",
           "--pids-limit", str(pids), "--memory", mem_sum(mem), "--memory-swap", mem_sum(mem),
           *(["--cpuset-cpus", opts["--cpuset"]] if opts.get("--cpuset") else []),
           "--user", f"{os.getuid()}:{os.getgid()}",
           "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1", "-w", "/srv"]
    for src, dst in mounts:
        cmd += ["-v", f"{src}:{dst}:ro"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    print(f"practice_check --realtime: {opponent}, {cpus:g} CPUs, memory {mem_sum(mem)}, pids {pids}, image {image}",
          file=sys.stderr, flush=True)
    return subprocess.run(cmd + [image, "bash", "-c", script]).returncode


def player_dir(task: Path) -> Path:
    """The directory of the task's player image: environment/seat (several seats) or environment."""
    seat = task / "environment" / "seat"
    return seat if (seat / "Dockerfile").is_file() else task / "environment"


def in_container(image: str, sport: str, name: str, workdir: str, env: dict, args: list, mounts=(),
                 python: str = "python3") -> dict:
    """`PYTHON -m core.practice ARGS` in a container of `image` (no network, limited) -> its last JSON line. python: the
    seat's sandbox interpreter in the seat's image (sport.toml [devworld.sandbox] python), else python3."""
    cmd = ["docker", "run", "--rm", "--name", f"numeric-{name}-{os.getpid()}", "--network", "none", "--cpus", "2",
           *docker_limits.args(sport, pids=512, memory="8g"), "--user", f"{os.getuid()}:{os.getgid()}",
           "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1", "-w", workdir]
    for src, dst in mounts:
        cmd += ["-v", f"{src}:{dst}:ro"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    r = subprocess.run(cmd + [image, python, "-m", "core.practice", *args], capture_output=True, text=True,
                       timeout=3600)
    lines = [x for x in r.stdout.splitlines() if x.startswith("{")]
    if r.returncode != 0 or not lines:
        return {"error": (r.stderr or r.stdout)[-1500:], "rc": r.returncode}
    return json.loads(lines[-1])


def build_seat_image(task: Path) -> tuple[str | None, str | None]:
    """docker build of the task's player directory -> (tag, error)."""
    name = re.sub(r"[^a-z0-9_.-]+", "-", task.name.lower())[:40].strip("-.")
    tag = f"ro-numeric-{name}:{hashlib.sha256(str(task).encode()).hexdigest()[:10]}"
    b = subprocess.run(["docker", "build", "-q", "-t", tag, str(player_dir(task))], capture_output=True, text=True,
                       timeout=3600)
    return (tag, None) if b.returncode == 0 else (None, (b.stderr or b.stdout)[-1500:])


def numeric(task: Path, seat: str | None, seat_image: str | None, build_seat: bool, no_seat: bool,
            probe_file: str | None = None) -> int:
    image, env = practice_env((task / "environment" / "docker-compose.yaml").read_text(), seat)
    sim = task / "environment" / "sim"
    sport = env.get("RO_SPORT")
    decl = tomllib.loads((sim / "sport" / "sport.toml").read_text())
    probe = (json.loads(Path(probe_file).read_text()) if probe_file
             else (decl.get("devworld") or {}).get("numeric"))
    if not probe:
        raise SystemExit(f"{sport}: no sport.toml [devworld.numeric] probe (or --probe FILE)")
    env = {k: v for k, v in env.items() if k not in ("PRACTICE_PORT", "PRACTICE_WORLDS")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    full_env = {**env, "RO_PLUGIN": "/srv/sport/plugin.py"}
    report = {"task": task.name, "sport": sport, "probe": probe, "tol": 1e-9}
    sandbox = player_dir(task) / "practice_sandbox"
    runs = {}
    with tempfile.TemporaryDirectory(prefix="numeric-") as tmp:
        tmp = Path(tmp)
        os.chmod(tmp, 0o755)
        if (sandbox / "MANIFEST.json").is_file():
            report["sandbox"] = str(sandbox.relative_to(task))
        else:                                    # an api task: the sandbox an open variant would get
            import gen_package
            sandbox = tmp / "sandbox"
            gen_package.build_sandbox(sim, decl, sandbox)
            report["sandbox"] = "built by gen_package.build_sandbox (the task has none)"
        man = json.loads((sandbox / "MANIFEST.json").read_text())
        report["transitional_cut"] = man.get("transitional_cut", [])
        arg = ["--numeric", json.dumps(probe)]

        def save(name, r):
            (tmp / f"{name}.json").write_text(json.dumps({k: v for k, v in r.items() if k != "against"}))
            os.chmod(tmp / f"{name}.json", 0o644)
            return tmp / f"{name}.json"

        runs["full"] = in_container(image, sport, "full", "/srv", full_env, arg, [(sim, "/srv")])
        if "error" not in runs["full"]:
            ref = save("full", runs["full"])
            runs["sandbox"] = in_container(image, sport, "sandbox", "/srv", full_env, arg + ["--against", "/ref/a.json"],
                                           [(sandbox, "/srv"), (ref, "/ref/a.json")])
        if not no_seat and "error" not in runs.get("sandbox", {"error": 1}):
            if seat_image is None and build_seat:
                seat_image, err = build_seat_image(task)
                if err:
                    report["seat_build_error"] = err
            if seat_image:
                ref = save("sandbox", runs["sandbox"])
                seat_env = {**env, "RO_PLUGIN": "/opt/practice/sport/plugin.py", "SEAT": env.get("PRACTICE_SEAT", "A")}
                seat_env.pop("PRACTICE_SEAT", None)
                import generate                  # tools/generate.py: the sport's sandbox interpreter
                runs["seat"] = in_container(seat_image, sport, "seat", "/opt/practice", seat_env,
                                            arg + ["--against", "/ref/a.json"], [(ref, "/ref/a.json")],
                                            python=generate.sandbox_python(decl) or "python3")
                if "error" not in runs["seat"]:     # the agent's world against the official code (reported)
                    runs["seat_vs_full"] = in_container(
                        image, sport, "compare", "/srv", {}, ["--compare", "/ref/a.json", "/ref/b.json"],
                        [(sim, "/srv"), (tmp / "full.json", "/ref/a.json"), (save("seat", runs["seat"]), "/ref/b.json")])
    for k, r in runs.items():
        report[k] = r if "error" in r or k == "seat_vs_full" else {
            "k": r["k"], "calls": len(r["digests"]), "wall_s": r["wall_s"], "versions": r["versions"],
            "last_digest": r["digests"][-1][:16] if r["digests"] else None,
            **({"against": r["against"]} if "against" in r else {})}
    b = (runs.get("sandbox") or {}).get("against") or {}
    report["b_tree"] = {"ok": bool(b.get("digests_equal")) and bool(b.get("same_shape")),
                        "first_digest_diff": b.get("first_digest_diff"), "max_abs_diff": b.get("max_abs_diff")}
    a = (runs.get("seat") or {}).get("against")
    report["a_image"] = (None if a is None else
                         {"ok": bool(a.get("within_tol")), "max_abs_diff": a.get("max_abs_diff"),
                          "same_shape": a.get("same_shape"), "digests_equal": a.get("digests_equal"),
                          "seat_vs_full": runs.get("seat_vs_full")})
    wanted = not no_seat and (build_seat or seat_image is not None)
    report["ok"] = (report["b_tree"]["ok"] and (a is not None or not wanted) and (a is None or report["a_image"]["ok"])
                    and not any("error" in r for r in runs.values()) and "seat_build_error" not in report)
    print(json.dumps(report, indent=1))
    return 0 if report["ok"] else 1


def main(argv):
    seat = None
    if "--seat" in argv:
        i = argv.index("--seat")
        seat, argv = argv[i + 1], argv[:i] + argv[i + 2:]
    if "--realtime" in argv:
        argv = [x for x in argv if x != "--realtime"]
        return realtime(Path(argv[0]).resolve(), seat, argv[1:])
    if "--numeric" in argv:
        seat_image = None
        if "--seat-image" in argv:
            i = argv.index("--seat-image")
            seat_image, argv = argv[i + 1], argv[:i] + argv[i + 2:]
        probe_file = None
        if "--probe" in argv:
            i = argv.index("--probe")
            probe_file, argv = argv[i + 1], argv[:i] + argv[i + 2:]
        task = Path([x for x in argv if not x.startswith("--")][0]).resolve()
        return numeric(task, seat, seat_image, "--build-seat" in argv, "--no-seat" in argv, probe_file)
    task = Path(argv[0]).resolve()
    image, env = practice_env((task / "environment" / "docker-compose.yaml").read_text(), seat)
    sport = env.get("RO_SPORT")
    cmd = ["docker", "run", "--rm", "--name", f"practice-check-{os.getpid()}", "--network", "none", "--cpus", "4",
           *docker_limits.args(sport, pids=512, memory="8g"), "-v", f"{task / 'environment' / 'sim'}:/srv:ro",
           "-w", "/srv", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1"]
    practice_player_dir = task / "environment" / "practice_player"
    if len(argv) > 1 and env.get("PRACTICE_PLAYER_URL") and practice_player_dir.is_dir():
        # the black-box practice player (core/practice_player.py) lives in its own container in the task; for this shape check (no
        # network) it runs in the checking container instead: its tree mounted apart, never in /srv
        pp = (tomllib.loads((task / "environment" / "sim" / "sport" / "sport.toml").read_text()).get("devworld")
               or {}).get("practice_player") or {}
        variants = {k: v["player"] for k, v in (pp.get("variants") or {}).items() if isinstance(v, dict) and v.get("player")}
        if argv[1] == pp.get("name", "practice_player"):
            env = {**env, "PRACTICE_PLAYER_URL": "", "PRACTICE_PLAYER_LOCAL": pp["player"], "PYTHONPATH": "/practice_player"}
            cmd += ["-v", f"{practice_player_dir}:/practice_player:ro"]
        elif argv[1] in variants:                 # a variant (core 0.5.17): the same container's classes by name
            env = {**env, "PRACTICE_PLAYER_URL": "", "PYTHONPATH": "/practice_player",
                   "PRACTICE_PLAYER_LOCAL": json.dumps({"practice_player": pp["player"], **variants})}
            cmd += ["-v", f"{practice_player_dir}:/practice_player:ro"]
        if pp.get("image") and (argv[1] == pp.get("name", "practice_player") or argv[1] in variants):
            # a practice player with a container image of its own (e.g. soccer_ssl's Sumatra: the official
            # image plus the player's runtime): the check runs in that image, as the practice player's container does
            image = service_image((task / "environment" / "docker-compose.yaml").read_text(), "practice_player") or image
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [image, "python3", "-m", "core.practice", "--check", *argv[1:]]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
