#!/usr/bin/env python3
"""Golden replays (docs/framework_zh.md §10; core rule 4): every sport keeps recorded matches whose replay through the
CURRENT core and sport code must reproduce the recorded result exactly (state hash, scores, winner, steps).

    python3 tools/golden.py replay SPORT [--external DIR]    replay sports/SPORT/golden/*/ (+ converted episodes of
                                                              the golden-data store DIR, if the sport has a converter)
    python3 tools/golden.py record SPORT CASE --format F --seed N [--first S] [--action-level high|low]
                                   [--opponent-level N] [--players a,b] [--params JSON]
                                                              record a new golden case with built-in players
                                                              (--level = --action-level; --opponent-level = the
                                                              scripted opponent's level, MatchConfig.level, of a
                                                              one-side format: any playable level, warm-up too)

A case is sports/SPORT/golden/CASE/episode.jsonl[.gz] + expected.json ({"expect": {state_sha, scores, winner, k}}).
The episode header holds the match configuration (the opponent level too), so a replay needs no options.
A replay that takes longer than sport.toml [golden] case_timeout_s (default 900) is stopped (its container stopped and
removed by name) and reported as {"ok": false, "error": "timeout"}; the next case runs. Every case reports its seconds
("s"). Container names start with golden-$RO_CI_TAG- when that is set (fw-ci.yml: one tag per CI job).
Each replay runs in a fresh process in the sport's simulator image, without network. For a migrated sport, a
converter sports/SPORT/golden/convert.py (convert(old_dir, out_dir) -> expected dict) turns the matches recorded by
the legacy task (the golden-data store, RO_GOLDEN_DATA or --external) into core episodes, which must replay to the
legacy result. Needs python >= 3.11 and docker.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docker_limits  # noqa: E402
import sportlib  # noqa: E402

KEYS = ("state_sha", "scores", "winner", "k")


DEFAULT_CASE_TIMEOUT_S = 900


class CaseTimeout(Exception):
    pass


def case_timeout(sport) -> float:
    """Seconds one golden replay may take: $RO_GOLDEN_CASE_TIMEOUT_S (an operator, a test), else sport.toml [golden]
    case_timeout_s, else 900."""
    return float(os.environ.get("RO_GOLDEN_CASE_TIMEOUT_S")
                 or (sportlib.decl(sport).get("golden") or {}).get("case_timeout_s") or DEFAULT_CASE_TIMEOUT_S)


def container_name(*parts) -> str:
    """golden-[<$RO_CI_TAG>-]<parts>-<pid>: unique per case; RO_CI_TAG (fw-ci.yml: the run id and attempt) lets
    a CI job remove exactly its own containers afterwards (the `if: always()` step of the golden job)."""
    tag = os.environ.get("RO_CI_TAG", "")
    return "-".join(["golden", *([tag] if tag else []), *map(str, parts), str(os.getpid())])


def remove_container(name):
    """Stop and remove the container `name` (only that one, by its exact name). Killing the docker client (what
    subprocess.run(timeout) does) leaves the container running: 10-30, two diverged replays ran 6-9 h past their CI
    runs."""
    subprocess.run(["docker", "stop", "-t", "5", name], capture_output=True, timeout=120)
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=120)


def docker(sport, sim, case, cmd, name, timeout=None):
    """Run `cmd` in the sport's image as container `name`; on a timeout (CaseTimeout) or any other exception (an
    interrupt, the job's SIGTERM) the container is stopped and removed before the exception goes on."""
    argv = ["docker", "run", "--rm", "--name", name, "--network", "none", *docker_limits.args(sport),
            "-v", f"{sim}:/srv:ro",
            "-v", f"{case}:/ep", "-w", "/srv", "-e", "MUJOCO_GL=osmesa", "-e", "PYOPENGL_PLATFORM=osmesa",
            "--user", f"{os.getuid()}:{os.getgid()}", sportlib.image(sport), "sh", "-c", cmd]
    t = timeout if timeout is not None else sportlib.stage_timeout(sport)
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = p.communicate(timeout=t)
    except subprocess.TimeoutExpired:
        remove_container(name)
        p.kill()
        p.communicate()
        remove_container(name)          # once more: a container the daemon was still creating when the client died
        raise CaseTimeout(f"{name}: no result after {t:g} s")
    except BaseException:
        remove_container(name)
        p.kill()
        remove_container(name)
        raise
    return subprocess.CompletedProcess(argv, p.returncode, out, err)


def replay_case(sport, sim, src: Path, work: Path) -> dict:
    case = work / src.name
    case.mkdir(parents=True, exist_ok=True)
    ep = src / "episode.jsonl"
    if ep.exists():
        shutil.copy2(ep, case / "episode.jsonl")
    else:
        with gzip.open(src / "episode.jsonl.gz", "rb") as f:
            (case / "episode.jsonl").write_bytes(f.read())
    want = json.loads((src / "expected.json").read_text())["expect"]
    t0, limit = time.monotonic(), case_timeout(sport)
    try:
        r = docker(sport, sim, case, "python3 -m core.episode /srv/sport/plugin.py /ep",
                   container_name(sport, src.name), timeout=limit)
    except CaseTimeout as e:
        return {"case": src.name, "ok": False, "error": "timeout", "detail": str(e), "s": round(time.monotonic() - t0)}
    except Exception as e:                       # e.g. docker itself missing: this case fails, the next one runs
        return {"case": src.name, "ok": False, "error": f"{type(e).__name__}: {e}"[-600:],
                "s": round(time.monotonic() - t0)}
    s = round(time.monotonic() - t0)
    if r.returncode != 0:
        return {"case": src.name, "ok": False, "error": (r.stderr or r.stdout)[-600:], "s": s}
    got = json.loads((case / "replay_check.json").read_text())
    diff = {k: {"want": want[k], "got": got.get(k)} for k in want if got.get(k) != want[k]}
    return {"case": src.name, "ok": not diff, "diff": diff, "state_sha": got["state_sha"][:16],
            "scores": got["scores"], "winner": got["winner"], "k": got["k"], "s": s}


def replay(sport: str, external: str | None = None) -> list[dict]:
    gdir = sportlib.SPORTS / sport / sportlib.decl(sport).get("golden", {}).get("episodes", "golden")
    with tempfile.TemporaryDirectory(prefix=f"golden-{sport}-") as tmp:
        sim = sportlib.assemble_sim(sport, Path(tmp) / "sim")
        cases = sorted(p for p in gdir.glob("*/") if (p / "expected.json").exists()) if gdir.is_dir() else []
        out = [replay_case(sport, sim, c, Path(tmp) / "cases") for c in cases]
        conv = gdir / "convert.py"
        ext = external or os.environ.get("RO_GOLDEN_DATA")
        if conv.exists() and ext and Path(ext).is_dir():
            spec = importlib.util.spec_from_file_location("convert", conv)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for old in mod.cases(Path(ext)):
                dst = Path(tmp) / "external" / f"{old.parent.name}--{old.name}"
                dst.mkdir(parents=True)
                want = mod.convert(old, dst)
                (dst / "expected.json").write_text(json.dumps({"expect": want}))
                out.append({**replay_case(sport, sim, dst, Path(tmp) / "ext-cases"), "external": True})
    return out


def opponent_levels(d: dict, fmt: str) -> list | None:
    """The levels a golden case of the format may set as MatchConfig.level (the scripted opponent's level, or a graded
    format's own level), i.e. every PLAYABLE level, warm-up levels included (a warm-up level is outside [official]
    levels: playable, never scheduled; tools/olympiad/plan.py levels_of, tools/check.py opponent_levels):
      a list  the format's own [formats.<f>] levels (official and warm-up, e.g. soccer match 1-2 with L1 warm-up)
      None    a format against the scripted opponent without its own levels: sport.toml does not list every playable
              level ([official] levels are only the official ones; e.g. curling-4: [official] levels = [2, 3], L1 a
              warm-up level), so the sport's plugin decides (it refuses an unknown level in the image)
      []      several sides, or a solo format without graded levels: no level at all."""
    f = d["formats"][fmt]
    if len(set((f.get("sides") or {s: s for s in f["seats"]}).values())) != 1 or \
            not (f.get("opponent") or f.get("levels")):
        return []
    return sorted(f["levels"]) if f.get("levels") else None


def record(sport, case, fmt, seed, first, level, players, opponent_level=None, params=None):
    """Record a golden case with built-in players in-process (core/local.py), then replay it once to fix expected.
    `level` is the action level (high | low); `opponent_level` the scripted opponent's level (MatchConfig.level; None =
    the sport's default), any playable level of the format (opponent_levels), warm-up levels included."""
    d = sportlib.decl(sport)
    f = d["formats"][fmt]
    seats = f["seats"]
    if opponent_level is not None and opponent_level < 1:
        raise SystemExit(f"--opponent-level {opponent_level}: levels start at 1")
    if opponent_level is not None:
        ok = opponent_levels(d, fmt)
        if ok is not None and opponent_level not in ok:
            raise SystemExit(f"--opponent-level {opponent_level}: format {fmt!r} of {sport} has levels "
                             f"{ok or 'none (no scripted opponent level)'}")
        off = (d.get("official") or {}).get("levels")
        if off and opponent_level not in off:
            print(f"note: level {opponent_level} is a warm-up level of {sport} (outside [official] levels {off})",
                  file=sys.stderr)
    names = dict(zip(seats, (players.split(",") if players else ["reference"] * len(seats))))
    dst = sportlib.SPORTS / sport / "golden" / case
    cfg = dict(sport=sport, format=fmt, seats=seats, seed=seed, first=first, action_level=level, sides=f.get("sides"))
    if opponent_level is not None:
        cfg["level"] = opponent_level
    if params:
        cfg["params"] = dict(params)                    # MatchConfig.params (e.g. a shorter game; the header has it)
    code = ("import json, sys\nsys.path.insert(0, '/srv')\nfrom core.episode import load_plugin\n"
            "from core.sport import MatchConfig\nfrom core import local\nP = '/srv/sport/plugin.py'\n"
            f"S = load_plugin(P)\ncfg = MatchConfig.from_json({cfg!r})\n"
            f"r = local.play(S, cfg, local.make_players(S, cfg, {names!r}, plugin=P), data='/ep', plugin=P, "
            f"every={sportlib.local_every(d)})\n"                 # [fairness] every (tools/sportlib.py), default 5
            "print(json.dumps({k: r[k] for k in ('scores', 'winner', 'k', 'digest')}))\n")
    with tempfile.TemporaryDirectory(prefix=f"golden-{sport}-") as tmp:
        sim = sportlib.assemble_sim(sport, Path(tmp) / "sim")
        work = Path(tmp) / "rec"
        work.mkdir()
        (work / "record.py").write_text(code)
        r = docker(sport, sim, work, "python3 /ep/record.py", container_name("rec", sport))
        if r.returncode != 0:
            raise SystemExit(r.stderr[-2000:])
        live = json.loads(r.stdout.strip().splitlines()[-1])
        dst.mkdir(parents=True, exist_ok=True)         # only once the recording ran (a refused level leaves nothing)
        shutil.copy2(work / "episode.jsonl", dst / "episode.jsonl")
        r = docker(sport, sim, work, "python3 -m core.episode /srv/sport/plugin.py /ep",
                   container_name("rep", sport))
        if r.returncode != 0:
            raise SystemExit("the fresh-process replay failed: " + (r.stderr or r.stdout)[-2000:])
        got = json.loads((work / "replay_check.json").read_text())
    if got["state_sha"] != live["digest"] or got["scores"] != live["scores"] or got["winner"] != live["winner"]:
        raise SystemExit(f"the fresh-process replay disagrees with the recording: {got} vs {live}")
    exp = {"expect": {k: got[k] for k in KEYS}, "source": f"core/local.py, players {names}, cfg {cfg}"}
    (dst / "expected.json").write_text(json.dumps(exp, indent=1) + "\n")
    return exp


def _term(signum, frame):
    """SIGTERM (a cancelled CI job, a timeout of golden.sh's caller) unwinds like an interrupt, so docker() removes the
    running case's container."""
    raise SystemExit(128 + signum)


def main(argv):
    signal.signal(signal.SIGTERM, _term)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("replay", "record"))
    ap.add_argument("sport")
    ap.add_argument("case", nargs="?")
    ap.add_argument("--external")
    ap.add_argument("--format", default="duel")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default="A")
    ap.add_argument("--action-level", "--level", dest="action_level", default="high", choices=("high", "low"),
                    help="high | low (the action level, not the opponent level: see --opponent-level)")
    ap.add_argument("--opponent-level", type=int, help="the scripted opponent's level (MatchConfig.level)")
    ap.add_argument("--players", default="")
    ap.add_argument("--params", default="", help="MatchConfig.params as JSON (the sport's own parameters, e.g. a "
                    "shorter game); recorded in the episode header")
    a = ap.parse_args(argv)
    if a.cmd == "record":
        if not a.case:
            ap.error("record needs CASE")
        print(json.dumps(record(a.sport, a.case, a.format, a.seed, a.first, a.action_level, a.players,
                                a.opponent_level, json.loads(a.params) if a.params else None)))
        return 0
    res = replay(a.sport, a.external)
    for r in res:
        print(json.dumps(r))
    bad = [r for r in res if not r["ok"]]
    print(f"golden {a.sport}: {len(res) - len(bad)}/{len(res)} identical")
    return 1 if bad or not res else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
