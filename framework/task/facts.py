"""Plugin facts: what a TaskSpec needs that sport.toml does not declare yet, read once from the sport's own World plugin
(compat for the sports not migrated yet; fw_pattern_1020.md 3.9: control step, cameras, robots per seat, the skill
planning budget live in plugin code today). A probe builds each task's match in the sport's simulator image (no
network, bounded) exactly as the match service does (core.serve.config_from_env with the task's compose environment,
Sport.build, core.local.seat_spec = what `game spec` tells the seat) and records:

    control_dt (realtime), the action layer's delay_steps and level, per seat: side, entities (the robots it
    commands), cameras (name, size, field of view and any scalar keys the plugin adds), the action types (the action
    layer's schema, which `game spec` describes; its `actions` key may hold the sport's text instead), the skills
    the spec marks available (skills_available: every section {"available": [...], <action type>: ...} of the
    seat's spec, with its path, its list and the action types it names); whether
    the match has reply views, a team channel; the plugin's revision

into framework/task/plugin_facts/<sport>.json (schema eo-plugin-facts/1), with `source`: the digest of the sport's
directory the facts come from, so that tools/ci/check-task-lock.sh reports stale facts. The sport
migration replaces each fact by a declaration in sport.toml; then the facts file goes.

    python3 -m framework.task.facts probe SPORT [SPORT ...]   probe every task of the sports (docker, the pinned image)
    python3 -m framework.task.facts check [SPORT ...]          stale or missing facts (exit 1)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import canon, images

REPO = Path(__file__).resolve().parents[2]
FACTS = Path(__file__).resolve().parent / "plugin_facts"
SCHEMA = "eo-plugin-facts/1"

PROBE = r'''
import json, os, sys, traceback
sys.path.insert(0, "/srv")
out = {}
try:
    from core.episode import load_plugin
    from core.serve import config_from_env
    from core import local, spec as spec_mod
    from core.service import own_hook
    plugin = os.environ["RO_PLUGIN"]
    sport = load_plugin(plugin)
    cfg = config_from_env()
    decl = spec_mod.load(plugin)
    m = sport.build(cfg)
    layer = sport.action_layer(cfg.action_level)
    out["protocol"] = sport.protocol
    out["revision"] = str(sport.revision)
    dt = getattr(m, "dt", None)
    out["control_dt"] = float(dt) if dt else None
    out["layer_delay_steps"] = int(getattr(layer, "delay_steps", 0) or 0)
    out["layer_level"] = getattr(layer, "level", None)
    out["reply_views"] = bool(own_hook(m, "reply_views"))
    out["camera_job"] = bool(own_hook(m, "camera_job"))
    out["seats"] = {}
    for seat in cfg.seats:
        sp = local.seat_spec(sport, cfg, seat, m, plugin)
        cams = []
        for c in sp.get("cameras") or []:
            if not isinstance(c, dict):
                c = {"name": str(c)}
            cams.append({k: v for k, v in c.items() if isinstance(v, (str, int, float, bool)) or v is None})
        try:
            ents = [str(e) for e in m.entities(seat)]
        except Exception:
            ents = []
        acts = sp.get("actions")
        try:        # the action layer's commands (a sport's [spec] actions text may stand in their place in /spec)
            sch = layer.schema(m, seat) if hasattr(layer, "schema") else None
        except Exception:
            sch = None
        if isinstance(sch, dict) and sch:
            acts = sch
        names = set(acts) if isinstance(acts, dict) else set()

        def available(x, path=""):
            # a spec section that lists which of its skills this match has: {"available": [...], <skill>: ...}
            found = []
            if isinstance(x, dict):
                av, among = x.get("available"), sorted(k for k in x if k in names)
                if isinstance(av, list) and among and all(isinstance(a, str) for a in av):
                    found.append({"path": path, "available": sorted(av), "among": among})
                for k, v in x.items():
                    found += available(v, f"{path}.{k}" if path else str(k))
            return found
        out["seats"][seat] = {"side": cfg.side_of(seat), "entities": ents, "cameras": cams,
                              "actions": list(acts) if isinstance(acts, dict) else None,      # the schema order
                              "skills_available": available(sp) if names else [],
                              "spec_keys": sorted(sp)}
    # a sport that draws its own images (camera_job): the frames of one observation and the tile size of a real drawing
    if out["camera_job"]:
        seat = cfg.seats[0]
        view = {}
        try:
            if sport.protocol == "realtime":
                for _ in range(60):
                    m.step()
            job, meta = m.camera_job(seat)
            vs = meta.get("view_steps")
            view["view_steps"] = vs
            if job is not None:
                img = sport.worker_call(None, "render", job)
                png = img["png"]
                view["image_px"] = [int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")]
        except Exception:
            view["error"] = traceback.format_exc()[-800:]
        out["view"] = view
except Exception:
    out["error"] = traceback.format_exc()[-3000:]
print("EO_FACTS " + json.dumps(out, default=str), flush=True)
'''

# the compose environment keys of the sim service that configure the match (core.serve.config_from_env)
CONFIG_ENV = ("RO_SPORT", "RO_FORMAT", "RO_SEATS", "RO_SEED", "RO_FIRST", "RO_LEVEL", "RO_SLOWDOWN", "RO_SIDES",
              "RCB_ACTION_LEVEL", "RCB_PLAY", "RO_RENDERER", "RO_TEAM_CHANNEL", "RO_PARAMS", "MUJOCO_GL",
              "PYOPENGL_PLATFORM", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RO_PLUGIN", "CLOCK_S",
              "START_TIMEOUT_S", "READY_TIMEOUT_S", "PREPARE_TIMEOUT_S", "MATCH_TIMEOUT_S")


def compose_default(v: str) -> str:
    """A compose value with its ${VAR:-default} parts replaced by the defaults (as with no run-time setting)."""
    v = str(v)
    while "${" in v:
        i = v.rindex("${")
        j = v.index("}", i)
        inner = v[i + 2:j]
        name, sep, dflt = inner.partition(":-")
        v = v[:i] + (dflt if sep else "") + v[j + 1:]
    return v


def _gen():
    sys.path.insert(0, str(REPO / "tools"))
    import generate  # noqa: E402  (tools/generate.py)
    return generate


def source_digest(sport: str) -> str:
    """The digest of what the facts are read from: the sport's directory (its plugin decides them; a change of the
    core that changes what `game spec` reports needs a new probe as well, which the golden replays and the
    conformance tests of the core change bring up)."""
    return canon.digest_files(canon.tree_files(REPO / "sports" / sport, exclude=(
        "golden", "tests", "screen", "retest.toml", "retest_metrics.py")))   # the growth re-test's files (framework/growth)
    #                                                                          never enter the simulator (sportlib.NOT_IN_SIM)


def probe_task(sport: str, tid: str, t: dict, sim: Path, image: str) -> dict:
    gen = _gen()
    sys.path.insert(0, str(REPO / "tools"))
    import docker_limits  # noqa: E402
    d = gen.sportlib.decl(sport)
    env = {k: compose_default(v) for k, v in gen.sim_env(d, t).items() if k in CONFIG_ENV}
    env["RO_PLUGIN"] = "/srv/sport/plugin.py"
    tag = os.environ.get("RO_CI_TAG")              # fw-ci.yml: its cleanup step removes eo-facts-<tag>-* by name
    name = "-".join(["eo-facts", *([tag] if tag else []), sport, str(os.getpid())])
    args = ["docker", "run", "--rm", "--name", name, "--network", "none",
            *docker_limits.args(sport, memory="6g"), "--cpus", "2", "-v", f"{sim}:/srv:ro", "-w", "/srv",
            "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
    for k, v in sorted(env.items()):
        args += ["-e", f"{k}={v}"]
    args += [image, "python3", "-c", PROBE]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:              # the killed client leaves the container running: remove it
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=120)
        return {"error": "probe timeout (900 s)"}
    for line in r.stdout.splitlines():
        if line.startswith("EO_FACTS "):
            return json.loads(line[len("EO_FACTS "):])
    return {"error": f"probe exit {r.returncode}: {(r.stderr or r.stdout)[-2000:]}"}


def probe(sport: str, only: set | None = None) -> dict:
    gen = _gen()
    d = gen.sportlib.decl(sport)
    image = images.resolve(d["sport"]["image"])["digest"]
    out = {"schema": SCHEMA, "sport": sport, "source": source_digest(sport), "image": image, "tasks": {}}
    old = load(sport)
    with tempfile.TemporaryDirectory(prefix=f"eo-facts-{sport}-") as tmp:
        sim = gen.sportlib.assemble_sim(sport, Path(tmp) / "sim")
        for tid, t in gen.tasks_of(sport):
            if only and tid not in only:
                if old and tid in old.get("tasks", {}):
                    out["tasks"][tid] = old["tasks"][tid]
                continue
            out["tasks"][tid] = probe_task(sport, tid, t, sim, image)
    FACTS.mkdir(parents=True, exist_ok=True)
    (FACTS / f"{sport}.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


def load(sport: str) -> dict | None:
    p = FACTS / f"{sport}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def task_facts(sport: str, tid: str) -> dict:
    """The probed facts of one task ({} when the sport has none or the probe failed)."""
    f = load(sport) or {}
    row = (f.get("tasks") or {}).get(tid) or {}
    return {} if row.get("error") else row


def stale(sport: str) -> str | None:
    """Why the sport's facts are not current (None when they are)."""
    f = load(sport)
    if f is None:
        return "no facts (python3 -m framework.task.facts probe " + sport + ")"
    if f.get("source") != source_digest(sport):
        return "the sport or the core changed since the probe"
    bad = sorted(t for t, row in (f.get("tasks") or {}).items() if row.get("error"))
    if bad:
        return "probe failed for " + ", ".join(bad)
    return None


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    gen = _gen()
    if cmd == "probe":
        only = None
        if "--task" in rest:
            i = rest.index("--task")
            only, rest = set(rest[i + 1].split(",")), rest[:i] + rest[i + 2:]
        bad = 0
        for s in rest or gen.generated_sports([]):
            f = probe(s, only)
            errs = [t for t, row in f["tasks"].items() if row.get("error")]
            bad |= bool(errs)
            print(f"{s}: {len(f['tasks'])} task(s) probed" + (f"; FAILED: {', '.join(errs)}" if errs else ""))
        return 1 if bad else 0
    if cmd == "check":
        bad = 0
        for s in rest or gen.generated_sports([]):
            why = stale(s)
            if why:
                bad = 1
                print(f"{s}: {why}")
        return bad
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
