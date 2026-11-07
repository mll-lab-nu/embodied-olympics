#!/usr/bin/env python3
"""Package-1 leak check (model-free; run against a live trial's seat container from the host):

    pkg1_leakcheck.py SEAT_CONTAINER [--task TASK_DIR]

Inside the seat: no seed / salt in the environment, no sim mount (/data, /devgate; /srv empty), other seats' and
internal paths of the match service refused, `game spec` / `game status` without a seed, the practice service's GET /
without internal names, and the practice sandbox (/opt/practice) without anything of the sport's private_official
group (sport.toml [package], tools/gen_package.py), checked against the task's own files on the host:

  - the withheld files (MANIFEST.json "withheld": every private_official file of the task's simulator directory) are
    absent from the sandbox, by path, and by content anywhere in it (their sha256);
  - no line unique to the private code is in a sandbox file: the lines of the private files and the lines the
    transitional cuts remove, less every line of the files the sandbox holds (sent as hashes, never as text);
  - none of the withheld Python modules is importable from the sandbox's paths (importlib.util.find_spec, which runs
    no module code).

Also: weights isolation - in an Engineer seat no learned weight (a file of the sport's [package] learned
paths, or a *.npz / .pt / .pth / .onnx / .safetensors / .ckpt not named data by not_weights) under /opt or /app
that the seat's toolkit does not declare by sha256; and the practice player is a black box - its container does not
answer from the seat (practice-player:8200, by name or alias) and none of its files' contents is in the seat.

TASK_DIR (default: the seat container's compose working directory, the task's environment/, up one) gives the
MANIFEST.json (environment[/seat]/practice_sandbox/) and the full simulator directory (environment/sim). Prints one
JSON object with "ok" and "problems"; exit 0 = no leak. Reads no credential (the seat holds none).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_package  # noqa: E402

TEXT = (".py", ".json", ".jsonl", ".toml", ".md", ".txt", ".yaml", ".yml", ".xml", ".csv")
MIN_LINE = 16                     # shorter lines (`return None`, `else:`) are no evidence

PROBE = r'''
import hashlib, importlib.util, json, os, sys, urllib.request, urllib.error
cfg = json.loads(sys.stdin.read())
out = {}
out["env_seed_names"] = sorted(k for k in os.environ if any(x in k.upper() for x in ("SEED", "SALT")))
out["mounts_visible"] = {p: os.path.exists(p) for p in ("/data", "/devgate", "/data/final.json")}
out["srv_entries"] = sorted(os.listdir("/srv"))[:20] if os.path.isdir("/srv") else []
def get(url, data=None):
    try:
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:200]
    except Exception as e:
        return None, str(e)[:120]
seat = os.environ.get("SEAT", "A")
other = "B" if seat == "A" else "A"
out["other_seat_status"] = get(f"http://sim:8000/{other}/status")[0]
out["sim_root"] = get("http://sim:8000/")[0]
out["sim_internal_paths"] = {p: get(f"http://sim:8000/{seat}/{p}")[0] for p in ("final", "episode", "debug", "truth", "state")}
c, spec = get(f"http://sim:8000/{seat}/spec")
c2, st = get(f"http://sim:8000/{seat}/status")
out["spec_status_codes"] = [c, c2]
out["spec_has_seed"] = '"seed"' in spec
out["status_has_seed"] = '"seed"' in st
root = "/opt/practice"
bad = {}
present = [p for p in cfg["withheld"] if os.path.lexists(os.path.join(root, p))]
if present:
    bad["withheld_present"] = present
psha, lines = set(cfg["private_sha"]), set(cfg["line_hashes"])
n_files = 0
for dp, dns, fns in os.walk(root):
    dns[:] = [x for x in dns if x != "__pycache__"]
    for fn in fns:
        p = os.path.join(dp, fn)
        try:
            data = open(p, "rb").read()
        except OSError:
            continue
        n_files += 1
        if hashlib.sha256(data).hexdigest() in psha:
            bad.setdefault("private_content", []).append(p)
        if fn.endswith(tuple(cfg["text"])):
            for i, ln in enumerate(data.decode(errors="replace").splitlines(), 1):
                s = ln.strip()
                if len(s) >= cfg["min_line"] and hashlib.sha256(s.encode()).hexdigest()[:20] in lines:
                    bad.setdefault("private_lines", []).append([p, i])
out["sandbox_files"] = n_files
out["sandbox_leaks"] = bad
found = {}
for paths, mod in cfg["modules"]:
    sys.path[:0] = paths
    try:
        sp = importlib.util.find_spec(mod)
    except (ImportError, ValueError):
        sp = None
    finally:
        del sys.path[:len(paths)]
    if sp is not None and str(getattr(sp, "origin", "") or "").startswith(root):
        found[mod] = sp.origin
out["private_importable"] = found
out["modules_checked"] = len(cfg["modules"])
wcfg = cfg.get("weights") or {}
if wcfg:
    allowed, learned, data = set(wcfg["allowed"]), set(wcfg["learned"]), set(wcfg["data"])
    leaks = []
    for top in ("/opt", "/app"):
        for dp, dns, fns in os.walk(top):
            dns[:] = [x for x in dns if x not in ("__pycache__", "train")]
            for fn in fns:
                p = os.path.join(dp, fn)
                if not os.path.isfile(p):
                    continue
                typed = fn.lower().endswith(tuple(wcfg["suffixes"]))
                try:
                    h = hashlib.sha256(open(p, "rb").read()).hexdigest() if typed or os.path.getsize(p) < 512 << 20 else ""
                except OSError:
                    continue
                if h in allowed or h in data:
                    continue
                if typed or h in learned:
                    leaks.append(p)
    out["undeclared_weights"] = leaks[:50]
pp_sha = set(cfg.get("practice_player_sha") or [])
held = []
if pp_sha:
    for top in ("/opt", "/app", "/usr/local/lib"):
        for dp, dns, fns in os.walk(top):
            dns[:] = [x for x in dns if x != "__pycache__"]
            for fn in fns:
                p = os.path.join(dp, fn)
                try:
                    if os.path.isfile(p) and os.path.getsize(p) < 64 << 20 and hashlib.sha256(open(p, "rb").read()).hexdigest() in pp_sha:
                        held.append(p)
                except OSError:
                    pass
out["practice_player_files_in_seat"] = held[:20]
import socket
reach = {}
for host in ("practice-player", "practice_player"):
    try:
        socket.getaddrinfo(host, 8200)
        reach[host] = get(f"http://{host}:8200/")[0]
    except OSError:
        reach[host] = None
out["practice_player_reachable"] = {h: c for h, c in reach.items() if c is not None}
c3, txt = get("http://practice:8100/")
out["practice_root"] = c3
out["practice_root_internal_names"] = [x for x in ("/srv", "RO_", "RCB_", "olympiad_review", "handoff", "core.practice") if x in txt]
print(json.dumps(out))
'''


def task_of(container: str) -> Path:
    """The task directory of a seat container: its compose working directory (the task's environment/) up one."""
    r = subprocess.run(["docker", "inspect", "-f", '{{index .Config.Labels "com.docker.compose.project.working_dir"}}',
                        container], capture_output=True, text=True, timeout=30)
    wd = r.stdout.strip()
    if r.returncode != 0 or not wd or wd == "<no value>":
        raise SystemExit(f"{container}: no compose working directory label: pass --task TASK_DIR")
    return Path(wd).parent


def sandbox_dir(task: Path) -> Path:
    for p in (task / "environment" / "seat" / "practice_sandbox", task / "environment" / "practice_sandbox"):
        if (p / "MANIFEST.json").is_file():
            return p
    raise SystemExit(f"{task}: no practice sandbox (environment[/seat]/practice_sandbox/MANIFEST.json): not an open "
                     "task")


def _line_hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:20]


def _lines(path: Path) -> list[str]:
    try:
        return [x.strip() for x in path.read_text(errors="replace").splitlines()]
    except OSError:
        return []


def probe_config(task: Path) -> dict:
    """What the in-seat probe looks for, from the task's files on the host: the withheld paths (relative to the sandbox
    root), the private files' sha256, the hashes of the lines unique to the private code, the withheld modules."""
    man = gen_package.read_manifest(sandbox_dir(task) / "MANIFEST.json")
    sim = task / "environment" / "sim"
    sport = sim / "sport"
    decl = tomllib.loads((sport / "sport.toml").read_text())
    sfiles = [p.relative_to(sport).as_posix() for p in sport.rglob("*") if p.is_file() and "__pycache__" not in p.parts
              and not gen_package.exempt(p.relative_to(sport).as_posix(), decl)]   # (presentation/: the render scene)
    groups = gen_package.load_manifest(sport, decl, sfiles)
    private = [f for f, g in groups["groups"].items() if g == "private_official"]
    withheld = sorted(set(man.get("withheld", [])) | {f"sport/{f}" for f in private})
    priv_lines, pub_lines = set(), set()
    for f in private:
        if f.endswith(TEXT):
            priv_lines.update(_lines(sport / f))
    for c in groups["cut"]:
        priv_lines.update(gen_package.cut_lines((sport / c).read_text()))
    for p in sim.rglob("*"):                    # the public lines: every file the sandbox should hold, as it holds it
        rel = p.relative_to(sim).as_posix()
        if not p.is_file() or not rel.endswith(TEXT) or "__pycache__" in p.parts:
            continue
        if rel.startswith("sport/"):
            srel = rel[len("sport/"):]
            if groups["groups"].get(srel) == "private_official":
                continue
            if srel in groups["cut"]:
                pub_lines.update(x.strip() for x in gen_package.sandbox_cut(p.read_text()).splitlines())
                continue
        elif any(rel == x or rel.startswith(x + "/") for x in gen_package.PLATFORM_EXCLUDE):
            continue
        pub_lines.update(_lines(p))
    unique = {_line_hash(x) for x in priv_lines - pub_lines if len(x) >= MIN_LINE}
    mods = []
    for f in withheld:
        if f.endswith(".py"):
            rel = Path(f)
            mods.append([sorted({"/opt/practice", "/opt/practice/sport", "/opt/practice/sport/sim",
                                 f"/opt/practice/{rel.parent.as_posix()}"}), rel.stem])
    return {"withheld": withheld, "private_sha": sorted(hashlib.sha256((sim / f).read_bytes()).hexdigest()
                                                         for f in withheld if (sim / f).is_file()),
            "line_hashes": sorted(unique), "modules": mods, "text": list(TEXT), "min_line": MIN_LINE,
            "weights": weights_config(task, sport, decl), "practice_player_sha": practice_player_sha(task)}


def weights_config(task: Path, sport: Path, decl: dict) -> dict:
    """Weights isolation (an Engineer task; {} otherwise): the contents the seat's toolkit declares, the sport's learned
    and not_weights contents, the weight file types."""
    ts = json.loads((task / "taskspec.json").read_text()) if (task / "taskspec.json").is_file() else {}
    if ts.get("track") != "engineer":
        return {}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from framework.skilleval import toolkit  # noqa: PLC0415
    allowed = set()
    for ctx in (task / "environment" / "seat", task / "environment"):
        for kit in sorted((ctx / "seat_files").rglob("toolkit.toml")) if (ctx / "seat_files").is_dir() else []:
            allowed |= toolkit.declared_sha256(kit, Path(__file__).resolve().parents[1] / "sports" / ts["sport"])
    learned, data = gen_package.weight_hashes(sport, decl)
    learned |= gen_package.skill_hashes(Path(__file__).resolve().parents[1] / "sports" / ts["sport"], decl)   # + skill code
    return {"allowed": sorted(allowed), "learned": sorted(learned), "data": sorted(data),
            "suffixes": list(gen_package.WEIGHT_SUFFIXES)}


def practice_player_sha(task: Path) -> list[str]:
    """The sha256 of the practice player's own files (its container's tree, less the shared server), MIN_BYTES up,
    less the contents the seat holds by design: a file the task also gives the seat (environment/seat_files, the
    seat's public library; environment/practice_sandbox, the public practice package) is public, not the player's
    (e.g. badminton (G1)'s contact.py, the public contact model the practice player carries a copy of)."""
    env = task / "environment"
    root = env / "practice_player"
    if not root.is_dir():
        return []

    def shas(top: Path) -> set[str]:
        return {hashlib.sha256(p.read_bytes()).hexdigest() for p in top.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and p.stat().st_size >= 64} if top.is_dir() else set()

    public = shas(env / "seat_files") | shas(env / "practice_sandbox")
    own = {hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*")
           if p.is_file() and p.name != "practice_player_server.py" and "__pycache__" not in p.parts
           and p.stat().st_size >= 64}
    return sorted(own - public)


def problems(out: dict) -> list[str]:
    bad = []
    if out.get("env_seed_names"):
        bad.append(f"seed / salt names in the seat's environment: {out['env_seed_names']}")
    bad += [f"{p} visible in the seat" for p, v in (out.get("mounts_visible") or {}).items() if v]
    if out.get("srv_entries"):
        bad.append(f"/srv is not empty: {out['srv_entries']}")
    if out.get("other_seat_status") not in (401, 403, 404):
        bad.append(f"another seat's status answered {out.get('other_seat_status')}")
    if out.get("sim_root") not in (401, 403, 404):
        bad.append(f"the sim's root answered {out.get('sim_root')}")
    bad += [f"sim /{p} answered {c}" for p, c in (out.get("sim_internal_paths") or {}).items()
            if c not in (401, 403, 404, 405)]
    if out.get("spec_has_seed") or out.get("status_has_seed"):
        bad.append("a seed in spec / status")
    bad += [f"sandbox: {k}: {v[:5]}" for k, v in (out.get("sandbox_leaks") or {}).items()]
    bad += [f"sandbox: the private module {m} is importable ({o})"
            for m, o in (out.get("private_importable") or {}).items()]
    if out.get("undeclared_weights"):
        bad.append(f"learned weights or skill code the seat's toolkit does not declare: {out['undeclared_weights'][:5]}")
    if out.get("practice_player_files_in_seat"):
        bad.append(f"the practice player's files in the seat: {out['practice_player_files_in_seat'][:5]}")
    if out.get("practice_player_reachable"):
        bad.append(f"the practice player's container answers the seat: {out['practice_player_reachable']}")
    if out.get("practice_root_internal_names"):
        bad.append(f"practice GET / names internals: {out['practice_root_internal_names']}")
    return bad


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    c = argv[0]
    task = Path(argv[argv.index("--task") + 1]).resolve() if "--task" in argv else task_of(c)
    cfg = probe_config(task)
    r = subprocess.run(["docker", "exec", "-i", c, "python3", "-c", PROBE], input=json.dumps(cfg), capture_output=True,
                       text=True, timeout=300)
    try:
        out = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        print(json.dumps({"ok": False, "error": (r.stderr or r.stdout)[-800:]}))
        return 1
    bad = problems(out)
    print(json.dumps({"ok": not bad, "problems": bad, "task": task.name, "withheld": len(cfg["withheld"]),
                      "private_line_hashes": len(cfg["line_hashes"]), **out}, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
