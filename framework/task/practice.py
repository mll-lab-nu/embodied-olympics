"""Practice shows public content plus declared non-official black-box NPCs (decided 10-21, SIDECAR rule 1, amended the
same evening: TaskSpec practice.sidecar `exposes: public_only` or `public_and_npc`): the official opponents of a Task
(its platform side's controller at any of its levels, the lock's private entries) are never reachable in practice,
testing or training - not as an opponent of the practice sidecar or of the in-seat sandbox, and not as files in the
sidecar or the seat (no black box of them either). Practice offers public practice opponents (`none`, the sport's own
public ones), self-play (`self`) and the sport's black-box practice NPC: a player program of its own, declared in
sport.toml [devworld.npc] with official = false, run in its own container (core/npc.py), whose files are none of the
official opponents' (or the reference player's) files and import none of their modules.

    violations(task_dir) -> [{"kind", "where", "what"}]
      kind "exposed"   the release itself exposes an official opponent:
                       - by name: the TaskSpec's practice.sidecar.opponents, or the package's practice opponents
                         (compose PRACTICE_OPPONENTS, RO_SERVICE_OPPONENTS, RO_SANDBOX_OPPONENTS), name an official
                         opponent (a level L<n>, the controller's ref, a private entry of the lock);
                       - by digest: a file in a practice sidecar's mount or in the seat image has the content of an
                         official-opponent file (the sport's private_official files, which the lock commits to as
                         private.opponent; the commitment is recomputed and must match the lock);
                       - the TaskSpec does not declare practice.sidecar.exposes = public_only (no NPC) or
                         public_and_npc (an NPC that the sport declares and the sidecar offers);
      kind "npc"       the sport's practice NPC breaks its rule: not declared non-official (official = false), named as
                       an official opponent, a file of its directory with an official-opponent / reference / private
                       file's content, an import of an official module (the sport's private_official / reference
                       modules, e.g. opponent, builtin_players), or its files in the seat image or the practice tree.
                       Behaviour similarity (its return placements against each official level's) is not checked here:
                       it needs matches (sport.toml [devworld.npc] strength, the screening hooks).
      kind "declared"  the sport's practice world declares an official opponent for this Task (sport.toml [devworld]
                       opponents / opponents_by_format, as core/practice.py resolves them) while the Task ships a
                       practice service: the release filters it out today (defaults.toml [practice] sidecar_mount =
                       public), but the sport offers no public practice opponent in its place; FWTEST2's black_box
                       sidecar served exactly these.
    marked(task_dir)  a Task the generator marked: its lock carries the gap practice.sidecar.opponents (a gap blocks
                      freezing; the generator writes it for the declared case from the same rule, declared_official).

    python3 -m framework.task.practice check [TASK_DIR ...]   every violation; exit 1 on one that is not marked
                                                              (CI: tools/ci/check-task-lock.sh)
    python3 -m framework.task.practice list [TASK_DIR ...]    the Tasks that fail, marked or not (the report)

The release tool refuses to freeze a Task with any violation (framework/task/release.py freeze).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from . import canon, secretset

REPO = Path(__file__).resolve().parents[2]
PUBLIC_ONLY = "public_only"
PUBLIC_AND_NPC = "public_and_npc"         # public content plus the sport's declared non-official black-box NPC
GAP_PATH = "practice.sidecar.opponents"
LEVEL = re.compile(r"^L\d+$")
PRACTICE_ENV = ("PRACTICE_OPPONENTS", "RO_SERVICE_OPPONENTS", "RO_SANDBOX_OPPONENTS")


def official_names(taskspec: dict | None = None, lock: dict | None = None) -> set:
    """The names an official opponent goes by: every level L<n> (any level of the platform's opponent is an official
    opponent), the platform sides' controller refs and levels, the private entries of the lock (opponent, ...)."""
    names = {"opponent"}
    for side in ((taskspec or {}).get("slots") or {}).get("sides") or []:
        c = side.get("controller") or {}
        if c.get("ref"):
            names.add(str(c["ref"]))
        if c.get("level"):
            names.add(str(c["level"]))
        names |= {str(x) for x in ((c.get("params") or {}).get("levels") or [])}
    names |= {str(k) for k in ((lock or {}).get("private") or {})}
    return names


def is_official(name, names: set) -> bool:
    return bool(LEVEL.match(str(name))) or str(name) in names


def world_opponents(d: dict, fmt: str, action_level: str) -> list[str]:
    """The opponents the sport's practice world declares for a task (core/practice.py Worlds: opponents_by_format
    "format.level" or "format", else opponents with none first)."""
    dw = d.get("devworld") or {}
    opp = [str(x) for x in dw.get("opponents") or ["none"]]
    if "none" not in opp:
        opp.insert(0, "none")
    by = dw.get("opponents_by_format") or {}
    for key in (f"{fmt}.{action_level}", fmt):
        if key in by:
            return [str(x) for x in by[key]]
    sb = dw.get("sandbox") or {}
    return opp + [str(x) for x in sb.get("opponents") or [] if str(x) not in opp]


def declared_official(d: dict, t: dict, has_practice: bool) -> list[str]:
    """The official opponents the sport's practice world declares for task entry t, when the task ships a practice
    service ([] otherwise): the generator marks the Task with this (a gap), the check reports it."""
    if not has_practice or not d.get("devworld"):
        return []
    return [x for x in world_opponents(d, t["format"], t.get("action_level", "high")) if is_official(x, set())]


def npc_decl(d: dict) -> dict | None:
    """sport.toml [devworld.npc] with its defaults (core/practice.py npc_decl), or None."""
    n = (d.get("devworld") or {}).get("npc")
    return {"name": "npc", "dir": "npc", **n} if isinstance(n, dict) else None


def npc_files(sport: str, d: dict) -> dict:
    """{file relative to the NPC's directory: sha256} of the sport's NPC (empty: none)."""
    n = npc_decl(d)
    if n is None:
        return {}
    root = secretset.SPORTS / sport / n["dir"]
    return secretset.files_of(root) if root.is_dir() else {}


def _official_modules(sport: str, d: dict) -> set:
    """The module names of the sport's secret set (official opponents, reference player, graders, ...)."""
    out = set()
    for f in secretset.secret_files(sport, d):
        if f.endswith(".py"):
            out.add(Path(f).stem)
    return out | {Path(f).stem for f in (d.get("package") or {}).get("transitional_cut") or [] if f.endswith(".py")}


def npc_problems(sport: str, d: dict, names: set | None = None) -> list[str]:
    """Why the sport's declared practice NPC is not a non-official black box ([] = it is, or there is none)."""
    import ast  # noqa: PLC0415
    n = npc_decl(d)
    if n is None:
        return []
    out = []
    if n.get("official") is not False:
        out.append("[devworld.npc] must declare official = false (a non-official practice NPC)")
    if is_official(n["name"], names or set()):
        out.append(f"[devworld.npc] name {n['name']!r} is an official opponent's name")
    root = secretset.SPORTS / sport / n["dir"]
    if not root.is_dir():
        return out + [f"[devworld.npc] dir {n['dir']!r}: no such directory of the sport"]
    secret = secretset.secret_hashes(sport, d)
    official_mods = _official_modules(sport, d)
    for rel, h in sorted(npc_files(sport, d).items()):
        if h in secret:
            out.append(f"npc/{rel} = sports/{sport}/{secret[h][0][0]} ({secret[h][0][1]})")
        if rel.endswith(".py"):
            tree = ast.parse((root / rel).read_bytes())
            for node in ast.walk(tree):
                mods = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                        [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                bad = sorted({m.split(".")[0] for m in mods} & official_mods)
                if bad:
                    out.append(f"npc/{rel} imports {', '.join(bad)} (an official module)")
    return out


def gap(names: list) -> dict:
    return {"path": GAP_PATH,
            "why": f"the sport's practice world declares the official opponent {', '.join(names)} ([devworld]); "
                   "decided 10-21: practice shows public content only (public practice opponents and self-play), "
                   "so this Task needs a public practice opponent before it can be frozen"}


def _compose_env(task: Path) -> dict:
    """{service: {VAR: value}} of the practice-opponent variables in the package's compose (none without one)."""
    cf = Path(task) / "environment" / "docker-compose.yaml"
    out: dict = {}
    if not cf.is_file():
        return out
    svc = None
    for line in cf.read_text().splitlines():
        m = re.match(r"^  (\S[^:]*):\s*$", line)
        if m:
            svc = m.group(1)
            continue
        m = re.match(r"^\s+(" + "|".join(PRACTICE_ENV) + r"):\s*(.*)$", line)
        if m and svc:
            out.setdefault(svc, {})[m.group(1)] = m.group(2).strip().strip("'\"")
    return out


def violations(task: Path, d: dict | None = None) -> list[dict]:
    """Every way the Task's practice exposes an official opponent ([] = public content only)."""
    import tomllib  # noqa: PLC0415
    task = Path(task)
    ts = json.loads((task / "taskspec.json").read_text())
    lock_f = task / "manifest.lock.json"
    lock = json.loads(lock_f.read_text()) if lock_f.is_file() else {}
    sport = ts["sport"]
    d = d or tomllib.loads((secretset.SPORTS / sport / "sport.toml").read_text())
    names = official_names(ts, lock)
    out = []
    prac = ts.get("practice") or {}
    side = prac.get("sidecar") or {}
    nd = npc_decl(d)
    npc_name = nd["name"] if nd else None
    offers_npc = bool(npc_name) and npc_name in (side.get("opponents") or [])
    want = PUBLIC_AND_NPC if offers_npc else PUBLIC_ONLY
    if side.get("exposes") != want:
        out.append({"kind": "exposed", "where": "taskspec practice.sidecar.exposes",
                    "what": f"{side.get('exposes')!r}, not {want!r}" + (" (the sidecar offers the practice NPC)"
                                                                         if offers_npc else "")})
    for why in npc_problems(sport, d, names) if offers_npc or nd else []:
        out.append({"kind": "npc", "where": f"sports/{sport}/sport.toml [devworld.npc]", "what": why})
    bad = [x for x in side.get("opponents") or [] if is_official(x, names)]
    if bad:
        out.append({"kind": "exposed", "where": "taskspec practice.sidecar.opponents", "what": ", ".join(bad)})
    for svc, env in sorted(_compose_env(task).items()):
        for var, val in sorted(env.items()):
            bad = [x for x in val.split(",") if x and is_official(x, names)]
            if bad:
                out.append({"kind": "exposed", "where": f"compose {svc} {var}", "what": ", ".join(bad)})
    # by digest: the official opponents' files (the sport's private_official files, committed in the lock)
    files = {f: c for f, c in secretset.secret_files(sport, d).items() if c == "private_official"}
    rows = {}
    for f in secretset.secret_files(sport, d):
        p = secretset.SPORTS / sport / f
        if p.is_file():
            rows[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    want = ((lock.get("private") or {}).get("opponent") or {}).get("digest")
    if lock and want and want != canon.digest_files(rows):
        out.append({"kind": "exposed", "where": "lock private.opponent",
                    "what": "the commitment does not match the sport's official files (a stale lock)"})
    secret = {h: f for h, f in ((rows.get(f), f) for f in files) if h}
    public = {hashlib.sha256((secretset.SPORTS / sport / f).read_bytes()).hexdigest()
              for f in secretset.public_files(sport, d) if (secretset.SPORTS / sport / f).is_file()}
    secret = {h: f for h, f in secret.items() if h not in public and
              (secretset.SPORTS / sport / f).stat().st_size >= secretset.MIN_BYTES}
    if (task / "environment").is_dir():
        for mount in secretset.sidecar_mounts(task):
            for rel, h in sorted(secretset.files_of(mount).items()):
                if h in secret:
                    out.append({"kind": "exposed", "where": f"practice sidecar {mount.name}/{rel}",
                                "what": f"= sports/{sport}/{secret[h]} (an official opponent's file)"})
        seat_files = secretset.seat_image_files(task)
        for rel, h in sorted(seat_files.items()):
            if h in secret:
                out.append({"kind": "exposed", "where": f"seat image {rel}",
                            "what": f"= sports/{sport}/{secret[h]} (an official opponent's file)"})
        npc_h = {h: f for f, h in npc_files(sport, d).items()
                 if (secretset.SPORTS / sport / (nd or {}).get("dir", "npc") / f).stat().st_size >= secretset.MIN_BYTES}
        tree_rel = (task / "environment" / "practice_sandbox", task / "environment" / "seat" / "practice_sandbox")
        holders = [("seat image", seat_files)] + [(f"practice tree {p.relative_to(task / 'environment')}",
                                                   secretset.files_of(p)) for p in tree_rel if p.is_dir()]
        for where, files in holders:
            for rel, h in sorted(files.items()):
                if h in npc_h:
                    out.append({"kind": "npc", "where": f"{where} {rel}",
                                "what": f"= the practice NPC's npc/{npc_h[h]} (its code is never in the seat)"})
    # declared: the sport's practice world offers an official opponent for this Task
    has_practice = bool(side.get("max_worlds")) or bool((prac.get("sandbox") or {}).get("in_seat"))
    fmt = ((ts.get("world") or {}).get("params") or {}).get("format") or ts.get("format")
    level = "low" if ts.get("action_layer") == "joint" else "high"
    entry = {"format": fmt, "action_level": _task_level(d, task, fmt, level)}
    dec = declared_official(d, entry, has_practice)
    if dec:
        out.append({"kind": "declared", "where": f"sports/{sport}/sport.toml [devworld]",
                    "what": f"the practice world offers {', '.join(dec)} for {fmt}"})
    return out


def _task_level(d: dict, task: Path, fmt: str, default: str) -> str:
    """The task entry's action level (sport.toml [[tasks]] by the task directory's id), else the default."""
    for t in d.get("tasks") or []:
        if t.get("id") == Path(task).name:
            return t.get("action_level", "high")
    return default


def marked(task: Path) -> bool:
    lock_f = Path(task) / "manifest.lock.json"
    lock = json.loads(lock_f.read_text()) if lock_f.is_file() else {}
    return any(g.get("path") == GAP_PATH for g in (lock.get("provenance") or {}).get("gaps") or [])


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd not in ("check", "list"):
        print(__doc__)
        return 2
    tasks = [Path(x) for x in rest] or sorted(p.parent for p in (REPO / "tasks").glob("*/taskspec.json"))
    bad = 0
    failing = []
    for t in tasks:
        v = violations(t)
        if not v:
            continue
        mk = marked(t)
        unmarked = [x for x in v if x["kind"] in ("exposed", "npc") or not mk]
        key = json.loads((t / "taskspec.json").read_text())["task_key"]
        failing.append((key, t.name, mk, v))
        if cmd == "check":
            tag = "FAIL" if unmarked else "MARKED"
            for x in v:
                print(f"{tag} [practice] {key}: {x['kind']}: {x['where']}: {x['what']}")
            bad |= bool(unmarked)
    if cmd == "list":
        for key, tid, mk, v in failing:
            print(f"{key}\t{tid}\t{'marked' if mk else 'UNMARKED'}\t" + "; ".join(f"{x['kind']}: {x['what']}" for x in v))
    print(f"practice check: {len(tasks)} task(s), {len(failing)} fail the public-only rule "
          f"({sum(1 for f in failing if f[2])} marked, not freezable)" + ("; UNMARKED violations" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
