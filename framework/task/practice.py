"""Practice shows public content plus declared non-official black-box practice players (decided 10-21, SIDECAR rule 1, amended the
same evening: TaskSpec practice.sidecar `exposes: public_only` or `public_and_practice_player`): the official opponents of a Task
(its platform side's controller at any of its levels, the lock's private entries) are never reachable in practice,
testing or training - not as an opponent of the practice sidecar or of the in-seat sandbox, and not as files in the
sidecar or the seat (no black box of them either). Practice offers public practice opponents (`none`, the sport's own
public ones), self-play (`self`) and the sport's black-box practice player: a player program of its own, declared in
sport.toml [devworld.practice_player] with official = false, run in its own container (core/practice_player.py), whose files are none of the
official opponents' (or the reference player's) files and import none of their modules.

    violations(task_dir) -> [{"kind", "where", "what"}]
      kind "exposed"   the release itself exposes an official opponent:
                       - by name: the TaskSpec's practice.sidecar.opponents, or the package's practice opponents
                         (compose PRACTICE_OPPONENTS, RO_SERVICE_OPPONENTS, RO_SANDBOX_OPPONENTS), name an official
                         opponent (a level L<n>, the controller's ref, a private entry of the lock);
                       - by digest: a file in a practice sidecar's mount or in the seat image has the content of an
                         official-opponent file (the sport's private_official files, which the lock commits to as
                         private.opponent; the commitment is recomputed and must match the lock);
                       - the TaskSpec does not declare practice.sidecar.exposes = public_only (no practice player) or
                         public_and_practice_player (a practice player that the sport declares and the sidecar offers);
      kind "practice_player"       the sport's practice player breaks its rule: not declared non-official (official = false), named as
                       an official opponent, a file of its directory with an official-opponent / reference / private
                       file's content, an import of an official module (the sport's private_official / reference
                       modules, e.g. opponent, builtin_players), or its files in the seat image or the practice tree.
                       Behaviour similarity (its return placements against each official level's) is not checked here:
                       it needs matches (sport.toml [devworld.practice_player] strength, the screening hooks).
      kind "weights"   weights isolation: an Engineer Task's seat image holds a learned weight (a file of
                       the sport's [package] learned paths, or any *.npz / .pt / .pth / .onnx / .safetensors / .ckpt
                       that [package] not_weights does not name) whose sha256 its toolkit does not declare (the
                       toolkit.toml files of the seat image: [[tools]] sha256, the files of a declared directory).
                       The platform's trained skills stay in the sidecar's practice world (environment/practice_world),
                       never in /opt/practice or /opt/robot of the seat unless the toolkit gives them.
      kind "skills"    the same for the platform's skill code (nothing of the platform's skills beyond the
                       toolkit, not even the code that runs, loads or lays out a policy): a file of the sport's
                       [package] skill_code (by content) in an Engineer Task's seat image that its toolkit does not
                       declare.
      kind "policies"  the Engineer seat's preset platform policies (sport.toml [seat.low] policies, the
                       TaskSpec's tools.policies, the robot library's catalog bodies/policies.toml): a file of the seat
                       image whose content is a catalog policy's file (licences aside) that the list does not name is
                       refused, even when the toolkit declares it; a listed policy's files are allowed (the "weights" and
                       "skills" checks do not apply to them). A Task without tools.policies keeps the checks above only.
      kind "declared"  the sport's practice world declares an official opponent for this Task (sport.toml [devworld]
                       opponents / opponents_by_format, as core/practice.py resolves them) while the Task ships a
                       practice service: the release filters it out today (defaults.toml [practice] sidecar_mount =
                       public), but the sport offers no public practice opponent in its place; a black_box
                       sidecar of an earlier test served exactly these.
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

def _task_dirs(*a, **k):
    from .listing import task_dirs  # noqa: PLC0415  (the one Tasks lister: no dot-entry)
    return task_dirs(*a, **k)


REPO = Path(__file__).resolve().parents[2]
PUBLIC_ONLY = "public_only"
PUBLIC_AND_PRACTICE_PLAYER = "public_and_practice_player"         # public content plus the sport's declared non-official black-box practice player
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


PRACTICE_PLAYER = "practice_player"      # the practice player's opponent name and its directory sports/<sport>/practice_player/
LEGACY_KEY = "npc"                        # the old [devworld] key (renamed 10-30): a declaration under it is refused


def practice_player_decl(d: dict, name: str | None = None) -> dict | None:
    """sport.toml [devworld.practice_player] with its defaults (core/practice.py practice_player_decl), or None. Its
    name and directory are the framework's (practice_player), the same in every sport. name: one of its variants
    ([devworld.practice_player.variants.<name>], core 0.5.17: more practice players in the same container and
    directory, each its own practice opponent; its keys over the practice player's), None without that variant."""
    n = (d.get("devworld") or {}).get(PRACTICE_PLAYER)
    if not isinstance(n, dict):
        return None
    base = {k: v for k, v in n.items() if k != "variants"}
    if name is None or name == PRACTICE_PLAYER:
        return {**base, "name": PRACTICE_PLAYER, "dir": PRACTICE_PLAYER}
    v = (n.get("variants") or {}).get(name)
    return {**base, **v, "name": str(name), "dir": PRACTICE_PLAYER} if isinstance(v, dict) else None


def practice_player_names(d: dict) -> list[str]:
    """The practice opponents of the sport's practice player container: practice_player and its variants."""
    n = (d.get("devworld") or {}).get(PRACTICE_PLAYER)
    if not isinstance(n, dict):
        return []
    return [PRACTICE_PLAYER, *[str(k) for k in (n.get("variants") or {})]]


def practice_player_files(sport: str, d: dict, root: str | None = None) -> dict:
    """{file relative to the practice player's directory: sha256} of the sport's practice player (empty: none).
    root: another directory of the sport in its place (the tests)."""
    n = practice_player_decl(d)
    if n is None:
        return {}
    root = secretset.SPORTS / sport / (root or n["dir"])
    return secretset.files_of(root) if root.is_dir() else {}


def _official_modules(sport: str, d: dict) -> set:
    """The module names of the sport's secret set (official opponents, reference player, graders, ...)."""
    out = set()
    for f in secretset.secret_files(sport, d):
        if f.endswith(".py"):
            out.add(Path(f).stem)
    return out | {Path(f).stem for f in (d.get("package") or {}).get("transitional_cut") or [] if f.endswith(".py")}


def practice_player_problems(sport: str, d: dict, names: set | None = None, root: str | None = None) -> list[str]:
    """Why the sport's declared practice player is not a non-official black box ([] = it is, or there is none)."""
    import ast  # noqa: PLC0415
    legacy = (d.get("devworld") or {}).get(LEGACY_KEY)
    if isinstance(legacy, dict):
        return ["[devworld.npc] was renamed: declare the practice player as [devworld.practice_player] (its files in "
                "practice_player/, its opponent name practice_player)"]
    n = practice_player_decl(d)
    if n is None:
        return []
    out = []
    raw = (d.get("devworld") or {}).get(PRACTICE_PLAYER) or {}
    for key in ("name", "dir"):
        if key in raw and raw[key] != PRACTICE_PLAYER:
            out.append(f"[devworld.practice_player] {key} = {raw[key]!r}: the practice player's {key} is "
                       f"{PRACTICE_PLAYER!r} in every sport (leave the key out)")
    if n.get("official") is not False:
        out.append("[devworld.practice_player] must declare official = false (a non-official practice player)")
    if is_official(n["name"], names or set()):
        out.append(f"[devworld.practice_player] name {n['name']!r} is an official opponent's name")
    for v in practice_player_names(d)[1:]:          # its variants (core 0.5.17): same container, directory and rule
        rv = ((raw.get("variants") or {}).get(v)) or {}
        if is_official(v, names or set()) or v in ("none", "self"):
            out.append(f"[devworld.practice_player.variants.{v}]: {v!r} is an official opponent's or a reserved name")
        for key in ("official", "name", "dir", "files", "needs", "resources", "image", "variants"):   # describe, strength: its own
            if key in rv:
                out.append(f"[devworld.practice_player.variants.{v}] {key}: a variant takes the practice player's "
                           "(one container, one directory, one rule); leave the key out")
        if not rv.get("player"):
            out.append(f"[devworld.practice_player.variants.{v}] needs player = \"module:Class\" (in practice_player/)")
    if n.get("image") is not None:               # its container's own image (a pinned tag; default the official image)
        from . import images as task_images  # noqa: PLC0415
        try:
            task_images.resolve(str(n["image"]))
        except task_images.PinError as e:
            out.append(f"[devworld.practice_player] image: {e}")
    rel_root = root or n["dir"]                  # root: another directory in its place (the tests)
    root = secretset.SPORTS / sport / rel_root
    if not root.is_dir():
        return out + [f"the practice player's directory sports/{sport}/{rel_root}/ does not exist"]
    secret = secretset.secret_hashes(sport, d)
    official_mods = _official_modules(sport, d)
    public = None
    for key in ("files", "needs"):               # extra files of its container; the learned skills its robots need
        for rel in n.get(key) or []:
            if public is None:
                public = {Path(f).as_posix() for f in secretset.public_files(sport, d)}
            src = secretset.SPORTS / sport / rel
            hit = [rel] if src.is_file() else ([q.relative_to(secretset.SPORTS / sport).as_posix()
                                                for q in src.rglob("*") if q.is_file()] if src.is_dir() else [])
            if not hit:
                out.append(f"[devworld.practice_player] {key}: {rel}: no such file or directory of the sport")
            bad = [f for f in hit if f not in public and "__pycache__" not in f]
            if bad:
                out.append(f"[devworld.practice_player] {key}: {', '.join(bad[:3])} not in the sport's public list "
                           "([package] shared_physics / public_practice): the practice player gets public files only")
    for rel, h in sorted(practice_player_files(sport, d, rel_root).items()):
        if h in secret:
            out.append(f"practice_player/{rel} = sports/{sport}/{secret[h][0][0]} ({secret[h][0][1]})")
        if rel.endswith(".py"):
            tree = ast.parse((root / rel).read_bytes())
            for node in ast.walk(tree):
                mods = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                        [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                bad = sorted({m.split(".")[0] for m in mods} & official_mods)
                if bad:
                    out.append(f"practice_player/{rel} imports {', '.join(bad)} (an official module)")
    return out


def weight_leaks(task: Path, ts: dict, d: dict, seat_files: dict | None = None) -> list[dict]:
    """Weights isolation (kinds "weights" and "skills"): the learned weights and the skill code in an Engineer Task's
    seat image that its toolkit does not declare ([] for an Athlete Task)."""
    if ts.get("track") != "engineer":
        return []
    sys.path.insert(0, str(REPO / "tools"))
    import gen_package  # noqa: PLC0415  (tools/gen_package.py)
    from ..skilleval import toolkit  # noqa: PLC0415
    sport = ts["sport"]
    sd = secretset.SPORTS / sport
    seat_files = seat_files if seat_files is not None else secretset.seat_image_files(task)
    declared, kits = set(), []
    for rel in sorted(seat_files):
        if rel.endswith("toolkit.toml"):
            for ctx in secretset.seat_contexts(task):
                if (ctx / rel).is_file():
                    declared |= toolkit.declared_sha256(ctx / rel, sd)
                    kits.append(rel)
    learned, data = gen_package.weight_hashes(sd, d)
    code = gen_package.skill_hashes(sd, d)
    listed, unlisted = policy_hashes(ts)
    out = []
    for rel, h in sorted(seat_files.items()):
        if h in listed:                      # a listed preset policy's file: the seat is given it
            continue
        if h in unlisted:
            out.append({"kind": "policies", "where": f"seat image {rel}",
                        "what": f"a file of the platform policy {', '.join(sorted(unlisted[h]))}, which the task's "
                                "policies list (sport.toml [seat.low] policies, taskspec.json tools.policies "
                                f"{list(((ts.get('tools') or {}).get('policies')) or [])}) does not name: list the "
                                "policy, or keep its files out of the seat"})
            continue
        if h in data or h in declared:
            continue
        if h in code:
            out.append({"kind": "skills", "where": f"seat image {rel}",
                        "what": "the platform's skill code ([package] skill_code) that the seat's toolkit does not "
                                "declare (" + (", ".join(kits) if kits else "the seat has no toolkit")
                                + "): declare it there by sha256, or keep it in the practice world only"})
            continue
        if rel.lower().endswith(gen_package.WEIGHT_SUFFIXES) or h in learned:
            out.append({"kind": "weights", "where": f"seat image {rel}",
                        "what": "a learned weight the seat's toolkit does not declare ("
                                + (", ".join(kits) if kits else "the seat has no toolkit")
                                + "): declare it there by sha256, or keep it in the practice world only"})
    return out


def policy_hashes(ts: dict) -> tuple[set, dict]:
    """(contents of the listed preset policies' files, {content: unlisted policy ids} of the catalog's other policy
    files), licences left out (the same licence text ships with several policies); (set(), {}) for a Task whose
    TaskSpec has no tools.policies (an Athlete Task, a Task generated before 10-31)."""
    ids = (ts.get("tools") or {}).get("policies")
    if ids is None:
        return set(), {}
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from bodies import policies as catalog  # noqa: PLC0415  (bodies/policies.py)
    cat = catalog.load()
    listed = {f["sha256"] for p in ids if p in cat.by_id for f in cat.files(p)}
    unlisted = {h: pids - set(ids) for h, pids in cat.policy_hashes().items() if not pids & set(ids)}
    return listed, {h: v for h, v in unlisted.items() if h not in listed}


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
    nd = practice_player_decl(d)
    offers_practice_player = any(x in (side.get("opponents") or []) for x in practice_player_names(d))
    want = PUBLIC_AND_PRACTICE_PLAYER if offers_practice_player else PUBLIC_ONLY
    if side.get("exposes") != want:
        out.append({"kind": "exposed", "where": "taskspec practice.sidecar.exposes",
                    "what": f"{side.get('exposes')!r}, not {want!r}" + (" (the sidecar offers the practice player)"
                                                                         if offers_practice_player else "")})
    for why in practice_player_problems(sport, d, names) if offers_practice_player or nd else []:
        out.append({"kind": "practice_player", "where": f"sports/{sport}/sport.toml [devworld.practice_player]", "what": why})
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
        out += weight_leaks(task, ts, d, seat_files)
        for rel, h in sorted(seat_files.items()):
            if h in secret:
                out.append({"kind": "exposed", "where": f"seat image {rel}",
                            "what": f"= sports/{sport}/{secret[h]} (an official opponent's file)"})
        pp_h = {h: f for f, h in practice_player_files(sport, d).items()
                 if (secretset.SPORTS / sport / (nd or {}).get("dir", "practice_player") / f).stat().st_size >= secretset.MIN_BYTES}
        tree_rel = (task / "environment" / "practice_sandbox", task / "environment" / "seat" / "practice_sandbox",
                    task / "environment" / "practice_world")
        holders = [("seat image", seat_files)] + [(f"practice tree {p.relative_to(task / 'environment')}",
                                                   secretset.files_of(p)) for p in tree_rel if p.is_dir()]
        for where, files in holders:
            for rel, h in sorted(files.items()):
                if h in pp_h:
                    out.append({"kind": "practice_player", "where": f"{where} {rel}",
                                "what": f"= the practice player's practice_player/{pp_h[h]} (its code is never in the seat)"})
    # declared: the sport's practice world offers an official opponent for this Task
    has_practice = bool(side.get("max_worlds")) or bool((prac.get("sandbox") or {}).get("in_seat"))
    fmt = ((ts.get("world") or {}).get("params") or {}).get("format") or ts.get("format")
    level = "low" if ts.get("action_layer") == "joint" else "high"
    entry = {"format": fmt, "action_level": _task_level(d, ts, fmt, level)}
    dec = declared_official(d, entry, has_practice)
    if dec:
        out.append({"kind": "declared", "where": f"sports/{sport}/sport.toml [devworld]",
                    "what": f"the practice world offers {', '.join(dec)} for {fmt}"})
    return out


def _task_level(d: dict, ts: dict, fmt: str, default: str) -> str:
    """The task entry's action level (the sport.toml [[tasks]] entry of the TaskSpec's format and track), else the
    default."""
    for t in d.get("tasks") or []:
        if t.get("format") == fmt and t.get("track") == ts.get("track"):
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
    tasks = [Path(x) for x in rest] or _task_dirs(
        REPO / "tasks", need="taskspec.json", variants=True)
    bad = 0
    failing = []
    for t in tasks:
        v = violations(t)
        if not v:
            continue
        mk = marked(t)
        unmarked = [x for x in v if x["kind"] in ("exposed", "practice_player", "weights", "skills", "policies") or not mk]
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
