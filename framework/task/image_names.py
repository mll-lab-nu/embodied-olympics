"""The user-facing names of the pinned images: ghcr.io/mll-lab-nu/embodied-olympics:<sport>-<release>.

Every image a Task uses is pinned in tools/images/digests.json under the name it was built with (the Task manifests
record that name and the image ID; framework/task/images.py). tools/images/aliases.json gives each pinned image one or
more additional registry names, one tag per sport (and per role: the practice player's image, the champion software's
world, the GPU training kit's seat base): each tag is a registry copy of exactly the pinned manifest (same repository
digest, so the same image ID). Names are labels; the image ID is the gate.

    ./eo images list [--registry]            the sports, their tags and pinned images (--registry: also each tag's
                                             manifest digest in the registry against the pin)
    ./eo images pull SPORT|TAG [...]         pull the images of a sport (every image its Tasks need: world, practice
    ./eo images pull --task TASK_ID            player, GPU kit seat base) by their new names, check each image ID
    ./eo images pull all                       against its pin, and tag it locally under the pinned (build) name too,
                                               so the Runner and the seat image builds (FROM the pinned name) find it
             [--dry-run]                     print the docker commands only

SPORT is a name of the table's `sports` (the README's), a sports/ directory id or a tag stem (a role image, the kit's
seat base); `./eo images list` shows them. Standard library only.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from . import images as pins_mod

REPO = Path(__file__).resolve().parents[2]
ALIASES = REPO / "tools" / "images" / "aliases.json"
SCHEMA = "eo-image-aliases/1"


class AliasError(ValueError):
    """An unknown sport / task / tag, a malformed alias table, or an image that is not the pinned one."""


def load(path: Path = ALIASES) -> dict:
    d = json.loads(Path(path).read_text())
    if d.get("schema") != SCHEMA:
        raise AliasError(f"{path}: schema must be {SCHEMA!r}")
    return d


def check_table(al: dict, pins: dict) -> list[str]:
    """Problems of the alias table against the pins: [] when every tag names a pinned image with a repo digest and
    every sport's tags exist."""
    out, imgs = [], pins.get("images") or {}
    for tag, t in (al.get("tags") or {}).items():
        p = imgs.get(t.get("pin"))
        if p is None:
            out.append(f"tag {tag}: pin {t.get('pin')!r} is not in tools/images/digests.json")
        elif not p.get("repo_digests"):
            out.append(f"tag {tag}: pin {t['pin']} has no repo digest (the registry copy needs one)")
    for name, s in (al.get("sports") or {}).items():
        for tag in s.get("tags") or []:
            if tag not in (al.get("tags") or {}):
                out.append(f"sport {name}: tag {tag} is not in the table")
    return out


def name_of(al: dict, tag: str) -> str:
    return f"{al['repository']}:{tag}"


def stem(al: dict, tag: str) -> str:
    suf = "-" + al["release"]
    return tag[:-len(suf)] if tag.endswith(suf) else tag


def tags_for(target: str, al: dict) -> list[str]:
    """The tags a sport / sports-dir id / tag (with or without the release suffix) / `all` stands for."""
    tags, sports = al.get("tags") or {}, al.get("sports") or {}
    if target == "all":
        return list(tags)
    if target in sports:
        return list(sports[target]["tags"])
    by_dir = [n for n, s in sports.items() if s.get("dir") == target]
    if by_dir:
        return list(dict.fromkeys(t for n in by_dir for t in sports[n]["tags"]))
    for t in (target, f"{target}-{al['release']}"):
        if t in tags:
            return [t]
    raise AliasError(f"unknown sport or image {target!r} (sports: {', '.join(sports)}; also a sports/ id, a tag "
                     f"such as soccer-ssl-champion or train-base, or all)")


def sport_of_task(task_id: str, al: dict) -> str | None:
    best = None
    for n, s in (al.get("sports") or {}).items():
        for p in s.get("task_prefixes") or []:
            if task_id.startswith(p) and (best is None or len(p) > best[1]):
                best = (n, len(p))
    return best[0] if best else None


def tags_for_task(task_id: str, al: dict, pins: dict, tasks_dir: Path = REPO / "tasks") -> list[str]:
    """The tags of a released Task: the images its lock pins (by image ID), plus the GPU kit seat base when its
    sport's seat images build FROM it."""
    lock_p = Path(tasks_dir) / task_id / "manifest.lock.json"
    if not lock_p.is_file() and Path(tasks_dir) == REPO / "tasks":     # a task key, as `eo run --task` takes it
        try:
            from framework.run import tasks as run_tasks  # noqa: PLC0415
            d = run_tasks.locate(task_id)
            task_id, lock_p = d.name, d / "manifest.lock.json"
        except (FileNotFoundError, ValueError):
            pass
    if not lock_p.is_file():
        raise AliasError(f"no Task {task_id!r} in {tasks_dir} (no manifest.lock.json)")
    lock = json.loads(lock_p.read_text())
    by_digest: dict = {}
    for tag, t in (al.get("tags") or {}).items():
        dg = ((pins.get("images") or {}).get(t["pin"]) or {}).get("digest")
        by_digest.setdefault(dg, []).append(tag)
    sport = sport_of_task(task_id, al)
    sport_tags = list((al.get("sports") or {}).get(sport, {}).get("tags") or [])
    out = []
    for art, img in sorted(pins_mod.lock_images(lock).items()):
        cands = by_digest.get(img["digest"]) or []
        if not cands:
            raise AliasError(f"{task_id}: {art} {img['ref']} ({img['digest'][:19]}) has no user-facing name")
        out.append(next((c for c in cands if c in sport_tags), cands[0]))
    out += [t for t in sport_tags if (al["tags"][t].get("role") == "seat_base") and t not in out]
    return out


def plan(tags: list[str], al: dict, pins: dict) -> list[dict]:
    """[{tag, name, pin, digest (image ID), repo_digest, pull}] for the tags: `pull` is the immutable reference
    (new repository @ the pinned manifest digest), so what arrives is the pinned manifest whatever the tag says."""
    out = []
    for tag in tags:
        t = al["tags"][tag]
        p = (pins.get("images") or {}).get(t["pin"])
        if p is None or not p.get("repo_digests"):
            raise AliasError(f"tag {tag}: its pin {t['pin']} is missing or has no repo digest")
        rd = p["repo_digests"][0].split("@", 1)[1]
        out.append({"tag": tag, "name": name_of(al, tag), "pin": t["pin"], "digest": p["digest"],
                    "repo_digest": rd, "pull": f"{al['repository']}@{rd}"})
    return out


def _run(cmd: list[str], timeout: int = 7200) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def pull(rows: list[dict], dry_run: bool = False, run=_run, inspect=pins_mod.docker_inspect, log=print) -> list[str]:
    """docker pull each row by digest, check the local image ID against the pin, tag it under its new name and its
    pinned name. [] when all is well, else one line per problem (nothing is tagged for an image that differs)."""
    bad = []
    for r in rows:
        cmds = [["docker", "pull", r["pull"]],
                ["docker", "tag", r["pull"], r["name"]],
                ["docker", "tag", r["pull"], r["pin"]]]
        if dry_run:
            for c in cmds:
                log(" ".join(c))
            continue
        log(f"pulling {r['name']} ({r['pull']})")     # layers this host has are not fetched again
        p = run(cmds[0])
        if p.returncode != 0:
            bad.append(f"{r['tag']}: docker pull failed: {(p.stderr or p.stdout).strip()[-300:]}")
            continue
        info = inspect(r["pull"])
        if info is None or info.get("Id") != r["digest"]:
            bad.append(f"{r['tag']}: image ID {(info or {}).get('Id')} is not the pinned {r['digest']} ({r['pin']})")
            continue
        for c in cmds[1:]:
            p = run(c, timeout=120)
            if p.returncode != 0:
                bad.append(f"{r['tag']}: {' '.join(c)}: {(p.stderr or p.stdout).strip()[-200:]}")
        log(f"ok {r['name']} = {r['pin']} (image {r['digest'][:19]})")
    return bad


def registry_digest(name: str, run=_run) -> str | None:
    """The manifest digest the registry serves for a name (docker buildx imagetools inspect), None when unknown."""
    p = run(["docker", "buildx", "imagetools", "inspect", name], timeout=120)
    if p.returncode != 0:
        return None
    for line in p.stdout.splitlines():
        if line.startswith("Digest:"):
            return line.split(None, 1)[1].strip()
    return None


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    al, pins = load(), pins_mod.load()
    probs = check_table(al, pins)
    if probs:
        for x in probs:
            print(x, file=sys.stderr)
        return 1
    cmd, rest = argv[0], argv[1:]
    if cmd == "list":
        reg = "--registry" in rest
        for name, s in al["sports"].items():
            print(f"{name:18s} {' '.join(stem(al, t) for t in s['tags'])}")
        print()
        bad = 0
        for r in plan(list(al["tags"]), al, pins):
            line = f"{r['name']:58s} = {r['pin']:58s} {r['repo_digest'][:19]}"
            if reg:
                got = registry_digest(r["name"])
                ok = got == r["repo_digest"]
                bad += not ok
                line += "  registry ok" if ok else f"  REGISTRY {got}"
            print(line)
        return 1 if bad else 0
    if cmd == "pull":
        dry = "--dry-run" in rest
        rest = [x for x in rest if x != "--dry-run"]
        tags: list = []
        try:
            while rest:
                x = rest.pop(0)
                if x == "--task":
                    if not rest:
                        raise AliasError("--task needs a Task id")
                    tags += tags_for_task(rest.pop(0), al, pins)
                else:
                    tags += tags_for(x, al)
        except AliasError as e:
            print(f"eo images: {e}", file=sys.stderr)
            return 2
        if not tags:
            print("eo images pull: name a sport, a Task (--task ID) or all", file=sys.stderr)
            return 2
        bad = pull(plan(list(dict.fromkeys(tags)), al, pins), dry_run=dry)
        for line in bad:
            print(line, file=sys.stderr)
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
