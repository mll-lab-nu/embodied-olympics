"""Image pins: every image a Task uses is referenced by digest, never by tag (a base
image referenced by tag can drift). tools/images/digests.json maps the tags the sports declare (sport.toml [sport] image) to the image they
were resolved to once; the generator writes the digest into the task's compose file and lock, and the Runner checks at
the start of a match that this host has exactly that image (verify_local).

The digest is the image's content digest as docker identifies it on a host: the image ID, i.e. the sha256 of the image
configuration (which names every filesystem layer by its digest). It is the same on every host that has the image,
whether pulled or loaded with `docker load` (a loaded image has no registry digest, and our registry does not serve
every base image any more: see provenance). The registry manifest digests seen on the pinning host are kept as
provenance (`repo_digests`); they do not enter a release.

tools/images/digests.json (schema eo-image-pins/1):
    {"schema": "eo-image-pins/1",
     "images": {TAG: {"ref": REPOSITORY, "digest": "sha256:<image id>", "repo_digests": [...], "pinned_on": HOST,
                      "pinned_at": UTC, "recipe": "tools/images/<dir>" | null, "created": ...}}}

    python3 -m framework.task.images pin TAG [TAG ...]   record the local image of each tag (never pulls or pushes;
                                                         an existing pin is kept unless --force)
    python3 -m framework.task.images check               every sport's image has a pin (exit 1 otherwise)
    python3 -m framework.task.images verify LOCK.json    this host has every image of a lock file (exit 1 otherwise)
    python3 -m framework.task.images show                the pins

Never re-push a pinned tag: a tag that points elsewhere is exactly the drift these pins catch (once seen: on one
host eai-olympiad:0.1.0 was a local build, image 0b6fb2ed, not the pinned e863659c of the other hosts).
"""
from __future__ import annotations

import datetime
import json
import socket
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PINS = REPO / "tools" / "images" / "digests.json"
SCHEMA = "eo-image-pins/1"


class PinError(ValueError):
    """An image tag without a pin, or a malformed pin file."""


def load(path: Path = PINS) -> dict:
    if not path.is_file():
        return {"schema": SCHEMA, "images": {}}
    d = json.loads(path.read_text())
    if d.get("schema") != SCHEMA:
        raise PinError(f"{path}: schema must be {SCHEMA!r}")
    return d


def save(pins: dict, path: Path = PINS):
    path.write_text(json.dumps(pins, indent=1, sort_keys=True) + "\n")


def repository(tag: str) -> str:
    """The repository of an image reference (without its tag or digest)."""
    ref = tag.split("@", 1)[0]
    head, _, last = ref.rpartition("/")
    return f"{head}/{last.split(':', 1)[0]}" if head else last.split(":", 1)[0]


def resolve(tag: str, pins: dict | None = None) -> dict:
    """{"ref", "digest", "tag", "repo_digests"} of a pinned tag; PinError when the tag has no pin."""
    pins = load() if pins is None else pins
    p = (pins.get("images") or {}).get(tag)
    if p is None:
        raise PinError(f"image {tag!r} has no pin in {PINS.relative_to(REPO)} (run: python3 -m framework.task.images "
                       f"pin {tag} on a host with the image)")
    return {"tag": tag, "ref": p["ref"], "digest": p["digest"], "repo_digests": list(p.get("repo_digests") or []),
            **({"natives": list(p["natives"])} if p.get("natives") else {})}   # core 0.5.41: tools/images/native


def compose_ref(pin: dict) -> str:
    """How a compose file names a pinned image: by its digest (the image ID)."""
    return pin["digest"]


def docker_inspect(ref: str) -> dict | None:
    r = subprocess.run(["docker", "image", "inspect", ref], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return None
    rows = json.loads(r.stdout)
    return rows[0] if rows else None


def pin(tags: list[str], force: bool = False, path: Path = PINS) -> list[str]:
    pins = load(path)
    out = []
    for tag in tags:
        if tag in pins["images"] and not force:
            out.append(f"{tag}: kept {pins['images'][tag]['digest']} (use --force to re-pin)")
            continue
        info = docker_inspect(tag)
        if info is None:
            raise PinError(f"{tag}: no such image on this host (pin it where it was built or pulled)")
        recipe = None
        for d in sorted((REPO / "tools" / "images").glob("*/VERSION")):
            name = "eai-" + d.parent.name
            if repository(tag).endswith("/" + name) and tag.endswith(":" + d.read_text().strip()):
                recipe = d.parent.relative_to(REPO).as_posix()
        pins["images"][tag] = {"ref": repository(tag), "digest": info["Id"],
                               "repo_digests": sorted(info.get("RepoDigests") or []),
                               "created": info.get("Created"), "recipe": recipe, "pinned_on": socket.gethostname(),
                               "pinned_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        out.append(f"{tag}: pinned {info['Id']}")
    save(pins, path)
    return out


def lock_images(lock: dict) -> dict:
    """{artifact: {"ref", "digest"}} of the pinned images of a lock file (official_runtime and any image entries)."""
    arts = lock.get("artifacts") or {}
    return {k: v for k, v in arts.items() if isinstance(v, dict) and str(v.get("ref", "")).count("/") >= 1
            and k.endswith("_runtime") and not str(v.get("ref", "")).startswith("build:")}


def verify_local(lock: dict, inspect=docker_inspect) -> list[str]:
    """The Runner's start check of a lock file's images on this host: [] when every pinned image is present with
    exactly its digest, else one line per problem. Seat images built from the package (ref build:...) are checked by
    their recipe digest (framework.task.verify), not here."""
    out = []
    for name, img in sorted(lock_images(lock).items()):
        info = inspect(img["digest"])
        if info is None:
            out.append(f"{name}: image {img['digest']} ({img['ref']}) is not on this host (`./eo images pull "
                       f"SPORT` or `--task TASK` pulls it)")
        elif info.get("Id") != img["digest"]:
            out.append(f"{name}: {img['digest']} resolves to {info.get('Id')}")
    return out


def sport_images() -> dict:
    """{tag: [sport, ...]} of the images the sports declare."""
    import tomllib
    out: dict = {}
    for f in sorted((REPO / "sports").glob("*/sport.toml")):
        tag = tomllib.loads(f.read_text())["sport"]["image"]
        out.setdefault(tag, []).append(f.parent.name)
    return out


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "pin":
        force = "--force" in rest
        for line in pin([x for x in rest if x != "--force"], force=force):
            print(line)
        return 0
    if cmd == "check":
        pins, bad = load(), 0
        for tag, sports in sport_images().items():
            if tag not in pins["images"]:
                bad = 1
                print(f"MISSING {tag} (sports: {', '.join(sports)})")
            else:
                print(f"ok {tag} -> {pins['images'][tag]['digest']} ({', '.join(sports)})")
        return bad
    if cmd == "verify":
        lock = json.loads(Path(rest[0]).read_text())
        bad = verify_local(lock)
        for line in bad:
            print(line)
        print("images ok" if not bad else f"{len(bad)} image problem(s)")
        return 1 if bad else 0
    if cmd == "show":
        print(json.dumps(load(), indent=1, sort_keys=True))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
