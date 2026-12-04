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


def raw_inspect(ref: str) -> dict | None:
    """`docker image inspect REF` as this host's daemon answers it (None when it has no such image)."""
    r = subprocess.run(["docker", "image", "inspect", ref], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return None
    rows = json.loads(r.stdout)
    return rows[0] if rows else None


# Two image stores. Docker's classic store names an image by its ID, the digest of its configuration: the digest the
# pins record. The containerd image store (the default of a fresh Docker Engine 29 and of Docker Desktop) names it by
# the digest of its manifest (or of its index, for a multi-platform image), and the configuration digest names no
# local image there. A manifest names its configuration by digest, so an image whose manifest digest is one the pin
# recorded (repo_digests: the registry's manifest of exactly that configuration) is the pinned image: the check stays
# content-based on both stores; a name alone never satisfies a pin.

def containerd_store(info: dict | None) -> bool:
    """The inspect output comes from the containerd image store (it carries the image's descriptor)."""
    return bool(info) and isinstance(info.get("Descriptor"), dict)


def manifest_digests(pin: dict) -> list[str]:
    """The registry manifest digests recorded for a pin (from its repo_digests)."""
    return [d.split("@", 1)[1] for d in pin.get("repo_digests") or [] if "@" in d]


def pin_of(digest: str, pins: dict | None = None) -> tuple[str, dict] | None:
    """(tag, pin) of the pin whose image ID (configuration digest) or recorded manifest digest is `digest`."""
    pins = load() if pins is None else pins
    for tag, p in sorted((pins.get("images") or {}).items()):
        if digest == p.get("digest") or digest in manifest_digests(p):
            return tag, p
    return None


def canonical_id(digest: str | None, pins: dict | None = None) -> str | None:
    """A local image ID as the pins and locks name it: a pinned manifest digest (the containerd store's ID of a pinned
    image) becomes the pin's configuration digest; any other ID is returned as it is."""
    hit = pin_of(digest, pins) if digest else None
    return hit[1]["digest"] if hit else digest


def _docker_api(path: str) -> dict | list | None:
    """GET on this host's Docker API over its unix socket (DOCKER_HOST, else the current context's, else the
    default socket); None when it is not a unix socket or the call fails. Used only to list the platform manifests
    of an image index under the containerd store (the CLI does not show them)."""
    import http.client  # noqa: PLC0415
    import os  # noqa: PLC0415
    import socket as so  # noqa: PLC0415
    host = os.environ.get("DOCKER_HOST") or ""
    if not host:
        r = subprocess.run(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
                           capture_output=True, text=True, timeout=30)
        host = (r.stdout or "").strip() or "unix:///var/run/docker.sock"
    if not host.startswith("unix://"):
        return None

    class Conn(http.client.HTTPConnection):
        def connect(self):
            self.sock = so.socket(so.AF_UNIX, so.SOCK_STREAM)
            self.sock.settimeout(30)
            self.sock.connect(host[len("unix://"):])
    try:
        c = Conn("localhost")
        c.request("GET", path)
        resp = c.getresponse()
        return json.loads(resp.read()) if resp.status == 200 else None
    except (OSError, ValueError, http.client.HTTPException):
        return None


def platform_manifests(ref: str, api=_docker_api) -> list[str]:
    """The platform manifest digests of a local image under the containerd store (an index lists one per platform;
    a single manifest lists itself)."""
    import urllib.parse  # noqa: PLC0415
    d = api(f"/images/{urllib.parse.quote(ref, safe='')}/json?manifests=1")
    rows = (d or {}).get("Manifests") or [] if isinstance(d, dict) else []
    return [m.get("ID") for m in rows if m.get("Kind", "image") == "image" and m.get("ID")]


def normalize(info: dict | None, pins: dict | None = None, manifests=platform_manifests) -> dict | None:
    """The inspect output with "Id" the pinned image ID (configuration digest) when the local image is a pinned one
    by content: its ID is the pin's (classic store), or its manifest digest, or a platform manifest of its index, is a
    manifest digest recorded for the pin (containerd store). "StoreId" keeps the ID the store uses (a reference that
    resolves on this host). An image that is not pinned is returned as it is (StoreId = Id)."""
    if info is None:
        return None
    sid = info.get("Id")
    out = dict(info, StoreId=sid)
    pins = load() if pins is None else pins
    hit = pin_of(sid, pins) if sid else None
    if hit is None and containerd_store(info):
        for m in manifests(sid) or []:
            hit = pin_of(m, pins)
            if hit is not None:
                break
    if hit is not None:
        out["Id"] = hit[1]["digest"]
    return out


def docker_inspect(ref: str, pins: dict | None = None, raw=raw_inspect, manifests=platform_manifests) -> dict | None:
    """`docker image inspect REF` on either image store, normalized (normalize): REF may be a pinned image ID that the
    containerd store does not know by that digest; it is then looked up by the pin's recorded manifest digests."""
    pins = load() if pins is None else pins
    info = raw(ref)
    if info is None and str(ref).startswith("sha256:"):
        hit = pin_of(ref, pins)
        if hit is not None and hit[1].get("digest") == ref:
            for m in manifest_digests(hit[1]):
                for cand in (m, f"{hit[1].get('ref')}@{m}"):
                    info = raw(cand)
                    if info is not None:
                        break
                if info is not None:
                    break
    return normalize(info, pins, manifests=manifests)


def pin(tags: list[str], force: bool = False, path: Path = PINS) -> list[str]:
    pins = load(path)
    out = []
    for tag in tags:
        if tag in pins["images"] and not force:
            out.append(f"{tag}: kept {pins['images'][tag]['digest']} (use --force to re-pin)")
            continue
        info = raw_inspect(tag)
        if info is None:
            raise PinError(f"{tag}: no such image on this host (pin it where it was built or pulled)")
        if containerd_store(info):
            raise PinError(f"{tag}: this host's Docker uses the containerd image store, whose image IDs are manifest "
                           "digests; pin on a host with the classic store (the pins record the configuration digest)")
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
