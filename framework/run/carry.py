"""Persistent snapshots: the mechanism of the persistent format (fw_pattern_1020.md §3.7; snapshot format eo-snapshot/1).

A snapshot is a seat's whole persistent state: the workspace (/app/output: code, weights, HANDOFF.md, other output) and
the agent user's home ($HOME) and the harness's own state directories (its memory and session history, wherever the
harness keeps them), minus the credential and login files the Entry's adapter declares (snapshot_exclude) and minus
what the harness reinstalls every match (snapshot_skip: its program, package caches; recorded apart as
`reinstallable`). The backend reads the stopped seat (no compute between matches) and
hands the file streams to this module; this module drops the excluded paths, checks the soft disk cap (the same for
every entrant: the Competition's persistent `disk`, = the Task's seat_resources.disk, which the Runner passes; 20 GiB,
decisions 9 and 14 of 10-21: over it the snapshot is still taken and kept as evidence, marked over_cap, and not
carried: the line goes on from its last carried snapshot; a hard cap waits for a disk quota on the hosts), writes a
deterministic tar into the content-addressed store and returns the manifest. The snapshot's identity is the digest of its manifest (every entry's path, type, mode, size and sha256; no
times, no owners), so the same state always has the same digest, and a carry-in is verified by re-reading the seat
after loading and comparing digests.

Store: <runs>/_snapshots/<hex>.tar and <hex>.json (manifest + which Runs produced it + which valid Runs made it
advanceable). Only a snapshot marked advanceable by a valid Run may be carried into the next match of its line
(invariant 6: a void Run never advances a snapshot; its rerun starts from the same carry-in). Policy (which snapshot
the next fixture of a line gets) belongs to the Competition; this module is only the mechanism.
"""
from __future__ import annotations

import fnmatch
import hashlib
import io
import os
import tarfile
from pathlib import Path, PurePosixPath

from . import canon, ids
from .tasks import size_bytes

FORMAT = "eo-snapshot/1"
DEFAULT_CAP = "20GiB"


def cap_bytes() -> int:
    """The default cap (the Runner passes each Run's own: the Task's quota)."""
    return size_bytes(DEFAULT_CAP) or 20 << 30


def excluded(path: str, patterns) -> str | None:
    """The pattern that excludes an absolute path (the path itself, a directory above it, or an fnmatch glob)."""
    for pat in patterns or []:
        p = pat.rstrip("/")
        if path == p or path.startswith(p + "/") or fnmatch.fnmatchcase(path, p):
            return pat
    return None


def _abs(src: str, member: str) -> str:
    """docker cp SRC - names its members after SRC's basename: map one back to its absolute path in the seat."""
    parent = str(PurePosixPath(src).parent)
    name = member.lstrip("./")
    return str(PurePosixPath(parent) / name) if name else src


def manifest_digest(entries: list) -> str:
    return canon.digest({"format": FORMAT, "entries": entries})


def build(streams, exclude, out_tar: Path, cap: int | None = None, skip=()) -> dict:
    """streams: [(seat path, tar bytes or binary file of `docker cp <seat path> -`)]. Writes the deterministic snapshot
    tar to out_tar (members named by their absolute seat path without the leading /) and returns the manifest:
    {"format", "digest", "entries": [[path, type, mode, size, sha256 or link target]], "bytes", "files",
     "excluded": [paths dropped: the credential and login files], "reinstallable": {"patterns", "files", "bytes"}
     (what `skip` left out: the harness's program and package caches), "skipped": [special files], "over_cap": bool,
     "roots": [seat paths]}. Over the cap the tar is written all the same (over_cap true; the snapshot is taken,
     never truncated; whether it is carried is the Runner's and the Competition's: carried false)."""
    cap = cap_bytes() if cap is None else cap
    members: dict[str, tuple] = {}
    dropped, skipped = [], []
    re_pats, re_files, re_bytes = set(), 0, 0
    for src, data in streams:
        fobj = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
        with tarfile.open(fileobj=fobj, mode="r|*") as tf:
            for m in tf:
                path = _abs(src, m.name)
                why = excluded(path, exclude)
                if why:
                    dropped.append(path)
                    continue
                why = excluded(path, skip)
                if why:
                    re_pats.add(why)
                    if m.isfile():
                        re_files, re_bytes = re_files + 1, re_bytes + m.size
                    continue
                if m.isdir():
                    members[path] = ("dir", m.mode & 0o7777, 0, "", None)
                elif m.issym():
                    members[path] = ("link", m.mode & 0o7777, 0, m.linkname, None)
                elif m.islnk():                     # a hard link to an earlier member: stored as a regular file
                    target = members.get(_abs(src, m.linkname))
                    if not target or target[0] != "file":
                        skipped.append(path)
                        continue
                    members[path] = ("file", m.mode & 0o7777, target[2], target[3], target[4])
                elif m.isfile():
                    blob = tf.extractfile(m).read()
                    members[path] = ("file", m.mode & 0o7777, len(blob), hashlib.sha256(blob).hexdigest(), blob)
                else:
                    skipped.append(path)
    entries = [[p, t, mode, size, h] for p, (t, mode, size, h, _b) in sorted(members.items())]
    total = sum(e[3] for e in entries)
    man = {"format": FORMAT, "entries": entries, "bytes": total, "files": sum(1 for e in entries if e[1] == "file"),
           "excluded": sorted(set(dropped)), "skipped": sorted(set(skipped)),
           "reinstallable": {"patterns": sorted(re_pats), "files": re_files, "bytes": re_bytes},
           "over_cap": total > cap, "cap": cap, "roots": [s for s, _ in streams], "digest": None}
    man["digest"] = manifest_digest(entries)
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w", format=tarfile.PAX_FORMAT) as tf:
        for p, (t, mode, size, h, blob) in sorted(members.items()):
            ti = tarfile.TarInfo(p.lstrip("/"))
            ti.mode, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = mode, 0, 0, 0, "", ""
            if t == "dir":
                ti.type = tarfile.DIRTYPE
                tf.addfile(ti)
            elif t == "link":
                ti.type, ti.linkname = tarfile.SYMTYPE, h
                tf.addfile(ti)
            else:
                ti.size = size
                tf.addfile(ti, io.BytesIO(blob))
    return man


def roots_present(tar_path, roots) -> list:
    """The declared roots a snapshot holds (the root itself or something under it), in the order given. A root the
    seat did not have when the snapshot was taken (a harness state dir its harness removes when its session ends on
    its own) is neither created nor read back at the carry-in, so the loaded state can equal the snapshot."""
    names = set()
    with tarfile.open(tar_path, "r|*") as tf:
        for m in tf:
            names.add("/" + m.name.strip("/"))
    out = []
    for r in roots:
        r = "/" + r.strip("/")
        if r in names or any(n.startswith(r + "/") for n in names):
            out.append(r)
    return out


def state_digest(streams, exclude=(), skip=()) -> tuple[str, list]:
    """The digest of a seat's current state (the same rule as a snapshot), for checking a carry-in after loading."""
    import tempfile  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as tmp:
        man = build(streams, exclude, Path(tmp) / "probe.tar", cap=1 << 62, skip=skip)
    return man["digest"], man["entries"]


class SnapshotStore:
    """Content-addressed snapshots: <root>/<hex>.tar, <root>/<hex>.json."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _hex(self, digest: str) -> str:
        if not str(digest).startswith(canon.PREFIX):
            raise ValueError(f"not a snapshot digest: {digest!r}")
        return digest[len(canon.PREFIX):]

    def tar(self, digest: str) -> Path:
        return self.root / f"{self._hex(digest)}.tar"

    def meta_path(self, digest: str) -> Path:
        return self.root / f"{self._hex(digest)}.json"

    def meta(self, digest: str) -> dict | None:
        return canon.read_json(self.meta_path(digest))

    def put(self, tar: Path, manifest: dict, run_id: str, seat: str) -> str:
        d = manifest["digest"]
        self.root.mkdir(parents=True, exist_ok=True)
        dst = self.tar(d)
        if not dst.exists():
            os.replace(tar, dst)
        else:
            Path(tar).unlink(missing_ok=True)
        meta = self.meta(d) or {"format": FORMAT, "digest": d, "manifest": {k: v for k, v in manifest.items()
                                                                              if k != "digest"},
                                "produced_by": [], "advanceable_from": []}
        meta["produced_by"].append({"run_id": run_id, "seat": seat, "at": ids.utc_now()})
        canon.write_json(self.meta_path(d), meta)
        return d

    def mark_advanceable(self, digest: str, run_id: str) -> None:
        """Called by the Runner only after the Judge ruled run_id valid."""
        meta = self.meta(digest)
        if meta is None:
            raise FileNotFoundError(f"no snapshot {digest}")
        if run_id not in meta["advanceable_from"]:
            meta["advanceable_from"].append(run_id)
        canon.write_json(self.meta_path(digest), meta)

    def advanceable(self, digest: str, from_run: str | None = None) -> bool:
        meta = self.meta(digest) or {}
        runs = meta.get("advanceable_from") or []
        return bool(runs) and (from_run is None or from_run in runs)

    def check_carry_in(self, carry: dict) -> list[str]:
        """Problems with a persistent fixture's carry_in ({seat: "none" | {line, position, snapshot, from_run}})."""
        bad = []
        for seat, c in (carry or {}).items():
            if not isinstance(c, dict) or c.get("snapshot") in (None, "empty"):
                continue
            d = c["snapshot"]
            if not self.tar(d).is_file():
                bad.append(f"seat {seat}: snapshot {d} is not in the store")
            elif not self.advanceable(d, c.get("from_run")):
                bad.append(f"seat {seat}: snapshot {d} was not made advanceable by a valid Run "
                           f"({c.get('from_run')}): a void Run never advances a snapshot")
        return bad


def advanceable(run: dict) -> dict:
    """{seat: carry-out digest} a valid Run makes available to the next match of each line ({} unless the Run is
    judged valid; a snapshot over the persistent disk's soft cap, carried false, never)."""
    if run.get("state") != "judged" or not (run.get("outcome") or {}).get("valid"):
        return {}
    return {s: c["out_candidate"] for s, c in (run.get("carry") or {}).items()
            if c.get("out_candidate") and c.get("carried", True)}
