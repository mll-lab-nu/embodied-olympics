#!/usr/bin/env python3
"""Persistent carry on the node of an apptainer match (ApptainerBackend; the mechanism of framework/run/carry.py, the
same rules as the docker backends). The job controller (jobctl.py) calls it outside every container:

    load    after each seat's home is prepared and before any step starts: every declared root the carry-in snapshot
            holds is emptied (except what the harness reinstalls: the Entry's snapshot_skip paths, which the seat's
            image provides here, where the docker backends reinstall them) and the snapshot unpacked into it; then
            the loaded state's digest (carry.py state_digest's rule: the same entries, the same canonical JSON) is
            written to status/carry_in.json for ApptainerBackend to compare with the snapshot's digest
    out     once the seats are reclaimed (stopped): each declared root packed as `docker cp <root> -` would pack it
            (members named after the root's last component) into RUN_DIR/carry_out/<seat>/<i>.tar; the submit side
            builds the snapshot from these streams (carry.build: the credential paths dropped, the reinstallables
            left out, the quota checked) and stores it

A seat path is found on the node through its mounts (job.json carry.<seat>.mounts: /app, /logs/agent and the home in
RUN_DIR/seats/<S>/, /tmp in the node's scratch). Standard library only, Python >= 3.6.
"""
import fnmatch
import hashlib
import json
import os
import shutil
import stat
import tarfile

FORMAT = "eo-snapshot/1"


def matches(path, patterns):
    for pat in patterns or []:
        p = pat.rstrip("/")
        if path == p or path.startswith(p + "/") or fnmatch.fnmatchcase(path, p):
            return pat
    return None


class Seat(object):
    def __init__(self, spec, expand):
        self.mounts = sorted(((m[0].rstrip("/") or "/", expand(m[1])) for m in spec["mounts"]),
                             key=lambda m: -len(m[0]))
        self.include = [r.rstrip("/") for r in spec.get("include") or []]
        self.exclude = list(spec.get("exclude") or [])
        self.skip = list(spec.get("skip") or [])

    def host(self, path):
        for s, h in self.mounts:
            if path == s or path.startswith(s + "/"):
                return h + path[len(s):]
        return None


def _safe(name):
    parts = [p for p in name.split("/") if p not in ("", ".")]
    return None if any(p == ".." for p in parts) else "/" + "/".join(parts)


def roots_present(tar_path, roots):
    names = set()
    with tarfile.open(tar_path, "r|*") as tf:
        for m in tf:
            names.add("/" + m.name.strip("/"))
    return [r for r in roots if r in names or any(n.startswith(r + "/") for n in names)]


def _clear(host_root, seat_root, keep):
    """Empty a root's directory except the kept paths (and the directories leading to them)."""
    if not os.path.isdir(host_root):
        os.makedirs(host_root)
        return
    for name in os.listdir(host_root):
        hp = os.path.join(host_root, name)
        sp = seat_root.rstrip("/") + "/" + name
        if matches(sp, keep):
            continue
        if os.path.isdir(hp) and not os.path.islink(hp) and any(k.rstrip("/").startswith(sp + "/") for k in keep):
            _clear(hp, sp, keep)
            continue
        if os.path.isdir(hp) and not os.path.islink(hp):
            shutil.rmtree(hp, ignore_errors=True)
        else:
            try:
                os.unlink(hp)
            except OSError:
                pass


def load(seat, tar_path):
    """Unpack the snapshot into the seat's roots (see the module text). -> {"roots": [...], "unmapped": [...]}."""
    roots = roots_present(tar_path, seat.include)
    for r in roots:
        h = seat.host(r)
        if h is not None:
            _clear(h, r, seat.skip)
    unmapped, dirs = [], []
    with tarfile.open(tar_path, "r|*") as tf:
        for m in tf:
            sp = _safe(m.name)
            if sp is None or not any(sp == r or sp.startswith(r + "/") for r in roots):
                continue
            hp = seat.host(sp)
            if hp is None:
                unmapped.append(sp)
                continue
            parent = os.path.dirname(hp)
            if not os.path.isdir(parent):
                os.makedirs(parent)
            if m.isdir():
                if not os.path.isdir(hp):
                    os.makedirs(hp)
                dirs.append((hp, m.mode & 0o7777))
            elif m.issym():
                if os.path.lexists(hp):
                    os.unlink(hp)
                os.symlink(m.linkname, hp)
            elif m.isfile():
                if os.path.lexists(hp) and not os.path.isdir(hp):
                    os.unlink(hp)
                src = tf.extractfile(m)
                with open(hp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                os.chmod(hp, m.mode & 0o7777)
    for hp, mode in reversed(dirs):                       # directories last: a read-only one still got its files
        os.chmod(hp, mode)
    return {"roots": roots, "unmapped": unmapped[:50]}


def entries(seat, roots):
    """The snapshot entries of the seat's current state under `roots` (carry.build's rule: path, type, mode, size,
    sha256 or link target; the excluded and the reinstallable paths left out)."""
    out = {}

    def add(sp, hp):
        if matches(sp, seat.exclude) or matches(sp, seat.skip):
            return False
        try:
            st = os.lstat(hp)
        except OSError:
            return False
        mode = stat.S_IMODE(st.st_mode)
        if stat.S_ISLNK(st.st_mode):
            out[sp] = [sp, "link", mode, 0, os.readlink(hp)]
        elif stat.S_ISDIR(st.st_mode):
            out[sp] = [sp, "dir", mode, 0, ""]
            return True
        elif stat.S_ISREG(st.st_mode):
            h = hashlib.sha256()
            with open(hp, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            out[sp] = [sp, "file", mode, st.st_size, h.hexdigest()]
        return False

    for r in roots:
        hr = seat.host(r)
        if hr is None or not os.path.lexists(hr):
            continue
        if not add(r, hr):
            continue
        for d, dnames, fnames in os.walk(hr):
            sd = r + d[len(hr):]
            keep = []
            for x in sorted(dnames):
                if add(sd + "/" + x, os.path.join(d, x)):
                    keep.append(x)
            dnames[:] = keep
            for x in fnames:
                add(sd + "/" + x, os.path.join(d, x))
    return [out[p] for p in sorted(out)]


def digest(ents):
    """carry.manifest_digest: sha256 over the canonical JSON (RFC 8785 for these values: strings and integers)."""
    body = json.dumps({"format": FORMAT, "entries": ents}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest()


def pack(seat, out_dir):
    """Each declared root as `docker cp <root> -` packs it, into out_dir/<i>.tar; -> [[root, file]]."""
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    done = []
    for i, r in enumerate(seat.include):
        hr = seat.host(r)
        if hr is None or not os.path.lexists(hr):
            continue
        name = "%d.tar" % i
        with tarfile.open(os.path.join(out_dir, name), "w", format=tarfile.PAX_FORMAT) as tf:
            tf.add(hr, arcname=os.path.basename(r.rstrip("/")) or "root", recursive=True)
        done.append([r, name])
    with open(os.path.join(out_dir, "roots.json"), "w") as f:
        json.dump(done, f)
    return done
