"""The team workspace (core 0.5.30, TEAMHSL, Chi 11-04; review windows core 0.5.33, Chi 11-05): in a format with
more than one seat per side, the seats of a side share one workspace while the world stands still (the preparation and
every review window), and each seat keeps its own read-only copy while the world runs.

Layout (the generator's compose, sport.toml [team_space]): every seat mounts its OWN volume at the task's path (e.g.
/team); the world mounts all of them under RO_TEAM_SPACE (one folder per seat: <root>/<seat>). The world never
shares a file between two seats' mounts: it copies.

    preparation   a sync thread in the world copies every change of one seat's copy to its teammates' copies (one
                  pass every PERIOD_S; per path the newest change wins, a deletion is a change, a change wins over a
                  deletion; regular files, folders and symlinks, a symlink copied as a link and never followed; a file
                  is written to a temporary name and renamed, so a reader sees the old or the new file). The other
                  side's copies never.
    kick-off      Service.mark_match_start (the first run) stops the sync at once (a copy under way is abandoned: the
                  old file stays). Each seat's copy is then made read-only (files and folders lose their write bits;
                  where the world may, they are given to root), and a manifest of every copy (path, size, sha256) is
                  written to <data>/team_space.json (information: whether the copies were identical when the sync
                  stopped).
    play          the copies are each seat's own: nothing is synced, nothing is shared (no common file, folder or
                  lock), so the team channel is the teammates' only link.
    review window when the world freezes for a review (open_window; realtime: a unit ended, e.g. a goal or half time),
                  every copy of the side is given back to the seats' user and made writable, and the sync runs again
                  by the preparation's rules from where it stopped (whatever differs from the last pass, in any copy,
                  is a change).
    resume        when the world runs again (freeze, as at the kick-off): the sync stops at once (a copy under way is
                  abandoned), the copies are read-only again and a new manifest is written (team_space.json `freezes`:
                  one row per stop; `windows`: one row per review window). The match's end stops it for good (end).

Every path is opened relative to the copy's root folder with O_NOFOLLOW (dir_fd walks): a symlink a seat plants is
copied as a symlink and never resolved in the world's file system. Standard library only; it names no sport."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
import time
from pathlib import Path

PERIOD_S = 1.0                     # one sync pass per second
CHUNK = 8 << 20                    # copy in 8 MiB pieces (the freeze is checked between pieces)
STATUS_DIR = ".teamspace"          # a seat's own status folder inside its copy (never synced)
TMP_PREFIX = ".ts-tmp-"            # the sync's temporary files (never synced)
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


class _Abort(Exception):
    pass


def _skip(rel: str) -> bool:
    return rel.split("/", 1)[0] == STATUS_DIR or os.path.basename(rel).startswith(TMP_PREFIX)


def _entry(fd: int, name: str):
    """(kind "f" | "d" | "l", size, mtime_ns, link target) of name in folder fd, never following it; None if gone."""
    try:
        st = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISLNK(st.st_mode):
            return ("l", 0, st.st_mtime_ns, os.readlink(name, dir_fd=fd))
        if stat.S_ISDIR(st.st_mode):
            return ("d", 0, 0, None)
        if stat.S_ISREG(st.st_mode):
            return ("f", st.st_size, st.st_mtime_ns, None)
    except OSError:
        pass
    return None


def _scan(root_fd: int) -> dict:
    """{rel: entry} of a copy (folders included), never following a symlink."""
    out: dict = {}

    def walk(fd: int, prefix: str):
        try:
            names = os.listdir(fd)
        except OSError:
            return
        for name in names:
            rel = prefix + name
            if _skip(rel):
                continue
            e = _entry(fd, name)
            if e is None:
                continue
            out[rel] = e
            if e[0] == "d":
                try:
                    sub = os.open(name, DIR_FLAGS, dir_fd=fd)
                except OSError:
                    continue
                try:
                    walk(sub, rel + "/")
                finally:
                    os.close(sub)
    walk(root_fd, "")
    return out


def _open_parent(root_fd: int, rel: str, create: bool, own=None) -> tuple[int, str]:
    """(an fd of rel's parent folder, rel's last name), every folder opened with O_NOFOLLOW from the root; `create`:
    make missing folders (`own(fd, name)` gives each new one to the seats' user). The caller closes the fd."""
    parts = rel.split("/")
    fd = os.dup(root_fd)
    try:
        for p in parts[:-1]:
            if create:
                try:
                    os.mkdir(p, 0o777, dir_fd=fd)
                    if own:
                        own(fd, p)
                except FileExistsError:
                    pass
            nfd = os.open(p, DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = nfd
    except BaseException:
        os.close(fd)
        raise
    return fd, parts[-1]


def _remove_at(fd: int, name: str) -> None:
    e = _entry(fd, name)
    if e is None:
        return
    if e[0] == "d":
        try:
            sub = os.open(name, DIR_FLAGS, dir_fd=fd)
        except OSError:
            return
        try:
            for n in os.listdir(sub):
                _remove_at(sub, n)
        finally:
            os.close(sub)
        try:
            os.rmdir(name, dir_fd=fd)
        except OSError:
            pass
    else:
        try:
            os.unlink(name, dir_fd=fd)
        except OSError:
            pass


def _remove(root_fd: int, rel: str) -> None:
    try:
        fd, name = _open_parent(root_fd, rel, False)
    except OSError:
        return
    try:
        _remove_at(fd, name)
    finally:
        os.close(fd)


class TeamSpace:
    """The sync of each side's seat copies (see the module text). `root`: RO_TEAM_SPACE (<root>/<seat>/ per seat);
    `sides`: {side: [seats]} (only sides with more than one seat are synced); `uid`: the seats' user (the copies a
    sync writes are given to it so that a teammate may change them; -1: leave the world's); `log(name, **fields)`:
    the caller's diagnostic rows (it takes its own lock).

    The caller (the world, under its lock) only moves flags: freeze() stops the sync (kick-off, resume, end),
    open_window() starts it again (a review window), end() stops it for good. The thread does the file work in
    order: it seals every stop (read-only, manifest) before it reopens the copies for a later window, and a pass
    started before a change of state is abandoned at its next check (the epoch)."""

    def __init__(self, root, sides: dict, data=None, uid: int = -1, period_s: float = PERIOD_S, log=None):
        self.root = Path(root)
        self.sides = {s: list(v) for s, v in sides.items() if len(v) > 1}
        self.data = Path(data) if data else None
        self.uid = int(uid)
        self.period_s = float(period_s)
        self.log = log or (lambda *a, **k: None)
        self.frozen = threading.Event()           # set: no sync (the world runs, or the match is over)
        self.wake = threading.Event()             # a change of state for the thread
        self.lock = threading.Lock()              # one pass / seal / reopen at a time (the thread, a test's sync_once)
        self.mu = threading.Lock()                # the state below (freeze / open_window run under the world lock)
        self.epoch = 0                            # every freeze and open_window: a pass of an older epoch stops
        self.pass_epoch = 0
        self.closes = self.sealed = 0             # the sync's stops (kick-off, each window's end, the end) / sealed
        self.opens = self.unsealed = 0            # the review windows opened / whose copies were made writable
        self.close_why: list = []                 # per stop: (kick_off | resume | end, the window it closed or why)
        self.stopped = False                      # the match is over: the thread ends once every stop is sealed
        self.windows: list = []                   # one row per review window (team_space.json `windows`)
        self.freezes: list = []                   # one row per seal (team_space.json `freezes`)
        self.hashes: dict = {}                    # seat -> {rel: ((ino, size, mtime_ns), sha256)}: the manifests' cache
        self.known: dict = {}                     # seat -> {rel: the entry the last pass left there}
        self.stats = {"passes": 0, "copied": 0, "deleted": 0, "bytes": 0, "errors": 0, "conflicts": 0}
        self.thread = None
        self.result: dict | None = None
        self.released = False

    # ------------------------------------------------------------------ lifecycle
    def prepare(self) -> "TeamSpace":
        for seats in self.sides.values():
            for s in seats:
                d = self.root / s
                d.mkdir(parents=True, exist_ok=True)
                try:                               # every seat's user may write its copy during the preparation
                    os.chmod(d, 0o777)
                    if self.uid >= 0 and os.geteuid() == 0:
                        os.chown(d, self.uid, self.uid)
                except OSError:
                    pass
                self.known[s] = {}
                self._status(s, "preparation")
        return self

    def start(self) -> "TeamSpace":
        self.prepare()
        self.thread = threading.Thread(target=self._loop, name="teamspace", daemon=True)
        self.thread.start()
        return self

    def freeze(self) -> None:
        """When the world runs (the kick-off; core 0.5.33: every resume after a review window) or the match ends: stop
        the sync now (the caller may hold the world lock: this only sets flags); the thread then makes the copies
        read-only and writes the manifest (seal). Nothing while the sync is stopped already."""
        with self.mu:
            if self.frozen.is_set():
                return
            self.frozen.set()
            self.epoch += 1
            self.closes += 1
            why = "end" if self.stopped else "kick_off" if self.closes == 1 else "resume"
            open_w = self.windows[-1] if self.windows and self.windows[-1]["closed_at"] is None else None
            self.close_why.append((why, open_w["label"] if open_w else why))
            if open_w is not None:
                w = self.windows[-1]
                w["closed_at"] = round(time.time(), 3)
                base = w["open_stats"]
                w.update({k: self.stats[k] - base[k] for k in ("passes", "copied", "deleted", "bytes")})
        self.wake.set()

    def open_window(self, label: str) -> bool:
        """When the world freezes for a review (core 0.5.33, Chi 11-05): the copies are made writable again and the
        sync runs by the preparation's rules until the next freeze. Nothing before the kick-off (the preparation's
        sync still runs) nor after the end. The caller may hold the world lock: this only sets flags. True when a
        window opened."""
        with self.mu:
            if self.stopped or self.closes == 0 or not self.frozen.is_set():
                return False
            self.epoch += 1
            self.opens += 1
            self.windows.append({"label": str(label), "opened_at": round(time.time(), 3), "closed_at": None,
                                 "open_stats": dict(self.stats)})     # the totals at the open (= at the last stop's
            #                                                           seal: nothing is copied while the world runs)
            self.frozen.clear()
        self.wake.set()
        self.log("team_space_open", label=str(label))
        return True

    def end(self) -> None:
        """The match is over: the sync stops for good (an open window is closed and sealed); the thread then ends."""
        with self.mu:
            self.stopped = True
        self.freeze()
        self.wake.set()

    def done(self) -> bool:
        """The match is over and every stop is sealed (the copies can be released)."""
        with self.mu:
            return self.stopped and self.sealed >= self.closes

    def wait(self, timeout: float | None = None) -> dict | None:
        """Until every stop so far is sealed (or the timeout); the last seal's result."""
        end = None if timeout is None else time.monotonic() + timeout
        while self.thread is not None and self.thread.is_alive():
            with self.mu:
                if self.sealed >= self.closes:
                    break
            if end is not None and time.monotonic() >= end:
                break
            time.sleep(0.02)
        return self.result

    def _loop(self):
        while True:
            t = time.monotonic()
            self.wake.clear()
            try:
                self.sync_once()
            except Exception as exc:  # noqa: BLE001
                self.stats["errors"] += 1
                self.log("team_space_error", error=str(exc)[:200])
            if self.done():                        # the match is over and sealed: removable again (non-root)
                self.release()
                return
            if self.frozen.is_set():
                self.wake.wait(1.0)
            else:
                self.wake.wait(max(0.05, self.period_s - (time.monotonic() - t)))

    # ------------------------------------------------------------------ one pass
    def sync_once(self) -> None:
        """One step (the thread's, or a test's): seal the copies after a stop not sealed yet, make them writable for a
        window not opened yet, then one pass over every side while the sync is on."""
        with self.lock:
            self._settle()
            with self.mu:
                if self.frozen.is_set():           # while the world runs nothing is synced
                    return
                self.pass_epoch = self.epoch
            try:
                for seats in self.sides.values():
                    self._sync_side(seats)
            except _Abort:                         # the sync stopped (or a window opened again) during the pass
                return
            self.stats["passes"] += 1

    def _settle(self) -> None:
        """With self.lock: the file work of the state changes since the last step, in order."""
        with self.mu:
            closes, opens, frozen = self.closes, self.opens, self.frozen.is_set()
            why, after = self.close_why[-1] if self.close_why else ("kick_off", "kick_off")
        if self.sealed < closes:
            try:
                self.result = self._seal(why, after)
            except Exception as exc:  # noqa: BLE001
                self.result = {"error": str(exc)[:300]}
                self.log("team_space_error", where="seal", error=str(exc)[:200])
            with self.mu:
                self.sealed = closes
        if not frozen and self.unsealed < opens:
            self._unseal()
            self.unsealed = opens

    def _check(self):
        if self.frozen.is_set() or self.epoch != self.pass_epoch:
            raise _Abort()

    def _sync_side(self, seats: list) -> None:
        fds = {}
        try:
            for s in seats:
                fds[s] = os.open(self.root / s, os.O_RDONLY | os.O_DIRECTORY)
            cur = {s: _scan(fds[s]) for s in seats}
            paths = sorted(set().union(*[set(c) | set(self.known[s]) for s, c in cur.items()]))
            gone: set = set()                      # folders removed in this pass (their contents follow)
            for rel in paths:
                self._check()
                if any(rel.startswith(g + "/") for g in gone):
                    for s in seats:
                        self.known[s].pop(rel, None)
                    continue
                changed = [s for s in seats if cur[s].get(rel) != self.known[s].get(rel)]
                if not changed:
                    continue
                live = [s for s in changed if rel in cur[s]]
                if not live:                           # deleted in every seat that changed it: delete everywhere
                    for s in seats:
                        if rel in cur[s]:
                            _remove(fds[s], rel)
                            self.stats["deleted"] += 1
                        cur[s].pop(rel, None)
                        self.known[s].pop(rel, None)
                    gone.add(rel)
                    continue
                if len(live) > 1 and len({cur[s][rel] for s in live}) > 1:
                    self.stats["conflicts"] += 1
                src = max(live, key=lambda s: (cur[s][rel][2], -seats.index(s)))
                want = cur[src][rel]
                for s in seats:
                    if s == src or _same(cur[s].get(rel), want):
                        continue
                    if want[0] == "d":
                        if rel in cur[s]:
                            _remove(fds[s], rel)
                        self._mkdir(fds[s], rel)
                    else:
                        self._copy(fds[src], fds[s], rel, want)
                    cur[s][rel] = _entry_rel(fds[s], rel)
                for s in seats:
                    if cur[s].get(rel) is None:
                        cur[s].pop(rel, None)
                        self.known[s].pop(rel, None)
                    else:
                        self.known[s][rel] = cur[s][rel]
        finally:
            for fd in fds.values():
                os.close(fd)

    def _own(self, fd: int, name: str) -> None:
        if self.uid >= 0 and os.geteuid() == 0:
            try:
                os.chown(name, self.uid, self.uid, dir_fd=fd, follow_symlinks=False)
            except OSError:
                pass

    def _mkdir(self, root_fd: int, rel: str) -> None:
        fd, name = _open_parent(root_fd, rel, True, self._own)
        try:
            try:
                os.mkdir(name, 0o777, dir_fd=fd)
                self._own(fd, name)
            except FileExistsError:
                pass
        finally:
            os.close(fd)

    def _copy(self, src_root: int, dst_root: int, rel: str, want: tuple) -> bool:
        """Copy one file or symlink from a seat's copy to a teammate's (a temporary name, then a rename)."""
        try:
            sfd, name = _open_parent(src_root, rel, False)
        except OSError:
            return False
        try:
            dfd, _ = _open_parent(dst_root, rel, True, self._own)
        except OSError as exc:
            os.close(sfd)
            self.stats["errors"] += 1
            self.log("team_space_error", path=rel, error=str(exc)[:200])
            return False
        tmp = f"{TMP_PREFIX}{os.getpid()}-{threading.get_ident()}"
        try:
            old = _entry(dfd, name)
            if old is not None and old[0] == "d":
                _remove_at(dfd, name)
            if want[0] == "l":
                os.symlink(want[3], tmp, dir_fd=dfd)
            else:
                ifd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=sfd)
                try:
                    ofd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o666, dir_fd=dfd)
                    try:
                        n = 0
                        while True:
                            self._check()
                            buf = os.read(ifd, CHUNK)
                            if not buf:
                                break
                            os.write(ofd, buf)
                            n += len(buf)
                        os.fchmod(ofd, (os.fstat(ifd).st_mode & 0o777) | 0o600)
                        os.utime(ofd, ns=(want[2], want[2]))
                    finally:
                        os.close(ofd)
                finally:
                    os.close(ifd)
                self.stats["bytes"] += n
            self._own(dfd, tmp)
            os.rename(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
            if want[0] == "l":
                try:
                    os.utime(name, ns=(want[2], want[2]), dir_fd=dfd, follow_symlinks=False)
                except (OSError, NotImplementedError):
                    pass
            self.stats["copied"] += 1
            return True
        except _Abort:
            _unlink_quiet(dfd, tmp)
            raise
        except OSError as exc:
            self.stats["errors"] += 1
            self.log("team_space_error", path=rel, error=str(exc)[:200])
            _unlink_quiet(dfd, tmp)
            return False
        finally:
            os.close(sfd)
            os.close(dfd)

    # ------------------------------------------------------------------ a stop (kick-off, resume, end)
    def _seal(self, why: str, after: str) -> dict:
        """With self.lock, after a freeze: every copy read-only first (so the gap after the world starts stays short),
        then its manifest (the cache spares a file unchanged since the last stop) and the status files;
        <data>/team_space.json. Stops not sealed yet are sealed once, as the last of them (`why`, `after`: the
        window it closed)."""
        at = round(time.time(), 3)
        label = after
        out = {"at": at, "why": why, "stats": dict(self.stats), "sides": {}}
        for side, seats in self.sides.items():
            for s in seats:
                self._status(s, "play")
                _read_only(self.root / s)
            man = {s: _manifest(self.root / s, self.hashes.setdefault(s, {})) for s in seats}
            digests = {s: m["digest"] for s, m in man.items()}
            out["sides"][side] = {"seats": man, "identical": len(set(digests.values())) == 1}
        row = {"at": at, "why": why, "after": label, "stats": dict(self.stats),
               "identical": {side: v["identical"] for side, v in out["sides"].items()},
               "files": {s: m["files"] for v in out["sides"].values() for s, m in v["seats"].items()},
               "bytes": {s: m["bytes"] for v in out["sides"].values() for s, m in v["seats"].items()}}
        self.freezes.append(row)
        out["frozen_at"] = self.freezes[0]["at"]           # the kick-off's (or the end's, without a kick-off)
        if self.data is not None:
            with self.mu:
                windows = [dict(w) for w in self.windows]
            try:
                (self.data / "team_space.json").write_text(json.dumps(
                    {**out, "freezes": self.freezes, "windows": windows}, indent=1, sort_keys=True))
            except OSError:
                pass
        self.log("team_space_frozen", why=why, after=label, stats=dict(self.stats),
                 sides={side: {"identical": v["identical"],
                               "files": {s: m["files"] for s, m in v["seats"].items()},
                               "bytes": {s: m["bytes"] for s, m in v["seats"].items()}}
                        for side, v in out["sides"].items()})
        return out

    def seal(self) -> dict:
        """A stop's seal now (tests; the thread seals by itself): freeze first."""
        self.freeze()
        with self.lock:
            self._settle()
        return self.result

    def _unseal(self) -> None:
        """With self.lock, when a review window opens: every copy of the synced sides back to the seats' user and
        writable, as in the preparation; the status files say so."""
        for seats in self.sides.values():
            for s in seats:
                _writable(self.root / s, self.uid)
                self._status(s, "review")

    def release(self) -> None:
        """After the match (the world's final write once it is over): where the world is not root (a container runtime
        that runs every container as the same user, e.g. apptainer), give the folders their owner's write bit back so
        that the runner can remove the run's directory; the copies stay as they were otherwise. Root: nothing (the
        runtime removes its volumes)."""
        if os.geteuid() == 0 or self.released:
            return
        self.released = True
        for seats in self.sides.values():
            for s in seats:
                for dirpath, dirnames, _ in os.walk(self.root / s, followlinks=False):
                    for p in [dirpath] + [os.path.join(dirpath, n) for n in dirnames]:
                        try:
                            if not os.path.islink(p):
                                os.chmod(p, (os.lstat(p).st_mode & 0o777) | 0o700)
                        except OSError:
                            pass

    def _status(self, seat: str, phase: str) -> None:
        """<copy>/.teamspace/status.json: what the copy is now (information for the seat; never synced). `phase`:
        preparation, review or play."""
        d = self.root / seat / STATUS_DIR
        try:
            d.mkdir(exist_ok=True)
            txt = {"preparation": "shared with your teammates' copies (synced about every second) until the match "
                                  "starts, and again in every review window",
                   "review": "shared with your teammates' copies (synced about every second) until the world runs "
                             "again",
                   "play": "your own copy, read-only while the world runs; nothing is shared with your teammates "
                           "until the next review window"}[phase]
            if phase != "play":
                os.chmod(d, 0o755)
            tmp = d / f"{TMP_PREFIX}status"            # a new file renamed over the old (read-only after a stop)
            tmp.write_text(json.dumps({"phase": phase, "copy": txt, "at": round(time.time(), 3)}) + "\n")
            os.replace(tmp, d / "status.json")
        except OSError:
            pass


def _same(a, b) -> bool:
    """The same content as far as the sync can tell: kind, size, mtime and link target (folders: kind only)."""
    if a is None or b is None:
        return a is b
    return a[0] == b[0] == "d" or a == b


def _entry_rel(root_fd: int, rel: str):
    try:
        fd, name = _open_parent(root_fd, rel, False)
    except OSError:
        return None
    try:
        return _entry(fd, name)
    finally:
        os.close(fd)


def _unlink_quiet(fd: int, name: str) -> None:
    try:
        os.unlink(name, dir_fd=fd)
    except OSError:
        pass


def _manifest(d: Path, cache: dict | None = None) -> dict:
    """{files, bytes, digest, entries: {rel: sha256 | "link:<target>" | "dir"}} of a copy (no symlink followed).
    `cache` ({rel: ((ino, size, mtime_ns), sha256)}, kept by the caller between stops): a file whose inode, size and
    mtime are unchanged is not read again (the manifest is information only)."""
    entries, total = {}, 0
    try:
        fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return {"files": 0, "bytes": 0, "digest": None, "entries": {}}
    try:
        for rel, (kind, size, _mt, target) in sorted(_scan(fd).items()):
            if kind == "d":
                entries[rel] = "dir"
                continue
            if kind == "l":
                entries[rel] = f"link:{target}"
                continue
            try:
                pfd, name = _open_parent(fd, rel, False)
                try:
                    ifd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=pfd)
                finally:
                    os.close(pfd)
                try:
                    st = os.fstat(ifd)
                    key = (st.st_ino, st.st_size, st.st_mtime_ns)
                    hit = cache.get(rel) if cache is not None else None
                    if hit is not None and hit[0] == key:
                        entries[rel] = hit[1]
                    else:
                        h = hashlib.sha256()
                        while True:
                            buf = os.read(ifd, CHUNK)
                            if not buf:
                                break
                            h.update(buf)
                        entries[rel] = h.hexdigest()
                        if cache is not None:
                            cache[rel] = (key, entries[rel])
                finally:
                    os.close(ifd)
                total += size
            except OSError:
                entries[rel] = "unreadable"
    finally:
        os.close(fd)
    if cache is not None:
        for rel in [r for r in cache if r not in entries]:
            del cache[rel]
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return {"files": sum(1 for v in entries.values() if v != "dir"), "bytes": total, "digest": digest,
            "entries": entries}


def _read_only(d: Path) -> None:
    """Every file and folder of a copy without write bits (owned by root where the world may), the copy's root
    included; symlinks untouched. Top-down, the copy's root first (core 0.5.33: it is sealed at every resume): a
    folder is read-only before it is listed, so a seat can neither add an entry the walk would miss nor swap one for
    a symlink under it."""
    root = os.geteuid() == 0

    def lock(p: str, st) -> None:
        if root:
            os.lchown(p, 0, 0)
        os.chmod(p, ((st.st_mode & 0o777) & ~0o222) | (0o555 if stat.S_ISDIR(st.st_mode) else 0o444))

    try:
        lock(str(d), os.lstat(d))
    except OSError:
        pass
    for dirpath, dirnames, filenames in os.walk(d, topdown=True, followlinks=False):
        for n in dirnames + filenames:
            p = os.path.join(dirpath, n)
            try:
                st = os.lstat(p)
                if not stat.S_ISLNK(st.st_mode):
                    lock(p, st)
            except OSError:
                pass


def _writable(d: Path, uid: int) -> None:
    """A review window opens (core 0.5.33): the copy back as in the preparation: files and folders given to the seats'
    user where the world may, files with the owner's write bit, folders rwx for it, the copy's root 0777; symlinks
    untouched; the status folder stays the world's (0755). Bottom-up: a folder is changed only after everything in
    it, so while the walk runs no folder it still has to visit is writable by a seat (a seat cannot swap an entry for
    a symlink under the walk)."""
    give = uid >= 0 and os.geteuid() == 0
    status = os.path.join(str(d), STATUS_DIR)
    for dirpath, dirnames, filenames in os.walk(d, topdown=False, followlinks=False):
        if dirpath == status or dirpath.startswith(status + os.sep):
            continue
        for n in filenames + dirnames:
            p = os.path.join(dirpath, n)
            if p == status:
                try:
                    os.chmod(p, 0o755)
                except OSError:
                    pass
                continue
            try:
                st = os.lstat(p)
                if stat.S_ISLNK(st.st_mode):
                    continue
                if give:
                    os.lchown(p, uid, uid)
                os.chmod(p, (st.st_mode & 0o777) | (0o700 if stat.S_ISDIR(st.st_mode) else 0o200))
            except OSError:
                pass
    try:
        if give:
            os.chown(d, uid, uid)
        os.chmod(d, 0o777)
    except OSError:
        pass


def from_env(cfg, data, root: str | None, uid: str | None, log=None) -> TeamSpace | None:
    """The match's team workspace (Service.__init__): RO_TEAM_SPACE names the root (None/empty: none); the sides with
    more than one seat; RO_TEAM_SPACE_UID the seats' user."""
    if not root:
        return None
    sides = {side: list(cfg.seats_of(side)) for side in cfg.side_list()}
    if not any(len(v) > 1 for v in sides.values()):
        return None
    try:
        u = int(uid) if uid not in (None, "") else -1
    except ValueError:
        u = -1
    return TeamSpace(root, sides, data=data, uid=u, log=log)


__all__ = ["TeamSpace", "PERIOD_S", "STATUS_DIR", "from_env"]
