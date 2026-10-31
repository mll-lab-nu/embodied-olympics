"""A seat of the docker backends (ComposeBackend, HarborBackend) as framework/ckpt/snap.py reads it.

Everything runs as one `docker exec` per poll at the lowest CPU priority (nice 19; the copy of a snapshot's new files
also at idle I/O priority when the seat image has ionice): the processes (/proc: pid, stat, command line) and the
listing of the watched roots (find: path, size, mtime, mode, access time; the caches, the harness's state and the
Entry's credential and reinstallable paths pruned, never read). Contents are read only for files that changed since the
last snapshot, with GNU tar's --atime-preserve=system when the seat's tar has it (the access times stay the programs'
read evidence: keeps_atime). Nothing is written into the seat.
"""
from __future__ import annotations

import shlex
import subprocess
import tarfile

from . import snap

SCAN = r"""me=$$
printf 'M\t%s\n' "$me"
for d in /proc/[0-9]*; do
  pid=${d#/proc/}; [ "$pid" = "$me" ] && continue
  st=$(cat "$d/stat" 2>/dev/null) || continue
  cl=$(tr '\0' '\037' < "$d/cmdline" 2>/dev/null | head -c 4000)
  [ -n "$cl" ] || continue
  nu=$(awk '/^NSpid:/{n=$NF} /^Uid:/{u=$2} END{print n ":" u}' "$d/status" 2>/dev/null)
  printf 'P\t%s\t%s\t%s\t%s\n' "$pid" "$nu" "$cl" "$st"
done
"""

OPENED = r"""for pid in "$@"; do
  for f in /proc/$pid/fd/*; do
    t=$(readlink "$f" 2>/dev/null) || continue
    case "$t" in /*) ;; *) continue ;; esac
    fl=$(awk '/^flags/{print $2}' "/proc/$pid/fdinfo/${f##*/}" 2>/dev/null)
    [ -n "$fl" ] || continue
    if [ $((0$fl & 3)) -ne 0 ]; then printf 'W\t%s\t%s\n' "$pid" "$t"; else printf 'R\t%s\t%s\n' "$pid" "$t"; fi
  done
done
"""
TAR_NOATIME = "tar --atime-preserve=system --null -T /dev/null -cf - >/dev/null 2>&1 && echo yes"

DETAIL = r"""for pid in "$@"; do
  d=/proc/$pid; [ -d "$d" ] || continue
  printf 'C\t%s\t%s\n' "$pid" "$(readlink "$d/cwd" 2>/dev/null)"
  printf 'E\t%s\t%s\n' "$pid" "$(tr '\0' '\037' < "$d/environ" 2>/dev/null | tr '\n' ' ' | head -c 20000)"
  for f in "$d"/fd/*; do t=$(readlink "$f" 2>/dev/null) && printf 'F\t%s\t%s\n' "$pid" "$t"; done
done
"""


def _q(x: str) -> str:
    return shlex.quote(x)


class DockerReader:
    """cid: the seat container; rules: snap.Rules (its roots are the seat paths watched)."""

    def __init__(self, cid: str, rules: snap.Rules, timeout: float = 60.0):
        self.cid, self.rules, self.timeout = cid, rules, timeout
        self.atimes: dict = {}
        self._noatime = None                # the seat's tar keeps access times (probed once)
        prune = [f"-name {_q(n)}" for n in snap.PRUNE]
        for p in rules.prune_paths():
            p = p.rstrip("/")
            prune += [f"-path {_q(p)}"]
        for m in rules.markers:              # the whole pattern quoted: find matches it, the seat's shell never globs it
            if rules.home:                   # (an unquoted `*` expanded to a harness's two /tmp/<marker>-* entries, find
                prune.append(f"-path {_q(rules.home + '/.' + m + '*')}")   # failed and every listing came back empty)
            prune += [f"-path {_q('/tmp/' + m + '*')}", f"-path {_q('/tmp/.' + m + '*')}"]
        roots = " ".join(_q(r) for r in rules.roots)
        self.find = (f"find {roots} \\( {' -o '.join(prune)} \\) -prune -o -type f "
                     f"-printf 'F\\t%p\\t%s\\t%T@\\t%m\\t%A@\\n' -o -type l -printf 'L\\t%p\\t%l\\n' 2>/dev/null")
        self.pkgs = (f"find {roots} -maxdepth 8 \\( -name node_modules -o -name .git -o -name __pycache__ \\) -prune "
                     f"-o -type d \\( -name site-packages -o -name dist-packages \\) -print -prune 2>/dev/null | "
                     f"while read -r d; do ls \"$d\"; done 2>/dev/null")

    def _exec(self, script: str, args=(), stdin: bytes | None = None, timeout: float | None = None, user="0"):
        argv = ["docker", "exec", "-u", str(user)] + (["-i"] if stdin is not None else []) + \
            [self.cid, "nice", "-n", "19", "sh", "-c", script, "sh"] + list(args)
        r = subprocess.run(argv, input=stdin, capture_output=True, timeout=timeout or self.timeout)
        return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")

    def alive(self) -> bool:
        r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", self.cid], capture_output=True,
                           timeout=30)
        return r.returncode == 0 and r.stdout.decode().strip() == "true"

    def scan(self):
        rc, out, err = self._exec(SCAN + self.find + "\nprintf 'X\\t%s\\n' \"$?\"")
        if rc != 0 and not out:
            if not self.alive():
                return None
            raise RuntimeError(f"scan: rc {rc}: {err[-200:]}")
        me, procs, listing, atimes, find_rc = None, [], {}, {}, None
        for line in out.splitlines():
            f = line.split("\t")
            if f[0] == "X" and len(f) == 2:
                find_rc = int(f[1]) if f[1].isdigit() else -1
                continue
            if f[0] == "M" and len(f) == 2:
                me = f[1]
            elif f[0] == "P" and len(f) >= 5:
                try:
                    ppid, start = snap._stat_fields("\t".join(f[4:]))
                    pid = int(f[1])
                except (ValueError, IndexError):
                    continue
                if str(ppid) == me:                  # this scan's own children
                    continue
                ns, _, uid = f[2].partition(":")
                procs.append({"pid": pid, "nspid": int(ns) if ns.isdigit() else pid, "ppid": ppid,
                              "start": start, "uid": int(uid) if uid.isdigit() else None,
                              "args": [a[:400] for a in f[3].split("\x1f") if a][:64]})
            elif f[0] == "F" and len(f) in (5, 6):
                try:
                    listing[f[1]] = (int(f[2]), f[3], int(f[4], 8), None)
                except ValueError:
                    continue
                if len(f) == 6:
                    atimes[f[1]] = f[5]
            elif f[0] == "L" and len(f) == 3:
                listing[f[1]] = (0, "", 0o777, f[2])
        if not listing and procs and find_rc != 0:
            # the processes answered but the listing did not: a failed find (its stderr is not kept), never an
            # empty seat; raised so that poll() logs it and takes no snapshot of a seat without files
            raise RuntimeError(f"scan: the file listing failed (find exit {find_rc}, no file listed, "
                               f"{len(procs)} processes)")
        self.uids = {p["pid"]: p.get("uid") for p in procs}
        self.atimes = atimes
        return listing, procs

    @property
    def keeps_atime(self) -> bool:
        """The seat's tar reads with O_NOATIME (GNU tar --atime-preserve=system; as root: CAP_FOWNER)."""
        if self._noatime is None:
            try:
                self._noatime = self._exec(TAR_NOATIME, timeout=30)[1].strip() == "yes"
            except Exception:  # noqa: BLE001
                return False
        return self._noatime

    def read(self, paths):
        """[(seat path, file object)] of the files (one tar stream out of the seat, idle I/O priority)."""
        if not paths:
            return
        tar = "tar --atime-preserve=system" if self.keeps_atime else "tar"
        script = (f"if command -v ionice >/dev/null 2>&1; then exec ionice -c3 {tar} --null -T - -cf - 2>/dev/null; "
                  f"else exec {tar} --null -T - -cf - 2>/dev/null; fi")
        argv = ["docker", "exec", "-i", "-u", "0", self.cid, "nice", "-n", "19", "sh", "-c", script]
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            p.stdin.write(b"\0".join(x.encode() for x in paths) + b"\0")
            p.stdin.close()
            with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        yield "/" + m.name.lstrip("/"), fobj
        except tarfile.TarError:
            return
        finally:
            try:
                p.kill()
            except OSError:
                pass
            p.wait(timeout=60)

    def detail(self, pids):
        if not pids:
            return {}
        by_uid: dict = {}                   # a process's cwd, environment and files: read as its own user (root in
        for x in pids:                      # the seat has no CAP_SYS_PTRACE over another user's processes)
            by_uid.setdefault(getattr(self, "uids", {}).get(x) or 0, []).append(int(x))
        out = ""
        for uid, group in by_uid.items():
            out += self._exec(DETAIL, [str(x) for x in group], user=uid)[1]
        res: dict = {}
        for line in out.splitlines():
            f = line.split("\t", 2)
            if len(f) != 3 or not f[1].isdigit():
                continue
            d = res.setdefault(int(f[1]), {"fds": []})
            if f[0] == "C":
                d["cwd"] = f[2]
            elif f[0] == "E":
                env = {}
                for kv in f[2].split("\x1f"):
                    k, _, v = kv.partition("=")
                    if k:
                        env[k] = v
                d["env"] = env
            elif f[0] == "F" and f[2].startswith("/") and not f[2].startswith(("/dev/", "/proc/", "/sys/")):
                d["fds"].append(f[2])
        for d in res.values():
            d["fds"] = sorted(set(d["fds"]))
        return res

    def opened(self, procs):
        """{"w": seat paths the program processes hold open for writing, "r": {pid: seat paths open for reading}}
        (read as each process's own user)."""
        by_uid: dict = {}
        for p in procs:
            by_uid.setdefault(getattr(self, "uids", {}).get(p["pid"]) or 0, []).append(str(int(p["pid"])))
        w, r = set(), {}
        for uid, group in by_uid.items():
            for line in self._exec(OPENED, group, user=uid)[1].splitlines():
                f = line.split("\t", 2)
                if len(f) != 3 or not f[1].isdigit():
                    continue
                if f[0] == "W":
                    w.add(f[2])
                elif f[0] == "R":
                    r.setdefault(int(f[1]), set()).add(f[2])
        return {"w": w, "r": r}

    def writers(self, procs):
        """Seat paths the program processes hold open for writing."""
        return self.opened(procs)["w"]

    def packages(self):
        rc, out, _ = self._exec(self.pkgs)
        got = set()
        for name in out.split():
            if name.endswith((".dist-info", ".egg-info")):
                n, _, v = name.rsplit(".", 1)[0].partition("-")
                got.add(f"{n}=={v}" if v else n)
        return sorted(got)


def world_steps(cid: str):
    """The world's step now: final.json `steps` (read by the docker daemon, `docker cp`: nothing runs in the world)."""
    r = subprocess.run(["docker", "cp", f"{cid}:/data/final.json", "-"], capture_output=True, timeout=30)
    if r.returncode != 0:
        return None
    import io  # noqa: PLC0415
    import json  # noqa: PLC0415
    try:
        with tarfile.open(fileobj=io.BytesIO(r.stdout)) as tf:
            m = next((m for m in tf.getmembers() if m.isfile()), None)
            d = json.loads(tf.extractfile(m).read()) if m else {}
    except (tarfile.TarError, ValueError):
        return None
    s = d.get("steps") if isinstance(d, dict) else None
    return int(s) if isinstance(s, (int, float)) and not isinstance(s, bool) else None


def gpu_meter(out_dir, seat_cids: dict, log=None):
    """The seats' GPU usage sampler (framework/ckpt/gpu.py), not started: seat_cids {seat: [container id, ...]} (the
    seat container and its sidecars). A seat's processes are those in its containers' cgroups; a seat whose container
    is not in this host's /proc (a remote docker daemon) is not sampled, and its record says why."""
    from . import gpu  # noqa: PLC0415
    import json  # noqa: PLC0415
    full, assigned, off = {}, {}, {}
    for s, cids in seat_cids.items():
        cids = [c for c in cids if c]
        r = subprocess.run(["docker", "inspect", *cids], capture_output=True, text=True, timeout=60) if cids else None
        try:
            cs = json.loads(r.stdout) if r is not None and r.returncode == 0 else []
        except ValueError:
            cs = []
        full[s] = [c.get("Id") for c in cs if c.get("Id")]
        devs = [x for c in cs for d in ((c.get("HostConfig") or {}).get("DeviceRequests") or [])
                if "gpu" in json.dumps(d).lower() for x in (d.get("DeviceIDs") or (["all"] if d.get("Count") else []))]
        assigned[s] = sorted(set(devs)) or None
        main = next((c for c in cs if (c.get("State") or {}).get("Pid")), None)
        if not cs:
            off[s] = "the seat's containers could not be inspected"
        elif main is not None and not gpu.container_visible(main["Id"], main["State"]["Pid"]):
            off[s] = "the seat's container processes are not in this host's /proc (another docker host or PID " \
                     "namespace): its GPU processes cannot be attributed"
    m = gpu.Meter(str(out_dir), list(seat_cids), gpu.cgroup_owner(full), assigned=assigned, log=log)
    m.off_seats.update(off)
    return m


def start_watcher(plan, seat_cids: dict, homes: dict, images: dict, world_cid=None, log=None, gpu_cids=None):
    """The docker backends' controller snapshots of a Run (framework.ckpt.Watcher), started; None when off.
    seat_cids {seat: container id}, homes {seat: the seat user's home}, images {seat: the seat image's identity};
    gpu_cids {seat: [container id]}: the containers whose GPU processes are the seat's (default: its seat container)."""
    from . import Watcher, rules_for  # noqa: PLC0415
    cfg = getattr(plan, "controllers", None)
    if not cfg:
        return None
    seats = {}
    for s, cid in seat_cids.items():
        if not cid:
            continue
        rules = rules_for(cfg, (plan.snapshot_paths or {}).get(s), homes.get(s) or "/root")
        seats[s] = (DockerReader(cid, rules), rules, images.get(s))
    clock = (lambda: world_steps(world_cid)) if world_cid else None
    meter = None
    try:                                            # the seats' measured GPU use next to the snapshots (gpu.py)
        meter = gpu_meter(plan.run_dir / "controllers", gpu_cids or {s: [c] for s, c in seat_cids.items() if c},
                          log=log)
    except Exception as e:  # noqa: BLE001  (a diagnostic: never in the match's way)
        (log or print)(f"gpu usage sampler off: {type(e).__name__}: {e}")
    return Watcher(plan.run_dir, cfg, seats, clock=clock, log=log, gpu=meter).start()
