#!/usr/bin/env python3
"""The controller snapshots of an apptainer match (framework/ckpt/snap.py, copied next to this file as ckpt_snap.py),
taken on the node outside every container: the job controller (jobctl.py) starts it at the lowest CPU and I/O priority
once the steps run, and stops it (SIGTERM: each seat's last snapshot first) before it reclaims the seats.

    ckpt_node.py RUN_DIR            (EO_NT: the node-local directory)

Each seat is read where its writable directories are on the node (job.json `ckpt`: /app, the seat user's home, /tmp ->
RUN_DIR/seats/<S>/..., EO_NT/work/<service>/tmp) and its processes in /proc (the PID namespace of its container,
found by its entry's command line and its own mounts). It writes only RUN_DIR/ckpt/ (no container mounts it): the
seats' index.jsonl and snap_NNN.json, the blobs in RUN_DIR/ckpt/store/; ApptainerBackend.collect copies them back.
It stops on its own once the world's final.json says the match is over (each seat's `end` snapshot). A seat with a
team workspace copy (job.json `ckpt` seat `team`: [seat path, node path]) then gets that copy kept as well
(ckpt_snap.team_copy: RUN_DIR/ckpt/<S>/team_copy.json, the files in the same store).

Next to the snapshots, in a thread of its own, the seats' GPU use (framework/ckpt/gpu.py, copied as ckpt_gpu.py):
every few seconds the processes holding a GPU context on this node, a seat's being those in the PID namespace (or the
process tree) of its containers' entries (the seat container and the sidecars of its step), written to
RUN_DIR/ckpt/<seat>/gpu_usage.jsonl.
Standard library only, Python >= 3.6.
"""
import json
import os
import signal
import sys
import time

R = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
NT = os.environ.get("EO_NT") or ""
sys.path.insert(0, os.path.join(R, "ctl"))
import ckpt_snap as snap  # noqa: E402

PLAN = json.load(open(os.path.join(R, "job.json")))
CK = PLAN.get("ckpt") or {}
OUT = os.path.join(R, "ckpt")
STOP = []


def log(*a):
    sys.stdout.write("%s %s\n" % (time.strftime("%H:%M:%S"), " ".join(str(x) for x in a)))
    sys.stdout.flush()


def expand(p):
    return p.replace("$R", R).replace("$NT", NT)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, IOError, ValueError):
        return None


def world_final():
    return read_json(os.path.join(R, PLAN.get("world_final") or "world_data/final.json")) or {}


def clock():
    s = world_final().get("steps")
    return int(s) if isinstance(s, (int, float)) and not isinstance(s, bool) else None


class SeatProcs(object):
    """The pids of one seat container: its entry (bash /eo/ctl/seat_entry.sh <service> ...) whose own mounts hold this
    Run's seat directory, then every process in that entry's PID namespace (its descendants when the namespace
    cannot be read)."""

    def __init__(self, seat, svc):
        self.seat, self.svc = seat, svc
        self.mark = "/%s/seats/%s/fs/app" % (os.path.basename(R), seat)
        self.anchor = None

    def _find(self):
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open("/proc/%s/cmdline" % d, "rb") as f:
                    args = f.read().split(b"\0")
            except (OSError, IOError):
                continue
            for i, a in enumerate(args[:-1]):
                if a.endswith(b"/eo/ctl/seat_entry.sh") and args[i + 1].decode("utf-8", "replace") == self.svc:
                    try:
                        with open("/proc/%s/mountinfo" % d) as f:
                            if self.mark not in f.read():
                                break
                    except (OSError, IOError):
                        break
                    return int(d)
        return None

    def __call__(self):
        if self.anchor is None or not os.path.exists("/proc/%d" % self.anchor):
            self.anchor = self._find()
        if self.anchor is None:
            return None
        pids = snap.pidns_members(self.anchor)
        if len(pids) > 1:
            return pids
        kids, frontier = set([self.anchor]), [self.anchor]       # the namespace unreadable: the descendants
        parent = {}
        for d in os.listdir("/proc"):
            if d.isdigit():
                p = snap.proc_info(int(d))
                if p:
                    parent.setdefault(p["ppid"], []).append(p["pid"])
        while frontier:
            x = frontier.pop()
            for c in parent.get(x, []):
                if c not in kids:
                    kids.add(c)
                    frontier.append(c)
        return sorted(kids)


def entry_pid(svc):
    """fn() -> the pid of this Run's container entry of service svc (seat_entry.sh / entry.sh <svc>, its own mounts
    holding this Run's logs/<svc>), or None."""
    mark = "/%s/logs/%s" % (os.path.basename(R), svc)

    def find():
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open("/proc/%s/cmdline" % d, "rb") as f:
                    args = f.read().split(b"\0")
            except (OSError, IOError):
                continue
            for i, a in enumerate(args[:-1]):
                if (a.endswith(b"/eo/ctl/seat_entry.sh") or a.endswith(b"/eo/ctl/entry.sh")) \
                        and args[i + 1].decode("utf-8", "replace") == svc:
                    try:
                        with open("/proc/%s/mountinfo" % d) as f:
                            if mark not in f.read():
                                break
                    except (OSError, IOError):
                        break
                    return int(d)
        return None
    return find


def gpu_meter(seat_names):
    """The seats' GPU usage sampler (ckpt_gpu.Meter), started; None when it cannot run at all."""
    try:
        import ckpt_gpu as gpu
    except ImportError as e:
        log("gpu usage sampler off:", repr(e))
        return None
    anchors, assigned = {}, {}
    for s in seat_names:
        svc = (CK.get("seats") or {}).get(s, {}).get("svc")
        members, devs = [svc] if svc else [], []
        for st in PLAN.get("steps") or []:
            if st.get("seat") == s:
                members += [m for m in st.get("members") or [] if m not in members]
                devs += [x for x in str(st.get("gpu_devices") or "").split(",") if x]
        anchors[s] = [entry_pid(m) for m in members]
        assigned[s] = devs or None
    try:
        return gpu.Meter(OUT, list(seat_names), gpu.tree_owner(anchors), assigned=assigned, log=log).start()
    except Exception as e:  # noqa: BLE001  (a diagnostic: never in the match's way)
        log("gpu usage sampler off:", repr(e))
        return None


def main():
    signal.signal(signal.SIGTERM, lambda *a: STOP.append("reclaimed"))
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    store = snap.Store(os.path.join(OUT, "store"))
    for d in ("blobs", "weights"):                      # there even when no seat ever has a file to store
        if not os.path.isdir(os.path.join(OUT, "store", d)):
            os.makedirs(os.path.join(OUT, "store", d))
    seats = {}
    for s, c in sorted((CK.get("seats") or {}).items()):
        rules = snap.Rules(c["roots"], exclude=c.get("exclude") or [], skip=c.get("skip") or [],
                           markers=CK.get("markers") or [], home=c.get("home"),
                           small_max=CK.get("small_max") or snap.SMALL_MAX)
        reader = snap.LocalReader([(m[0], expand(m[1])) for m in c["mounts"]], rules, SeatProcs(s, c["svc"]))
        seats[s] = snap.Snapshotter(s, reader, store, OUT, rules, quota=CK.get("weights_quota") or snap.DEFAULT_QUOTA,
                                    clock=clock, image=c.get("image"), log=log,
                                    poll_s=CK.get("poll_s") or snap.POLL_S)
    log("watching", sorted(seats))
    meter = gpu_meter(sorted(seats))
    poll = float(CK.get("poll_s") or snap.POLL_S)
    why = "end"
    after_end = float(CK.get("after_end_s") or 0)   # the post-match window: files the agent writes in it are kept
    graded_at = None
    while True:
        if STOP:
            why = STOP[0]
            break
        for sn in seats.values():
            if STOP:
                break
            try:
                sn.poll()
            except Exception as e:  # noqa: BLE001
                log("seat", sn.seat, "poll failed:", repr(e))
        fin = world_final()
        if fin.get("graded_ready") and fin.get("reason"):   # the post-match window runs from here (never the video)
            graded_at = graded_at or time.time()
            if time.time() - graded_at >= after_end:
                break
        t = time.time()
        while time.time() - t < poll and not STOP:
            time.sleep(0.2)
    for sn in seats.values():
        try:
            sn.end(why)
        except Exception as e:  # noqa: BLE001
            log("seat", sn.seat, "end failed:", repr(e))
    for s, c in sorted((CK.get("seats") or {}).items()):
        if not c.get("team"):
            continue
        tp, node = c["team"][0], expand(c["team"][1])
        try:                                        # the seat's own team workspace copy as of the match end
            rec = snap.team_copy(s, snap.LocalReader([(tp, node)], snap.Rules([tp])), store, OUT, tp, why=why)
            log("seat", s, "team copy", tp, len(rec["files"]), "files", rec["bytes"], "bytes")
        except Exception as e:  # noqa: BLE001
            log("seat", s, "team copy failed:", repr(e))
    if meter is not None:
        try:
            meter.stop()
        except Exception as e:  # noqa: BLE001
            log("gpu usage sampler: stop failed:", repr(e))
    with open(os.path.join(OUT, "done.json"), "w") as f:
        json.dump({"t": round(time.time(), 3), "why": why,
                   "seats": dict((s, sn.n) for s, sn in seats.items())}, f, sort_keys=True)
    log("done", why)
    return 0


if __name__ == "__main__":
    sys.exit(main())
