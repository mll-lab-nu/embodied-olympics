"""Controller checkpoints: what a seat deployed, saved by the platform at every deploy (opponent_capability_design
section 4: "控制器快照"). Standard library only, Python >= 3.6: the node side of ApptainerBackend runs this file with a
cluster node's system Python (it is copied next to the job controller as ckpt_snap.py).

A seat's controller is what plays when the agent stops editing: its program files, its weights, the files it reads,
the command lines and environment it was started with, the packages it installed, the image it ran in. The platform
saves it from OUTSIDE the seat, read-only, at every deploy event:

    files     a program file (core/client.py PROG_EXT, the same rule as the act headers' program_sha) changed, or a
              weights file changed (WEIGHT_EXT), once the change has settled (the listing was the same on two polls,
              or MAX_SETTLE_S passed)
    proc      a new program process (a process the seat runs that is neither the seat's own plumbing, the agent's
              harness, a shell running a command line, nor a short-lived tool) lived through one poll
    start     the first look at the seat;  end   the match is over (or the seat is about to be reclaimed)

A snapshot is content-addressed: every stored file is a blob named by its sha256 (blobs/ for files up to SMALL_MAX,
weights/ for weights and larger files, which count against the seat's weights quota). A snapshot that changes no file
writes no blob, only its manifest. Over the quota a weights file is not stored but recorded (path, size, why), never
dropped silently. Media files, logs over SMALL_MAX, caches, the harness's own directories and installed packages are
not stored (counted per reason in `omitted`; the installed packages are listed in `packages`). The credential paths
the Entry declares are never read.

Layout under OUT (the Run's controllers/ directory: never part of the match record, the replay or any hash):
    OUT/<seat>/index.jsonl       one row per snapshot: {n, t, k, why, digest, program_sha, output_sha, files, bytes,
                                 new_blobs, new_bytes, unstored, procs}
    OUT/<seat>/snap_NNN.json     the manifest (SCHEMA): files {path: [sha256, size, mode, class]}, links, unstored,
                                 omitted, procs (the program processes: pid, nspid, start, cwd, argv, env with secret
                                 values redacted, open files), packages, weights {stored_bytes, quota}, reads (below)
    OUT/<seat>/resources.json    written after the match (framework/ckpt/resources.py, link.finalize): the seat's
                                 cumulative wall time, model calls, tokens and GPU time at each snapshot
    OUT/<seat>/gpu_usage.jsonl   the seat's GPU use sampled on the host during the match (framework/ckpt/gpu.py)
    STORE/blobs/ab/<sha256>      file contents;  STORE/weights/ab/<sha256>   weights and large files

Read evidence (`reads`: which program process read which version of a program / config file since the previous
snapshot; framework/ckpt/link.py tells from it whether a running process loaded a change): every poll,
    open      a program process holds the file open for reading (/proc/<pid>/fd, the same look as its writers)
    atime     a config / data file (CONFIG_EXT, never a program file: the act headers' hash reads those) was read
              after its last change (atime > mtime, newly), while the seat's program processes ran (all of them are
              named); only when the reader's own reads keep the access time (O_NOATIME, tar --atime-preserve=system):
              `read_evidence` {open, atime} in each manifest says which kinds were looked for
each {path, proc [nspid, start], how, t, sha (the content read: the stored version, None if it was never stored)}.

Readers give the snapshotter the seat's view: scan() -> (listing {path: (size, mtime token, mode, link target)},
procs [{pid, nspid, ppid, start, args}]), read(paths) -> [(path, file object)], detail(pids) -> {pid: {cwd, env, fds}},
packages() -> ["name==version"]; optional: writers(procs) -> paths open for writing, opened(procs) -> {"w": those,
"r": {pid: paths open for reading}}, atimes (the last scan's access times {path: token}) and keeps_atime (its reads
leave the access times alone). LocalReader (here) reads a seat whose directories are on this machine
(ApptainerBackend's node); the docker backends use framework/ckpt/docker_reader.py.
"""
import errno
import fnmatch
import hashlib
import json
import os
import re
import time

SCHEMA = "eo-controller-snapshot/1"
PROG_EXT = ("py", "sh", "bash", "js", "mjs", "ts", "toml", "yaml", "yml", "cfg", "ini", "c", "cc", "cpp", "h", "hpp",
            "rs", "go", "jl", "r", "lua", "m")             # = core/client.py PROG_EXT
PROG_NAMES = ("Makefile",)
CLIENT_SKIP = ("views", "frames", "snapshots", "__pycache__", ".git", "node_modules", ".cache")   # = client PROG_SKIP
WEIGHT_EXT = ("pt", "pth", "onnx", "npz", "npy", "safetensors", "ckpt", "bin", "h5", "hdf5", "keras", "pkl", "pickle",
              "joblib", "pb", "tflite", "gguf", "msgpack", "engine", "trt", "params", "zip", "tar", "gz")
MEDIA_EXT = ("png", "jpg", "jpeg", "gif", "bmp", "webp", "tif", "tiff", "mp4", "webm", "avi", "mov", "mkv", "wav",
             "mp3", "ogg", "flac", "svg", "pdf")
LOG_EXT = ("log", "jsonl", "txt", "csv", "tsv", "out", "err")
PRUNE = ("__pycache__", ".git", "node_modules", ".cache", ".npm", ".nvm", "site-packages", "dist-packages",
         ".mypy_cache", ".pytest_cache", ".ipynb_checkpoints", ".ruff_cache")
# config / data files a program reads (a jump plan, a gains table, a waypoint list): a change is a new controller
# version as much as a program change ("config"), unless the file is one the seat keeps writing (a log, a state file)
CONFIG_EXT = ("json", "csv", "tsv", "txt", "xml", "conf", "env", "properties", "dat")
CONFIG_MAX = 1 << 20
WRITTEN_NAMES = ("log", "state", "status", "progress", "metric", "history", "trace", "telemetry", "stats", "heartbeat",
                 "debug", "result", "record", "event", "cache", "lock", "pid", "tmp", "temp", "summary", "report")
WRITTEN_DIRS = ("logs", "log", "views", "frames", "snapshots", "runs", "results", "replays", "recordings", "tmp")
# No edit of a config file is ever dropped: a file a running program holds open for writing is that program's own
# state (never a trigger); any other change triggers, at most one config-only snapshot per CONFIG_GAP_S (changes in
# between coalesced into the next one), HF_GAP_S when every pending change is of a high-frequency file (changed HF_N
# times within HF_WINDOW_S: marked so in the record).
CONFIG_GAP_S = 20.0
HF_N, HF_WINDOW_S, HF_GAP_S = 20, 300.0, 120.0     # 20 changes in 5 min: a machine writing, not an agent
SMALL_MAX = 2 << 20
DEFAULT_QUOTA = 4 << 30
POLL_S = 3.0
MIN_GAP_S = 5.0                 # at most one snapshot per seat this often (a crash-looping program: rows, no blobs)
WEIGHTS_GAP_S = 60.0            # a weights-only change (a training loop saving every few seconds): this often
MAX_SETTLE_S = 20.0
MAX_ROWS = 3000                 # snapshots per seat per match; beyond: counted in the index's last row
MAX_READS = 500                 # read evidence rows per snapshot (beyond: counted, `reads_dropped`)
OMIT_PATHS = 40                 # paths kept per omitted reason (all are counted)
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASS|AUTH|CRED|COOKIE|SESSION|PRIVATE", re.I)
# the seat's own plumbing and short-lived tools: never a program process
PLUMBING = ("/eo/ctl/", "seat_entry.sh", "exec_agent.py", "ro_client --session", "/solution/solve.sh")
TOOLS = ("sleep", "tail", "cat", "find", "tar", "ps", "grep", "sed", "awk", "ls", "head", "wc", "sort", "tee", "less",
         "top", "watch", "kill", "pkill", "pgrep", "curl", "wget", "git", "pip", "pip3", "apt", "apt-get", "du", "df",
         "stat", "readlink", "tr", "cut", "xargs", "env", "true", "false", "test", "date", "id", "whoami", "nproc",
         "free", "uptime", "nvidia-smi", "timeout", "nohup", "setsid", "stdbuf", "nice", "ionice", "taskset", "chrt",
         "flock", "time", "script", "tmux", "screen", "sshd", "tini", "dumb-init", "docker-init", "game", "make",
         "runc", "runc:[2:INIT]", "starter", "starter-suid", "appinit", "sinit", "squashfuse_ll", "fuse-overlayfs")
SHELLS = ("sh", "bash", "dash", "zsh", "ash", "ksh", "fish")
WRAPPERS = ("env", "timeout", "nohup", "setsid", "stdbuf", "nice", "ionice", "taskset", "chrt", "flock", "time")


def ext_of(path):
    name = path.rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[1].lower() if "." in name.lstrip(".") else ""


def is_program(path):
    name = path.rsplit("/", 1)[-1]
    return name in PROG_NAMES or ext_of(path) in PROG_EXT


def is_weights(path):
    return ext_of(path) in WEIGHT_EXT


def is_config(path, size=0):
    """A config / data file a program reads (CONFIG_EXT, small), not by its name or place a file the seat writes."""
    if ext_of(path) not in CONFIG_EXT or size > CONFIG_MAX:
        return False
    parts = path.lower().split("/")
    stem = parts[-1].rsplit(".", 1)[0]
    if any(w in stem for w in WRITTEN_NAMES):
        return False
    return not any(d in WRITTEN_DIRS for d in parts[:-1])


class Rules(object):
    """Which of a seat's files a controller snapshot keeps. roots: the seat paths watched (e.g. /app, $HOME, /tmp, with
    $HOME expanded); exclude: the Entry's credential paths (never read, counted only); skip: what its harness
    reinstalls; markers: the harnesses' process names (their state directories under $HOME and /tmp are the agent's,
    not the controller's: the Agent Snapshot, framework/run/carry.py, keeps those)."""

    def __init__(self, roots, exclude=(), skip=(), markers=(), home=None, small_max=SMALL_MAX):
        self.roots = [r.rstrip("/") or "/" for r in roots]
        self.exclude = list(exclude or [])
        self.skip = list(skip or [])
        self.markers = [m for m in markers or [] if m]
        self.home = (home or "").rstrip("/") or None
        self.small_max = int(small_max)

    @staticmethod
    def _match(path, patterns):
        for pat in patterns:
            p = pat.rstrip("/")
            if path == p or path.startswith(p + "/") or fnmatch.fnmatchcase(path, p):
                return True
        return False

    def harness_dir(self, path):
        """A harness's own state: $HOME/.<marker>*, /tmp/<marker>*, /tmp/.<marker>*."""
        for base, dot in ((self.home, True), ("/tmp", False), ("/tmp", True)):
            if not base or not path.startswith(base + "/"):
                continue
            first = path[len(base) + 1:].split("/", 1)[0]
            for m in self.markers:
                if first.startswith(("." + m) if dot else m):
                    return True
        return False

    def prune_paths(self):
        """Seat paths whose whole tree is never listed (find -prune / os.walk): credentials, reinstallables."""
        return list(self.exclude) + list(self.skip)

    def omit(self, path):
        """The reason a path is not part of the controller (None: it is)."""
        if self._match(path, self.exclude):
            return "credential"
        if self._match(path, self.skip):
            return "reinstallable"
        if any(("/" + d + "/") in path + "/" for d in PRUNE):
            return "cache"
        if self.harness_dir(path):
            return "harness"
        return None

    def kind(self, path, size):
        """(class, omit reason): class file (stored, blobs/), weights (stored under the quota, weights/) or omit."""
        why = self.omit(path)
        if why:
            return "omit", why
        e = ext_of(path)
        if e in MEDIA_EXT:
            return "omit", "media"
        if e in WEIGHT_EXT:
            return "weights", None
        if size <= self.small_max:
            return "file", None
        if e in LOG_EXT:
            return "omit", "large_log"
        return "weights", None                      # a large data file: kept under the same quota


def digest_of(obj):
    return "sha256:" + hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def client_sha(files, prefix="/app/output/"):
    """core/client.py program_sha over a snapshot's /app/output files ({seat path: sha256 hex}): the same files
    (program extensions + Makefile, outside CLIENT_SKIP directories), the same order (os.walk top-down, sorted: a
    directory's files before its subdirectories), the same rows "relpath\\0sha16\\n" (tools/snapshot_watch.py
    client_sha). The value the act headers carry (core/deploys.py program_sha) when the files are the same."""
    rows = []
    for path, dig in files.items():
        if not path.startswith(prefix):
            continue
        rel = path[len(prefix):]
        parts = rel.split("/")
        if any(x in CLIENT_SKIP for x in parts[:-1]):
            continue
        if not is_program(path):
            continue
        rows.append(([(1, x) for x in parts[:-1]] + [(0, parts[-1])], "%s\0%s\n" % (rel, dig[:16])))
    rows.sort(key=lambda r: r[0])
    return hashlib.sha256("".join(r[1] for r in rows).encode()).hexdigest()[:16]


def program_sha(files):
    """sha256[:16] over every program file of the snapshot (all roots): path + content."""
    rows = sorted("%s\0%s\n" % (p, d[:16]) for p, d in files.items() if is_program(p))
    return hashlib.sha256("".join(rows).encode()).hexdigest()[:16]


def redact_env(env):
    """A process environment for the record: values of secret-looking names replaced (the names kept)."""
    out = {}
    for k, v in sorted((env or {}).items()):
        out[k] = "<redacted>" if SECRET.search(k) else (v if len(v) <= 400 else v[:400] + "...")
    return out


def program_procs(procs, markers=()):
    """The processes of a seat that are programs of the entrant (deploy candidates), from [{args, ...}]."""
    out = []
    for p in procs:
        if is_program_proc(p.get("args") or [], markers):
            out.append(p)
    return out


def is_program_proc(args, markers=()):
    if not args:
        return False
    line = " ".join(args)
    if any(x in line for x in PLUMBING):
        return False
    a = list(args)
    while a:
        exe = a[0].rsplit("/", 1)[-1]
        if any(exe.startswith(m) for m in markers):
            return False                            # the agent's harness itself
        if exe in WRAPPERS:
            a = a[1:]
            while a and (a[0].startswith("-") or "=" in a[0] or a[0].replace(".", "").isdigit()):
                a = a[1:]                           # the wrapper's options, VAR=value, a timeout's seconds
            continue
        if exe in SHELLS:
            rest = a[1:]
            if any(x == "-c" or (x.startswith("-") and not x.startswith("--") and "c" in x) for x in rest):
                return False                        # a shell running a command line (its child is the program)
            script = [x for x in rest if not x.startswith("-")]
            return bool(script)                     # a shell script, not an interactive shell
        if exe in TOOLS:
            return False
        if exe.startswith("python") or exe in ("node", "deno", "bun", "ruby", "perl", "julia", "Rscript", "lua",
                                               "java"):
            rest = list(a[1:])
            if rest[:1] == ["-c"]:
                return len(" ".join(rest)) > 80    # `python3 -c '<a short probe>'`: no; a long inline program: yes
            if any(x == "-m" for x in rest):
                mod = rest[rest.index("-m") + 1] if rest.index("-m") + 1 < len(rest) else ""
                return mod not in ("pip", "http.server", "json.tool", "venv", "ensurepip")
            script = [x for x in rest if not x.startswith("-")]
            return bool(script) and not script[0].endswith("/game")
        return True                                 # a compiled program
    return False


class Store(object):
    """Content-addressed blobs: ROOT/blobs/ab/<sha256>, ROOT/weights/ab/<sha256>."""

    def __init__(self, root):
        self.root = root

    def path(self, cls, sha):
        return os.path.join(self.root, "weights" if cls == "weights" else "blobs", sha[:2], sha)

    def has(self, cls, sha):
        return os.path.exists(self.path(cls, sha))

    def put(self, cls, fobj, limit=None):
        """Stream a file into the store: (sha256 hex, bytes, new). limit: stop (and keep nothing) beyond it."""
        d = os.path.join(self.root, "weights" if cls == "weights" else "blobs")
        if not os.path.isdir(d):
            os.makedirs(d)
        tmp = os.path.join(d, ".in-%d-%d" % (os.getpid(), int(time.time() * 1e6)))
        h, n = hashlib.sha256(), 0
        try:
            with open(tmp, "wb") as out:
                while True:
                    b = fobj.read(1 << 20)
                    if not b:
                        break
                    n += len(b)
                    if limit is not None and n > limit:
                        raise OverLimit(n)
                    h.update(b)
                    out.write(b)
            sha = h.hexdigest()
            dst = self.path(cls, sha)
            if os.path.exists(dst):
                os.unlink(tmp)
                return sha, n, False
            if not os.path.isdir(os.path.dirname(dst)):
                os.makedirs(os.path.dirname(dst))
            os.chmod(tmp, 0o444)
            os.replace(tmp, dst)
            return sha, n, True
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def open(self, cls, sha):
        return open(self.path(cls, sha), "rb")


# ------------------------------------------------------------------------------------- the team workspace copy
# A format with several seats per side gives each seat its own copy of the side's team workspace (core/teamspace.py,
# the TaskSpec side's team_space path, e.g. /team), read-only from the kick-off. A controller's program may read it, so
# the seat's copy as of the match end is kept next to the snapshots (TEAM_COPY in the seat's directory, the files in
# the same store): a replay restores it at that path (framework/ckpt/replay.py; the team format's re-test, Chi 11-05).
# Every regular file and symlink of the copy is kept (no weights quota: the copy is the side's, bounded by TEAM_COPY_MAX
# per seat, beyond which a file is recorded unstored), except the workspace's own status folder and temporary files.
TEAM_COPY = "team_copy.json"
TEAM_COPY_SCHEMA = "eo-team-copy/1"
TEAM_COPY_MAX = 8 << 30
TEAM_SKIP = (".teamspace",)                         # = core/teamspace.py STATUS_DIR (never synced, never kept)
TEAM_TMP = ".ts-tmp-"                               # = core/teamspace.py TMP_PREFIX


def team_copy(seat, reader, store, out, path, why="end", cap=TEAM_COPY_MAX, small_max=SMALL_MAX):
    """The seat's copy of the team workspace at `path` (reader: the seat's view of that path only: a LocalReader or a
    DockerReader whose rules' roots are [path]), stored; OUT/<seat>/TEAM_COPY written. Returns the record."""
    path = path.rstrip("/")
    got = reader.scan()
    listing = (got[0] if got else None) or {}
    files, links, unstored = {}, {}, {}
    to_read = []
    total = 0
    for p in sorted(listing):
        rel = p[len(path) + 1:] if p.startswith(path + "/") else None
        if rel is None or rel.split("/", 1)[0] in TEAM_SKIP or os.path.basename(rel).startswith(TEAM_TMP):
            continue
        size, _mt, mode, target = listing[p]
        if target is not None:
            links[p] = target
            continue
        if total + size > cap:
            unstored[p] = {"size": size, "why": "team_copy_cap"}
            continue
        total += size
        to_read.append(p)
    new_bytes = 0
    for p, f in reader.read(to_read):
        size, _mt, mode, _t = listing[p]
        cls = "weights" if (ext_of(p) in WEIGHT_EXT or size > small_max) else "file"
        try:
            sha, n, new = store.put(cls, f)
        except Exception as e:  # noqa: BLE001  (a file that cannot be read: recorded, never dropped silently)
            unstored[p] = {"size": size, "why": "read_failed: %r" % (e,)}
            continue
        files[p] = [sha, n, mode, cls]
        new_bytes += n if new else 0
    for p in to_read:
        if p not in files and p not in unstored:
            unstored[p] = {"size": listing[p][0], "why": "unreadable"}
    rec = {"schema": TEAM_COPY_SCHEMA, "seat": seat, "path": path, "why": why, "t": round(time.time(), 3),
           "files": files, "links": links, "unstored": unstored,
           "bytes": sum(v[1] for v in files.values()), "new_bytes": new_bytes}
    rec["digest"] = digest_of({"files": files, "links": links})
    d = os.path.join(out, seat)
    if not os.path.isdir(d):
        os.makedirs(d)
    tmp = os.path.join(d, TEAM_COPY + ".tmp")
    with open(tmp, "w") as f:
        json.dump(rec, f, sort_keys=True, indent=1)
    os.replace(tmp, os.path.join(d, TEAM_COPY))
    return rec


class OverLimit(Exception):
    pass


class Snapshotter(object):
    """One seat's controller snapshots: poll() every POLL_S, take(why) on a deploy event, end() at the match end."""

    def __init__(self, seat, reader, store, out_dir, rules, quota=DEFAULT_QUOTA, clock=None, image=None,
                 log=None, poll_s=POLL_S):
        self.seat, self.reader, self.store, self.rules = seat, reader, store, rules
        self.out = os.path.join(out_dir, seat)
        if not os.path.isdir(self.out):
            os.makedirs(self.out)
        self.quota = int(quota)
        self.clock = clock or (lambda: None)        # the world's step now (final.json steps), None if unknown
        self.image = image
        self.log = log or (lambda *a: None)
        self.poll_s = float(poll_s)
        self.n = 0
        self.cache = {}                             # path -> (size, mtime token, sha256 hex, class)
        self.wshas = set()                          # weights blobs counted against this seat's quota
        self.wbytes = 0
        self.listing = {}
        self.procs = []
        self.prev_key = None                        # program+weights listing key of the previous poll
        self.taken_key = None                       # ... of the last snapshot
        self.change_at = None
        self.seen = {}                              # (nspid, start) -> first seen (program processes)
        self.known = set()                          # program processes already snapshotted
        self.last_t = 0.0
        self.last_weights_t = 0.0
        self.last_digest = None
        self.cfg_seen = {}                          # config path -> mtime token last seen
        self.cfg_changes = {}                       # config path -> [times it changed]
        self.hf = set()                             # config files changed HF_N times within HF_WINDOW_S
        self.prog_written = set()                   # files a program process held open for writing (its state)
        self.cfg_pending = set()                    # config files changed since the last snapshot
        self.prev_cfg_key = None
        self.taken_cfg_key = None
        self.cfg_change_at = None
        self.last_cfg_t = 0.0
        self.prev_files = {}
        self.reads_pending = []                     # read evidence since the last snapshot (module text)
        self.read_keys = set()
        self.reads_dropped = 0
        self.atime_seen = {}                        # config path -> access time token last seen
        self.atime_base = False                     # the first look sets the baseline (no evidence)
        self.dropped = 0
        self.errors = 0
        self.ended = False

    # ------------------------------------------------------------------ polling
    def _key(self, listing):
        rows = []
        for p, v in listing.items():
            if is_program(p) or is_weights(p):
                if self.rules.omit(p) is None:
                    rows.append((p, v[0], v[1]))
        rows.sort()
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()

    def _config_key(self, now):
        """Track the config files' changes and key them (the files a program process holds open for writing left
        out: its own state). A change is never dropped: high-frequency files are only marked (and rate-limited)."""
        rows = []
        for p, v in self.listing.items():
            if v[3] is not None or not is_config(p, v[0]) or self.rules.omit(p) is not None:
                continue
            if p in self.prog_written:
                continue
            old = self.cfg_seen.get(p)
            if old != v[1]:
                if old is not None:
                    t = [x for x in self.cfg_changes.get(p, []) if now - x <= HF_WINDOW_S] + [now]
                    self.cfg_changes[p] = t
                    if len(t) >= HF_N:
                        self.hf.add(p)
                self.cfg_pending.add(p)
            self.cfg_seen[p] = v[1]
            rows.append((p, v[0], v[1]))
        for p in list(self.cfg_seen):
            if p not in self.listing and p not in self.prog_written:
                self.cfg_pending.add(p)             # a config file removed
                del self.cfg_seen[p]
        rows.sort()
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()

    def _writers(self):
        """Files the seat's program processes hold open for writing (the reader's writers(), when it has one)."""
        fn = getattr(self.reader, "writers", None)
        progs = program_procs(self.procs, self.rules.markers)
        if fn is None or not progs:
            return
        try:
            got = fn(progs)
        except Exception as e:  # noqa: BLE001
            self.log("ckpt %s: writers failed: %r" % (self.seat, e))
            return
        for p in got or ():
            if is_config(p) and p not in self.prog_written:
                self.prog_written.add(p)
                self.cfg_pending.discard(p)

    def _evidence(self, now):
        """The program processes' open files (writers: their state files; readers: read evidence) and the config
        files read after their last change (access times), from this poll's look."""
        fn = getattr(self.reader, "opened", None)
        progs = program_procs(self.procs, self.rules.markers)
        if fn is None:
            self._writers()
        elif progs:
            try:
                got = fn(progs) or {}
            except Exception as e:  # noqa: BLE001
                self.log("ckpt %s: open files failed: %r" % (self.seat, e))
                got = {}
            for p in got.get("w") or ():
                if is_config(p) and p not in self.prog_written:
                    self.prog_written.add(p)
                    self.cfg_pending.discard(p)
            by_pid = dict((p["pid"], p) for p in progs)
            for pid, paths in (got.get("r") or {}).items():
                pr = by_pid.get(pid)
                if pr is None:
                    continue
                k = [pr.get("nspid") or pr["pid"], pr.get("start")]
                for path in sorted(paths):
                    v = self.listing.get(path)
                    if (v is None or v[3] is not None or path in self.prog_written or self.rules.omit(path)
                            or not (is_program(path) or is_config(path, v[0]))):
                        continue
                    self._read(path, k, v[1], "open", now)
        self._atime_reads(progs, now)

    def _atime_reads(self, progs, now):
        at = getattr(self.reader, "atimes", None)
        if not at or not getattr(self.reader, "keeps_atime", False):
            return
        keys = [[p.get("nspid") or p["pid"], p.get("start")] for p in progs]
        base = not self.atime_base
        self.atime_base = True
        for path, a in at.items():
            v = self.listing.get(path)
            if (v is None or v[3] is not None or is_program(path) or not is_config(path, v[0])
                    or path in self.prog_written or self.rules.omit(path)):
                continue
            old = self.atime_seen.get(path)
            self.atime_seen[path] = a
            if base or old == a or not keys:
                continue
            try:
                after = float(a) > float(v[1])
            except (TypeError, ValueError):
                continue
            if after:                               # read since it last changed (the seat's programs ran)
                for k in keys:
                    self._read(path, k, v[1], "atime", now)

    def _read(self, path, proc, mt, how, now):
        rk = (path, tuple(proc), mt, how)
        if rk in self.read_keys:
            return
        self.read_keys.add(rk)
        if len(self.reads_pending) >= MAX_READS:
            self.reads_dropped += 1
            return
        self.reads_pending.append({"path": path, "proc": list(proc), "mt": mt, "how": how, "t": round(now, 3)})

    def poll(self):
        """One look at the seat: a snapshot when a deploy event happened. False when the seat is gone."""
        if self.ended:
            return False
        try:
            got = self.reader.scan()
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            self.log("ckpt %s: scan failed: %r" % (self.seat, e))
            return True
        if got is None:
            return False
        self.listing, self.procs = got
        now = time.time()
        key = self._key(self.listing)
        why = []
        if self.n == 0:
            why.append("start")
        if key != self.taken_key:
            if self.change_at is None:
                self.change_at = now
            settled = key == self.prev_key or now - self.change_at >= MAX_SETTLE_S
            only_weights = self._only_weights_changed()
            if settled and (not only_weights or now - self.last_weights_t >= WEIGHTS_GAP_S):
                why.append("weights" if only_weights else "files")
        self.prev_key = key
        self._evidence(now)
        cfg_key = self._config_key(now)
        pending = self.cfg_pending - self.prog_written     # config files changed since the last snapshot
        if self.n and pending:
            if self.cfg_change_at is None:
                self.cfg_change_at = now
            settled = cfg_key == self.prev_cfg_key or now - self.cfg_change_at >= MAX_SETTLE_S
            gap = HF_GAP_S if pending <= self.hf else CONFIG_GAP_S
            if settled and (why or now - self.last_cfg_t >= gap):
                why.append("config")                # a config / data file the program reads changed
        self.prev_cfg_key = cfg_key
        live = set()
        new = []
        for p in program_procs(self.procs, self.rules.markers):
            k = (p.get("nspid") or p.get("pid"), p.get("start"))
            live.add(k)
            first = self.seen.setdefault(k, now)
            if k not in self.known and now - first >= min(self.poll_s, 2.0) * 0.9:
                new.append(k)
        for k in list(self.seen):
            if k not in live:
                del self.seen[k]
        if new:
            why.append("proc")
        if why and (now - self.last_t >= MIN_GAP_S or "start" in why):
            self.take(why, key=key, new_procs=new, cfg_key=cfg_key)
        return True

    def _only_weights_changed(self):
        changed = False
        for p, v in self.listing.items():
            if not is_program(p) and not is_weights(p):
                continue
            c = self.cache.get(p)
            if c is None or c[0] != v[0] or c[1] != v[1]:
                if is_program(p) and self.rules.omit(p) is None:
                    return False
                changed = True
        for p in self.cache:
            if p not in self.listing and is_program(p):
                return False
        return changed

    def end(self, why="end"):
        """The match is over (or the seat is reclaimed): a last snapshot from a fresh look."""
        if self.ended:
            return
        try:
            got = self.reader.scan()
            if got is not None:
                self.listing, self.procs = got
        except Exception as e:  # noqa: BLE001
            self.log("ckpt %s: final scan failed: %r" % (self.seat, e))
        try:
            self.take([why], key=self._key(self.listing))
        finally:
            self.ended = True

    # ------------------------------------------------------------------ one snapshot
    def take(self, why, key=None, new_procs=(), cfg_key=None):
        now = time.time()
        if self.n >= MAX_ROWS:
            self.dropped += 1
            return None
        before = dict(self.cache)                   # the versions stored so far (read evidence of older contents)
        files, links, unstored = {}, {}, {}
        omitted = {}
        to_read = []
        for path in sorted(self.listing):
            size, mt, mode, target = self.listing[path]
            cls, reason = ("link", None) if target is not None else self.rules.kind(path, size)
            if cls == "omit":
                o = omitted.setdefault(reason, {"files": 0, "bytes": 0, "paths": []})
                o["files"] += 1
                o["bytes"] += size
                if len(o["paths"]) < OMIT_PATHS and reason != "credential":
                    o["paths"].append(path)
                continue
            if cls == "link":
                if self.rules.omit(path) is None:
                    links[path] = target
                continue
            c = self.cache.get(path)
            if c is not None and c[0] == size and c[1] == mt and c[2]:
                files[path] = [c[2], size, mode, cls]
                continue
            if cls == "weights" and self.wbytes + size > self.quota:
                unstored[path] = {"size": size, "class": cls, "why": "over_quota"}
                continue
            to_read.append((path, size, mode, cls))
        new_blobs, new_bytes = 0, 0
        if to_read:
            want = dict((p, (s, m, c)) for p, s, m, c in to_read)
            try:
                for path, fobj in self.reader.read([p for p, _, _, _ in to_read]):
                    if path not in want:
                        continue
                    size, mode, cls = want.pop(path)
                    limit = None
                    if cls == "weights":
                        limit = self.quota - self.wbytes
                    try:
                        sha, n, fresh = self.store.put(cls, fobj, limit=limit)
                    except OverLimit as e:
                        unstored[path] = {"size": int(e.args[0]), "class": cls, "why": "over_quota"}
                        continue
                    files[path] = [sha, n, mode, cls]
                    self.cache[path] = (self.listing[path][0], self.listing[path][1], sha, cls)
                    if cls == "weights" and sha not in self.wshas:
                        self.wshas.add(sha)
                        self.wbytes += n
                    if fresh:
                        new_blobs, new_bytes = new_blobs + 1, new_bytes + n
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                self.log("ckpt %s: read failed: %r" % (self.seat, e))
            for path, (size, mode, cls) in want.items():          # vanished between the listing and the read
                unstored[path] = {"size": size, "class": cls, "why": "unreadable"}
        for path in list(self.cache):
            if path not in self.listing:
                del self.cache[path]
        shas = dict((p, v[0]) for p, v in files.items())
        reads = []
        for ev in self.reads_pending:               # the content each read saw: this snapshot's or the stored one
            path, mt = ev["path"], ev["mt"]
            cur, old = self.listing.get(path), before.get(path)
            sha = (files[path][0] if cur is not None and cur[1] == mt and path in files else
                   old[2] if old is not None and old[1] == mt else None)
            reads.append({"path": path, "proc": ev["proc"], "how": ev["how"], "t": ev["t"], "sha": sha})
        cfg = dict((p, v[0]) for p, v in files.items() if is_config(p, v[1]) and p not in self.prog_written)
        changed = {"program": [], "config": [], "weights": [], "state": [], "other": []}
        cur = dict((p, v[0]) for p, v in files.items())
        cur.update((p, "unstored:%d" % u["size"]) for p, u in unstored.items())   # an over-quota file changes too
        for p in sorted(set(cur) | set(self.prev_files)):
            a, b = cur.get(p), self.prev_files.get(p)
            if a == b or not self.prev_files and self.n == 0:
                continue
            kind = ("program" if is_program(p) else "weights" if files.get(p, [0, 0, 0, ""])[3] == "weights"
                    or is_weights(p) or p in unstored else "state" if p in self.prog_written
                    else "config" if p in cfg or (b and is_config(p)) else "other")
            changed[kind].append(p)
        dig = digest_of({"files": dict((p, [v[0], v[2]]) for p, v in files.items()), "links": links,
                         "unstored": dict((p, [u["size"], self.listing.get(p, (0, ""))[1]])
                                          for p, u in unstored.items())})
        procs = program_procs(self.procs, self.rules.markers)
        detail = {}
        try:
            detail = self.reader.detail([p["pid"] for p in procs]) if procs else {}
        except Exception as e:  # noqa: BLE001
            self.log("ckpt %s: process detail failed: %r" % (self.seat, e))
        prow = []
        for p in procs:
            d = detail.get(p["pid"]) or {}
            prow.append({"pid": p["pid"], "nspid": p.get("nspid"), "ppid": p.get("ppid"), "start": p.get("start"),
                         "argv": p.get("args"), "cwd": d.get("cwd"), "env": redact_env(d.get("env")),
                         "open_files": d.get("fds") or [],
                         "new": (p.get("nspid") or p.get("pid"), p.get("start")) in set(new_procs)})
            self.known.add((p.get("nspid") or p.get("pid"), p.get("start")))
        try:
            packages = self.reader.packages()
        except Exception:  # noqa: BLE001
            packages = None
        self.n += 1
        k = None
        try:
            k = self.clock()
        except Exception:  # noqa: BLE001
            pass
        man = {"schema": SCHEMA, "seat": self.seat, "n": self.n, "t": round(now, 3),
               "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "k": k, "why": list(why),
               "digest": dig, "same_files_as_previous": dig == self.last_digest,
               "program_sha": program_sha(shas), "output_sha": client_sha(shas),
               "config_sha": hashlib.sha256("".join(sorted("%s\0%s\n" % (p, d[:16]) for p, d in cfg.items()))
                                            .encode()).hexdigest()[:16],
               "config_files": sorted(cfg), "high_frequency": sorted(p for p in self.hf if p in cfg),
               "written_by_program": sorted(p for p in self.prog_written if p in files),
               "changed": dict((k, v) for k, v in changed.items() if v),
               "files": files, "links": links, "unstored": unstored, "omitted": omitted,
               "procs": prow, "procs_all": len(self.procs), "packages": packages, "image": self.image,
               "roots": self.rules.roots,
               "weights": {"stored_bytes": self.wbytes, "quota": self.quota,
                           "over_quota": sorted(p for p, u in unstored.items() if u["why"] == "over_quota")},
               "new_blobs": new_blobs, "new_bytes": new_bytes, "reads": reads,
               "read_evidence": {"open": callable(getattr(self.reader, "opened", None)),
                                 "atime": bool(getattr(self.reader, "keeps_atime", False)
                                               and getattr(self.reader, "atimes", None) is not None)}}
        if self.reads_dropped:
            man["reads_dropped"] = self.reads_dropped
        name = "snap_%03d.json" % self.n
        tmp = os.path.join(self.out, name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(man, f, sort_keys=True, indent=1)
        os.replace(tmp, os.path.join(self.out, name))
        man["controller_sha"] = hashlib.sha256(json.dumps(
            [man["program_sha"], man["config_sha"], sorted((p, v[0]) for p, v in files.items()
                                                            if v[3] == "weights")]).encode()).hexdigest()[:16]
        row = {"n": self.n, "t": man["t"], "k": k, "why": man["why"], "digest": dig,
               "program_sha": man["program_sha"], "output_sha": man["output_sha"],
               "config_sha": man["config_sha"], "controller_sha": man["controller_sha"],
               "changed": dict((k2, len(v)) for k2, v in changed.items() if v), "files": len(files),
               "bytes": sum(v[1] for v in files.values()), "new_blobs": new_blobs, "new_bytes": new_bytes,
               "unstored": len(unstored), "over_quota": len(man["weights"]["over_quota"]),
               "procs": [{"nspid": p["nspid"], "pid": p["pid"], "start": p["start"], "argv": (p["argv"] or [])[:8]}
                         for p in prow], "reads": len(reads), "manifest": name}
        if self.dropped:
            row["dropped_before"] = self.dropped
        with open(os.path.join(self.out, "index.jsonl"), "a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        self.last_t = now
        if "weights" in why or any(cls == "weights" for _, _, _, cls in to_read):
            self.last_weights_t = now
        self.taken_key = key if key is not None else self._key(self.listing)
        self.change_at = None
        self.taken_cfg_key = cfg_key if cfg_key is not None else self._config_key(now)
        self.cfg_change_at = None
        self.cfg_pending = set()
        if "config" in why:
            self.last_cfg_t = now
        self.prev_files = cur
        self.last_digest = dig
        self.reads_pending, self.read_keys, self.reads_dropped = [], set(), 0
        self.log("ckpt %s: snapshot %d (%s) %d files, %d new blobs, %d B" % (self.seat, self.n, ",".join(why),
                                                                              len(files), new_blobs, new_bytes))
        return man


# ---------------------------------------------------------------------------------------------- a seat on this machine
def _stat_fields(raw):
    """/proc/<pid>/stat -> (ppid, starttime) (the command name may hold spaces and parentheses)."""
    rest = raw[raw.rfind(")") + 2:].split()
    return int(rest[1]), int(rest[19])


def proc_info(pid):
    """{pid, nspid, ppid, start, args} of a process of this machine, None when it is gone."""
    try:
        with open("/proc/%d/stat" % pid) as f:
            ppid, start = _stat_fields(f.read())
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            args = [a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a][:64]
        nspid = None
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("NSpid:"):
                    nspid = int(line.split()[-1])
                    break
    except (OSError, IOError, ValueError, IndexError):
        return None
    return {"pid": pid, "nspid": nspid, "ppid": ppid, "start": start, "args": [a[:400] for a in args]}


def proc_detail(pid):
    out = {}
    try:
        out["cwd"] = os.readlink("/proc/%d/cwd" % pid)
    except OSError:
        pass
    try:
        with open("/proc/%d/environ" % pid, "rb") as f:
            env = {}
            for kv in f.read().split(b"\0"):
                k, _, v = kv.decode("utf-8", "replace").partition("=")
                if k:
                    env[k] = v
            out["env"] = env
    except (OSError, IOError):
        pass
    fds = []
    try:
        for fd in sorted(os.listdir("/proc/%d/fd" % pid), key=lambda x: int(x) if x.isdigit() else 0)[:200]:
            try:
                t = os.readlink("/proc/%d/fd/%s" % (pid, fd))
            except OSError:
                continue
            if t.startswith("/") and not t.startswith(("/dev/", "/proc/", "/sys/")):
                fds.append(t)
    except OSError:
        pass
    out["fds"] = sorted(set(fds))
    return out


class LocalReader(object):
    """A seat whose writable directories are directories of this machine (ApptainerBackend's node): mounts
    [(seat path, host directory)], the most specific first; procs: a function returning the pids of the seat's
    processes (its container's PID namespace), or None while the seat is not up yet."""

    def __init__(self, mounts, rules, procs=None):
        self.mounts = sorted(((s.rstrip("/") or "/", h) for s, h in mounts), key=lambda m: -len(m[0]))
        self.rules = rules
        self.pids = procs or (lambda: [])
        self.atimes = {}                            # the last scan's access times (read evidence)
        self.keeps_atime = hasattr(os, "O_NOATIME")  # its reads open with O_NOATIME (False after one is refused)
        prune = set()
        for p in rules.prune_paths():
            prune.add(p.rstrip("/"))
        self.prune = prune

    def host(self, path):
        for s, h in self.mounts:
            if path == s or path.startswith(s + "/"):
                return h + path[len(s):]
        return None

    def scan(self):
        listing, atimes = {}, {}
        for seat_root, host_root in self.mounts:
            if not os.path.isdir(host_root):
                continue
            for d, dirs, files in os.walk(host_root):
                sd = seat_root + d[len(host_root):]
                keep = []
                for x in sorted(dirs):
                    sp = sd.rstrip("/") + "/" + x
                    if x in PRUNE or sp in self.prune or self.rules.harness_dir(sp):
                        continue
                    if os.path.islink(os.path.join(d, x)):
                        listing[sp] = (0, "", 0o777, os.readlink(os.path.join(d, x)))
                        continue
                    keep.append(x)
                dirs[:] = keep
                for x in files:
                    hp = os.path.join(d, x)
                    sp = sd.rstrip("/") + "/" + x
                    try:
                        st = os.lstat(hp)
                    except OSError:
                        continue
                    if os.path.islink(hp):
                        try:
                            listing[sp] = (0, "", 0o777, os.readlink(hp))
                        except OSError:
                            pass
                        continue
                    listing[sp] = (st.st_size, str(st.st_mtime_ns), st.st_mode & 0o7777, None)
                    atimes[sp] = str(st.st_atime_ns)
        self.atimes = atimes
        pids = self.pids()
        if pids is None:
            return listing, []
        procs = [p for p in (proc_info(x) for x in pids) if p is not None]
        return listing, procs

    def read(self, paths):
        for p in paths:
            hp = self.host(p)
            if hp is None:
                continue
            f = self._open(hp)
            if f is None:
                continue
            with f:
                yield p, f

    def _open(self, hp):
        """A file opened for reading without touching its access time (O_NOATIME: the file's owner only; refused:
        a plain open, and keeps_atime False from then on)."""
        noatime = getattr(os, "O_NOATIME", 0) if self.keeps_atime else 0
        try:
            return os.fdopen(os.open(hp, os.O_RDONLY | noatime), "rb")
        except (OSError, IOError) as e:
            if not noatime or e.errno != errno.EPERM:
                return None
        self.keeps_atime = False
        try:
            return open(hp, "rb")
        except (OSError, IOError):
            return None

    def detail(self, pids):
        return dict((p, proc_detail(p)) for p in pids)

    def opened(self, procs):
        """{"w": the seat paths the processes hold open for writing, "r": {pid: seat paths open for reading}}."""
        return {"w": self.writers(procs), "r": self._fds(procs, write=False)}

    def writers(self, procs):
        """Seat paths the given processes hold open for writing (/proc/<pid>/fdinfo flags: O_WRONLY / O_RDWR)."""
        out = set()
        for paths in self._fds(procs, write=True).values():
            out |= paths
        return out

    def _fds(self, procs, write):
        """{pid: seat paths} the processes hold open for writing (write) or for reading only."""
        res = {}
        rev = sorted(((h.rstrip("/"), s) for s, h in self.mounts), key=lambda m: -len(m[0]))
        for p in procs:
            pid = p["pid"]
            out = res.setdefault(pid, set())
            try:
                fds = os.listdir("/proc/%d/fd" % pid)
            except OSError:
                continue
            for fd in fds:
                try:
                    t = os.readlink("/proc/%d/fd/%s" % (pid, fd))
                    with open("/proc/%d/fdinfo/%s" % (pid, fd)) as f:
                        flags = next((int(x.split()[1], 8) for x in f if x.startswith("flags:")), 0)
                except (OSError, IOError, ValueError):
                    continue
                if not t.startswith("/") or bool(flags & 3) != write:
                    continue
                for h, s in rev:                    # a host path of a seat directory -> its seat path
                    if t == h or t.startswith(h + "/"):
                        t = s + t[len(h):]
                        break
                out.add(t)
        return res

    def packages(self):
        out = set()
        for seat_root, host_root in self.mounts:
            for d, dirs, _files in os.walk(host_root):
                depth = d[len(host_root):].count("/")
                for x in list(dirs):
                    if x in ("site-packages", "dist-packages"):
                        try:
                            for name in os.listdir(os.path.join(d, x)):
                                if name.endswith((".dist-info", ".egg-info")):
                                    stem = name.rsplit(".", 1)[0]
                                    n, _, v = stem.partition("-")
                                    out.add("%s==%s" % (n, v) if v else n)
                        except OSError:
                            pass
                dirs[:] = [x for x in dirs if x not in PRUNE and depth < 8 and not x.startswith(".git")]
        return sorted(out)


def pidns_members(anchor):
    """The pids of this machine in the same PID namespace as `anchor` (a container's processes; [] if unreadable)."""
    try:
        ns = os.readlink("/proc/%d/ns/pid" % anchor)
    except OSError:
        return []
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            if os.readlink("/proc/%s/ns/pid" % d) == ns:
                out.append(int(d))
        except OSError:
            continue
    return out
