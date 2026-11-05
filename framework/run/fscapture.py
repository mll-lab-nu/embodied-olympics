"""Seat filesystem capture (Chi 11-05, "save everything"): at the end of every evaluation match (and of a void or
aborted one, before its containers go) each seat's scratch space and home outside /app/output, as one compressed
tarball under seats/<seat>/fs_capture/ with its manifest. Standard library only, Python >= 3.6: the node side of the
apptainer backend runs this file with a cluster node's system Python (copied next to the job controller).

    seats/<S>/fs_capture/fs.tar.zst      PAX tar, members named by their absolute seat path without the leading "/"
                                         (.tar.gz where no `zstd` binary exists: the node side; the Runner recompresses
                                         it to .tar.zst on the submit side, finalize_capture)
    seats/<S>/fs_capture/listing.tsv     one row per member: path, type, mode, size, sha256 (file) or link target
    seats/<S>/fs_capture/manifest.json   FORMAT: roots, the tarball's name / size / sha256, counts, what was left out
                                         and why (credentials: paths only; caches skipped over the cap), the listing's
                                         credential-looking names and the content scan's findings (pattern names and
                                         paths, never the matched text)

What is captured: the roots (default ROOTS: /tmp, the seat user's home, the in-seat practice log directory), every
regular file, directory and symbolic link under them; hard links are kept as links to a member already written;
sockets, FIFOs and devices are listed as `special`, never read.

What is never captured (rules(), DENY_*): the credential and login paths - the platform's own list (auth files,
*.env, SSH / cloud keys, the credential tmpfs) plus every harness adapter's snapshot_exclude (fullsave.seat_spec). Each excluded
path is recorded (path only). The listing is then scanned for credential-looking names (SUSPECT_NAME: recorded as
`suspect_names`, kept) and small text members for key / token patterns (SECRET_PATTERNS, the same set as the archive's
pre-upload scan: `secret_findings`, kept; the archive blocks a unit with a hit from leaving the private copies).

The cap (default 5 GB compressed, `cap`): over it the capture is written again without the obvious reproducible caches
(CACHES + the adapter's snapshot_skip: package-manager caches, the model-provider CLIs' own binaries), recorded as
`skipped` (patterns, files, bytes, the first paths). Nothing else is ever dropped: a capture still over the cap is kept
whole (over_cap true). A capture stops early only when the output disk falls below `min_free` bytes (truncated true).
"""
import fnmatch
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import time

FORMAT = "eo-fscapture/1"
DEFAULT_CAP = 5 * 10 ** 9                 # bytes of the compressed tarball (Chi 11-05: 5 GB per seat)
DEFAULT_LEVEL = 3                         # zstd level (fast; the archive does not recompress it)
MIN_FREE = 20 * 10 ** 9                   # stop writing when the output disk has less than this left
ROOTS = ("/tmp", "$HOME", "/var/log/ro_practice")
# credential and login paths, never captured ($HOME expanded; a directory covers what is under it; fnmatch globs). The
# harnesses' own login files come on top of these from every adapter's snapshot_exclude (players/adapters.toml,
# framework/run/fullsave.py seat_spec): this module names no harness
DENY_PATHS = (
    "/dev/shm", "/run/secrets", "/tmp/eo-cred", "/tmp/eo-cred*",
    "$HOME/.ssh", "$HOME/.gnupg", "$HOME/.aws", "$HOME/.azure", "$HOME/.config/gcloud", "$HOME/.docker/config.json",
    "$HOME/.netrc", "$HOME/.git-credentials", "$HOME/.config/gh/hosts.yml", "$HOME/.huggingface/token",
    "$HOME/.cache/huggingface/token", "$HOME/.config/eo",
)
# credential file names wherever they are (fnmatch on each path component; a matching directory is left out whole)
DENY_NAMES = (".env", "*.env", ".env.*", "auth.json", ".credentials*", "credentials", "credentials.json",
              "credentials.yaml", "credentials.toml", "*.token", "*oauth*token*", "oauth_creds.json", ".netrc",
              ".git-credentials", "id_rsa*", "id_ed25519*", "id_ecdsa*", "id_dsa*", "*.pem", "*.key", "*.p12",
              "*.pfx", "*.keystore", "secrets", ".secrets", "hosts.yml", "*_key.asc", "*headers*.json", "*headers*.txt",
              "*hidden_seeds*", "*calibration_seeds*")
# obvious reproducible caches, left out only when the capture is over the cap: the package managers' caches here, the
# harnesses' own programs from every adapter's snapshot_skip (fullsave.seat_spec)
CACHES = ("$HOME/.cache/pip", "$HOME/.cache/uv", "$HOME/.local/share/uv", "$HOME/.npm", "$HOME/.nvm",
          "$HOME/.cache/yarn", "$HOME/.yarn/cache", "$HOME/.local/share/pnpm", "$HOME/.cache/pnpm", "/tmp/pip-*",
          "/tmp/uv-*", "$HOME/.local/lib/node_modules", "$HOME/.cache/node-gyp")
SUSPECT_NAME = re.compile(r"(?i)(secret|token|passw|credential|api[-_]?key|oauth|cookie|\.env$|^\.?env\.|auth)")
# (name, regex): the archive's pre-upload scan set (its SECRET_PATTERNS, the specific ones)
SECRET_PATTERNS = (
    ("anthropic_key", rb"sk-ant-[A-Za-z0-9_-]{20,}"),
    ("openai_key", rb"\bsk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{40,}"),
    ("openai_key_legacy", rb"\bsk-[A-Za-z0-9]{40,}"),
    ("hf_token", rb"\bhf_[A-Za-z0-9]{30,}"),
    ("github_token", rb"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}"),
    ("github_pat", rb"\bgithub_pat_[A-Za-z0-9_]{50,}"),
    ("aws_key_id", rb"\bAKIA[0-9A-Z]{16}\b"),
    ("google_api_key", rb"\bAIza[0-9A-Za-z_-]{35}"),
    ("private_key_block", rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("slack_token", rb"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    ("jwt", rb"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ("bearer", rb"(?i)bearer [A-Za-z0-9._~+/-]{30,}"),
    ("json_secret_field", rb'"(?:access_token|refresh_token|id_token|api_key|apiKey|client_secret|password|secret_key|'
                          rb'OPENAI_API_KEY|ANTHROPIC_API_KEY|[A-Z_]*_OAUTH_TOKEN)"\s*:\s*"[^"]{16,}"'),
)
_SECRET_ANY = re.compile(b"|".join(b"(?:" + p.replace(b"(?i)", b"") + b")" for _n, p in SECRET_PATTERNS), re.I)
_SECRET_RE = [(n, re.compile(p)) for n, p in SECRET_PATTERNS]
SCAN_MAX_FILE = 8 << 20                   # content scan: members up to this size,
SCAN_MAX_TOTAL = 2 << 30                  # at most this much in all
BINARY_EXT = (".so", ".o", ".a", ".pt", ".pth", ".ckpt", ".npz", ".npy", ".mp4", ".png", ".jpg", ".jpeg", ".gif",
              ".webp", ".zip", ".gz", ".zst", ".xz", ".bz2", ".whl", ".bin", ".safetensors", ".onnx", ".pkl", ".pyc",
              ".tar", ".mjb", ".h5", ".parquet", ".wasm", ".node", ".ttf", ".woff", ".woff2")
CHUNK = 1 << 20


def expand(paths, home):
    out = []
    for p in paths or ():
        p = str(p)
        if "$HOME" in p:
            if not home:
                continue
            p = p.replace("$HOME", home.rstrip("/") or "/")
        out.append(p.rstrip("/") or "/")
    return out


def rules(home, exclude=(), skip=(), roots=None, cap=None, level=None):
    """The capture spec of one seat (JSON): roots, deny paths and names, cache patterns, cap and level. `exclude` and
    `skip`: the Entry adapter's snapshot_exclude / snapshot_skip ($HOME as declared or expanded)."""
    rs = []
    for r in expand(roots or ROOTS, home):
        if r not in rs:
            rs.append(r)
    return {"format": FORMAT, "home": home or "", "roots": rs,
            "deny_paths": sorted(set(expand(DENY_PATHS, home) + expand(exclude, home))),
            "deny_names": list(DENY_NAMES),
            "caches": sorted(set(expand(CACHES, home) + expand(skip, home))),
            "cap": int(DEFAULT_CAP if cap is None else cap), "level": int(level or DEFAULT_LEVEL)}


def _match(path, patterns):
    for pat in patterns or ():
        p = pat.rstrip("/")
        if path == p or path.startswith(p + "/") or fnmatch.fnmatchcase(path, p):
            return pat
        if any(c in p for c in "*?[") and fnmatch.fnmatchcase(path, p + "/*"):
            return pat
    return None


def denied(path, spec):
    """The rule that keeps `path` out of every capture (a deny path, or a deny name of the path or a directory above
    it), else None."""
    why = _match(path, spec.get("deny_paths"))
    if why:
        return why
    names = spec.get("deny_names") or ()
    for part in path.strip("/").split("/"):
        for pat in names:
            if fnmatch.fnmatchcase(part, pat):
                return "name:" + pat
    return None


def _scannable(path, size):
    return 0 < size <= SCAN_MAX_FILE and not path.lower().endswith(BINARY_EXT)


def scan_bytes(data):
    """{pattern name: count} of the key / token patterns in `data` (placeholders and filler left out)."""
    out = {}
    if not _SECRET_ANY.search(data):
        return out
    for name, rx in _SECRET_RE:
        for m in rx.finditer(data):
            t = m.group(0)
            if b"placeholder" in t.lower() or re.search(rb"(.)\1{11}", t):
                continue
            out[name] = out.get(name, 0) + 1
    return out


class _Hashing(object):
    """A file object that hashes (and, when asked, keeps for the scan) what tarfile reads through it."""

    def __init__(self, f, keep):
        self.f, self.h, self.buf, self.n = f, hashlib.sha256(), (bytearray() if keep else None), 0

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        self.n += len(b)
        if self.buf is not None:
            self.buf.extend(b)
        return b


class _Counter(object):
    """Counts the bytes of the uncompressed tar stream on their way to the compressor."""

    def __init__(self, f):
        self.f, self.n = f, 0

    def write(self, b):
        self.n += len(b)
        return self.f.write(b)

    def flush(self):
        pass


def compressor():
    """("zstd", path of the binary) when a `zstd` binary is on PATH, else ("gzip", None)."""
    z = shutil.which("zstd")
    return ("zstd", z) if z else ("gzip", None)


class _Out(object):
    def __init__(self, path_base, level, kind=None):
        kind = kind or compressor()[0]
        self.kind = kind
        if kind == "zstd":
            self.path = path_base + ".tar.zst"
            self.proc = subprocess.Popen(["zstd", "-q", "-f", "-T0", "-%d" % level, "-o", self.path],
                                         stdin=subprocess.PIPE)
            self.raw = self.proc.stdin
        else:
            self.path = path_base + ".tar.gz"
            self.proc = None
            self.raw = gzip.open(self.path, "wb", compresslevel=6)
        self.count = _Counter(self.raw)

    def size(self):
        try:
            return os.path.getsize(self.path)
        except OSError:
            return 0

    def close(self):
        self.raw.close()
        if self.proc is not None and self.proc.wait() != 0:
            raise RuntimeError("zstd exited with %s" % self.proc.returncode)


def _free(path):
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize
    except OSError:
        return None


class _Run(object):
    """One pass over the sources into one tarball."""

    def __init__(self, spec, out, skip_caches, min_free, out_dir):
        self.spec, self.out, self.skip_caches, self.min_free, self.out_dir = spec, out, skip_caches, min_free, out_dir
        self.tf = tarfile.open(fileobj=out.count, mode="w|", format=tarfile.PAX_FORMAT)
        self.rows, self.seen = [], set()
        self.excluded, self.special, self.suspect, self.errors = [], [], [], []
        self.findings = {}
        self.cache = {"patterns": set(), "files": 0, "bytes": 0, "paths": []}
        self.scanned = 0
        self.truncated = False
        self._since_check = 0

    def _guard(self, n):
        self._since_check += n
        if self._since_check < (256 << 20):
            return
        self._since_check = 0
        free = _free(self.out_dir)
        if free is not None and free < self.min_free:
            self.truncated = True

    def _cache(self, path, size, isfile):
        why = _match(path, self.spec.get("caches"))
        if not why:
            return False
        self.cache["patterns"].add(why)
        if isfile:
            self.cache["files"] += 1
            self.cache["bytes"] += size
            if len(self.cache["paths"]) < 200:
                self.cache["paths"].append(path)
        return self.skip_caches

    def want(self, path, size=0, isfile=False):
        """True if `path` goes into the tarball (records why not otherwise)."""
        if path in self.seen or self.truncated:
            return False
        why = denied(path, self.spec)
        if why:
            self.excluded.append([path, why])
            return False
        if self._cache(path, size, isfile):
            return False
        return True

    def _scan_name(self, path):
        if SUSPECT_NAME.search(path.rsplit("/", 1)[-1]):
            self.suspect.append(path)

    def add_file(self, path, mode, size, mtime, f):
        ti = tarfile.TarInfo(path.lstrip("/"))
        ti.type, ti.mode, ti.size, ti.mtime = tarfile.REGTYPE, mode & 0o7777, size, int(mtime or 0)
        keep = _scannable(path, size) and self.scanned < SCAN_MAX_TOTAL
        r = _Hashing(f, keep)
        self.tf.addfile(ti, r)
        self.seen.add(path)
        self.rows.append([path, "file", oct(mode & 0o7777), size, r.h.hexdigest()])
        self._scan_name(path)
        if keep:
            self.scanned += r.n
            for name, c in scan_bytes(bytes(r.buf)).items():
                k = (path, name)
                self.findings[k] = self.findings.get(k, 0) + c
        self._guard(size)

    def add_dir(self, path, mode, mtime):
        ti = tarfile.TarInfo(path.lstrip("/") or ".")
        ti.type, ti.mode, ti.mtime = tarfile.DIRTYPE, mode & 0o7777, int(mtime or 0)
        self.tf.addfile(ti)
        self.seen.add(path)
        self.rows.append([path, "dir", oct(mode & 0o7777), 0, ""])

    def add_link(self, path, mode, target, mtime, hard=False):
        if hard:
            tpath = "/" + target.lstrip("/")
            if tpath not in self.seen:
                self.special.append([path, "hardlink to an absent member"])
                return
            target = tpath.lstrip("/")
        ti = tarfile.TarInfo(path.lstrip("/"))
        ti.type = tarfile.LNKTYPE if hard else tarfile.SYMTYPE
        ti.linkname, ti.mode, ti.mtime = target, mode & 0o7777, int(mtime or 0)
        self.tf.addfile(ti)
        self.seen.add(path)
        self.rows.append([path, "hardlink" if hard else "link", oct(mode & 0o7777), 0, target])
        self._scan_name(path)

    # ------------------------------------------------------------------ sources
    def from_tar(self, root, stream):
        """A `docker cp <root> -` stream: members named after the root's last component."""
        parent = root.rstrip("/").rsplit("/", 1)[0] or "/"
        with tarfile.open(fileobj=stream, mode="r|*") as tin:
            for m in tin:
                name = m.name.lstrip("./")
                if any(p == ".." for p in name.split("/")):
                    self.special.append([name, "unsafe name"])
                    continue
                path = (parent.rstrip("/") + "/" + name) if name else root
                path = "/" + path.strip("/")
                if self.truncated:
                    break
                if m.isfile():
                    if not self.want(path, m.size, True):
                        continue
                    self.add_file(path, m.mode, m.size, m.mtime, tin.extractfile(m))
                elif m.isdir():
                    if self.want(path):
                        self.add_dir(path, m.mode, m.mtime)
                elif m.issym():
                    if self.want(path):
                        self.add_link(path, m.mode, m.linkname, m.mtime)
                elif m.islnk():
                    if self.want(path):
                        lname = m.linkname.lstrip("./")
                        self.add_link(path, m.mode, parent.rstrip("/") + "/" + lname, m.mtime, hard=True)
                else:
                    self.special.append([path, "special file"])

    def from_dir(self, root, host):
        """A seat root found at `host` on this machine (the apptainer node: the seat's bind directories)."""
        if not os.path.lexists(host):
            return False
        inodes = {}

        def one(sp, hp):
            try:
                st = os.lstat(hp)
            except OSError as e:
                self.errors.append([sp, type(e).__name__])
                return False
            if stat.S_ISDIR(st.st_mode):
                if not self.want(sp):
                    return False
                self.add_dir(sp, st.st_mode, st.st_mtime)
                return True
            if stat.S_ISLNK(st.st_mode):
                if self.want(sp):
                    self.add_link(sp, st.st_mode, os.readlink(hp), st.st_mtime)
                return False
            if stat.S_ISREG(st.st_mode):
                if not self.want(sp, st.st_size, True):
                    return False
                key = (st.st_dev, st.st_ino)
                if st.st_nlink > 1 and key in inodes:
                    self.add_link(sp, st.st_mode, inodes[key], st.st_mtime, hard=True)
                    return False
                try:
                    with open(hp, "rb") as f:
                        self.add_file(sp, st.st_mode, st.st_size, st.st_mtime, _Exact(f, st.st_size))
                    if st.st_nlink > 1:
                        inodes[key] = sp
                except OSError as e:
                    self.errors.append([sp, type(e).__name__])
                return False
            self.special.append([sp, "special file"])
            return False

        if not one(root, host):
            return True
        for d, dnames, fnames in os.walk(host):
            sd = root.rstrip("/") + d[len(host):] if d != host else root
            keep = []
            for x in sorted(dnames):
                if self.truncated:
                    break
                if one((sd.rstrip("/") + "/" + x), os.path.join(d, x)):
                    keep.append(x)
            dnames[:] = keep
            for x in sorted(fnames):
                if self.truncated:
                    break
                one((sd.rstrip("/") + "/" + x), os.path.join(d, x))
        return True

    def close(self):
        self.tf.close()
        self.out.close()


class _Exact(object):
    """A file read as exactly `size` bytes (a file that grows or shrinks while it is read: padded / cut, so the tar
    stays consistent with its header)."""

    def __init__(self, f, size):
        self.f, self.left = f, size

    def read(self, n=-1):
        if self.left <= 0:
            return b""
        n = self.left if n is None or n < 0 else min(n, self.left)
        b = self.f.read(n)
        if len(b) < n:
            b += b"\0" * (n - len(b))
        self.left -= len(b)
        return b


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def capture(sources, out_dir, spec, seat="", kind=None, min_free=MIN_FREE):
    """Write the capture of one seat into out_dir and return its manifest. sources: [(seat root, "tar", opener)]
    (opener() -> a binary file streaming `docker cp <root> -`, read once per pass; may return None when the root is
    absent) or [(seat root, "dir", host path)]. Over spec["cap"] the capture is written once more without the caches."""
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    t0 = time.time()
    base = os.path.join(out_dir, "fs")
    cap = int(spec.get("cap") or DEFAULT_CAP)
    run, first, size_first = None, None, None
    for skip in (False, True):
        out = _Out(base, int(spec.get("level") or DEFAULT_LEVEL), kind)
        run = _Run(spec, out, skip, min_free, out_dir)
        found = []
        try:
            for root, how, src in sources:
                if run.truncated:
                    break
                if how == "dir":
                    if run.from_dir(root, src):
                        found.append(root)
                    continue
                stream = src()
                if stream is None:
                    continue
                try:
                    run.from_tar(root, stream)
                    found.append(root)
                except tarfile.ReadError as e:
                    run.errors.append([root, "unreadable stream: %s" % str(e)[:120]])
                finally:
                    close = getattr(stream, "close", None)
                    if close:
                        close()
        finally:
            run.close()
        size = out.size()
        if skip or size <= cap or not run.cache["files"] or run.truncated:
            break
        first, size_first = run, size            # its cache tally is what the second pass leaves out
        os.unlink(out.path)                      # over the cap with caches in it: once more without them
    names = [x for x in os.listdir(out_dir) if x.startswith("fs.tar.") and os.path.join(out_dir, x) != out.path]
    for x in names:                              # a stale tarball of another compressor (a re-run)
        os.unlink(os.path.join(out_dir, x))
    with open(os.path.join(out_dir, "listing.tsv"), "w") as f:
        f.write("# path\ttype\tmode\tsize\tsha256_or_target\n")
        for r in run.rows:
            f.write("\t".join(str(x).replace("\t", " ").replace("\n", " ") for x in r) + "\n")
    tally = (first or run).cache
    skipped = {"patterns": sorted(tally["patterns"]), "files": tally["files"], "bytes": tally["bytes"],
               "paths": tally["paths"], "size_with_caches": size_first} if run.skip_caches else None
    man = {"format": FORMAT, "seat": seat, "roots": spec.get("roots"), "roots_found": found,
           "tarball": os.path.basename(out.path), "compressor": out.kind, "level": int(spec.get("level") or 3),
           "tar_bytes": out.count.n, "bytes": out.size(), "sha256": _sha256(out.path),
           "files": sum(1 for r in run.rows if r[1] == "file"), "dirs": sum(1 for r in run.rows if r[1] == "dir"),
           "links": sum(1 for r in run.rows if r[1] in ("link", "hardlink")),
           "content_bytes": sum(r[3] for r in run.rows if r[1] == "file"),
           "excluded": {"count": len(run.excluded), "paths": run.excluded[:2000],
                        "rules": {"deny_paths": spec.get("deny_paths"), "deny_names": spec.get("deny_names")}},
           "caches": {"patterns": sorted(run.cache["patterns"]), "files": run.cache["files"],
                      "bytes": run.cache["bytes"]},
           "skipped": skipped, "cap": cap, "over_cap": out.size() > cap, "truncated": run.truncated,
           "suspect_names": run.suspect[:2000],
           "secret_findings": [{"path": p, "pattern": n, "count": c} for (p, n), c in sorted(run.findings.items())],
           "scanned_bytes": run.scanned, "special": run.special[:500], "errors": run.errors[:200],
           "taken_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    return man


def finalize_capture(out_dir, level=None):
    """On the submit side: a node capture written as .tar.gz (no zstd binary on the node) recompressed to .tar.zst,
    the decompressed streams checked equal, the manifest updated (tarball, compressor, bytes, sha256). Returns the
    manifest (None without one)."""
    mp = os.path.join(out_dir, "manifest.json")
    if not os.path.isfile(mp):
        return None
    with open(mp) as f:
        man = json.load(f)
    gz = os.path.join(out_dir, man.get("tarball") or "")
    if not gz.endswith(".tar.gz") or not os.path.isfile(gz) or not shutil.which("zstd"):
        return man
    zst = gz[:-3] + ".zst"
    h1, h2 = hashlib.sha256(), hashlib.sha256()
    p = subprocess.Popen(["zstd", "-q", "-f", "-T0", "-%d" % int(level or man.get("level") or 3), "-o", zst],
                         stdin=subprocess.PIPE)
    with gzip.open(gz, "rb") as fi:
        while True:
            b = fi.read(CHUNK)
            if not b:
                break
            h1.update(b)
            p.stdin.write(b)
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("zstd failed on %s" % gz)
    d = subprocess.Popen(["zstd", "-dc", "-q", zst], stdout=subprocess.PIPE)
    while True:
        b = d.stdout.read(CHUNK)
        if not b:
            break
        h2.update(b)
    d.stdout.close()
    if d.wait() != 0 or h1.hexdigest() != h2.hexdigest():
        os.unlink(zst)
        raise RuntimeError("%s: the recompressed stream differs" % gz)
    os.unlink(gz)                                 # the same tar, now as .tar.zst (checked above)
    man.update(tarball=os.path.basename(zst), compressor="zstd", recompressed_from="gzip", bytes=os.path.getsize(zst),
               sha256=_sha256(zst), tar_sha256=h1.hexdigest())
    man["over_cap"] = man["bytes"] > int(man.get("cap") or DEFAULT_CAP)
    with open(mp, "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    return man


def tar_stream(cid, root, docker="docker"):
    """opener for a container's root: `docker cp <cid>:<root> -` as a stream (None when the root is absent)."""
    def opener():
        p = subprocess.Popen([docker, "cp", "%s:%s" % (cid, root), "-"], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        head = p.stdout.read(512)
        if not head:
            p.wait()
            return None
        return _ProcStream(p, head)
    return opener


class _ProcStream(object):
    def __init__(self, p, head):
        self.p, self.head = p, head

    def read(self, n=-1):
        if self.head:
            if n is None or n < 0:
                b, self.head = self.head + self.p.stdout.read(), b""
                return b
            b, self.head = self.head[:n], self.head[n:]
            if len(b) < n:
                b += self.p.stdout.read(n - len(b))
            return b
        return self.p.stdout.read(n)

    def close(self):
        try:
            self.p.stdout.close()
        finally:
            if self.p.poll() is None:
                self.p.terminate()
            self.p.wait()


def main(argv):
    """python3 fscapture.py SPEC.json OUT_DIR SEAT ROOT=HOSTPATH ... (the apptainer node's controller)."""
    with open(argv[0]) as f:
        spec = json.load(f)
    srcs = [(a.split("=", 1)[0], "dir", a.split("=", 1)[1]) for a in argv[3:]]
    man = capture(srcs, argv[1], spec, seat=argv[2])
    print(json.dumps({k: man[k] for k in ("tarball", "bytes", "files", "over_cap", "truncated")}))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
