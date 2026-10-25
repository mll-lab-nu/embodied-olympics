"""Crash artefacts in a Run's collected files: core dumps are left behind, and recorded.

A program that crashes in a seat (or in the world) can leave a core dump in its working directory: a seat's
/app/output then holds files of a gigabyte or more each, which the backend would copy back, the Runner would seal
into the evidence and every later reader would carry along. They are never evidence of the match (the seat's
programs and logs are), so the backends leave them out of what they collect and record that they happened:

  platform/crash_artifacts.json   {"rule": ..., "excluded": [{path, bytes, kind}]} (path relative to the Run dir)
  platform/events.jsonl           one `crash_artifact_excluded` event per file (seat, path, bytes, kind)

framework/analyze shows them (platform.crash_artifacts and a finding per seat).

What counts (by name AND content, so a program's own `core.py` or `core/` is never touched):
  core_dump       an ELF core file (e_type ET_CORE) named core, core.*, core_*, *.core or vgcore.*: the kernel's
                  default core_pattern names (core, core.<pid>, core.<exe>.<time>...) and valgrind's
  gpu_core_dump   a CUDA GPU core dump (*.nvcudmp)

Remote side (apptainer's submit host): scan_cmd() lists the candidates with find + od (POSIX tools only); the
backend passes rsync_excludes() of the matches to its copy so the bytes never travel. Any side: prune() removes
what is left in a local copy (docker cp copies everything; a dump written while the copy ran).
"""
from __future__ import annotations

import fnmatch
import os
import shlex
from pathlib import Path

from framework.run import canon

RULE = ("ELF core files named core, core.*, core_*, *.core or vgcore.*, and CUDA GPU core dumps (*.nvcudmp), are "
        "not collected; each is recorded here")
CORE_GLOBS = ("core", "core.*", "core_*", "*.core", "vgcore.*")
GPU_GLOBS = ("*.nvcudmp",)
HEAD_BYTES = 18                     # e_ident (16) + e_type (2)
FILE = "crash_artifacts.json"


def _named(name: str, globs) -> bool:
    return any(fnmatch.fnmatchcase(name, g) for g in globs)


def kind_of(name: str, head: bytes) -> str | None:
    """The crash artefact a file is (core_dump / gpu_core_dump), from its name and its first HEAD_BYTES; else None."""
    if _named(name, GPU_GLOBS):
        return "gpu_core_dump"
    if not _named(name, CORE_GLOBS) or len(head) < HEAD_BYTES or head[:4] != b"\x7fELF":
        return None
    e_type = head[16:18]
    order = {1: "little", 2: "big"}.get(head[5])
    return "core_dump" if order and int.from_bytes(e_type, order) == 4 else None


def candidate(name: str) -> bool:
    return _named(name, CORE_GLOBS) or _named(name, GPU_GLOBS)


def scan_local(root: str | Path) -> list[dict]:
    """[{rel, bytes, kind}] of the crash artefacts under a local directory (symlinks are not followed)."""
    root = Path(root)
    out = []
    if not root.is_dir():
        return out
    for d, _dirs, files in os.walk(root):
        for n in files:
            if not candidate(n):
                continue
            p = Path(d) / n
            try:
                if p.is_symlink() or not p.is_file():
                    continue
                with p.open("rb") as f:
                    head = f.read(HEAD_BYTES)
                size = p.stat().st_size
            except OSError:
                continue
            k = kind_of(n, head)
            if k:
                out.append({"rel": p.relative_to(root).as_posix(), "bytes": size, "kind": k})
    return sorted(out, key=lambda r: r["rel"])


def scan_cmd(root: str) -> str:
    """A shell command listing the candidates under `root` on another machine: `<bytes>\\t<hex head>\\t<path>` lines
    (POSIX find / wc / od; prints nothing when `root` does not exist). parse_scan() decides which are artefacts."""
    names = " -o ".join(f"-name {shlex.quote(g)}" for g in CORE_GLOBS + GPU_GLOBS)
    per = ('for f do s=$(wc -c <"$f" 2>/dev/null) || continue; '
           f'h=$(od -An -tx1 -N{HEAD_BYTES} "$f" 2>/dev/null | tr -d " \\n"); '
           'printf "%s\\t%s\\t%s\\n" "$s" "$h" "$f"; done')
    q = shlex.quote(root)
    return (f"[ -d {q} ] || exit 0; find {q} -type f \\( {names} \\) "
            f"-exec sh -c {shlex.quote(per)} sh {{}} + 2>/dev/null; true")


def parse_scan(text: str, root: str) -> list[dict]:
    """scan_cmd()'s output -> [{rel, bytes, kind}] of the crash artefacts (relative to `root`)."""
    base = root.rstrip("/") + "/"
    out = []
    for line in (text or "").splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3 or not parts[2].startswith(base):
            continue
        size, hexhead, path = parts
        try:
            head = bytes.fromhex(hexhead.strip())
            n = int(size.strip())
        except ValueError:
            continue
        k = kind_of(path.rsplit("/", 1)[-1], head)
        if k:
            out.append({"rel": path[len(base):], "bytes": n, "kind": k})
    return sorted(out, key=lambda r: r["rel"])


def _rsync_literal(rel: str) -> str:
    # rsync reads a backslash as an escape only in a pattern that has a wildcard; escape them all when there is one
    if any(c in rel for c in "*?["):
        rel = "".join("\\" + c if c in "*?[]\\" else c for c in rel)
    return "/" + rel


def rsync_excludes(rows: list[dict]) -> list[str]:
    """rsync arguments that leave these files (relative to the copied directory) out of the copy."""
    return [f"--exclude={_rsync_literal(r['rel'])}" for r in rows]


def prune(root: str | Path) -> list[dict]:
    """Remove the crash artefacts from a local copy; [{rel, bytes, kind}] of what was removed."""
    rows = scan_local(root)
    for r in rows:
        try:
            (Path(root) / r["rel"]).unlink()
        except OSError:
            pass
    return rows


def copytree_ignore(src: str | Path, sink: list):
    """An `ignore` for shutil.copytree(src, ...): the crash artefacts are not copied, and are appended to `sink`
    as [{rel, bytes, kind}] (relative to `src`)."""
    src = Path(src)

    def ignore(d, names):
        skip = set()
        for n in names:
            if not candidate(n):
                continue
            p = Path(d) / n
            try:
                if p.is_symlink() or not p.is_file():
                    continue
                with p.open("rb") as f:
                    k = kind_of(n, f.read(HEAD_BYTES))
                if k:
                    sink.append({"rel": p.relative_to(src).as_posix(), "bytes": p.stat().st_size, "kind": k})
                    skip.add(n)
            except OSError:
                continue
        return skip
    return ignore


class Ledger:
    """The crash artefacts one Run's collect left out: noted per copied directory, written once at the end."""

    def __init__(self, run_dir: str | Path, events=None):
        self.run_dir = Path(run_dir)
        self.events = events
        self.rows: list[dict] = []
        self._seen: set = set()

    def note(self, local: str | Path, rows: list[dict], seat: str | None = None) -> None:
        """`rows` (relative to the local directory `local`, which lies inside the Run dir) were not collected."""
        try:
            prefix = Path(local).resolve().relative_to(self.run_dir.resolve()).as_posix()
        except ValueError:
            prefix = str(local)
        for r in rows:
            path = f"{prefix}/{r['rel']}" if prefix not in ("", ".") else r["rel"]
            if path in self._seen:
                continue
            self._seen.add(path)
            row = {"path": path, "bytes": int(r["bytes"]), "kind": r["kind"], **({"seat": seat} if seat else {})}
            self.rows.append(row)
            if self.events is not None:
                self.events.add("crash_artifact_excluded", **row)

    def write(self) -> list[dict]:
        """platform/crash_artifacts.json when anything was left out (no file otherwise); the rows."""
        if self.rows:
            rows = sorted(self.rows, key=lambda r: r["path"])
            canon.write_json(self.run_dir / "platform" / FILE,
                             {"rule": RULE, "excluded": rows, "bytes": sum(r["bytes"] for r in rows)})
        return list(self.rows)
