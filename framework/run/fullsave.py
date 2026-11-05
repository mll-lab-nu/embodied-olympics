"""Save everything (Chi 11-05): what a Run keeps beyond the match record, for every evaluation match.

Three additions, each its own switch in the Runner's options (save_everything = the default of all three: on for an
official fixture, off for dev / CI runs; EO_SAVE_EVERYTHING=0|1 overrides it for a runner process):
  fs_capture     each seat's /tmp, home and in-seat practice log directory outside /app/output, at the match's end and
                 on a void or aborted Run before its containers go: seats/<S>/fs_capture/ (framework/run/fscapture.py;
                 credentials never; cap fs_capture_cap, default 5 GB compressed per seat)
  think_raw      each seat's raw model traffic from its metering proxy (RO_THINK_RAW=1 in the world: core/launch.py,
                 players/metering/think_proxy.py): world/think_raw_<S>.jsonl.zst, one line per call, linked to
                 think_calls_<S>.jsonl by seq and epoch, credentials redacted
  practice_log   the practice service's operation journal (core/practicelog.py, written in the service's own
                 container, which the seat cannot reach): world/practice_<S>.jsonl (always on: it is small)
finalize() runs after the backend's collect, on the Runner's host: a raw log the proxy wrote as gzip members (the sim
images have no zstd module) recompressed to .jsonl.zst (checked: the same bytes), a node capture written as .tar.gz
recompressed to .tar.zst, and platform/fullsave.json: what was saved, where, how big, and what was left out.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from . import canon, ids
from . import fscapture

PRACTICE_JOURNAL = "/tmp/eo_practice/journal.jsonl"   # = core/taskspec.py PRACTICE_JOURNAL's default (core 0.5.36)
RAW_LEVEL = 10                                         # zstd level of the recompressed raw log (with --long)
RAW_LONG = 27                                          # zstd window log: decodable by any zstd without --long flags
CHUNK = 8 << 20


def _flag(v) -> bool | None:
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def settings(fixture: dict | None, options: dict | None) -> dict:
    """{"fs_capture", "think_raw", "practice_log": bool, "fs_cap": bytes, "fs_level", "fs_roots"} for one Run."""
    o = options or {}
    base = _flag(os.environ.get("EO_SAVE_EVERYTHING"))
    if base is None:
        base = _flag(o.get("save_everything"))
    if base is None:
        base = (fixture or {}).get("kind") == "official"
    cap = o.get("fs_capture_cap") or os.environ.get("EO_FS_CAPTURE_CAP")
    if isinstance(cap, str):
        from .tasks import size_bytes  # noqa: PLC0415
        cap = size_bytes(cap) if not cap.isdigit() else int(cap)
    out = {"fs_capture": base, "think_raw": base, "practice_log": True,
           "fs_cap": int(cap or fscapture.DEFAULT_CAP), "fs_level": int(o.get("fs_capture_level") or 3),
           "fs_roots": list(o.get("fs_capture_roots") or fscapture.ROOTS)}
    for k in ("fs_capture", "think_raw", "practice_log"):
        v = _flag(o.get(k))
        if v is not None:
            out[k] = v
    return out


def adapter_paths() -> tuple[list, list]:
    """(every harness adapter's snapshot_exclude, every one's snapshot_skip) from players/adapters.toml: a seat's capture
    leaves out every harness's login files, whichever harness the seat ran (a program may have copied one)."""
    from . import entries as entmod  # noqa: PLC0415
    try:
        ads = entmod.pl().adapters()
    except Exception:  # noqa: BLE001
        return [], []
    exc, skip = set(), set()
    for t in ads.values():
        if isinstance(t, dict):
            exc |= set(t.get("snapshot_exclude") or [])
            skip |= set(t.get("snapshot_skip") or [])
    return sorted(exc), sorted(skip)


def seat_spec(plan, seat: str, home: str | None) -> dict:
    """The fscapture spec of one seat: the platform's credential rules + every adapter's snapshot_exclude (the Entry's
    own included) and snapshot_skip (the caches left out over the cap)."""
    save = getattr(plan, "save", None) or {}
    sp = (getattr(plan, "snapshot_paths", None) or {}).get(seat) or {}
    exc, skip = adapter_paths()
    return fscapture.rules(home, exclude=list(sp.get("exclude") or ()) + exc, skip=list(sp.get("skip") or ()) + skip,
                           roots=save.get("fs_roots"), cap=save.get("fs_cap"), level=save.get("fs_level"))


def capture_container(plan, events, seat: str, cid: str | None, home: str | None, run_dir: Path) -> dict | None:
    """The seat's filesystem capture from its (running or stopped) container (the docker backends)."""
    if not cid:
        events.add("fs_capture_failed", seat=seat, error="no container")
        return None
    spec = seat_spec(plan, seat, home)
    out = Path(run_dir) / "seats" / seat / "fs_capture"
    try:
        man = fscapture.capture([(r, "tar", fscapture.tar_stream(cid, r)) for r in spec["roots"]], str(out), spec,
                                seat=seat)
    except Exception as e:  # noqa: BLE001  (a capture failure never fails the Run's collect)
        events.add("fs_capture_failed", seat=seat, error=f"{type(e).__name__}: {e}"[:300])
        return None
    events.add("fs_capture", seat=seat, **_brief(man))
    return man


def _brief(man: dict) -> dict:
    return {k: man.get(k) for k in ("tarball", "bytes", "files", "over_cap", "truncated")} | {
        "excluded": (man.get("excluded") or {}).get("count", 0),
        "skipped_bytes": (man.get("skipped") or {}).get("bytes", 0),
        "secret_findings": len(man.get("secret_findings") or []), "suspect_names": len(man.get("suspect_names") or [])}


def practice_from_container(project, svc: str, seat: str, run_dir: Path, events) -> bool:
    """world/practice_<seat>.jsonl from the seat's practice service container (docker cp; a stopped one too)."""
    dst = Path(run_dir) / "world" / f"practice_{seat}.jsonl"
    try:
        ok = project.cp_out(svc, PRACTICE_JOURNAL, dst)
    except Exception:  # noqa: BLE001
        ok = False
    if ok and dst.is_file():
        events.add("practice_journal", seat=seat, bytes=dst.stat().st_size)
        return True
    return False


# ------------------------------------------------------------------------------------------------- finalize
def gz_members(path: Path):
    """The decompressed bytes of each complete gzip member of a file, in order; a last member cut off (a proxy killed
    mid-write) is dropped and reported: yields (bytes, None) per member, then (None, "cut") if the tail was cut."""
    import zlib  # noqa: PLC0415
    d, cur = zlib.decompressobj(31), []
    with open(path, "rb") as f:
        pending = b""
        while True:
            data = pending or f.read(CHUNK)
            pending = b""
            if not data:
                break
            try:
                cur.append(d.decompress(data))
            except zlib.error:
                yield None, "corrupt"
                return
            if d.eof:
                cur.append(d.flush())
                yield b"".join(cur), None
                cur, pending, d = [], d.unused_data, zlib.decompressobj(31)
    if cur and any(cur):
        yield None, "cut"


def _gz_to_zst(src: Path, dst: Path) -> dict:
    """Recompress a stream of gzip members (one raw-log line each) to one zstd file; the decompressed bytes checked
    equal. A cut last member is left out (truncated_tail)."""
    h1, h2, n, cut = hashlib.sha256(), hashlib.sha256(), 0, None
    tmp = dst.with_name(dst.name + ".part")
    p = subprocess.Popen(["zstd", "-q", "-f", "-T0", f"-{RAW_LEVEL}", f"--long={RAW_LONG}", "-o", str(tmp)],
                         stdin=subprocess.PIPE)
    try:
        for b, why in gz_members(src):
            if b is None:
                cut = why
                break
            h1.update(b)
            n += len(b)
            p.stdin.write(b)
    finally:
        p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"zstd failed on {src}")
    d = subprocess.Popen(["zstd", "-dc", "-q", f"--long={RAW_LONG}", str(tmp)], stdout=subprocess.PIPE)
    while True:
        b = d.stdout.read(CHUNK)
        if not b:
            break
        h2.update(b)
    d.stdout.close()
    if d.wait() != 0 or h1.hexdigest() != h2.hexdigest():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{src}: the recompressed stream differs")
    os.replace(tmp, dst)
    if cut:                                       # keep the original next to it: its cut tail is not in the .zst
        os.replace(src, src.with_name(src.name + ".cut"))
    else:
        src.unlink()                              # the same lines, now as one zstd file (checked above)
    return {"bytes_raw": n, "sha256_raw": h1.hexdigest(), "truncated_tail": bool(cut), **({"tail": cut} if cut else {})}


def finalize(run_dir: Path, events=None, save: dict | None = None) -> dict:
    """After collect: the raw logs recompressed to .jsonl.zst, node captures to .tar.zst, platform/fullsave.json."""
    run_dir = Path(run_dir)
    world = run_dir / "world"
    rep = {"schema": "eo-fullsave/1", "settings": save or {}, "think_raw": {}, "practice": {}, "fs_capture": {},
           "errors": [], "at": ids.utc_now()}
    have_zstd = bool(shutil.which("zstd"))
    for f in sorted(world.glob("think_raw_*.jsonl.gz")) if world.is_dir() else []:
        seat = f.name[len("think_raw_"):-len(".jsonl.gz")]
        dst = f.with_name(f"think_raw_{seat}.jsonl.zst")
        if not have_zstd:
            rep["think_raw"][seat] = {"file": f"world/{f.name}", "bytes": f.stat().st_size, "note": "no zstd here"}
            continue
        try:
            if dst.exists():                      # a proxy with a zstd module wrote some calls already
                dst = f.with_name(f"think_raw_{seat}.gz.jsonl.zst")
            r = _gz_to_zst(f, dst)
            rep["think_raw"][seat] = {"file": f"world/{dst.name}", "bytes": dst.stat().st_size,
                                      "recompressed_from": "gzip", **r}
        except Exception as e:  # noqa: BLE001
            rep["errors"].append(f"think_raw {seat}: {type(e).__name__}: {e}"[:300])
    for f in sorted(world.glob("think_raw_*.jsonl.zst")) if world.is_dir() else []:
        seat = f.name[len("think_raw_"):].split(".", 1)[0]
        rep["think_raw"].setdefault(seat, {"file": f"world/{f.name}", "bytes": f.stat().st_size})
    for f in sorted(world.glob("practice_*.jsonl")) if world.is_dir() else []:
        seat = f.name[len("practice_"):-len(".jsonl")]
        try:
            import importlib.util  # noqa: PLC0415  (core/ is not a package of the framework)
            spec = importlib.util.spec_from_file_location(
                "eo_practicelog", Path(__file__).resolve().parents[2] / "core" / "practicelog.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            chain = mod.verify(str(f))
        except Exception as e:  # noqa: BLE001
            chain = {"ok": None, "error": f"{type(e).__name__}: {e}"[:200]}
        rep["practice"][seat] = {"file": f"world/{f.name}", "bytes": f.stat().st_size, "chain": chain}
    for d in sorted((run_dir / "seats").glob("*/fs_capture")) if (run_dir / "seats").is_dir() else []:
        seat = d.parent.name
        try:
            man = fscapture.finalize_capture(str(d))
        except Exception as e:  # noqa: BLE001
            rep["errors"].append(f"fs_capture {seat}: {type(e).__name__}: {e}"[:300])
            man = None
        if man:
            rep["fs_capture"][seat] = {"dir": f"seats/{seat}/fs_capture", **_brief(man), "sha256": man.get("sha256"),
                                       "content_bytes": man.get("content_bytes"), "cap": man.get("cap")}
    if events is not None:
        events.add("fullsave", think_raw=sorted(rep["think_raw"]), practice=sorted(rep["practice"]),
                   fs_capture=sorted(rep["fs_capture"]), errors=len(rep["errors"]))
    canon.write_json(run_dir / "platform" / "fullsave.json", rep)
    return rep
