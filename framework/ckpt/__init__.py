"""Controller checkpoints (opponent_capability_design section 4.1): every backend saves, at every deploy event of a
seat, a restartable snapshot of what that seat deployed (framework/ckpt/snap.py: the mechanism, standard library only),
numbered per seat and linked to the world's deployment rows (core/deploys.py) after the match (link.py).

Where they live: <run>/controllers/<seat>/ (index.jsonl, snap_NNN.json), the contents in the store
<runs>/_controllers/{blobs,weights}/ (content-addressed, shared by every Run). The Run's evidence (framework/run/
evidence.py: task, world, platform, carry, seats) never includes controllers/: a snapshot is a diagnostic, never part of
the match record, its replay or any hash, and never shown to the agent.

    config(task, runs_dir, options) -> the Plan's `controllers` (None: off)
    Watcher                      the runner-side poller of the docker backends (one thread, every seat), and the
                                 seats' GPU usage sampler next to it (gpu.py: its own thread)
    link.finalize(run_dir, ...)  after collect: deploy rows <-> snapshots, controller.toml, summary.json, and each
                                 seat's resources.json (resources.py: cumulative wall time, model calls, tokens, GPU
                                 time allocated and used at every snapshot)

Settings: the TaskSpec's `controller_checkpoint` {weights_quota, roots, poll_s} (the same for every entrant), else the
defaults below; $EO_CKPT=off turns them off (tests); $EO_CKPT_WEIGHTS_QUOTA overrides the quota (dev runs only).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from . import snap

DEFAULT_ROOTS = ["/app", "$HOME", "/tmp"]


def _players_markers() -> list:
    try:
        from framework.run import entries  # noqa: PLC0415
        return list(entries.pl().shell_markers())
    except Exception:  # noqa: BLE001
        return []


def config(task, runs_dir: Path, options: dict | None = None) -> dict | None:
    """The Plan's controller-checkpoint settings (None when turned off)."""
    if os.environ.get("EO_CKPT", "on").lower() in ("off", "0", "no", "false"):
        return None
    from framework.run.tasks import size_bytes  # noqa: PLC0415
    ts = getattr(task, "taskspec", None) or {}
    cc = dict(ts.get("controller_checkpoint") or {}) if isinstance(ts, dict) else {}
    cc.update((options or {}).get("controller_checkpoint") or {})
    quota = cc.get("weights_quota", snap.DEFAULT_QUOTA)
    if os.environ.get("EO_CKPT_WEIGHTS_QUOTA"):
        quota = os.environ["EO_CKPT_WEIGHTS_QUOTA"]
    q = size_bytes(quota) if isinstance(quota, str) else int(quota)
    return {"enabled": True, "weights_quota": int(q if q is not None else snap.DEFAULT_QUOTA),
            "roots": list(cc.get("roots") or DEFAULT_ROOTS), "poll_s": float(cc.get("poll_s") or snap.POLL_S),
            "small_max": int(cc.get("small_max") or snap.SMALL_MAX), "markers": _players_markers(),
            "store": str(Path(runs_dir) / "_controllers")}


def rules_for(cfg: dict, paths: dict | None, home: str) -> snap.Rules:
    """A seat's snap.Rules: the configured roots, the Entry's snapshot exclude / skip paths ($HOME expanded)."""
    from framework.run.entries import expand_home  # noqa: PLC0415
    paths = paths or {}
    return snap.Rules(expand_home(cfg["roots"], home), exclude=expand_home(paths.get("exclude") or [], home),
                      skip=expand_home(paths.get("skip") or [], home), markers=cfg.get("markers") or [],
                      home=home, small_max=cfg.get("small_max") or snap.SMALL_MAX)


def team_path(task, seat: str) -> str | None:
    """The seat path of the seat's own team workspace copy (the TaskSpec side's team_space.path, e.g. /team; a format
    with several seats per side), None when the seat's side has none."""
    ts = getattr(task, "taskspec", None) or {}
    for sd in ((ts.get("slots") or {}).get("sides") or []) if isinstance(ts, dict) else []:
        if seat in [x.get("id") for x in sd.get("seats") or []]:
            p = (sd.get("team_space") or {}).get("path")
            return str(p).rstrip("/") or None if p else None
    return None


def team_volume(volumes, path: str | None) -> str | None:
    """The named volume a seat container mounts at its team workspace path ([(kind, source, target, ro)], the
    backend's container volumes), None when there is none."""
    if not path:
        return None
    for kind, src, dst, _ro in volumes or []:
        if kind != "bind" and str(dst).rstrip("/") == path:
            return src
    return None


def take_team_copy(seat: str, reader, store, out, path: str, why: str = "end", log=None) -> dict | None:
    """snap.team_copy() that never raises into the backend (a failure is logged and left out: the replay then starts
    without the copy, as for a Run from before it was kept)."""
    try:
        return snap.team_copy(seat, reader, store, str(out), path, why=why)
    except Exception as e:  # noqa: BLE001
        (log or (lambda *a: None))(f"ckpt {seat}: team copy {path}: {type(e).__name__}: {e}")
        return None


class Watcher:
    """The docker backends' controller snapshots: one thread polling every seat (seats: {seat: (reader, rules,
    image)}); finish() takes each seat's last snapshot (the match end) and stops. Never raises into the backend."""

    def __init__(self, run_dir: Path, cfg: dict, seats: dict, clock=None, log=None, gpu=None, team=None):
        self.cfg = cfg
        self.team = dict(team or {})              # {seat: (reader of the team workspace copy, its seat path)}
        self.gpu = gpu                            # gpu.Meter: the seats' measured GPU use (its own thread)
        self.out = Path(run_dir) / "controllers"
        self.out.mkdir(parents=True, exist_ok=True)
        store = snap.Store(cfg["store"])
        self.log = log or (lambda *a: None)
        self.snappers = {s: snap.Snapshotter(s, r, store, str(self.out), rules, quota=cfg["weights_quota"],
                                             clock=clock, image=image, log=self.log, poll_s=cfg["poll_s"])
                         for s, (r, rules, image) in seats.items()}
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.finished = False

    def start(self) -> "Watcher":
        if self.gpu is not None:
            try:
                self.gpu.start()
            except Exception as e:  # noqa: BLE001
                self.log(f"gpu usage sampler: {type(e).__name__}: {e}")
        self.thread = threading.Thread(target=self._loop, name="eo-ckpt", daemon=True)
        self.thread.start()
        return self

    def _loop(self) -> None:
        while not self.stop_ev.is_set():
            for sn in self.snappers.values():
                if self.stop_ev.is_set():
                    break
                with self.lock:
                    try:
                        sn.poll()
                    except Exception as e:  # noqa: BLE001
                        self.log(f"ckpt {sn.seat}: {type(e).__name__}: {e}")
            self.stop_ev.wait(self.cfg["poll_s"])

    def finish(self, why: str = "end", timeout: float = 300.0) -> None:
        """The last snapshot of every seat (the seats still running), then stop."""
        if self.finished:
            return
        self.finished = True
        self.stop_ev.set()
        if self.thread is not None:
            self.thread.join(timeout)
        for sn in self.snappers.values():
            with self.lock:
                try:
                    sn.end(why)
                except Exception as e:  # noqa: BLE001
                    self.log(f"ckpt {sn.seat}: end: {type(e).__name__}: {e}")
        for s, (reader, path) in sorted(self.team.items()):     # each seat's team workspace copy as of the end
            take_team_copy(s, reader, snap.Store(self.cfg["store"]), self.out, path, why=why, log=self.log)
        if self.gpu is not None:
            try:
                self.gpu.stop()
            except Exception as e:  # noqa: BLE001
                self.log(f"gpu usage sampler: stop: {type(e).__name__}: {e}")
