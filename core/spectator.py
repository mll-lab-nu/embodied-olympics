"""What spectators get (docs/framework_zh.md §3.1, §4.3): the broadcast log and the replay video. Neither is ever read
back by the match, the replay or the grader; any failure here only switches the spectator output off.

Broadcast log (/data/broadcast.jsonl, RCB_BROADCAST=1): the unchanged legacy writer (broadcast_log.py, copied next
to core/ as spectator/broadcast_log.py by the generator) with the same lines as every legacy sport: a header, a frame
{"k", "q": qpos, ...extra} every `every` control steps (realtime) or after every action (turn), and the events run,
action, unit_over, end. A frame is Match.broadcast_frame() ({"q": [...], ...extra}) when the sport defines it, else
the qpos of Match.render_state().

Replay video (/data/replay.mp4, RCB_RENDER_VIDEO=1): after the match is graded-ready, a fresh process replays the
episode and draws the spectator camera with the spectator renderer (RO_VIDEO_RENDERER, default the players'
renderer; any renderer of renderers/ can re-render later from the episode). The camera: sport.toml
[broadcast] camera (a camera definition); a sport without one has no video (core 0.5.24). Frames of a non-default
renderer carry its label. python -m core.video is this module's video part: python -m core.spectator PLUGIN DIR.
The video is written as replay.part.mp4 and renamed when complete (core 0.2.13): replay.mp4 exists only after a
finished render, which is what the grader's video_rendered reads.

The spectator scene (core 0.2.4): the sport's presentation scene when it declares one (sports/<sport>/presentation/,
renderers/presentation: the match scene with fine visual meshes on the same bodies, same kinematics) and its assets
are present, else the match scene; RO_VIDEO_SCENE=match forces the match scene. A presentation scene is in the
simulator directory only when the sport declares it for its players' images (core 0.2.9: then a task's video shows
the players' scene, untagged: it is the competition picture); otherwise a task's video is the match scene and
re-renders from a checkout get the presentation. Every frame drawn from a spectators-only presentation scene carries
the presentation tag (renderer rule 6), whatever the renderer.
The players' images never use it (observe.CameraWorker).

A sport's own spectator scene (core 0.2.28): when the sport defines Sport.spectator_scene(cfg), the video draws that
scene (no presentation dressing) with Match.spectator_state() (default render_state()) - e.g. bodies the players'
scene leaves out (e.g. the vehicles, as mocap bodies, over a course scene without them). The players'
images and the replayed match never use either.

Live frames and parallel drawing (core 0.5.24): with the video on, Broadcast also records the video's frames live
(StateLog -> /data/spectator_states.pkl); render_video draws them without replaying the match, in RO_VIDEO_PROCS
processes (render_video's docstring).

The StateLog for a live channel (core 0.5.28, LIVEPROD): RCB_RENDER_VIDEO=live records the StateLog without the
post-match video (nothing is drawn, the record stays in /data). The StateLog header carries what a render host needs
to draw the frames without the match's seed or a replay: `scene` (the spectator scene the video would draw: its MJCF,
its assets inline up to SCENE_INLINE_MAX bytes, else their sha256 digests, which scene_from_header resolves from a
checkout of the same code), `camera` (the [broadcast] camera at the video's size) and `renderer`. Each key is left out
when it cannot be made; the header is written once, before the match starts.

Always the whole match (core 0.5.25, Chi 11-04): a video is every frame of the match at the set frame rate, checked
against the match before it is kept, or there is none; never a part, never a lower rate. RO_VIDEO_COMPLETE=1 (a
persistent series, whose next match shows it): no budget of its own; the service retries a failed attempt and opens
the post-match window only once the video is ready (core/service.py finalize).

Frame rate and event frames (core 0.2.29): the video's frame rate is sport.toml [broadcast] fps (default
VIDEO_FPS = 25 since core 0.5.32, Chi 11-05; 10 before; a realtime sport draws every round(1 / (fps x dt)) control
steps). A sport may define Match.spectator_frames(): called
after every replayed step, it returns the extra states (each a render state like render_state()'s, in the scene the
video draws) to draw before that step's regular frame, e.g. the physics step of a contact that falls between two
regular frames. Each extra frame lengthens the video by one frame; video.json counts them (event_frames). Sports
that do not define it are unchanged; the match never calls it.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

from . import spec as spec_mod
from .sport import FINISHED, MatchBase, MatchConfig

ROOT = Path(__file__).resolve().parent
WRITER = ROOT.parent / "spectator" / "broadcast_log.py"


def frame_of(m) -> dict | None:
    """The spectator frame of a match now: Match.broadcast_frame() if the sport defines it, else render_state's qpos."""
    if getattr(type(m), "broadcast_frame", None) is not MatchBase.broadcast_frame:
        return m.broadcast_frame()
    st = m.render_state() or {}
    return {"q": list(st["qpos"])} if "qpos" in st else None


STATES = "spectator_states.pkl"      # core 0.5.24: the video's frames recorded live (StateLog), read by render_video
STATES_SCHEMA = "ro-spectator-states/1"
STATELOG_ON = ("1", "live")         # RCB_RENDER_VIDEO values that record the StateLog (core 0.5.28: live = no video)
SCENE_INLINE_MAX = 8 << 20           # core 0.5.28: a header scene's assets inline up to this many bytes, else digests


def uses_spectator_state(sport, m, scene_what: str | None = None, environ=None) -> bool:
    """Whether the video draws Match.spectator_state() (else render_state()): with the sport's own spectator scene, or
    (core 0.5.24) with the match scene of a sport that has no spectator scene (e.g. two worlds' robots in one court).
    scene_what None: the scene the video will draw, from the settings (a spectator scene unless RO_VIDEO_SCENE=match)."""
    if not hasattr(m, "spectator_state"):
        return False
    if not hasattr(sport, "spectator_scene"):
        return True
    if scene_what is None:
        from . import taskspec
        return taskspec.setting("RO_VIDEO_SCENE", environ=environ) != "match"
    return scene_what == "spectator"


def frame_every(sport, m, fps: float) -> int:
    return max(1, int(round(1.0 / (fps * m.dt)))) if sport.protocol == "realtime" and m.dt else 1


class StateLog:
    """The video's frames recorded live (core 0.5.24, SERIESFEED; RCB_RENDER_VIDEO=1): every `every` control steps
    (realtime; a turn match: every broadcast frame) the spectator state the video draws (Match.spectator_state() or
    render_state(), arrays as float32) plus the sport's event frames, appended to /data/spectator_states.pkl (a pickle
    stream: a header, (k, kind, state) per frame, an end mark). render_video then draws the frames without replaying
    the match (a long match's replay alone took most of the post-match window). It costs the match about 0.05 ms per
    recorded frame; any failure only switches it off (render_video then replays). Never read back by the match.
    Core 0.5.28: also on with RCB_RENDER_VIDEO=live (no video); the header carries the spectator scene, the camera and
    the renderer when `plugin` is given (header_scene: a render host draws the frames without the seed)."""

    def __init__(self, sport, cfg, m, decl, environ=None, plugin: str | None = None):
        from . import taskspec
        self.f, self.m, self.sport, self.n, self.last_k = None, m, sport, 0, None
        if taskspec.setting("RCB_RENDER_VIDEO", environ=environ) not in STATELOG_ON:
            return
        try:
            import pickle
            fps = video_fps(decl, environ)
            self.every = frame_every(sport, m, fps)
            self.own = uses_spectator_state(sport, m, None, environ)
            self.events = hasattr(m, "spectator_frames")
            self.realtime = sport.protocol == "realtime"
            path = Path(taskspec.setting("RCB_DATA", environ=environ)) / STATES
            self.f = open(path, "wb")
            self.dump = lambda x: pickle.dump(x, self.f, protocol=4)
            head = {"schema": STATES_SCHEMA, "fps": fps, "every": self.every, "own": self.own,
                    "protocol": sport.protocol}
            if plugin is not None:
                head.update(header_scene(sport, plugin, cfg, m, decl, environ))
            self.dump(head)
            self.f.flush()                       # the header at once (a live reader waits for it)
        except Exception:  # noqa: BLE001  (spectator output only)
            self.f = None

    def frame(self, force: bool = False):
        """Record this step's frame when it is on the video's grid (realtime: every `every` steps), at the end of play,
        or (force, core 0.5.26) when the service ends the match: a match ended early by the platform (a stop, an
        abort, a check's end) is drawn to its own last step."""
        if self.f is None:
            return
        m = self.m
        try:
            for st in (m.spectator_frames() if self.events else ()) or ():
                self.dump((int(m.k), "event", _copy_state(st, small=True)))
            k = int(m.k)
            if self.realtime and (k == self.last_k or (k % self.every and m.phase().state != FINISHED and not force)):
                return
            self.last_k = k
            self.dump((k, "frame", _copy_state(m.spectator_state() if self.own else m.render_state(), small=True)))
            self.n += 1
        except Exception:  # noqa: BLE001
            self.close(failed=True)

    def close(self, failed: bool = False):
        if self.f is None:
            return
        try:
            if not failed:
                self.dump({"end": True, "frames": self.n})
            self.f.close()
        except Exception:  # noqa: BLE001
            pass
        self.f = None


def header_scene(sport, plugin: str, cfg, m, decl, environ=None) -> dict:
    """The StateLog header's scene keys (core 0.5.28, LIVEPROD): {"scene": scene_record(...), "camera": the [broadcast]
    camera at the video's size, "renderer": the video's renderer}, each left out when it cannot be made (no camera,
    no scene, any failure). `cfg` is the world's (with the world seed): the scene is the one the video draws."""
    out: dict = {}
    try:
        cam = video_camera(sport, cfg, m, decl)
        if cam is None or not hasattr(sport, "scene"):
            return out                           # no video for this sport: nothing to draw
        vs = video_settings({**decl}, cam, environ)
        out["camera"] = {**cam, "width": vs["width"], "height": vs["height"]}
    except Exception:  # noqa: BLE001  (spectator output only)
        return out
    try:
        from . import taskspec
        import renderers
        out["renderer"] = taskspec.setting("RO_VIDEO_RENDERER", environ=environ) or cfg.renderer or \
            (decl.get("observation") or {}).get("renderer") or renderers.DEFAULT
    except Exception:  # noqa: BLE001
        pass
    try:
        scene, what = spectator_scene(sport, plugin, cfg)
        out["scene"] = scene_record(scene, what)
    except Exception:  # noqa: BLE001
        pass
    return out


def _sha(b: bytes) -> str:
    import hashlib
    return "sha256:" + hashlib.sha256(b).hexdigest()


def _scene_size(scene) -> int:
    return 0 if scene is None else sum(len(v) for v in (scene.assets or {}).values()) + _scene_size(scene.match)


def scene_record(scene, what: str, inline_max: int | None = None) -> dict:
    """A renderers.base.Scene as plain data for the StateLog header (core 0.5.28): engine, xml, look, credits, players,
    the match scene a presentation dresses (`match`, the same form), and the assets: inline ({path: bytes}) when all
    of them together are at most `inline_max` bytes (default SCENE_INLINE_MAX), else `asset_digests` ({path: sha256})
    for scene_from_header to find in a checkout. `what`: spectator_scene()'s second value."""
    inline = _scene_size(scene) <= (SCENE_INLINE_MAX if inline_max is None else inline_max)

    def rec(sc):
        d = {"engine": sc.engine, "xml": sc.xml, "look": sc.look, "credits": list(sc.credits or ()),
             "players": bool(sc.players), "match": rec(sc.match) if sc.match is not None else None}
        if inline:
            d["assets"] = {str(k): bytes(v) for k, v in (sc.assets or {}).items()}
        else:
            d["asset_digests"] = {str(k): _sha(bytes(v)) for k, v in (sc.assets or {}).items()}
        return d
    return {"what": what, **rec(scene)}


# where a checkout's scene files live (written as one string: tools/ci/testmap.py reads a bare literal naming a data
# directory as reading that whole tree, which would make every core test depend on every sport; the render host's
# checkout is read here, never this repository's)
ASSET_DIRS = tuple("bodies sports renderers core framework".split())


def _asset_index(code_root: Path, names: set) -> dict:
    """{sha256: path} of the checkout's files whose name is one of `names` (the assets a header asks for)."""
    out: dict = {}
    for top in ASSET_DIRS:
        base = Path(code_root) / top
        if not base.is_dir():
            continue
        for f in base.rglob("*"):
            if f.name in names and f.is_file():
                try:
                    out.setdefault(_sha(f.read_bytes()), f)
                except OSError:
                    pass
    return out


def scene_from_header(header: dict, code_root=None):
    """(Scene, what) from a StateLog header (core 0.5.28), or None when the header has no scene or an asset given
    by digest is not found under `code_root` (a checkout of the code the match ran; matched by content, the file's
    name and sha256). The render host's way to the exact spectator scene without the match's seed. The camera to
    draw it with is header["camera"] (a renderers.base.CameraDef dict), the renderer header["renderer"]."""
    rec = (header or {}).get("scene")
    if not isinstance(rec, dict) or not rec.get("xml"):
        return None
    from renderers.base import Scene
    want: dict = {}

    def digests(r):
        if r is None:
            return
        want.update({v: Path(k).name for k, v in (r.get("asset_digests") or {}).items()})
        digests(r.get("match"))
    digests(rec)
    index = _asset_index(Path(code_root), set(want.values())) if want and code_root is not None else {}
    if want and not all(d in index for d in want):
        return None

    def build(r):
        if r is None:
            return None
        assets = dict(r.get("assets") or {})
        assets.update({k: index[v].read_bytes() for k, v in (r.get("asset_digests") or {}).items()})
        return Scene(engine=r.get("engine") or "mujoco", xml=r["xml"], assets=assets, look=r.get("look"),
                     match=build(r.get("match")), credits=tuple(r.get("credits") or ()),
                     players=bool(r.get("players")))
    return build(rec), rec.get("what") or "match"


def read_states(path: Path):
    """(header, [(k, kind, state)]) of a complete StateLog file, else None (absent, cut short, unreadable)."""
    import pickle
    try:
        with open(path, "rb") as f:
            head = pickle.load(f)
            rows = []
            while True:
                x = pickle.load(f)
                if isinstance(x, dict) and x.get("end"):
                    return head, rows
                rows.append(x)
    except Exception:  # noqa: BLE001  (EOF before the end mark, or no file)
        return None


VIDEO_FPS = 25          # core 0.5.32 (Chi 11-05): the video's (and so the StateLog's) default frame rate; 10 before


def video_fps(decl: dict, environ=None) -> float:
    """RO_VIDEO_FPS, else sport.toml [broadcast] fps, else VIDEO_FPS (core 0.5.24; 25 since 0.5.32)."""
    from . import taskspec
    return max(0.5, float(taskspec.setting_float("RO_VIDEO_FPS", environ=environ)
                          or (decl.get("broadcast") or {}).get("fps", VIDEO_FPS)))


class Broadcast:
    def __init__(self, sport, cfg, m, decl, environ=None, plugin: str | None = None, **header):
        from . import taskspec                   # the one reader of the environment (core 0.4.0)
        self.m, self.log = m, None
        self.clean = lambda x: x                 # the service's scrub of a hidden seed (core/seeds.py)
        # core 0.5.24: the video's frames, recorded live; core 0.5.28: the scene in its header (plugin)
        self.states = StateLog(sport, cfg, m, decl, environ, plugin=plugin)
        if taskspec.setting("RCB_BROADCAST", environ=environ) != "1" or not WRITER.exists():
            return
        try:
            spec = importlib.util.spec_from_file_location("ro_broadcast_log", WRITER)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            every = int((decl.get("broadcast") or {}).get("every", 2 if sport.protocol == "realtime" else 1))
            self.log = mod.BroadcastLog(every=every, path=os.path.join(taskspec.setting("RCB_DATA", environ=environ),
                                                                        "broadcast.jsonl"),
                                        sport=sport.name, mode=cfg.format, protocol=sport.protocol, dt=m.dt,
                                        seats=list(cfg.seats), sides={s: cfg.side_of(s) for s in cfg.seats}, **header)
        except Exception:  # noqa: BLE001  (spectator output only)
            self.log = None

    def frame(self, force: bool = False):
        self.states.frame(force=force)
        if self.log is None:
            return
        try:
            fr = frame_of(self.m)
            if fr is not None:
                fr = self.clean(dict(fr))
                self.log.frame(self.m.k, fr.pop("q", ()), force=force, **fr)
        except Exception:  # noqa: BLE001
            self.log = None

    def event(self, ev: str, **fields):
        if ev == "end":
            self.states.close()
        if self.log is not None:
            self.log.event(ev, self.m.k, **self.clean(fields))


# ------------------------------------------------------------------------------------------------ the replay video
def video_camera(sport, cfg, m, decl) -> dict | None:
    """sport.toml [broadcast] camera; None without one (core 0.5.24, LEAKAUDIT H2: never a seat's own camera, which
    would show one side's view to the other side's seat in a persistent feed)."""
    cam = (decl.get("broadcast") or {}).get("camera")
    return dict(cam) if cam else None


def spectator_scene(sport, plugin: str, cfg):
    """(scene, what): the scene spectators see, what = "match" | "presentation" | "match (presentation unavailable:
    ...)". Spectator output only: a failure here falls back to the match scene."""
    from . import taskspec
    what = taskspec.setting("RO_VIDEO_SCENE")
    if hasattr(sport, "spectator_scene") and what != "match":
        try:
            return sport.spectator_scene(cfg), "spectator"
        except Exception as exc:  # noqa: BLE001  (spectator output only: the match scene)
            return sport.scene(cfg), f"match (spectator scene unavailable: {exc})"
    base = sport.scene(cfg)
    if what == "match":
        return base, "match"
    if not (Path(plugin).resolve().parent / "presentation" / "presentation.toml").is_file():
        return base, "match"                       # no presentation (in a task: unless declared for the players)
    try:
        from renderers import presentation
        scene = presentation.for_plugin(plugin, base)
    except Exception as exc:  # noqa: BLE001  (missing assets, no tomllib, ...: the match scene)
        return base, f"match (presentation unavailable: {exc})"
    return (scene, "presentation") if scene is not None else (base, "match")


VIDEO_RENDER_OPTS = ("plane_grid", "cull")   # core 0.5.32: the renderer options a video may use (the same picture)


def video_render_opts(decl: dict) -> dict:
    """sport.toml [broadcast] render = {plane_grid, cull} (core 0.5.32, VIDEO25): the video's renderer options that
    leave its picture as it is and draw it faster (renderers/mujoco: a floor plane's render grid, e.g. the 0.05 m
    default grid of a soccer field is ~0.8 M triangles a frame; geoms wholly outside the view not sent). Never the
    players' other camera-only simplifications (no multisampling, coarse meshes): the video is the competition
    picture; other keys are ignored."""
    r = (decl.get("broadcast") or {}).get("render") or {}
    return {k: r[k] for k in VIDEO_RENDER_OPTS if isinstance(r, dict) and r.get(k) is not None}


def video_settings(decl: dict, cam: dict, environ=None) -> dict:
    """The video's frame rate, image size, render processes and time budget (core 0.5.24): RO_VIDEO_FPS, else sport.toml
    [broadcast] fps, else VIDEO_FPS; RO_VIDEO_SIZE (WxH), else the camera's size; RO_VIDEO_PROCS (0 = every CPU of this
    process (core 0.5.32; all but one before), at most PROCS_MAX, and as many as the container's free memory and pids
    hold); RCB_VIDEO_TIMEOUT_S, a bounded
    render's budget (with RO_VIDEO_COMPLETE=1: one attempt's, enforced by the service)."""
    from . import taskspec
    fps = video_fps(decl, environ)
    size = str(taskspec.setting("RO_VIDEO_SIZE", environ=environ) or "")
    w, h = int(cam.get("width") or 640), int(cam.get("height") or 360)
    if "x" in size:
        try:
            w, h = (int(x) for x in size.lower().split("x", 1))
        except ValueError:
            pass
    w, h = max(16, w - w % 8), max(16, h - h % 8)          # libx264 blocks: no resize by the writer
    procs = taskspec.setting_int("RO_VIDEO_PROCS", environ=environ)
    procs = 1 if procs is None else procs
    if procs <= 0:
        try:
            ncpu = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            ncpu = os.cpu_count() or 1
        procs = max(1, min(PROCS_MAX, ncpu, _mem_procs(), _pids_procs()))   # core 0.5.32: every CPU (was ncpu - 1)
    return {"fps": fps, "width": w, "height": h, "procs": int(procs),
            "budget_s": float(taskspec.setting_float("RCB_VIDEO_TIMEOUT_S", environ=environ) or 300.0)}


PROCS_MAX = 16           # render processes at most (core 0.5.32: 8 before; the world has 12 vCPUs, core/machine.py)
PROC_MEM = 0.45 * 2**30  # one render process's memory: 12 processes of one llvmpipe thread each drew HSL at 848x480
#                          with a peak of 5.39 GiB, their parent and the page cache included (11-05, VIDEO25; 0.7 before)
MEM_KEEP = 1.0 * 2**30   # left free in the container (the world's own processes go on)


def _mem_procs() -> int:
    """How many render processes this container's memory allows next to what it uses now (cgroup v2 memory.max -
    memory.current - MEM_KEEP, over PROC_MEM; core 0.5.32: the inactive page cache of memory.stat, which the kernel
    gives back first, e.g. the episode just written, is not counted as used); PROCS_MAX without a limit to read."""
    cands = [Path("/sys/fs/cgroup")]
    try:                                         # this process's own cgroup (a scope under the host's view: apptainer)
        rel = next((x[3:] for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::")), "")
        if rel.strip("/"):
            cands.insert(0, Path("/sys/fs/cgroup") / rel.strip().lstrip("/"))
    except OSError:
        pass
    for cg in cands:
        try:
            mx = (cg / "memory.max").read_text().strip()
            if mx == "max":
                continue
            used = int((cg / "memory.current").read_text().strip())
            try:
                stat = dict(x.split() for x in (cg / "memory.stat").read_text().splitlines() if len(x.split()) == 2)
                used -= int(stat.get("inactive_file", 0))
            except (OSError, ValueError):
                pass
            free = int(mx) - used - MEM_KEEP
            return max(1, int(free // PROC_MEM))
        except (OSError, ValueError):
            continue
    return PROCS_MAX
PROC_PIDS = 12           # tasks (threads) one render process may hold: itself and its few Python threads, llvmpipe's
#                          LP_NUM_THREADS, ffmpeg with one encoder thread; the world container's pids limit is 256
#                          (core 0.5.32: 12 processes of one llvmpipe thread held 130 tasks with their parent;
#                          16 before)
PIDS_KEEP = 48           # left for the world's own processes


def _cgroup_dirs() -> list:
    cands = [Path("/sys/fs/cgroup")]
    try:                                         # this process's own cgroup (a scope under the host's view: apptainer)
        rel = next((x[3:] for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::")), "")
        if rel.strip("/"):
            cands.insert(0, Path("/sys/fs/cgroup") / rel.strip().lstrip("/"))
    except OSError:
        pass
    return cands


def _pids_procs() -> int:
    """How many render processes the container's pids limit allows next to what runs now (core 0.5.26: 8 processes of
    llvmpipe's default thread count, one per visible CPU, ran a 256-pid world out of tasks: `No ffmpeg exe could be
    found` and broken pipes); PROCS_MAX without a limit to read."""
    for cg in _cgroup_dirs():
        try:
            mx = (cg / "pids.max").read_text().strip()
            if mx == "max":
                continue
            free = int(mx) - int((cg / "pids.current").read_text().strip()) - PIDS_KEEP
            return max(1, int(free // PROC_PIDS))
        except (OSError, ValueError):
            continue
    return PROCS_MAX


def render_env(procs: int) -> dict:
    """The render processes' environment (core 0.5.26): llvmpipe's threads LP_NUM_THREADS = this process's CPUs over
    the processes (at least 1; the parallelism is the processes'), and IMAGEIO_FFMPEG_EXE resolved once here, so no
    process has to find (run) ffmpeg on its own while its siblings start."""
    try:
        ncpu = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        ncpu = os.cpu_count() or 1
    out = {"LP_NUM_THREADS": str(max(1, ncpu // max(1, procs)))}
    try:
        import imageio_ffmpeg
        out["IMAGEIO_FFMPEG_EXE"] = os.environ.get("IMAGEIO_FFMPEG_EXE") or imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001  (the render then fails loudly, with the library's own message)
        pass
    return out


STALL_S = 600.0          # a complete render whose processes finish no segment for this long gives up the attempt (a
#                          pool that keeps restarting workers that die at start never raises: TEST1104 repro)
MARGIN_S = 20.0          # of a bounded render's budget: kept for the concatenation and the process's own exit
SEGMENT = 300            # frames per work unit: the processes take segments in match order


def _copy_state(st, small: bool = False):
    """A render state's copy (arrays copied; small: float arrays as float32, for the live record)."""
    import numpy as np
    out = {}
    for k, v in (st or {}).items():
        if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) for x in v):
            v = np.asarray(v, dtype=float)
        if isinstance(v, np.ndarray):
            out[k] = v.astype(np.float32) if small and v.dtype.kind == "f" else v.copy()
        else:
            out[k] = copy.deepcopy(v)
    return out


_W: dict = {}                # a render process's renderer (set once by _init_worker)


def _init_worker(scene, name, cam, tag, fps, opts=None):
    import renderers
    from renderers.base import CameraDef
    _W.update(R=renderers.load(name)(scene, **(opts or {})), cd=CameraDef.from_dict(cam), tag=tag, fps=fps)
    if tag is not None:
        from renderers.label import stamp
        _W["stamp"] = stamp


def _draw_segment(job):
    """One segment of frames (index, states, path) drawn into its own mp4 by this process's renderer."""
    import imageio.v2 as imageio
    i, states, path = job
    w = imageio.get_writer(str(path), fps=_W["fps"], codec="libx264", quality=7, macro_block_size=8,
                           output_params=["-threads", "1"])     # one encoder thread: the processes are the parallelism
    prev = img = None
    try:
        for st in states:
            if img is None or st is not prev:    # core 0.5.32: a turn's held frame (the same state again) drawn once
                img = _W["R"].render(st, [_W["cd"]])[0]
                img = _W["stamp"](img, _W["tag"]) if "stamp" in _W else img
                prev = st
            w.append_data(img)
    finally:
        w.close()
    return i


RENDER_ENV = ("LP_NUM_THREADS", "IMAGEIO_FFMPEG_EXE")


def render_video(plugin: str, data: Path, fps: float | None = None, hold_s: float = 1.0, environ=None) -> dict:
    """_render_video with this process's render variables (render_env) put back afterwards."""
    saved = {k: os.environ.get(k) for k in RENDER_ENV}
    try:
        return _render_video(plugin, data, fps, hold_s, environ)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _render_video(plugin: str, data: Path, fps: float | None = None, hold_s: float = 1.0, environ=None) -> dict:
    """Replay data/episode.jsonl and draw the spectator camera -> data/replay.mp4 (+ video.json).

    Core 0.5.24 (SERIESFEED, Chi 11-04: a persistent series shows each seat a broadcast video of its previous match):
    the frames recorded live (StateLog), else a replay that keeps the spectator state of every frame (one pass, no
    image yet), are drawn by RO_VIDEO_PROCS spawned processes, segments of SEGMENT frames taken in match order, each
    into its own part, joined without re-encoding.

    Core 0.5.25 (Chi 11-04: the broadcast video is the platform's output and always complete): every frame of the
    whole match at the set frame rate, or no replay.mp4 at all; never the start of a match, never a lower frame rate.
    The joined file is checked before it is kept: its frame count is the frames drawn, and the regular frames run from
    the match's first steps to its last step (final.json `steps`) without a gap (realtime: at most `every` control
    steps apart); video.json says `complete` and the file's sha256. A bounded render (RO_VIDEO_COMPLETE unset: the
    spectators' video of any match) stops at its budget RCB_VIDEO_TIMEOUT_S with no video (video.json says why). With
    RO_VIDEO_COMPLETE=1 (a persistent series' feed) the render has no budget of its own: the service bounds each
    attempt, retries a failed one, and opens the post-match window once the video is ready (core/service.py)."""
    import time
    t0 = time.monotonic()
    (Path(data) / "replay.mp4").unlink(missing_ok=True)          # a new render replaces any earlier video
    from .episode import EpisodeRows, _first, header_cfg, load_plugin, replay
    from . import taskspec
    sport = load_plugin(plugin)
    decl = spec_mod.load(plugin)
    rows = EpisodeRows(Path(data) / "episode.jsonl")     # core 0.5.16: streamed, as the replay check (REPLAYOOM)
    cfg = header_cfg(_first(rows, lambda r: r["ev"] == "header"))
    m0 = sport.build(cfg)
    complete = taskspec.setting("RO_VIDEO_COMPLETE", environ=environ) == "1"
    cam = video_camera(sport, cfg, m0, decl)
    if cam is None or not hasattr(sport, "scene"):
        return _video_info(data, {"video": False, "complete": False,
                                  "why": "the sport defines no camera or scene for spectators"})
    vs = video_settings(decl, cam, environ)
    if fps is not None:
        vs["fps"] = float(fps)
    fps = vs["fps"]
    cam = {**cam, "width": vs["width"], "height": vs["height"]}
    deadline = None if complete else t0 + vs["budget_s"] - MARGIN_S
    import renderers
    name = taskspec.setting("RO_VIDEO_RENDERER", environ=environ) or cfg.renderer or \
        (decl.get("observation") or {}).get("renderer") or renderers.DEFAULT
    scene, scene_what = spectator_scene(sport, plugin, cfg)
    every = frame_every(sport, m0, fps)
    realtime = sport.protocol == "realtime"
    repeat = max(1, int(round(fps * hold_s))) if sport.protocol == "turn" else 1
    own = uses_spectator_state(sport, m0, scene_what)
    del m0
    states: list = []                                # the frames in order (a turn's held frame: the same state again)
    ks: list = []                                    # the control step of every regular frame (the check)
    n_event = 0
    live = read_states(Path(data) / STATES)          # the frames recorded during the match (StateLog), when complete
    if live is not None and (live[0].get("own"), live[0].get("every")) == (own, every):
        for k, kind, st in live[1]:
            if kind == "event":
                states.append(st)
                n_event += 1
            else:
                states.extend([st] * repeat)
                ks.append(int(k))
        source = "live"
    else:
        source = "replay"

    def keep(match, *_):
        nonlocal n_event
        extra = match.spectator_frames() if hasattr(match, "spectator_frames") else ()
        for st in extra or ():                       # event frames (e.g. a contact between two regular frames)
            states.append(_copy_state(st))
            n_event += 1
        seen["m"] = match
        if realtime and match.k % every and match.phase().state != FINISHED:
            return
        st = _copy_state(match.spectator_state() if own else match.render_state())
        states.extend([st] * repeat)
        ks.append(int(match.k))

    seen: dict = {}
    if source == "replay":
        replay(sport, rows, observer=keep)
        m_end = seen.get("m")
        if realtime and m_end is not None and ks and int(m_end.k) != ks[-1]:
            # core 0.5.26: a match the platform ended between two frames (a stop, a check's end): its last step too
            states.append(_copy_state(m_end.spectator_state() if own else m_end.render_state()))
            ks.append(int(m_end.k))
    t_replay = time.monotonic() - t0
    from renderers.label import frame_label
    procs = max(1, min(vs["procs"], len(states) or 1))
    os.environ.update(render_env(procs))             # before any renderer is built here or in a spawned process
    ropts = video_render_opts(decl)                 # core 0.5.32: the picture unchanged, drawn faster
    R = renderers.load(name)(scene, **ropts)
    tag = frame_label(R, scene)                      # None: the default renderer on the match scene (no tag)
    R.close()
    info = {"video": False, "complete": False, "frames": 0, "fps": fps, "renderer": name,
            "camera": cam.get("name", ""), "size": [vs["width"], vs["height"]], "scene": scene_what, "label": tag,
            "event_frames": n_event, "procs": procs, "mode": "complete" if complete else "bounded",
            **({} if complete else {"budget_s": vs["budget_s"]}), "source": source,
            ("replay_s" if source == "replay" else "load_s"): round(t_replay, 1)}
    if not states:
        return _video_info(data, {**info, "why": "the replay drew no frame"})
    out = Path(data) / "replay.mp4"
    part = out.with_suffix(".part.mp4")               # renamed once complete and checked: a killed render leaves none
    seg = max(1, min(SEGMENT, -(-len(states) // procs)))
    jobs = [(i, states[a:a + seg], Path(data) / f".replay.seg{i:05d}.mp4")
            for i, a in enumerate(range(0, len(states), seg))]
    done: set = set()
    why = None
    t2 = time.monotonic()
    late = f"the render ran out of its budget ({vs['budget_s']:g} s) before the whole match was drawn"
    if procs == 1:
        _init_worker(scene, name, cam, tag, fps, ropts)
        try:
            for j in jobs:
                if deadline is not None and time.monotonic() > deadline:
                    why = late
                    break
                done.add(_draw_segment(j))
        except Exception as exc:  # noqa: BLE001
            why = f"the render failed: {type(exc).__name__}: {str(exc)[:200]}"
        finally:
            _W.clear()
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")                # never fork: the renderer's threads (llvmpipe) hang a forked child
        pool = ctx.Pool(procs, initializer=_init_worker, initargs=(scene, name, cam, tag, fps, ropts))
        try:
            it = pool.imap_unordered(_draw_segment, jobs)
            for _ in jobs:
                try:
                    done.add(it.next(timeout=STALL_S) if deadline is None else
                             it.next(timeout=max(0.0, deadline - time.monotonic())))
                except mp.TimeoutError:
                    why = late if deadline is not None else (
                        f"no part of the video finished in {STALL_S:g} s (the render processes stalled)")
                    break
        except Exception as exc:  # noqa: BLE001  (a render process failed)
            why = f"a render process failed: {type(exc).__name__}: {str(exc)[:200]}"
        finally:
            pool.terminate()
            pool.join()
    t_draw = time.monotonic() - t2
    ok = why is None and len(done) == len(jobs)
    if why is None and not ok:
        why = f"{len(jobs) - len(done)} of {len(jobs)} parts of the video were not drawn"
    try:
        if ok:
            _concat([j[2] for j in jobs], part, Path(data))
            check = check_video(part, len(states), ks, end_k(data), every, realtime)
            if check["why"]:
                ok, why = False, check["why"]
            else:
                info.update(check["facts"])
                info["sha256"] = _sha256(part)
                part.replace(out)
    except Exception as exc:  # noqa: BLE001  (spectator output only)
        ok, why = False, f"joining the parts failed: {str(exc)[:200]}"
    finally:
        for j in jobs:
            j[2].unlink(missing_ok=True)
        part.unlink(missing_ok=True)
    if ok and source == "live":
        (Path(data) / STATES).unlink(missing_ok=True)   # drawn: the episode keeps everything it was made from
    info.update(video=ok, complete=ok, frames=len(states) if ok else 0, procs=procs, draw_s=round(t_draw, 1),
                total_s=round(time.monotonic() - t0, 1), match_frames=len(states),
                bytes=out.stat().st_size if ok and out.exists() else 0, **({"why": why} if why else {}))
    return _video_info(data, info)


def end_k(data: Path) -> int | None:
    """The match's last control step: final.json `steps` (the service writes it before the video), else the episode's
    end row; None when neither says."""
    try:
        v = json.loads((Path(data) / "final.json").read_text()).get("steps")
        if isinstance(v, int):
            return v
    except (OSError, ValueError, AttributeError):
        pass
    try:
        from .episode import EpisodeRows
        last = None
        for r in EpisodeRows(Path(data) / "episode.jsonl"):
            if r.get("ev") == "end" and isinstance(r.get("k"), int):
                last = r["k"]
        return last
    except Exception:  # noqa: BLE001
        return None


def count_frames(path: Path) -> int:
    """The video frames in an mp4 (ffmpeg's count, no decoding: imageio_ffmpeg)."""
    import imageio_ffmpeg
    return int(imageio_ffmpeg.count_frames_and_secs(str(path))[0])


def check_video(path: Path, n_frames: int, ks: list, k_end: int | None, every: int, realtime: bool) -> dict:
    """Is the joined video the whole match? {"why": None | the first thing that is wrong, "facts": {...}}: the file
    holds every frame drawn; the regular frames end at the match's last step k_end; realtime: they start within the
    first `every` steps and are never more than `every` steps apart (a review freeze holds the step: no frame lost)."""
    facts = {"k_first": ks[0] if ks else None, "k_last": ks[-1] if ks else None, "k_end": k_end, "every": every}
    try:
        got = count_frames(path)
    except Exception as exc:  # noqa: BLE001
        return {"why": f"the video's frames could not be counted: {str(exc)[:200]}", "facts": facts}
    facts["file_frames"] = got
    if got != n_frames:
        return {"why": f"the video holds {got} frames of the {n_frames} drawn", "facts": facts}
    if not ks:
        return {"why": "no regular frame of the match", "facts": facts}
    if k_end is not None and not (0 <= k_end - ks[-1] < max(1, every) if realtime else ks[-1] == k_end):
        # core 0.5.26: the match's own last step (final.json `steps`, an early end included); a recording from before
        # its last frame was forced may stop within one frame interval of it (nothing the video's frame grid could show)
        return {"why": f"the video ends at step {ks[-1]}, the match at step {k_end}", "facts": facts}
    if realtime:
        if ks[0] > every:
            return {"why": f"the video starts at step {ks[0]}, after the match's first {every} steps", "facts": facts}
        gap = max((b - a for a, b in zip(ks, ks[1:])), default=0)
        if gap > every:
            return {"why": f"the video skips {gap} steps (a frame every {every})", "facts": facts}
    return {"why": None, "facts": facts}


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return "sha256:" + h.hexdigest()


def _concat(parts, dest: Path, data: Path) -> None:
    """The parts joined in order into dest without re-encoding (ffmpeg's concat demuxer, imageio's ffmpeg)."""
    import subprocess
    import imageio_ffmpeg
    lst = data / ".replay.parts.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    try:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(dest)], check=True, cwd=str(data),
                       timeout=300, capture_output=True)
    finally:
        lst.unlink(missing_ok=True)


def _video_info(data, info: dict) -> dict:
    (Path(data) / "video.json").write_text(json.dumps(info))
    return info


def main(argv):
    from . import floatmode
    from .episode import read_header
    fmode, argv = floatmode.parse_mode(argv)
    want = floatmode.wanted(fmode, read_header(Path(argv[1]) / "episode.jsonl"), argv[1])
    floatmode.ensure(want, "core.spectator")     # core 0.5.1: the episode's float mode (a restart when it differs;
    print(json.dumps(render_video(argv[0], Path(argv[1]))))   # a recorded mode is never overridden: replay checks)


if __name__ == "__main__":
    main(sys.argv[1:])
