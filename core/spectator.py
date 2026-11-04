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
processes, within RCB_VIDEO_TIMEOUT_S (render_video's docstring).

Frame rate and event frames (core 0.2.29): the video's frame rate is sport.toml [broadcast] fps (default 10; a
realtime sport draws every round(1 / (fps x dt)) control steps). A sport may define Match.spectator_frames(): called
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
    recorded frame; any failure only switches it off (render_video then replays). Never read back by the match."""

    def __init__(self, sport, cfg, m, decl, environ=None):
        from . import taskspec
        self.f, self.m, self.sport, self.n, self.last_k = None, m, sport, 0, None
        if taskspec.setting("RCB_RENDER_VIDEO", environ=environ) != "1":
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
            self.dump({"schema": STATES_SCHEMA, "fps": fps, "every": self.every, "own": self.own,
                       "protocol": sport.protocol})
        except Exception:  # noqa: BLE001  (spectator output only)
            self.f = None

    def frame(self):
        if self.f is None:
            return
        m = self.m
        try:
            for st in (m.spectator_frames() if self.events else ()) or ():
                self.dump((int(m.k), "event", _copy_state(st, small=True)))
            k = int(m.k)
            if self.realtime and (k == self.last_k or (k % self.every and m.phase().state != FINISHED)):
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


def video_fps(decl: dict, environ=None) -> float:
    """RO_VIDEO_FPS, else sport.toml [broadcast] fps, else 10 (core 0.5.24)."""
    from . import taskspec
    return max(0.5, float(taskspec.setting_float("RO_VIDEO_FPS", environ=environ)
                          or (decl.get("broadcast") or {}).get("fps", 10)))


class Broadcast:
    def __init__(self, sport, cfg, m, decl, environ=None, **header):
        from . import taskspec                   # the one reader of the environment (core 0.4.0)
        self.m, self.log = m, None
        self.clean = lambda x: x                 # the service's scrub of a hidden seed (core/seeds.py)
        self.states = StateLog(sport, cfg, m, decl, environ)    # core 0.5.24: the video's frames, recorded live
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
        self.states.frame()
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


def video_settings(decl: dict, cam: dict, environ=None) -> dict:
    """The video's frame rate, image size, render processes and time budget (core 0.5.24): RO_VIDEO_FPS, else sport.toml
    [broadcast] fps, else 10; RO_VIDEO_SIZE (WxH), else the camera's size; RO_VIDEO_PROCS (0 = every CPU of this
    process but one, at most 8, and as many as the container's free memory holds); RCB_VIDEO_TIMEOUT_S, the whole
    render's budget."""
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
        procs = max(1, min(PROCS_MAX, ncpu - 1, _mem_procs()))
    return {"fps": fps, "width": w, "height": h, "procs": int(procs),
            "budget_s": float(taskspec.setting_float("RCB_VIDEO_TIMEOUT_S", environ=environ) or 300.0)}


PROCS_MAX = 8            # render processes at most
PROC_MEM = 0.7 * 2**30   # one render process's memory, measured 0.4-0.65 GB (848x480, 11-04), with a margin
MEM_KEEP = 1.0 * 2**30   # left free in the container (the world's own processes go on)


def _mem_procs() -> int:
    """How many render processes this container's memory allows next to what it uses now (cgroup v2 memory.max -
    memory.current - MEM_KEEP, over PROC_MEM); PROCS_MAX without a limit to read."""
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
            free = int(mx) - int((cg / "memory.current").read_text().strip()) - MEM_KEEP
            return max(1, int(free // PROC_MEM))
        except (OSError, ValueError):
            continue
    return PROCS_MAX
MARGIN_S = 20.0          # of the budget: kept for the concatenation and the process's own exit
PROBE_FRAMES = 8         # frames drawn before the plan, spread over the match (one more builds the renderer)
PLAN_FACTOR = 1.35       # the plan's margin over the probe (the encoding 5-15 %; a probe 180 ms that ran ~215 ms)
SEGMENT = 300            # frames per work unit: the processes take segments in match order; at the deadline the
#                          finished start of the match is kept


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


def _init_worker(scene, name, cam, tag, fps):
    import renderers
    from renderers.base import CameraDef
    _W.update(R=renderers.load(name)(scene), cd=CameraDef.from_dict(cam), tag=tag, fps=fps)
    if tag is not None:
        from renderers.label import stamp
        _W["stamp"] = stamp


def _draw_segment(job):
    """One segment of frames (index, states, path) drawn into its own mp4 by this process's renderer."""
    import imageio.v2 as imageio
    i, states, path = job
    w = imageio.get_writer(str(path), fps=_W["fps"], codec="libx264", quality=7, macro_block_size=8)
    try:
        for st in states:
            img = _W["R"].render(st, [_W["cd"]])[0]
            w.append_data(_W["stamp"](img, _W["tag"]) if "stamp" in _W else img)
    finally:
        w.close()
    return i


def render_video(plugin: str, data: Path, fps: float | None = None, hold_s: float = 1.0, environ=None) -> dict:
    """Replay data/episode.jsonl and draw the spectator camera -> data/replay.mp4 (+ video.json).

    Core 0.5.24 (SERIESFEED, Chi 11-04: a persistent series shows each seat a broadcast video of its previous match):
    the frames recorded live (StateLog), else a replay that keeps the spectator state of every frame (one pass, no
    image yet), are drawn by RO_VIDEO_PROCS spawned processes, segments of SEGMENT frames taken in match order, each
    into its own part, joined without re-encoding. The render fits its budget (RCB_VIDEO_TIMEOUT_S): frames spread
    over the match are timed first, and when every frame would not fit, every n-th frame is drawn (video.json
    `stride`, the frame rate divided by n: the same match time). A render that still runs out of time keeps the
    finished start of the match (video.json `partial`: how much it covers, and why); none finished: no replay.mp4."""
    import time
    t0 = time.monotonic()
    (Path(data) / "replay.mp4").unlink(missing_ok=True)          # a new render replaces any earlier video
    from .episode import EpisodeRows, _first, header_cfg, load_plugin, replay
    sport = load_plugin(plugin)
    decl = spec_mod.load(plugin)
    rows = EpisodeRows(Path(data) / "episode.jsonl")     # core 0.5.16: streamed, as the replay check (REPLAYOOM)
    cfg = header_cfg(_first(rows, lambda r: r["ev"] == "header"))
    m0 = sport.build(cfg)
    cam = video_camera(sport, cfg, m0, decl)
    if cam is None or not hasattr(sport, "scene"):
        return _video_info(data, {"video": False, "why": "the sport defines no camera or scene for spectators"})
    vs = video_settings(decl, cam, environ)
    if fps is not None:
        vs["fps"] = float(fps)
    fps = vs["fps"]
    cam = {**cam, "width": vs["width"], "height": vs["height"]}
    deadline = t0 + vs["budget_s"] - MARGIN_S
    import renderers
    from . import taskspec
    name = taskspec.setting("RO_VIDEO_RENDERER", environ=environ) or cfg.renderer or \
        (decl.get("observation") or {}).get("renderer") or renderers.DEFAULT
    scene, scene_what = spectator_scene(sport, plugin, cfg)
    every = frame_every(sport, m0, fps)
    repeat = max(1, int(round(fps * hold_s))) if sport.protocol == "turn" else 1
    own = uses_spectator_state(sport, m0, scene_what)
    del m0
    states: list = []                                # the frames in order (a turn's held frame: the same state again)
    n_event = 0
    live = read_states(Path(data) / STATES)          # the frames recorded during the match (StateLog), when complete
    if live is not None and (live[0].get("own"), live[0].get("every")) == (own, every):
        for _k, kind, st in live[1]:
            if kind == "event":
                states.append(st)
                n_event += 1
            else:
                states.extend([st] * repeat)
        source = "live"
    else:
        source = "replay"

    def keep(match, *_):
        nonlocal n_event
        extra = match.spectator_frames() if hasattr(match, "spectator_frames") else ()
        for st in extra or ():                       # event frames (e.g. a contact between two regular frames)
            states.append(_copy_state(st))
            n_event += 1
        if sport.protocol == "realtime" and match.k % every and match.phase().state != FINISHED:
            return
        st = _copy_state(match.spectator_state() if own else match.render_state())
        states.extend([st] * repeat)

    if source == "replay":
        replay(sport, rows, observer=keep)
    t_replay = time.monotonic() - t0
    from renderers.base import CameraDef
    R = renderers.load(name)(scene)
    from renderers.label import frame_label
    tag = frame_label(R, scene)                      # None: the default renderer on the match scene (no tag)
    info = {"video": False, "frames": 0, "fps": fps, "renderer": name, "camera": cam.get("name", ""),
            "size": [vs["width"], vs["height"]], "scene": scene_what, "label": tag, "event_frames": n_event,
            "procs": vs["procs"], "budget_s": vs["budget_s"], "source": source,
            ("replay_s" if source == "replay" else "load_s"): round(t_replay, 1)}
    if not states:
        return _video_info(data, {**info, "why": "the replay drew no frame"})
    cd = CameraDef.from_dict(cam)
    R.render(states[0], [cd])                        # builds the renderer at this size (not timed)
    probe = states[::max(1, len(states) // PROBE_FRAMES)][:PROBE_FRAMES]     # spread over the match
    t1 = time.monotonic()
    for st in probe:
        R.render(st, [cd])
    per_frame = (time.monotonic() - t1) / len(probe) * PLAN_FACTOR    # + the encoding, + a margin
    R.close()
    procs = max(1, min(vs["procs"], len(states)))
    left = deadline - time.monotonic()
    need = len(states) * per_frame / procs
    stride = 1 if need <= left else int(math.ceil(need / max(left, 1e-3)))
    if left <= 0 or len(states) // stride < 1 or fps / stride < MIN_FPS:
        return _video_info(data, {**info, "why": f"no time left to draw the video ({len(states)} frames at "
                                               f"{per_frame * 1000:.0f} ms each, {procs} processes, "
                                               f"{max(left, 0):.0f} s left)"})
    frames = states[::stride]
    out_fps = fps / stride
    out = Path(data) / "replay.mp4"
    part = out.with_suffix(".part.mp4")               # renamed once complete: a killed render leaves no replay.mp4
    seg = max(1, min(SEGMENT, -(-len(frames) // procs)))
    jobs = [(i, frames[a:a + seg], Path(data) / f".replay.seg{i:05d}.mp4")
            for i, a in enumerate(range(0, len(frames), seg))]
    done: set = set()
    why = None
    t2 = time.monotonic()
    if procs == 1:
        _init_worker(scene, name, cam, tag, out_fps)
        for j in jobs:
            if time.monotonic() > deadline:
                why = f"the render ran out of its budget ({vs['budget_s']:g} s)"
                break
            done.add(_draw_segment(j))
        _W.clear()
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")                # never fork: the renderer's threads (llvmpipe) hang a forked child
        pool = ctx.Pool(procs, initializer=_init_worker, initargs=(scene, name, cam, tag, out_fps))
        try:                                         # segments in match order: what finishes first is the start
            it = pool.imap_unordered(_draw_segment, jobs)
            for _ in jobs:
                try:
                    done.add(it.next(timeout=max(0.0, deadline - time.monotonic())))
                except mp.TimeoutError:
                    why = f"the render ran out of its budget ({vs['budget_s']:g} s)"
                    break
        except Exception as exc:  # noqa: BLE001  (a render process failed)
            why = f"a render process failed: {str(exc)[:200]}"
        finally:
            pool.terminate()
            pool.join()
    t_draw = time.monotonic() - t2
    n_ok = 0                                         # the longest run of finished segments from the start
    while n_ok in done:
        n_ok += 1
    ok = n_ok > 0
    covers = sum(len(jobs[i][1]) for i in range(n_ok))
    try:
        if ok:
            _concat([jobs[i][2] for i in range(n_ok)], part, Path(data))
            part.replace(out)
    except Exception as exc:  # noqa: BLE001  (spectator output only)
        ok, why = False, f"joining the parts failed: {str(exc)[:200]}"
    finally:
        for j in jobs:
            j[2].unlink(missing_ok=True)
    if ok and source == "live" and covers == len(frames):
        (Path(data) / STATES).unlink(missing_ok=True)   # drawn: the episode keeps everything it was made from
    if ok and covers < len(frames):                  # a start of the match only: say how much
        info["partial"] = {"frames": covers, "of": len(frames), "covers_s": round(covers / out_fps, 1)}
    info.update(video=ok, frames=covers if ok else 0, fps=out_fps, stride=stride, procs=procs,
                frame_ms=round(per_frame * 1000, 1), draw_s=round(t_draw, 1),
                total_s=round(time.monotonic() - t0, 1), match_frames=len(states),
                bytes=out.stat().st_size if ok and out.exists() else 0, **({"why": why} if why else {}))
    return _video_info(data, info)


MIN_FPS = 0.5            # below this the plan gives up (a slide show, not a video)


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
