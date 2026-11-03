"""Observations (sport rule 1, docs/framework_zh.md §9): what a seat gets is the camera images, its own body and the
referee's information, and nothing else. The sport declares the fields of Match.observe() in sport.toml
([observation] fields); a field outside that whitelist is never delivered and is a technical error of the match.

The camera images: Match.cameras(seat, query) returns camera definitions, the task's renderer (renderers/, chosen by
the task parameter `renderer`) draws them from the sport's scene and Match.render_state(), and the core lays the
images out as tiles of one PNG (left to right, `columns` per row), described in the reply (`tiles`).

Reply images (core 0.2.8): Match.reply_views(seat, cmd, info) right after an action -> reply_job() snapshots the
frames under the lock -> CameraWorker.draw_job() draws them off the lock (the same renderer, scene and worker as the
observation) -> one PNG of tiles, each tile also naming its frame (`frame`, `label`) when there are several.

The scene of the players' images (core 0.2.9, renderer rule 6): Sport.scene(cfg), or the presentation scene the sport
declares for its players (sports/<sport>/presentation/presentation.toml `players`, bundled into the simulator by the
generator; renderers/presentation.players_scene): the same kinematics, finer visual meshes. Any other presentation
scene is refused (spectators only)."""
from __future__ import annotations

import base64
import copy
import pickle
import struct
import zlib
from pathlib import Path

import numpy as np


class WhitelistError(Exception):
    pass


def filter_fields(obs: dict, allowed: set[str] | None) -> tuple[dict, list[str]]:
    """(the whitelisted part of obs, the names that were not allowed)."""
    if allowed is None:
        return obs, []
    bad = sorted(k for k in obs if k not in allowed)
    return {k: v for k, v in obs.items() if k in allowed}, bad


def png_level() -> int:
    """zlib level of the players' PNG images (RO_PNG_LEVEL, sport.toml [observation] png_level; default 6): lossless
    at every level, a lower one encodes faster (an every-step camera's delivery latency) into larger files."""
    from . import taskspec
    try:
        return min(9, max(0, int(taskspec.setting("RO_PNG_LEVEL") or 6)))
    except ValueError:
        return 6


try:                                   # ISA-L's zlib (the isal package, when the sim image has it): the same zlib
    from isal import isal_zlib as _deflate      # stream (a standard PNG IDAT), levels 0-3, several times faster
    DEFLATE_MAX = 3
except ImportError:
    _deflate, DEFLATE_MAX = zlib, 9


def png(img: np.ndarray, level: int | None = None) -> bytes:
    """A minimal RGB8 PNG encoder (no imaging library needed in the sim); lossless at every level and with either
    deflate (ISA-L's levels stop at 3: a higher level is drawn as 3)."""
    level = png_level() if level is None else int(level)
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", _deflate.compress(raw, min(level, DEFLATE_MAX))) + chunk(b"IEND", b""))


def reply_job(m, spec: dict | None, columns: int) -> dict | None:
    """Under the lock: Match.reply_views()'s answer -> a self-contained draw job (deep copies: the match may move on
    while the job is drawn off the lock). A frame without a state gets render_state() now."""
    if not spec or not spec.get("frames"):
        return None
    order = spec.get("order", "frame")
    if order not in ("frame", "camera"):
        raise ValueError(f"reply_views: order must be 'frame' or 'camera', not {order!r}")
    now = None
    frames = []
    for f in spec["frames"]:
        st = f.get("state")
        if st is None:
            now = m.render_state() if now is None else now
            st = now
        cams = list(f.get("cameras") or [])
        if not cams:
            raise ValueError("reply_views: every frame needs at least one camera")
        frames.append({"state": st, "cams": cams, "label": f.get("label")})
    return copy.deepcopy({"frames": frames, "order": order, "columns": int(spec.get("columns") or columns),
                          "note": spec.get("note")})


def compose(images: list[np.ndarray], names: list[str], columns: int = 2) -> tuple[np.ndarray, list[dict]]:
    """Tiles left to right, `columns` per row, each at its own size; -> (sheet, [{camera, x, y, width, height}])."""
    rows = [list(range(i, min(i + columns, len(images)))) for i in range(0, len(images), columns)]
    widths = [sum(images[j].shape[1] for j in r) for r in rows]
    heights = [max(images[j].shape[0] for j in r) for r in rows]
    sheet = np.zeros((sum(heights), max(widths), 3), np.uint8)
    tiles, y = [], 0
    for r, hgt in zip(rows, heights):
        x = 0
        for j in r:
            h, w = images[j].shape[:2]
            sheet[y:y + h, x:x + w] = images[j][..., :3]
            tiles.append({"camera": names[j], "x": x, "y": y, "width": w, "height": h})
            x += w
        y += hgt
    return sheet, tiles


def players_scene(sport, plugin: str, cfg):
    """The scene of the players' images: the sport's presentation scene when it declares `players`, else
    Sport.scene(cfg)."""
    scene = sport.scene(cfg)
    d = Path(plugin).resolve().parent
    if not (d / "presentation" / "presentation.toml").is_file():
        return scene
    from renderers import presentation
    return presentation.players_scene(d, scene)


def camera_lod(decl: dict) -> dict:
    """sport.toml [observation.camera_lod] (core 0.5.4): a camera-only simplification of the players' scene, never
    of the physics: `meshes` (a directory under the sport's: mesh files that replace the scene's assets of the same
    names, e.g. decimated robot meshes), `plane_grid` ({plane geom name: the render grid spacing in m}: MuJoCo draws a
    plane as squares of its third size; contact ignores it) and `msaa` (the offscreen multisampling, the scene's
    visual/quality offsamples; 0 = off). {} = the players' scene as it is."""
    return dict((decl.get("observation") or {}).get("camera_lod") or {})


def camera_scene(scene, plugin: str, decl: dict):
    """The players' scene with the camera-only mesh replacements of camera_lod(decl) (same names; at least one must
    match). The drawing options (plane_grid, msaa) go to the renderer (camera_opts)."""
    lod = camera_lod(decl)
    if not lod.get("meshes"):
        return scene
    import dataclasses
    d = Path(plugin).resolve().parent / str(lod["meshes"])
    assets = dict(scene.assets or {})
    n = 0
    for f in sorted(d.iterdir()):
        if f.name in assets:
            assets[f.name] = f.read_bytes()
            n += 1
    if not n:                                   # e.g. another robot body than the meshes were made for: as it is
        import sys
        print(f"camera_lod: no file in {d} names a mesh of this scene; the players' scene is drawn as it is",
              file=sys.stderr, flush=True)
        return scene
    return dataclasses.replace(scene, assets=assets)


def camera_opts(decl: dict) -> dict:
    """The renderer options of camera_lod(decl): plane_grid and msaa (renderers/mujoco)."""
    lod = camera_lod(decl)
    return {k: lod[k] for k in ("plane_grid", "msaa") if lod.get(k) is not None}


def _tile_proc(conn, scene, renderer_name, opts):
    """A TilePool process: the same renderer and scene; draws its share of each job's cameras."""
    import os
    os.dup2(2, 1)                                   # stray prints of the simulator go to stderr (a worker's stdout
    import renderers                                # may be its protocol pipe)
    try:
        r = renderers.load(renderer_name)(scene, **opts)
        conn.send(("ready", None))
    except Exception as exc:  # noqa: BLE001
        conn.send(("error", repr(exc)))
        return
    while True:
        try:
            job = conn.recv()
        except EOFError:
            return
        if job is None:
            return
        try:
            state, cams, idx = job
            conn.send(("ok", r.render(state, cams, only=idx)))
        except Exception as exc:  # noqa: BLE001
            conn.send(("error", repr(exc)))


class TilePool:
    """Draws the tiles of one job in `procs` processes at once (this one and procs - 1 helpers, each with its own copy
    of the renderer and the scene): llvmpipe's vertex stage, the main cost of a robot-heavy tile, is serial within a
    process, so tiles drawn side by side finish about procs times sooner on enough cores. Tile i goes to process
    i % procs; every process sets all the job's cameras before drawing its share (Renderer.parallel_tiles), so the
    images are pixel-identical to drawing the job in one process. The helpers inherit this process's environment
    (LP_NUM_THREADS: llvmpipe threads EACH), CPU affinity and nice level."""

    def __init__(self, renderer, scene, renderer_name: str, procs: int, opts: dict | None = None):
        import multiprocessing as mp
        self.renderer, self.helpers = renderer, []
        ctx = mp.get_context("spawn")
        for _ in range(max(0, int(procs) - 1)):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_tile_proc, args=(b, scene, renderer_name, dict(opts or {})), daemon=True)
            p.start()
            b.close()
            self.helpers.append((p, a))
        for p, a in self.helpers:
            kind, why = a.recv()
            if kind != "ready":
                self.close()
                raise RuntimeError(f"a tile process failed to start: {why}")

    def render(self, state: dict, cams: list) -> list:
        n = len(self.helpers) + 1
        shares = [list(range(j, len(cams), n)) for j in range(n)]
        busy = []
        for (p, a), idx in zip(self.helpers, shares[1:]):
            if idx:
                a.send((state, cams, idx))
                busy.append((a, idx))
        out = [None] * len(cams)
        if shares[0]:
            for i, img in zip(shares[0], self.renderer.render(state, cams, only=shares[0])):
                out[i] = img
        for a, idx in busy:
            kind, val = a.recv()
            if kind != "ok":
                raise RuntimeError(f"a tile process failed: {val}")
            for i, img in zip(idx, val):
                out[i] = img
        return out

    def warm(self, state: dict, cams: list):
        """Every process draws one camera of each image size of the job. A process builds a renderer the first time
        it draws a size (30-70 ms), and tile i goes to process i % procs: a later layout with more tiles, or with
        another order, would otherwise meet a cold process in the match."""
        first = {}
        for i, c in enumerate(cams):
            first.setdefault((c.width, c.height), i)
        idx = sorted(first.values())
        for p, a in self.helpers:
            a.send((state, cams, idx))
        self.renderer.render(state, cams, only=idx)
        for p, a in self.helpers:
            kind, val = a.recv()
            if kind != "ok":
                raise RuntimeError(f"a tile process failed: {val}")

    def close(self):
        for p, a in self.helpers:
            try:
                a.send(None)
                a.close()
            except OSError:
                pass
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
        self.helpers = []


class CameraWorker:
    """Draws a seat's camera definitions with the task's renderer (in-process or inside a render worker process).
    procs > 1 (RO_CAMERA_PROCS; the renderer must draw shares, Renderer.parallel_tiles): a job's tiles are drawn in
    that many processes at once (TilePool), pixel-identical to drawing them in one."""

    def __init__(self, scene, renderer_name: str | None, procs: int = 1, opts: dict | None = None):
        import renderers
        if getattr(scene, "match", None) is not None and not getattr(scene, "players", False):
            raise ValueError("the players' images are drawn from the match scene (Sport.scene) or the presentation "
                             "scene the sport declares for them; any other presentation scene is for spectators only "
                             "(renderer rule 6)")
        self.name = renderer_name or renderers.DEFAULT
        self.renderer = renderers.load(self.name)(scene, **(opts or {}))
        self.pool = None
        if int(procs) > 1 and getattr(self.renderer, "parallel_tiles", False):
            self.pool = TilePool(self.renderer, scene, self.name, int(procs), opts)

    def _render(self, state: dict, defs: list) -> list:
        if self.pool is not None and len(defs) > 1:
            return self.pool.render(state, defs)
        return self.renderer.render(state, defs)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool = None

    def draw(self, state: dict, cams: list[dict], columns: int = 2) -> dict:
        from renderers.base import CameraDef
        defs = [CameraDef.from_dict(c) for c in cams]
        images = self._render(state, defs)
        sheet, tiles = compose(images, [c.name for c in defs], columns)
        return {"png": png(sheet), "tiles": tiles, "renderer": self.name}

    def draw_frames(self, job: dict) -> dict:
        """A reply job (reply_job()): every frame's cameras drawn from that frame's state, laid out frame after
        frame or camera after camera; a tile names its camera, and its frame (index, label) when there are several."""
        from renderers.base import CameraDef
        frames = job["frames"]
        drawn = []                                  # per frame: [(name, image)]
        for f in frames:
            defs = [CameraDef.from_dict(c) for c in f["cams"]]
            drawn.append(list(zip([c.name for c in defs], self._render(f["state"], defs))))
        cells = []                                  # (frame index, camera name, image)
        if job.get("order") == "camera":
            for j in range(max(len(d) for d in drawn)):
                cells += [(i, d[j][0], d[j][1]) for i, d in enumerate(drawn) if j < len(d)]
        else:
            cells = [(i, name, img) for i, d in enumerate(drawn) for name, img in d]
        sheet, tiles = compose([c[2] for c in cells], [c[1] for c in cells], int(job.get("columns", 2)))
        many = len(frames) > 1
        for t, (i, _, _) in zip(tiles, cells):
            if many:
                t["frame"] = i
            if frames[i].get("label"):
                t["label"] = frames[i]["label"]
        out = {"png": png(sheet), "tiles": tiles, "renderer": self.name}
        if job.get("note"):
            out["note"] = job["note"]
        return out

    def draw_job(self, job: dict) -> dict:
        """Any job of the core's camera worker: a reply job (frames) or an observation (state + cameras). An
        observation marked `warm` (a stream's warm-up job, core/realtime.py init_streams) first has every tile
        process draw each of its image sizes (TilePool.warm)."""
        if "frames" in job:
            return self.draw_frames(job)
        if job.get("warm") and self.pool is not None:
            from renderers.base import CameraDef
            self.pool.warm(job["state"], [CameraDef.from_dict(c) for c in job["cams"]])
        out = self.draw(job["state"], job["cams"], job.get("columns", 2))
        if job.get("b64") and out.get("png"):
            # X1RT 11-02 (a stream frame, core/realtime.py take_frames): the image's base64 text made here, in the
            # camera worker, and sent out of band (core/workers._send): the world's process neither encodes it nor
            # copies it (a 2 MB image cost that process ~10 ms of the GIL: base64, its str and the JSON scan)
            out["png_b64"] = pickle.PickleBuffer(base64.b64encode(out.pop("png")))
        return out
