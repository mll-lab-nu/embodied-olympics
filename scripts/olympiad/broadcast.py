#!/usr/bin/env python3
"""实时比赛画面: live broadcast video of the running real-time Olympiad matches, plus an instant replay of every point.

    python3 scripts/olympiad/broadcast.py [--port 8048] [--hosts host-2.example.org]

Endpoints: /stream/<match> (MJPEG, the live broadcast camera), /replay/<match>/<point|last> (MP4 of one finished point
at real speed), /snapshot/<match>.jpg, /api/matches (JSON, CORS open: the live board on :8047 embeds the streams) and
/ (a page with every match).

Zero impact on the matches: the sims (round 2 on) append a compact state log, /data/broadcast.jsonl
(broadcast/broadcast_log.py), and nothing else changes there. This process finds the running matches like the live
board does (live_board.discover: `docker ps` and the Harbor job directories, locally and over ssh), reads only the new
bytes of each log with `docker exec <sim> tail -c +N` (never a game endpoint), copies the match's sim directory (scene
files) once, and draws the frames OUTSIDE the sim: a render helper container from the eai-olympiad image (MuJoCo,
OSMesa, CPU only, no GPU, no network, --cpus capped, nice 10) rebuilds the MuJoCo state from the logged qpos.
Nothing is read or drawn while nobody watches (no page or stream request within IDLE_S seconds).

Live video: the world runs slowed by S, so the live picture is slow motion (shown on screen); it trails the sim by
about DELAY_S seconds (the log is read every TAIL_S s) and is interpolated between logged frames (every 2 control
steps). The frame rate is up to MAX_FPS per stream, lower when several streams share the helper or the host is busy.
Replays are rendered once per point on demand (or as soon as the point ends while someone watches) and cached on disk.
"""
from __future__ import annotations

import argparse
from collections import deque
import bisect
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import threading
import time
import pickle
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_board as lb  # noqa: E402  (discovery, docker exec / ssh helpers, job names, match ids)

IMAGE = "ghcr.io/embodied-agent-interface-v2-internal/eai-olympiad:0.1.0"
CACHE = Path(os.environ.get("BROADCAST_CACHE", Path.home() / ".cache" / "olympiad_broadcast"))
SUPPORTED = {(sp, mode) for sp in ("tabletennis", "tennis", "badminton", "baseball") for mode in ("single", "duel")}
UNIT = {"baseball": "pitch"}          # what a replay covers (a point, or a pitch in baseball)
TAIL_S, DISCOVER_S, IDLE_S, DELAY_S = 1.0, 15.0, 60.0, 2.0
MAX_FPS, MIN_FPS = 24.0, 3.0
SIZE = (960, 540)
TRAIL = 8                 # logged frames of the ball's recent path drawn behind it
REPLAY_FPS = 25
LOCK = threading.Lock()
STATE = {"matches": {}, "last_view": 0.0, "hosts": [], "errors": {}, "discovered": 0.0}

BC_SCRIPT = r"""
cd /data 2>/dev/null || { echo "@@BC -1"; exit 0; }
off=$1; cap=$2
s=$(stat -c %s broadcast.jsonl 2>/dev/null || echo -1)
echo "@@BC $s"
[ "$s" -gt "$off" ] && tail -c +$((off+1)) broadcast.jsonl | head -c "$cap"
exit 0
"""


# ---------------------------------------------------------------- the render helper container
class Helper:
    """One render helper process (a container); requests are serialized."""

    def __init__(self, role, cpus):
        self.role, self.cpus = role, cpus
        self.lock = threading.Lock()
        self.proc = None
        self.scenes = set()
        self.rt = 0.05                     # running mean seconds per frame
        self.busy_s = 0.0                  # helper seconds spent (CPU use estimate)

    def start(self):
        name = f"eai-broadcast-{self.role}-{os.getuid()}-{os.getpid()}"
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            ["docker", "run", "-i", "--rm", "--name", name, "--network", "none", "--cpus", str(self.cpus),
             "--memory", "3g", "--pids-limit", "64", "-e", "MUJOCO_GL=osmesa", "-e", "PYOPENGL_PLATFORM=osmesa",
             "-e", f"LP_NUM_THREADS={max(1, int(self.cpus))}", "-e", "OMP_NUM_THREADS=1",
             "-v", f"{CACHE / 'sims'}:/cache/sims:ro", "-v", f"{HERE / 'broadcast'}:/bc:ro", "-w", "/bc",
             IMAGE, "nice", "-n", "10", "python3", "/bc/render_helper.py"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(CACHE / f"helper-{self.role}.log", "ab"))
        self.scenes = set()
        if self._recv()[1] != "ready":
            raise RuntimeError("render helper did not start")

    def _recv(self):
        h = self.proc.stdout.read(8)
        if len(h) < 8:
            raise EOFError("render helper exited")
        n = struct.unpack("<Q", h)[0]
        b = self.proc.stdout.read(n)
        return pickle.loads(b)

    def call(self, req, timeout_hint=None):
        with self.lock:
            for attempt in (0, 1):
                try:
                    if self.proc is None or self.proc.poll() is not None:
                        self.start()
                    if req[0] != "scene" and req[1] not in self.scenes:
                        raise KeyError("scene")
                    b = pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL)
                    self.proc.stdin.write(struct.pack("<Q", len(b)) + b)
                    self.proc.stdin.flush()
                    rep = self._recv()
                    self.busy_s += rep[2] if len(rep) > 2 else 0.0
                    if rep[0] != "ok":
                        raise RuntimeError(rep[1])
                    if req[0] == "scene":
                        self.scenes.add(req[1])
                    return rep[1], (rep[2] if len(rep) > 2 else 0.0)
                except KeyError:
                    raise
                except (EOFError, BrokenPipeError, OSError):
                    if self.proc is not None:
                        self.proc.kill()
                    self.proc = None
                    if attempt:
                        raise
        raise RuntimeError("unreachable")

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self.proc.kill()


LIVE = Helper("live", 2)
CLIP = Helper("clip", 1)


def helper_call(helper, bm, req):
    """A request for match bm; (re)loads its scene into the helper first if needed."""
    try:
        return helper.call(req)
    except KeyError:
        helper.call(("scene", bm.id, f"/cache/sims/{bm.id}", bm.sport, bm.mode))
        return helper.call(req)


# ---------------------------------------------------------------- per match
class BMatch:
    def __init__(self, d):
        self.__dict__.update(d)
        self.info = lb.parse_job(self.job, self.proj)
        self.id = lb.match_id(self.proj, self.host)
        self.sport, self.mode = self.info["sport"], "duel" if self.info["duel"] else "single"
        self.off, self.buf, self.hdr = 0, b"", None
        self.ks, self.recs, self.events, self.points = [], [], [], []
        self.size = -1
        self.simdir_ok = False
        self.err = ""
        self.last_tail = 0.0
        self.tail_lock = threading.Lock()
        self.stream = None
        self.replays = {}                  # point n -> path
        self.replay_lock = threading.Lock()
        self.gone = None                   # time the match left the discovery (kept a while for its replays)

    # ---- reading the log (incremental)
    def tail(self, force=False):
        if not self.tail_lock.acquire(blocking=False):
            return
        try:
            if not force and time.time() - self.last_tail < TAIL_S or self.gone:
                return
            self.last_tail = time.time()
            out = lb.dexec(self.host, self.sim, BC_SCRIPT, self.off, 4_000_000, timeout=20)
            if out is None:
                self.err = "读取广播日志失败"
                return
            i = out.find(b"@@BC ")
            j = out.find(b"\n", i)
            if i < 0 or j < 0:
                self.err = "读取广播日志失败"
                return
            header = out[i + 5:j].strip()
            if not re.fullmatch(rb"-?\d+", header):
                self.err = "广播日志响应不完整，正在重试"
                return
            self.size = int(header)
            if self.size < 0:
                self.err = "这场比赛的模拟器没有广播日志（第 2 轮起的版本才有）"
                return
            data = out[j + 1:]
            if self.size < self.off:          # replaced: start over
                self.off, self.buf, self.ks, self.recs, self.events, self.points, self.hdr = 0, b"", [], [], [], [], None
                return
            self.off += len(data)
            lines = (self.buf + data).split(b"\n")
            self.buf = lines.pop()
            for ln in lines:
                self.ingest(ln)
            self.err = ""
            if not self.simdir_ok:
                self.copy_simdir()
        except (OSError, ValueError, tarfile.TarError) as ex:
            self.err = f"读取广播日志失败，正在重试：{ex}"[:200]
        finally:
            self.tail_lock.release()

    def ingest(self, ln):
        try:
            e = json.loads(ln)
        except ValueError:
            return
        if "q" in e and "ev" not in e:
            k = int(e["k"])
            if self.ks and k <= self.ks[-1]:
                return
            self.recs.append(e)
            self.ks.append(k)
            return
        ev = e.get("ev")
        if ev == "hdr":
            self.hdr = e
            self.mode = e.get("mode", self.mode)
            self.sport = e.get("sport", self.sport)
            return
        self.events.append(e)
        if ev == "point":
            k0 = self.points[-1]["k"] if self.points else (self.ks[0] - 1 if self.ks else -1)
            self.points.append(dict(n=len(self.points) + 1, k0=k0, k=int(e["k"]), score=e.get("score"),
                                    winner=e.get("winner"), how=e.get("how") or "", note=e.get("note"),
                                    flight=e.get("flight")))

    def copy_simdir(self):
        dst = CACHE / "sims" / self.id
        if (dst / ".ok").exists():
            self.simdir_ok = True
            return
        raw = lb.run(self.host, ["docker", "exec", self.sim, "tar", "-C", "/srv", "-cf", "-", "--exclude=__pycache__",
                                 "--exclude=think_proxy.py", "."], timeout=60)
        if not raw:
            self.err = "复制场景文件失败"
            return
        tmp = dst.with_name(self.id + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:
            for mem in t.getmembers():
                if mem.issym() or mem.islnk() or mem.name.startswith("/") or ".." in Path(mem.name).parts:
                    continue
                t.extract(mem, tmp)
        (tmp / ".ok").write_text(time.strftime("%F %T"))
        shutil.rmtree(dst, ignore_errors=True)
        tmp.rename(dst)
        self.simdir_ok = True

    # ---- what is shown
    @property
    def slowdown(self):
        try:
            return float((self.hdr or {}).get("slowdown") or self.info.get("slow") or 1)
        except (TypeError, ValueError):
            return 1.0

    @property
    def dt(self):
        return float((self.hdr or {}).get("dt") or 0.01)

    def labels(self):
        p = self.info["players"]
        if self.mode == "duel":
            return f"A  {p.get('A', 'A')}", f"B  {p.get('B', 'B')}"
        if self.sport == "baseball":
            return f"{p.get('A', 'Player')}  bases", f"target L{self.info.get('level', '?')}"
        return f"{p.get('A', 'Player')}", f"CPU L{self.info.get('level', '?')}"

    @property
    def unit(self):
        return UNIT.get(self.sport, "point")

    def note_at(self, k):
        e = next((p for p in reversed(self.points) if p["k"] <= k), None)
        return e.get("note") if e else None

    def score_at(self, k):
        sc = None
        for p in self.points:
            if p["k"] <= k:
                sc = p["score"]
        if sc is None:
            return 0, 0
        if isinstance(sc, dict):
            return sc.get("A", 0), sc.get("B", 0)
        return sc[0], sc[1]

    def who(self, w):
        a, b = self.labels()
        return {"you": a, "A": a, "opponent": b, "B": b, "let": "let", None: "let"}.get(w, str(w))

    def result_text(self, p):
        if self.unit == "pitch" or p["winner"] is None and self.sport == "baseball":
            return f"Pitch {p['n']}: {p['how']}"
        return f"Point {p['n']} to {self.who(p['winner'])}: {p['how']}"

    def trail(self, i, n=TRAIL):
        """The records before record i in the same point (the ball's recent path)."""
        k = self.ks[i]
        kmin = max([p["k"] for p in self.points if p["k"] < k], default=-1)
        return [self.recs[j] for j in range(max(0, i - n), i) if self.ks[j] > kmin]

    def rows(self, k):
        a, b = self.labels()
        sa, sb = self.score_at(k)
        return [(a, sa), (b, sb)]

    def phase_at(self, k):
        """'pause' (review), 'end' or 'run' at the latest log position, for the live caption."""
        ph = "wait"
        for e in self.events:
            if e.get("k", 0) <= k and e["ev"] in ("run", "pause", "end", "start"):
                ph = e["ev"]
        return ph

    def live_overlay(self, k, at_end):
        S = self.slowdown
        tag = "LIVE  x%g slow motion" % S if S != 1 else "LIVE  real speed"
        ov = dict(rows=self.rows(k), tag=tag, live=True, note=self.note_at(k),
                  sub=(f"the game runs at 1/{S:g} of real speed" if S != 1 else ""),
                  clock=f"game time {k * self.dt:7.2f} s · {self.unit} {sum(1 for p in self.points if p['k'] <= k) + 1}")
        last = next((p for p in reversed(self.points) if p["k"] <= k), None)
        ph = self.phase_at(k) if at_end else "run"
        if ph == "end":
            ov["caption"] = "Match over"
        elif ph == "pause":
            ov["caption"] = "Review: the world is frozen until the players are ready"
        elif ph in ("wait", "hdr"):
            ov["caption"] = "Waiting for the players to start"
        if last and (k - last["k"]) * self.dt < 1.5 and ph != "end":
            ov["caption"] = self.result_text(last)[:110]
        return ov

    def info_json(self):
        a, b = self.labels()
        return dict(id=self.id, sport=self.sport, mode=self.mode, host=lb.short(self.host), job=self.job,
                    players=[a, b], slowdown=self.slowdown, has_log=self.hdr is not None, err=self.err,
                    supported=(self.sport, self.mode) in SUPPORTED, frames=len(self.ks),
                    dt=self.dt, k=self.ks[-1] if self.ks else None, phase=self.phase_at(self.ks[-1]) if self.ks else None,
                    score=list(self.score_at(self.ks[-1] if self.ks else 0)), gone=bool(self.gone),
                    unit=self.unit,
                    points=[dict(n=p["n"], winner=(self.who(p["winner"]) if p["winner"] is not None else ""),
                                 how=p["how"], score=p["score"]) for p in self.points],
                    viewers=self.stream.clients if self.stream else 0,
                    playback=self.stream.playback_info() if self.stream else None)

    # ---- replays
    def replay(self, n):
        """The MP4 of finished point n (rendered once, cached)."""
        with self.replay_lock:
            if n in self.replays and self.replays[n].exists():
                return self.replays[n]
            p = next((x for x in self.points if x["n"] == n), None)
            if p is None:
                return None
            lo = bisect.bisect_right(self.ks, p["k0"])
            hi = bisect.bisect_right(self.ks, p["k"])
            if hi <= lo:
                return None
            step = max(1, round(1.0 / REPLAY_FPS / self.dt))          # control steps per video frame (real speed)
            recs, ovs = [], []
            a, b = self.labels()
            before = self.score_at(p["k"] - 1) if p["k0"] < p["k"] else (0, 0)
            cap = self.result_text(p)[:110]
            tag = f"REPLAY  {self.unit} {n}"
            note0 = self.note_at(p["k0"]) if p["k0"] >= 0 else None
            k, kend = self.ks[lo], p["k"]
            while k <= kend:
                i = min(bisect.bisect_left(self.ks, k), hi - 1)
                recs.append(self.recs[i])
                ovs.append(dict(rows=[(a, before[0]), (b, before[1])], tag=tag, live=False, note=note0,
                                sub="real speed", clock=f"game time {k * self.dt:7.2f} s", trail=self.trail(i)))
                k += step
            after = self.score_at(p["k"])
            fl = p.get("flight") or []
            if len(fl) > 1:                                             # baseball: the batted ball's flight
                last = self.recs[hi - 1]
                tr = []
                for t, x, y, z in fl:
                    r = dict(last, ball=[x, y, z], t=10.0)
                    recs.append(r)
                    ovs.append(dict(rows=[(a, before[0]), (b, before[1])], tag=tag, live=False, cam="wide", halo=0.9,
                                    sub="real speed", clock=f"batted ball {t:5.2f} s", trail=list(tr[-TRAIL:])))
                    tr.append(r)
            hold, htrail = (recs[-1], tr[-TRAIL - 1:-1]) if len(fl) > 1 else (self.recs[hi - 1], self.trail(hi - 1))
            for _ in range(int(REPLAY_FPS * 1.6)):                      # hold the end with the result
                recs.append(hold)
                ovs.append(dict(rows=[(a, after[0]), (b, after[1])], tag=tag, live=False, note=self.note_at(p["k"]),
                                sub="real speed", caption=cap, trail=htrail, cam="wide" if len(fl) > 1 else None,
                                halo=0.9 if len(fl) > 1 else None))
            mp4, _ = helper_call(CLIP, self, ("clip", self.id, recs, ovs, SIZE, REPLAY_FPS, "main"))
            out = CACHE / "replays" / self.id / f"{n}.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(mp4)
            self.replays[n] = out
            return out


# ---------------------------------------------------------------- live streams
class Stream(threading.Thread):
    """The live broadcast of one match while at least one client watches it."""

    def __init__(self, bm):
        super().__init__(daemon=True)
        self.bm = bm
        self.cond = threading.Condition()
        self.jpeg, self.seq = None, 0
        self.clients = 0
        self.last_client = time.time()
        self.pos = None
        self.fps = MAX_FPS
        self.last_key = None
        self.frames = 0
        self.reader_stop = threading.Event()
        self.frame_times = deque(maxlen=160)
        self.display_step = None
        self.display_phase = "wait"
        self.buffering = False

    def read_log(self):
        """Docker/SSH reads must never block the render clock."""
        while not self.reader_stop.is_set():
            try:
                self.bm.tail()
            except Exception as ex:
                self.bm.err = f"读取广播日志失败，正在重试：{ex}"[:200]
            if self.bm.gone:
                return
            self.reader_stop.wait(TAIL_S)

    def run(self):
        threading.Thread(target=self.read_log, daemon=True).start()
        try:
            self.render_loop()
        finally:
            self.reader_stop.set()

    def playback_info(self):
        now = time.monotonic()
        stamps = list(self.frame_times)
        recent = [t for t in stamps if t >= now - 3.0]
        return dict(step=self.display_step, phase=self.display_phase, buffering=self.buffering,
                    fps=round(len(recent) / 3.0, 1),
                    behind_s=round(max(0, self.bm.ks[-1] - self.display_step) * self.bm.dt * self.bm.slowdown, 2)
                    if self.display_step is not None and self.bm.ks else None)

    def render_loop(self):
        bm = self.bm
        last = time.monotonic()
        last_sent = 0.0
        while True:
            if self.clients <= 0 and time.time() - self.last_client > 10:
                with LOCK:
                    if bm.stream is self:
                        bm.stream = None
                return
            t0 = time.monotonic()
            if not bm.ks or not bm.simdir_ok:
                time.sleep(0.5)
                continue
            now = time.monotonic()
            rate = 1.0 / (bm.slowdown * bm.dt)                       # control steps per wall second
            latest = bm.ks[-1]
            delay = DELAY_S * rate
            if self.pos is None or latest - self.pos > 3 * delay + 4 * rate:
                self.pos = max(bm.ks[0], latest - delay)
            else:
                source_phase = bm.phase_at(latest)
                if self.buffering and latest - self.pos < delay and source_phase == "run":
                    last = now
                    time.sleep(1.0 / MAX_FPS)
                    continue
                self.buffering = False
                desired = self.pos + (now - last) * rate
                self.pos = min(latest, desired)
                if desired > latest and source_phase == "run":
                    self.buffering = True
            last = now
            i = max(0, bisect.bisect_right(bm.ks, self.pos) - 1)
            ra = bm.recs[i]
            rb, alpha = None, 0.0
            if i + 1 < len(bm.ks):
                gap = bm.ks[i + 1] - bm.ks[i]
                if gap <= 2 * int((bm.hdr or {}).get("every", 2)) and gap > 0:
                    rb, alpha = bm.recs[i + 1], (self.pos - bm.ks[i]) / gap
            k_show = bm.ks[i] + alpha * (bm.ks[i + 1] - bm.ks[i]) if rb is not None else bm.ks[i]
            ov = bm.live_overlay(int(k_show), at_end=self.pos >= latest - 1e-6)
            key = (round(k_show, 2), json.dumps(ov, sort_keys=True))
            if key != self.last_key or time.monotonic() - last_sent > 2.0:
                try:
                    if key != self.last_key:
                        ov["trail"] = bm.trail(i)
                        jpg, rt = helper_call(LIVE, bm, ("frame", bm.id, ra, rb, alpha, ov, SIZE, "main"))
                        LIVE.rt = 0.8 * LIVE.rt + 0.2 * rt
                        self.jpeg = jpg
                        self.last_key = key
                        self.frames += 1
                        self.frame_times.append(time.monotonic())
                        self.display_step = k_show
                        self.display_phase = bm.phase_at(latest) if self.pos >= latest - 1e-6 else "run"
                    with self.cond:
                        self.seq += 1
                        self.cond.notify_all()
                    last_sent = time.monotonic()
                except Exception as ex:  # noqa: BLE001
                    bm.err = f"渲染出错：{ex}"[:200]
                    time.sleep(1.0)
            self.fps = target_fps()
            time.sleep(max(0.0, 1.0 / self.fps - (time.monotonic() - t0)))


def target_fps():
    """Up to MAX_FPS per stream; less when the streams share the helper or the host is loaded."""
    with LOCK:
        n = sum(1 for m in STATE["matches"].values()
                if m.stream is not None and m.stream.clients > 0 and m.ks and m.phase_at(m.ks[-1]) == "run")
    fps = min(MAX_FPS, 0.85 / (max(1, n) * max(LIVE.rt, 1e-3)))
    try:
        if os.getloadavg()[0] > 0.9 * os.cpu_count():
            fps /= 2
    except OSError:
        pass
    return max(MIN_FPS, fps)


def get_stream(bm):
    with LOCK:
        if bm.stream is None or not bm.stream.is_alive():
            bm.stream = Stream(bm)
            bm.stream.start()
        return bm.stream


# ---------------------------------------------------------------- discovery
def discoverer(hosts):
    while True:
        time.sleep(1.0)
        if time.time() - STATE["last_view"] > IDLE_S and not any_clients():
            continue
        if time.time() - STATE["discovered"] < DISCOVER_S:
            continue
        try:
            found, counts, errs = lb.discover(hosts)
        except Exception as ex:  # noqa: BLE001
            found, counts, errs = None, {}, {"本机": str(ex)}
        now = time.time()
        with LOCK:
            STATE["discovered"], STATE["errors"] = now, errs
            if found is None:
                continue
            cur = STATE["matches"]
            new = {}
            for (h, proj), d in found.items():
                if proj.split("-")[0] not in lb.REALTIME:
                    continue
                mid = lb.match_id(proj, h)
                new[mid] = cur.get(mid) or BMatch(d)
                new[mid].gone = None
            for mid, m in cur.items():           # finished: keep an hour for the replays
                if mid not in new:
                    m.gone = m.gone or now
                    archive_match(m)
                    if now - m.gone < 3600:
                        new[mid] = m
            STATE["matches"] = new
        for m in list(new.values()):            # read the logs of the matches now (replays need the frames)
            if not m.gone:
                threading.Thread(target=m.tail, daemon=True).start()


def any_clients():
    with LOCK:
        return any(m.stream is not None and m.stream.clients > 0 for m in STATE["matches"].values())


def eager_replays():
    """While someone watches, render each newly finished point's replay right away (one at a time)."""
    while True:
        time.sleep(2.0)
        if time.time() - STATE["last_view"] > IDLE_S and not any_clients():
            continue
        with LOCK:
            ms = [m for m in STATE["matches"].values() if (m.sport, m.mode) in SUPPORTED and m.simdir_ok]
        for m in ms:
            if not m.gone:
                m.tail()
            if m.points and m.points[-1]["n"] not in m.replays:
                try:
                    m.replay(m.points[-1]["n"])
                except Exception as ex:  # noqa: BLE001
                    m.err = f"回放渲染出错：{ex}"[:200]


# Finished broadcasts survive a spectator-server restart. They are explicitly
# marked FINAL and use a saved still, while point replays remain real-speed MP4s.
def archive_match(bm):
    if not bm.stream or not bm.stream.jpeg:
        return
    out = CACHE / "finished"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{bm.id}.jpg").write_bytes(bm.stream.jpeg)
    info = bm.info_json()
    info.update(gone=True, phase="end", viewers=0, playback=None,
                frame_url=f"/archive/frame/{bm.id}", replay_base=f"/archive/replay/{bm.id}",
                archived_at=time.time())
    (out / f"{bm.id}.json").write_text(json.dumps(info, ensure_ascii=False))


def archived_matches():
    out = []
    for p in (CACHE / "finished").glob("*.json"):
        try:
            m = json.loads(p.read_text())
            if time.time() - m["archived_at"] < 3600:
                out.append(m)
        except (OSError, ValueError, KeyError):
            continue
    return out


# ---------------------------------------------------------------- page
PAGE_PATH = HERE / "broadcast" / "page.html"
PAGE = PAGE_PATH.read_text(encoding="utf-8")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def match(self, mid):
        with LOCK:
            return STATE["matches"].get(mid)

    def do_HEAD(self):  # noqa: N802
        self.do_GET()

    def do_GET(self):  # noqa: N802
        STATE["last_view"] = time.time()
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self.send(200, PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/matches":
            with LOCK:
                ms = list(STATE["matches"].values())
            out = dict(now=time.time(), matches=[m.info_json() for m in ms if (m.sport, m.mode) in SUPPORTED],
                       other=[m.info_json() for m in ms if (m.sport, m.mode) not in SUPPORTED],
                       helper=dict(live_rt_s=round(LIVE.rt, 4), live_busy_s=round(LIVE.busy_s, 1),
                                   clip_busy_s=round(CLIP.busy_s, 1)),
                       errors=STATE["errors"])
            known = {m["id"] for m in out["matches"]}
            out["matches"].extend(m for m in archived_matches() if m["id"] not in known)
            return self.send(200, json.dumps(out, ensure_ascii=False).encode(), "application/json; charset=utf-8")
        mm = re.match(r"^/archive/frame/([a-z0-9]+)$", path)
        if mm:
            p = CACHE / "finished" / f"{mm.group(1)}.jpg"
            return self.send(200, p.read_bytes(), "image/jpeg") if p.exists() else self.send(404, b"no saved frame", "text/plain")
        mm = re.match(r"^/archive/replay/([a-z0-9]+)/(\d+)$", path)
        if mm:
            p = CACHE / "replays" / mm.group(1) / f"{int(mm.group(2))}.mp4"
            return self.file(p, "video/mp4") if p.exists() else self.send(404, b"no saved replay", "text/plain")
        mm = re.match(r"^/stream/([a-z0-9]+)$", path)
        if mm:
            return self.mjpeg(mm.group(1))
        mm = re.match(r"^/snapshot/([a-z0-9]+)\.jpg$", path)
        if mm:
            bm = self.match(mm.group(1))
            if bm is None:
                return self.send(404, b"no such match", "text/plain")
            st = get_stream(bm)
            st.last_client = time.time()
            for _ in range(100):
                if st.jpeg:
                    break
                time.sleep(0.1)
            return self.send(200, st.jpeg, "image/jpeg") if st.jpeg else self.send(503, b"no frame yet", "text/plain")
        mm = re.match(r"^/replay/([a-z0-9]+)/(\d+|last)(?:\.mp4)?$", path)
        if mm:
            bm = self.match(mm.group(1))
            if bm is None or (bm.sport, bm.mode) not in SUPPORTED:
                return self.send(404, b"no such match", "text/plain")
            bm.tail()
            if not bm.points:
                return self.send(404, b"no finished point yet", "text/plain")
            n = bm.points[-1]["n"] if mm.group(2) == "last" else int(mm.group(2))
            try:
                p = bm.replay(n)
            except Exception as ex:  # noqa: BLE001
                return self.send(500, f"replay failed: {ex}".encode(), "text/plain")
            if p is None:
                return self.send(404, b"no such point", "text/plain")
            return self.file(p, "video/mp4")
        return self.send(404, b"not found", "text/plain")

    def file(self, p, ctype):
        data = p.read_bytes()
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            a = int(m.group(1)) if m.group(1) else len(data) - int(m.group(2))
            b = int(m.group(2)) if m.group(1) and m.group(2) else len(data) - 1
            a, b = max(0, a), min(len(data) - 1, b)
            body = data[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def mjpeg(self, mid):
        bm = self.match(mid)
        if bm is None or (bm.sport, bm.mode) not in SUPPORTED:
            return self.send(404, b"no such match", "text/plain")
        # Without a broadcast log there can be no first frame. Report this
        # before opening an MJPEG response rather than leaving an empty stream.
        if not bm.hdr and (bm.size < 0 or bm.gone):
            return self.send(503, (bm.err or "等待广播日志，请稍后重试").encode(), "text/plain; charset=utf-8")
        st = get_stream(bm)
        with st.cond:
            st.clients += 1
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            seen = -1
            while True:
                with st.cond:
                    st.cond.wait_for(lambda: st.seq != seen, timeout=5.0)
                    seq, jpg = st.seq, st.jpeg
                STATE["last_view"] = time.time()
                st.last_client = time.time()
                unchanged = seq == seen
                seen = seq
                if unchanged or jpg is None:
                    if bm.gone or st is not bm.stream:
                        return
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                self.wfile.write(jpg + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with st.cond:
                st.clients -= 1
            st.last_client = time.time()


class Server(ThreadingHTTPServer):
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8048)
    ap.add_argument("--hosts", default="host-2.example.org")
    a = ap.parse_args()
    try:
        os.nice(10)
    except OSError:
        pass
    hosts = [h for h in a.hosts.split(",") if h]
    threading.Thread(target=discoverer, args=(hosts,), daemon=True).start()
    threading.Thread(target=eager_replays, daemon=True).start()
    try:
        Server(("0.0.0.0", a.port), H).serve_forever()
    finally:
        LIVE.stop()
        CLIP.stop()


if __name__ == "__main__":
    main()
