"""The world thread and the observation pipeline (IMPL-CORE item 6, fwspec world-report integrity; core 0.4.0): the
world thread does only the boundary and the step (final.json is written by a reporter thread from a snapshot taken
under the lock, the newest snapshot wins; the episode file stays open and its commands digest is kept as rows arrive);
every step's lag and costs are measured (final.json `integrity`, slow_step rows); an observation's newest frame is
delivered at its available step (the declared camera latency), never earlier, its state is the world's at delivery,
and a drawing that misses it is late (render_miss_fraction). Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_integrity.py
"""
from __future__ import annotations

import collections
import json
import os
import random
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_core as tc  # noqa: E402

from core import taskspec  # noqa: E402
from core.episode import REPLAYED, Episode, read_rows  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import MatchConfig, sha_json  # noqa: E402


def test_episode_digest_is_kept_as_rows_arrive():
    d = Path(tempfile.mkdtemp(prefix="integ-ep-"))
    ep = Episode(d / "episode.jsonl")
    assert ep.commands_sha() == sha_json([])
    rnd = random.Random(3)
    for i in range(400):
        ev = rnd.choice(["cmd", "observe", "resume", "end", "forfeit", "header", "retire"])
        ep.write(ev, k=i, seat=rnd.choice("AB"), cmd={"v": rnd.random(), "t": (1, 2), "e": None, "s": "x"})
        if i % 37 == 0:
            rows = [{k: v for k, v in r.items() if k not in ("ts", "wall")} for r in read_rows(d / "episode.jsonl")
                    if r["ev"] in REPLAYED and r["ev"] != "header"]
            assert ep.commands_sha() == sha_json(rows)
    rows = [{k: v for k, v in r.items() if k not in ("ts", "wall")} for r in read_rows(d / "episode.jsonl")
            if r["ev"] in REPLAYED and r["ev"] != "header"]
    assert sha_json(rows) == ep.commands_sha()       # the file's rows, the replay's digest
    assert ep.n_commands == len(rows)                # core 0.5.16: the count, not the rows (REPLAYOOM)


def test_background_episode_writer_writes_the_same_file_and_never_blocks_the_caller():
    """Episode(background=True) (the match service): the same bytes and the same commands_sha as the synchronous
    writer for the same rows; write() returns at once while the file is slow (the writer thread waits for the disk,
    not the world thread); flush() returns once every row is in the file."""
    import core.episode as E
    rows = []
    rnd = random.Random(7)
    for i in range(300):
        rows.append((rnd.choice(["cmd", "observe", "event", "resume"]), dict(k=i, seat=rnd.choice("AB"),
                                                                            cmd={"v": rnd.random(), "t": [1, 2]})))
    clock = {"t": 0.0}
    real_time, real_mono = E.time.time, E.time.monotonic

    def fake():
        clock["t"] += 0.001
        return 1000.0 + clock["t"]
    files = {}
    try:
        E.time.time = E.time.monotonic = fake
        for bg in (False, True):
            clock["t"] = 0.0
            d = Path(tempfile.mkdtemp(prefix=f"ep-bg{int(bg)}-"))
            ep = Episode(d / "episode.jsonl", background=bg)
            for ev, row in rows:
                ep.write(ev, **row)
            assert ep.flush(timeout=30)
            files[bg] = ((d / "episode.jsonl").read_bytes(), ep.commands_sha())
            ep.close()
    finally:
        E.time.time, E.time.monotonic = real_time, real_mono
    assert files[True] == files[False] and files[True][0].count(b"\n") == len(rows)

    class SlowFile:                                   # a disk that takes 0.3 s per write
        closed = False

        def __init__(self):
            self.parts = []

        def write(self, text):
            time.sleep(0.3)
            self.parts.append(text)

        def flush(self):
            pass

        def close(self):
            self.closed = True
    ep = Episode(Path(tempfile.mkdtemp(prefix="ep-slow-")) / "episode.jsonl", background=True)
    ep._f = SlowFile()
    t = time.monotonic()
    for i in range(20):
        ep.write("cmd", k=i, seat="A", cmd={"i": i})
    assert time.monotonic() - t < 0.25                 # the caller never waited for the slow file
    assert ep.flush(timeout=30)
    assert "".join(ep._f.parts).count("\n") == 20

    # a reader in the same process sees every row written before its call (read_rows waits for the writer)
    from core.episode import read_rows  # noqa: PLC0415
    p = Path(tempfile.mkdtemp(prefix="ep-read-")) / "episode.jsonl"
    ep = Episode(p, background=True)
    real_drain = ep._drain

    def slow_drain():
        time.sleep(0.5)                                # the writer starts late
        real_drain()
    ep._drain = slow_drain
    for i in range(50):
        ep.write("cmd", k=i, seat="A", cmd={"i": i})
    assert [r["k"] for r in read_rows(p)] == list(range(50))
    ep.close()


def test_host_pressure_reads_the_kernels_stall_information():
    """host_pressure (the slow_step row's host-stall probe): per resource of /proc/pressure the some / full shares
    (avg10, avg60, avg300) and totals; None where the kernel has none."""
    from core.realtime import host_pressure
    p = host_pressure()
    if not os.path.exists("/proc/pressure/io"):
        assert p is None
        return
    assert set(p) <= {"io", "cpu", "memory"} and "io" in p
    assert {"avg10", "avg60", "avg300", "total"} <= set(p["io"]["some"])


def test_final_json_never_goes_back_in_time():
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0)
    svc = RealtimeService(tc.SPORT, tc.PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="integ-final-")))  # no loop, no
    with svc.cond:                                                                                    # reporter
        old, s1 = svc.final_record()
        svc.errors.append({"where": "test", "error": "newer"})
        new, s2 = svc.final_record()
        svc.errors.pop()
    svc.write_record(new, s2)
    svc.write_record(old, s1)                          # an older snapshot written later: dropped
    assert json.loads((svc.data / "final.json").read_text())["errors"] == [{"where": "test", "error": "newer"}]
    assert svc.final_written == s2 > s1


def test_mid_match_final_json_is_cheap_and_the_graded_one_is_whole():
    """The reporter's mid-match final.json (every second) summarizes the per-request lists (act_s, obs_age_s: n and
    percentiles, recomputed at most every 30 s), has no reaction report and reuses the integrity percentiles between
    refreshes with the maxima and counts current; the graded final.json has the whole lists and the reaction report
    (core/service.py summarize_list, core/realtime.py HEAVY_EVERY_S: an 11 v 11 match's reporter took ~100 ms a
    second at 56 000 command rows and 1.56 MB, holding the GIL off the world thread)."""
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0)
    svc = RealtimeService(tc.SPORT, tc.PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="integ-cheap-")))
    rnd = random.Random(5)
    for s in ("A", "B"):
        svc.seats[s].stats["act_s"] = [rnd.random() for _ in range(500)]
    for i in range(200):
        svc.ep.write("cmd", k=i, seat="AB"[i % 2], cmd={"type": "x"}, seen=i, received_step=i)
    for i in range(300):
        svc.costs.add(lag=0.001 * (i % 7), lock=0.0, apply=0.0, step=0.01, host=0.0)
        svc.lates.append(0.002)
    svc.late_max = 0.002
    svc.write_final()
    mid = json.loads((svc.data / "final.json").read_text())
    assert mid["reaction"] is None and mid["seats"]["A"]["act_s"]["n"] == 500 and mid["seats"]["A"]["act_s"]["summary"]
    assert mid["integrity"]["world_lag_max_s"] == 0.006 and mid["integrity"]["as_of_step"] == svc.run_steps
    svc.costs.add(lag=0.5, lock=0.0, apply=0.0, step=0.01, host=0.0)    # a new maximum and more acts: current at once
    svc.lates.append(0.3)
    svc.late_max = 0.3
    svc.seats["A"].stats["act_s"].append(0.5)
    svc.write_final()
    mid2 = json.loads((svc.data / "final.json").read_text())
    assert mid2["integrity"]["world_lag_max_s"] == 0.5 and mid2["integrity"]["late_step_max_s"] == 0.3
    assert mid2["seats"]["A"]["act_s"]["n"] == 501
    svc.grading = True
    svc.write_final()
    graded = json.loads((svc.data / "final.json").read_text())
    assert isinstance(graded["seats"]["A"]["act_s"], list) and len(graded["seats"]["A"]["act_s"]) == 501
    assert isinstance(graded["reaction"], dict) and "as_of_step" not in graded["integrity"]
    assert graded["integrity"]["world_lag_max_s"] == 0.5


def test_mid_match_percentiles_are_over_the_last_samples():
    """X1RT 11-03: mid-match the integrity's and the seats' percentiles are over each list's last MID_LAST samples
    (`percentiles_of_last`; the maxima and counts: of the whole match), so the reporter's cost stays bounded (a
    9-robot duel at step 90 000: ~100 ms stalls every 30 s); the graded final.json's are over the whole match."""
    import core.realtime as rt_mod
    import core.service as svc_mod
    old = rt_mod.MID_LAST, svc_mod.MID_LAST
    rt_mod.MID_LAST = svc_mod.MID_LAST = 100
    try:
        cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0)
        svc = RealtimeService(tc.SPORT, tc.PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="integ-last-")))
        svc.seats["A"].stats["act_s"] = [1.0] * 400 + [0.1] * 100
        for i in range(400):
            svc.costs.add(lag=0.05 if i < 300 else 0.001, lock=0.0, apply=0.0, step=0.01, host=0.0)
            svc.lates.append(0.04 if i < 300 else 0.002)
        svc.late_max = 0.04
        svc.write_final()
        mid = json.loads((svc.data / "final.json").read_text())
        integ, act = mid["integrity"], mid["seats"]["A"]["act_s"]
        assert integ["percentiles_of_last"] == 100 and integ["costs"]["lag"]["n"] == 100
        assert integ["world_lag_p99_s"] == 0.001 and integ["world_lag_max_s"] == 0.05
        assert integ["late_step_p99_s"] < 0.003 and integ["late_step_max_s"] == 0.04
        assert mid["sim_lag"]["late_max_s"] == 0.04 and mid["sim_lag"]["percentiles_of_last"] == 100
        assert act["n"] == 500 and act["p99"] == 0.1 and act["percentiles_of_last"] == 100
        svc.grading = True
        svc.write_final()
        graded = json.loads((svc.data / "final.json").read_text())
        assert "percentiles_of_last" not in graded["integrity"] and graded["integrity"]["costs"]["lag"]["n"] == 400
        assert graded["integrity"]["world_lag_p99_s"] == 0.05 and len(graded["seats"]["A"]["act_s"]) == 500
    finally:
        rt_mod.MID_LAST, svc_mod.MID_LAST = old


def test_frame_stream_percentiles_come_from_its_histogram():
    """X1RT 11-03: ready_steps' percentiles from the histogram are those of the listed values (a 90 000-item list,
    built and sorted in the reporter thread, held the GIL off the world thread)."""
    from core.stream import pct, pct_hist, rounded
    rnd = random.Random(3)
    for _ in range(100):
        xs = [rnd.choice((0, 1, 2, 2, 3, 9)) for _ in range(rnd.randint(1, 300))]
        assert pct_hist(collections.Counter(xs)) == pct(xs)
        fs = [rnd.random() / 7 for _ in range(rnd.randint(1, 300))]
        assert rounded(pct(fs)) == pct([round(x, 4) for x in fs])
    assert pct_hist({}) is None and rounded(None) is None


def test_the_world_thread_never_writes_final_json_and_reports_its_costs():
    svc, post = tc.service(["A", "B"], fmt="duel")
    writers = []
    orig = svc.write_record

    def spy(final, seq):
        writers.append(threading.current_thread().name)
        return orig(final, seq)
    svc.write_record = spy
    world = []
    loop0 = svc.loop

    m = svc.m
    step0 = m.step

    def step():
        world.append(threading.current_thread().name)
        if m.k == 20:
            time.sleep(0.12)                            # one slow step (an in-world planner, say)
        return step0()
    m.step = step
    fin = tc.run_all(svc, post, ["A", "B"])
    assert world and writers and not set(world) & set(writers), (set(world), set(writers))
    i = fin["integrity"]
    assert i["costs"]["step"]["max"] >= 0.1 and i["slow_steps"]["step"] >= 1, i
    assert i["world_lag_max_s"] >= 0.05 and i["late_step_p99_s"] >= 0 and i["plan_miss_fraction"] == 0.0, i
    assert i["render_miss_fraction"] is None and i["observation_latency_steps"] is None   # no camera declared
    rows = read_rows(svc.data / "episode.jsonl")
    slow = [r for r in rows if r["ev"] == "slow_step"]
    assert slow and slow[0]["what"] == ["step"] and slow[0]["step_s"] >= 0.1, slow[:1]
    assert fin["sim_lag"]["late_max_s"] >= 0.05 and fin["valid_trial"] and fin["deterministic"], fin["errors"]
    del loop0


def _img_service(latency, slow_draw=0.0, slowdown=1.0, model="request", own=False, period=1):
    """A realtime fixture with one camera (core/observe.py drawing in-process) and a declared camera latency.
    own: the sport draws its own images instead (Match.camera_job + Sport.worker_call "render")."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    from renderers.base import Scene
    World = type(tc.SPORT.build(MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1)))

    class ImgWorld(World):
        def cameras(self, seat, query=None):
            return [tc._CAM]

        def render_state(self):
            return {"qpos": [], "mocap_pos": [[self.pos["A.e0"] * 0.01, 0.0, 0.2]], "mocap_quat": [[1, 0, 0, 0]]}

    class OwnWorld(World):
        camera_model = "request"                    # the core sets "stream" before the first camera job

        def camera_job(self, seat):
            frames = 1 if self.camera_model == "stream" else 4
            return ({"k": int(self.k), "frames": frames, "seat": seat},
                    {"view_steps": [int(self.k)] * frames, "own_tag": int(self.k), "wall_mono": time.monotonic()})

    class ImgSport(type(tc.SPORT)):
        def build(self, cfg):
            return (OwnWorld if own else ImgWorld)(cfg)

        def scene(self, cfg):
            return Scene(xml=tc._TINY)

        def worker_call(self, obj, kind, job):
            from core.observe import png
            import numpy as np
            return {"png": png(np.full((4, 4 * job["frames"], 3), job["k"] % 256, np.uint8))}

    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    env = {**os.environ, "RO_CAMERA_LATENCY_STEPS": str(latency)}
    env.pop("RO_TASKSPEC", None)
    ts = taskspec.load(env)
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=slowdown)
    import core.realtime as rt
    keep, keep_p = rt.camera_model, rt.camera_period
    rt.camera_model = lambda *a: model             # the task's camera model (TaskSpec sensors.delivery)
    rt.camera_period = lambda *a: period           # core 0.5.37: the frame period (sensors.cameras[].period_steps)
    try:
        svc = RealtimeService(ImgSport(), tc.PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="integ-img-")), ts=ts)
    finally:
        rt.camera_model, rt.camera_period = keep, keep_p
    if slow_draw:
        draw0 = svc.draw

        def draw(seat, job):
            time.sleep(slow_draw)
            return draw0(seat, job)
        svc.draw = draw
    threading.Thread(target=svc.loop, daemon=True).start()
    post = svc.routes(True)
    for s in ("A", "B"):
        threading.Thread(target=post["start"], args=(s, {}), daemon=True).start()
    while svc.phase != "running":
        time.sleep(0.01)
    return svc, post


def test_observations_arrive_at_the_declared_latency():
    svc, post = _img_service(4, slowdown=5.0)          # 1 step = 50 ms: the drawing fits in 4 steps
    assert svc.spec("A")[1]["sensors"]["camera_latency_steps"] == 4
    th = [threading.Thread(target=tc.play, args=(svc, post, s), daemon=True) for s in ("A", "B")]
    for t in th:
        t.start()
    got = []
    while len(got) < 6 and svc.phase != "over":
        code, out = post["observe"]("A", {})
        ob = out.get("observation") or {}
        if code == 200 and ob.get("frames"):
            got.append((ob, out["now"]))
    fin = tc.finish(svc)
    assert len(got) >= 3, len(got)
    on_time = 0
    for ob, now in got:
        f = ob["frames"][-1]
        assert f["available_step"] == f["step"] + 4 and ob["latency_steps"] == 4, f
        assert ob["step"] == ob["delivered_step"] == now["step"]   # the state is the world's at delivery
        if not f["late"] and now["world"] == "running":           # (a freeze during the hold delivers at once)
            assert ob["delivered_step"] >= f["available_step"], (ob["delivered_step"], f)
            on_time += 1
    assert on_time, [o["frames"][-1] for o, _ in got]
    i = fin["integrity"]
    assert i["observation_latency_steps"] == 4 and i["observations"] >= 5 and i["render_miss_fraction"] is not None
    assert i["observation_age_steps"]["p50"] >= 4, i["observation_age_steps"]
    rows = [r for r in read_rows(svc.data / "episode.jsonl") if r["ev"] == "observe"]
    assert all("delivered_step" in r for r in rows)


def test_every_step_camera_returns_the_frame_taken_L_steps_ago_at_once():
    """core 0.5.4 (core/stream.py): a frame of every step drawn in the background; observe returns the frame of step
    k - L at once (no hold), stamped with its step and available step; the stream's report in final.json; the world
    and its replay are unchanged."""
    svc, post = _img_service(3, slowdown=5.0, model="stream")     # 1 step = 50 ms: a tiny scene draws in time
    assert svc.streams and set(svc.streams) == {"A", "B"}
    th = [threading.Thread(target=tc.play, args=(svc, post, s), daemon=True) for s in ("A", "B")]
    for t in th:
        t.start()
    got, walls, empty = [], [], 0
    while len(got) < 8 and svc.phase != "over":
        t0 = time.monotonic()
        code, out = post["observe"]("A", {})
        ob = out.get("observation") or {}
        if code == 200 and ob.get("camera_model") == "stream":
            if ob.get("frames"):
                got.append(ob)
                walls.append(time.monotonic() - t0)
            else:
                empty += 1
        time.sleep(0.03)
    fin = tc.finish(svc)
    assert len(got) >= 4, (len(got), empty)
    for ob in got:
        f = ob["frames"][0]
        assert len(ob["frames"]) == 1 and f["available_step"] == f["step"] + 3, ob["frames"]
        assert ob.get("image_png_b64")
    on_time = [w for ob, w in zip(got, walls) if not ob["frames"][0]["late"]]
    assert on_time and max(on_time) < 0.05, walls                    # at once: well under one step (50 ms)
    cs = fin["integrity"]["camera_stream"]["A"]
    assert cs["frames_taken"] > 10 and cs["frames_drawn"] > 5 and cs["latency_steps"] == 3, cs
    assert fin["integrity"]["observe_wall_s"]["n"] >= 8
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    rows = [r for r in read_rows(svc.data / "episode.jsonl") if r["ev"] == "observe" and r.get("view_steps")]
    assert rows and all(r["view_steps"] == [r["k"] - 3] for r in rows if not r.get("late")), rows[:4]


def test_camera_with_a_frame_period_takes_every_nth_step():
    """core 0.5.37 (X1 11-05, amfootball): a frame every N control steps (sensors.cameras[].period_steps): the stream
    takes frames only at the unit's first step + a multiple of N; observe at step k returns the newest frame taken at
    or before k - L (never a step without a frame), at once; about 1/N of the steps are drawn; the world is unchanged."""
    svc, post = _img_service(2, slowdown=5.0, model="stream", period=2)
    assert svc.cam_period == 2
    th = [threading.Thread(target=tc.play, args=(svc, post, s), daemon=True) for s in ("A", "B")]
    for t in th:
        t.start()
    got = []
    while len(got) < 10 and svc.phase != "over":
        code, out = post["observe"]("A", {})
        ob = out.get("observation") or {}
        if code == 200 and ob.get("camera_model") == "stream" and ob.get("frames"):
            got.append(ob)
        time.sleep(0.027)
    fin = tc.finish(svc)
    assert len(got) >= 5, len(got)
    rows = [r for r in read_rows(svc.data / "episode.jsonl") if r["ev"] == "observe" and r.get("view_steps")]
    base = svc.cam_base[1]
    for r in rows:
        k_f = r["view_steps"][0]
        assert (k_f - base) % 2 == 0, (r, base)                              # only steps with a frame
        if not r.get("late"):
            assert k_f == svc.frame_target(r["k"] - 2, None) or r["k"] - 2 - k_f in (0, 1), r   # the newest due
    assert {svc.frame_target(t, svc.cam_base[0]) for t in range(base, base + 6)} == {base, base + 2, base + 4}
    cs = fin["integrity"]["camera_stream"]["A"]
    assert cs["frames_taken"] <= fin["steps"] // 2 + 3, (cs, fin["steps"])
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]


def test_every_step_camera_of_a_sport_that_draws_its_own_images():
    """core 0.5.5: a sport with its own camera_job streams too: its Match learns camera_model = "stream" before its first
    job (one frame per job), each observation is the frame of k - L with that frame's own metadata (not the world's
    now), and the replay is unchanged."""
    svc, post = _img_service(2, slowdown=5.0, model="stream", own=True)
    assert svc.streams and svc.m.camera_model == "stream"
    th = [threading.Thread(target=tc.play, args=(svc, post, s), daemon=True) for s in ("A", "B")]
    for t in th:
        t.start()
    got = []
    while len(got) < 6 and svc.phase != "over":
        code, out = post["observe"]("A", {})
        ob = out.get("observation") or {}
        if code == 200 and ob.get("frames"):
            got.append(ob)
        time.sleep(0.03)
    fin = tc.finish(svc)
    assert len(got) >= 3, len(got)
    for ob in got:
        f = ob["frames"][0]
        assert ob["own_tag"] == f["step"] and ob["view_steps"] == [f["step"]], (ob.get("own_tag"), f)
        assert "wall_mono" not in ob and ob.get("image_png_b64")
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]


def test_a_drawn_frame_is_delivered_in_the_lock_section_of_its_step():
    """X1RT 11-02: a stream observation whose frame of k - L is drawn takes it, and composes its state, in the same
    world-lock section as its step k, so the world cannot step in between. Before, the frame was fetched off the lock and
    the state composed under a second lock: a world step in between made an on-time frame a late observation (g4 x1:
    a 4-robot duel 0.07-0.32 %, a 9-robot duel 26-35 %). Here the off-lock fetch is made to last two steps."""
    svc, post = _img_service(3, slowdown=5.0, model="stream")     # 1 step = 50 ms: a tiny scene draws in time
    fs = svc.streams["A"]
    get0, slow_gets = fs.get, []

    def slow_get(*a, **kw):                                         # the old path: the world steps meanwhile
        slow_gets.append(1)
        time.sleep(2 * svc.period)
        return get0(*a, **kw)
    fs.get = slow_get
    th = [threading.Thread(target=tc.play, args=(svc, post, s), daemon=True) for s in ("A", "B")]
    for t in th:
        t.start()
    got = []
    while len(got) < 8 and svc.phase != "over":
        n = len(slow_gets)
        code, out = post["observe"]("A", {})
        ob = out.get("observation") or {}
        if code == 200 and ob.get("camera_model") == "stream" and ob.get("frames"):
            got.append((ob, out["now"], len(slow_gets) == n))
        time.sleep(0.07)
    fin = tc.finish(svc)
    ready = [(ob, now) for ob, now, fast in got if fast]           # the frame was drawn: no off-lock fetch
    assert len(ready) >= 4, (len(ready), len(got))
    for ob, now in ready:
        f = ob["frames"][0]
        assert not f["late"] and ob["delivered_step"] == now["step"] == f["step"] + 3, (f, ob["delivered_step"])
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]


def test_a_raw_image_is_spliced_into_the_reply_as_the_same_json():
    """X1RT 11-02 (core/http.py): a JsonRaw value (a frame's base64 text made in the camera worker) is written into
    the reply's bytes as they are; the reply parses to what json.dumps of the text gives; in-process callers read it
    as text or bytes."""
    import base64
    import json
    from core.http import JsonRaw, encode_reply
    from core.workers import _recv, _send
    import pickle
    img = os.urandom(300000)
    b64 = base64.b64encode(img)
    r, w = os.pipe()
    with os.fdopen(w, "wb") as fw:                     # the worker's reply, its image out of band
        th = threading.Thread(target=_send, args=(fw, (True, {"png_b64": pickle.PickleBuffer(b64), "n": 3})))
        th.start()
        with os.fdopen(r, "rb") as fr:
            ok, out = _recv(fr)
        th.join()
    assert ok and out["n"] == 3 and bytes(out["png_b64"]) == b64
    raw = JsonRaw(out["png_b64"])
    value = {"call": "observe", "now": {"step": 7, "x": [1.5, "a"]},
             "observation": {"image_png_b64": raw, "tiles": [{"camera": "c", "x": 0}]}}
    parts = encode_reply(value)
    assert len(parts) > 1 and any(isinstance(p, memoryview) for p in parts)
    got = json.loads(b"".join(bytes(p) for p in parts))
    want = json.loads(json.dumps({**value, "observation": {**value["observation"], "image_png_b64": b64.decode()}}))
    assert got == want
    assert base64.b64decode(raw) == img and str(raw) == b64.decode() and raw[:8] == b64[:8].decode() and raw
    assert encode_reply({"a": 1}) == [b'{"a": 1}']


def test_a_late_drawing_is_a_render_miss():
    svc, post = _img_service(1, slow_draw=0.15)          # 1 step = 10 ms: a 150 ms drawing misses it
    try:
        code, out = post["observe"]("A", {})
        ob = out["observation"]
        assert code == 200 and ob["frames"][-1]["late"] is True, ob["frames"]
        assert ob["delivered_step"] - ob["frames"][-1]["step"] > 1
    finally:
        fin = tc.run_all(svc, post, ["A", "B"])
    i = fin["integrity"]
    assert i["late_observations"] >= 1 and i["render_miss_fraction"] > 0, i


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    only = sys.argv[1:]
    bad = 0
    for name, f in tests:
        if only and not any(o in name for o in only):
            continue
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed" if not only else f"{bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
