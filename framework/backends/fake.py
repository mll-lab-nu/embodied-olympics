"""An in-process backend for the Runner's unit tests: no containers. Each seat is a directory on the host (its
"filesystem": app/output and home), the world writes a scripted final.json. Faults are scripted per attempt.

    FakeBackend(script={1: "platform_fault", 2: "valid"}, seat_files={"A": {"home/.agentcfg/credentials.json": "x"}})

script values: "valid" (the world ends the match, A wins), "agent_fault" (a seat no-show: decided against it),
"platform_fault" (the world dies before finalising), "refuse" (the pre-start check refuses), "provision_error".
live={attempt: [readings, ...]}: what live_metrics() returns while the match runs, one reading a call (the last one
repeats; an exception in the list is raised instead: base.TransportFault, the match out of reach); such a match runs
until the Runner's monitor aborts it (abort(): the Host ends it, reason aborted, with the Host's fault {code:
integrity_abort, where}), a reading says `over`, or LIVE_WAIT_S passes (then it completes as "valid").
A persistent Run's broadcast video (the plan asks for it: RO_VIDEO_COMPLETE=1, video_wait_s): the fake world "draws"
it for video_s seconds after the match (final.json video_state drawing, then ready with world/replay.mp4 and a
complete video.json; video_fail: failed, no file) while the seats' post-match window runs from the match end (event
post_match_open) and the seats are reclaimed match end + grace (slept only with grace_sleep, else virtual: the events
carry after_match_s); then the backend waits for the video (base.await_series_video) before the Run is collected.
"""
from __future__ import annotations

import io
import json
import shutil
import tarfile
import time
from pathlib import Path

from framework.run import canon, carry, entries as entmod, ids
from framework.run.tasks import size_text
from .base import Backend, EventLog, Plan, BackendError

LIVE_WAIT_S = 10.0


class FakeHandle:
    def __init__(self, plan: Plan, root: Path, mode: str, events: EventLog):
        self.plan, self.root, self.mode, self.events = plan, root, mode, events
        self.killed = False
        self.live: list = []
        self.aborted: dict | None = None


class FakeBackend(Backend):
    kind = "compose"          # behaves as a certified-less compose backend in the records
    version = "fake-0.1"

    def __init__(self, script=None, seat_files=None, root: Path | None = None, home: str = "/root", live=None,
                 video_s: float = 0.0, video_fail: bool = False, grace_sleep: bool = False):
        super().__init__(backend_id="fake")
        self.video_s, self.video_fail, self.grace_sleep = float(video_s), bool(video_fail), bool(grace_sleep)
        self.script = dict(script or {})
        self.live = dict(live or {})
        self.seat_files = dict(seat_files or {})
        self.root = Path(root) if root else None
        self.home = home
        self.calls: list[tuple] = []
        self.attempt = 0
        self.seen_env: list[dict] = []

    def capabilities(self) -> dict:
        return {"schema": "eo-backend-capability/1", "backend_id": self.backend_id, "kind": self.kind,
                "version": self.version, "hosts": [{"name": "fake", "physical_cores": 64, "reserved_cores": 0,
                                                    "memory": "512GiB", "gpus": []}],
                "certification": {"id": None, "suites": [], "passed_at": None},
                "capabilities": {"max_seats": 16, "topology": {"world": 1, "gateway": "per_seat_identity",
                                                               "practice_sidecar": "per_seat"},
                                 "isolation": {"seat_network": "isolated", "cross_seat": "deny",
                                               "egress_after_install": "cut"},
                                 "cpu": {"whole_cores": True, "cpuset": True, "smt_share": False},
                                 "memory": {"pool": "per_container"},
                                 "gpu": {"exclusive_per_seat": True, "max_per_match": 0},
                                 "network": {"networks_per_match": "2n+1", "address_pool_free": 100},
                                 "snapshot": {"supported": True, "method": "fake", "max_size": "4GiB"},
                                 "seat_auth": "address", "events": ["harness_exit"], "collect": True,
                                 "long_running_harness": True, "safeguards": dict(self.SAFEGUARDS),
                                 "service_guarantees": []}}

    def check(self, run_id, request, entries, reserve=True, task=None, mode="official", carry_in=None) -> dict:
        self.attempt += 1
        self.calls.append(("check", run_id))
        scripted = self.script.get(self.attempt, "valid")
        ok = scripted != "refuse"
        return {"schema": "eo-preflight/1", "run_id": run_id, "mode": mode, "backend_id": self.backend_id,
                "request": {k: request[k] for k in ("seats", "per_seat", "world", "networks", "snapshot",
                                                     "wall_cap_s", "service_guarantee")},
                "checks": [{"name": "fake", "category": "topology", "need": True, "offer": ok, "ok": ok}],
                "result": "accept" if ok else "refuse", "reservation": {"key": ids.slug(run_id), "env": {}} if ok
                else None}

    def release_reservation(self, preflight):
        self.calls.append(("release_reservation", (preflight or {}).get("run_id")))

    def provision(self, plan: Plan):
        mode = self.script.get(self.attempt, "valid")
        self.calls.append(("provision", plan.run_id))
        self.seen_env.append(dict(plan.world_env))
        root = (self.root or plan.run_dir.parent) / f"_fake_{ids.slug(plan.run_id)}"
        if root.exists():
            shutil.rmtree(root)
        events = EventLog(plan.run_dir / "platform" / "events.jsonl")
        h = FakeHandle(plan, root, mode, events)
        h.live = list(self.live.get(self.attempt) or [])
        for s in plan.entries:
            for sub in ("app/output", self.home.lstrip("/")):
                (root / s / sub).mkdir(parents=True, exist_ok=True)
        if mode == "provision_error":
            self.release(h)                          # a failed provision cleans up after itself
            raise BackendError("fake: compose up failed")
        for s, c in plan.carry_in.items():           # load the carry-in snapshot into the seat
            with tarfile.open(c["tar"]) as tf:
                tf.extractall(root / s, filter="fully_trusted")   # our own snapshot: modes kept as taken
            got = self._digest(h, s)
            canon.write_json(plan.run_dir / "carry" / f"{s}.in.json", {"expected": c["digest"], "loaded": got})
            events.add("carry_in_loaded", seat=s, digest=got)
        for s, d in plan.series_feed.items():        # persistent: the series feed (prev/, library/; never carried)
            dst = root / s / "app" / "series"
            shutil.copytree(d, dst, dirs_exist_ok=True)
            events.add("series_feed", seat=s, files=sorted(x.relative_to(dst).as_posix() for x in dst.rglob("*")
                                                           if x.is_file()))
        for s, files in self.seat_files.items():
            for rel, text in files.items():
                p = root / s / rel.lstrip("/")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text)
        return h

    def _streams(self, h, s):
        out = []
        for path in entmod.expand_home(h.plan.snapshot_paths[s]["include"], self.home):
            src = h.root / s / path.lstrip("/")
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as tf:
                tf.add(src, arcname=Path(path).name)
            out.append((path, buf.getvalue()))
        return out

    def _digest(self, h, s):
        exc = entmod.expand_home(h.plan.snapshot_paths[s]["exclude"], self.home)
        return carry.state_digest(self._streams(h, s), exc)[0]

    def start(self, h):
        self.calls.append(("start", h.plan.run_id))
        h.events.add("match_start")
        for s in h.plan.entries:
            h.events.add("harness_exit", seat=s, code=0)

    def events(self, h):
        return list(h.events.rows)

    def inject(self, h, fault):
        h.killed = True
        h.events.add("fault_injected", fault=fault)
        return {"fault": fault}

    def live_metrics(self, h) -> dict:
        if not h.live:
            return {}
        r = h.live.pop(0) if len(h.live) > 1 else h.live[0]
        if isinstance(r, BaseException):
            raise r
        if r.get("over"):
            h.over_seen = True
        return dict(r)

    def force_end(self, h, why: str = "") -> dict:
        h.killed = True
        h.events.add("world_stopped", service="sim", by="runner", why=why)
        return {"stopped": "fake"}

    def abort(self, h, reason: str = "platform_fault", where: str = "") -> dict:
        if getattr(self, "hung", False):           # a hung Host carries out nothing
            h.events.add("management", cmd=f"abort {reason} {where}", code=1)
            return {"abort": reason, "where": where}
        h.aborted = {"reason": reason, "where": where or "platform"}
        h.events.add("management", cmd=f"abort {reason} {where}", code=0)
        return {"abort": reason, "where": where}

    def wait(self, h, deadline):
        time.sleep(0.05)
        t = time.time()
        while h.live and h.aborted is None and not h.killed and not getattr(h, "over_seen", False) and \
                time.time() - t < LIVE_WAIT_S:
            time.sleep(0.01)
        w = h.plan.run_dir / "world"
        w.mkdir(parents=True, exist_ok=True)
        seats = list(h.plan.entries)
        sides = h.plan.task.sides
        if h.mode == "platform_fault" or h.killed:
            (w / "final.json").write_text(json.dumps({"phase": "running", "finalized": False}))
            (w / "episode.jsonl").write_text(json.dumps({"ev": "header", "k": 0}) + "\n" +
                                             json.dumps({"ev": "match_start", "k": 0, "ts": time.time()}) + "\n")
            h.events.add("container_exit", service="sim", code=137)
            return {"ended": "world_exited"}
        reason = "no_show" if h.mode == "agent_fault" else "match_over"
        if h.aborted:                              # the Host ended the match at the platform's request (SIGUSR2)
            reason = "aborted"
        final = {"reason": reason, "finalized": True, "graded_ready": True, "deterministic": True,
                 "valid_trial": True, "winner": "A", "scores": {sides[s]: (5 if sides[s] == "A" else 2) for s in seats},
                 "t0": {"epoch": time.time(), "source": "barrier", "arrivals": {s: time.time() for s in seats}},
                 "side_outcome": {sides[s]: {"result": "won" if sides[s] == "A" else
                                             ("forfeit" if reason == "no_show" else "lost"),
                                             "place": 1 if sides[s] == "A" else 2, "why": reason} for s in seats},
                 "sim_lag": {"late_max_s": 0.1, "late_p99_s": 0.05, "run_sim_s": 10, "run_wall_s": 100}}
        sd = {s: sides[s] for s in seats}          # the minimal record a real core writes (IMPL-JUDGE's patch)
        final.update({"schema": "ro-final/1", "cfg": {"seats": seats}, "sides": sd, "phase": "over",
                      "match_winner": "A" if reason == "match_over" else ("A" if "A" in sd.values() else None),
                      "ranking": sorted(set(sd.values())), "state_sha": "s", "commands_sha": "c", "source_sha": "x",
                      "steps": 10, "joined": {s: not (reason == "no_show" and sides[s] != "A") for s in seats},
                      "player_modes": {s: "oracle" for s in seats}, "meter_error": {}, "errors": [],
                      "taskspec": {"options": {"timing.t0": "barrier"}, "overrides": {}}})
        if reason == "no_show":
            final["forfeiting"] = next((s for s in seats if sides[s] != "A"), None)
        if h.aborted:
            final.update(match_winner=None, faults=[{"class": "platform", "code": h.aborted["reason"],
                                                     "where": h.aborted["where"], "at_step": 5}])
        (w / "final.json").write_text(json.dumps(final))
        rows = [{"ev": "header", "k": 0}] + [{"ev": "session", "seat": s} for s in seats] + \
            ([{"ev": "start_timeout", "k": 0}] if reason == "no_show" else [{"ev": "match_start", "k": 0}]) + \
            [{"ev": "end", "k": 10, "reason": reason, "ts": time.time()}]
        if (h.aborted or {}).get("reason") == "no_arrival":     # nobody ever arrived: no t0, no play
            rows = [{"ev": "header", "k": 0}, {"ev": "end", "k": 0, "reason": reason, "ts": time.time()}]
            final.update(t0={"epoch": None, "source": None, "arrivals": {}}, joined={s: False for s in seats})
        (w / "episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (w / "replay_check.json").write_text(json.dumps({"state_sha": "s", "scores": final["scores"],
                                                          "winner": final["match_winner"], "commands_sha": "c",
                                                          "source_sha": "x", "k": 10}))
        for s in seats:
            (w / f"think_calls_{s}.jsonl").write_text("")
        if h.plan.world_env.get("RCB_RENDER_VIDEO") == "live":     # the live StateLog a fresh match records
            (w / "spectator_states.pkl").write_bytes(b"fake-statelog" * 8)
        h.events.add("match_end")
        if h.plan.world_env.get("RO_VIDEO_COMPLETE") == "1" and h.plan.video_wait_s:
            self._series_video(h, w, final)
        return {"ended": "match_over"}

    def _series_video(self, h, w: Path, final: dict) -> None:
        """The fake world's complete broadcast video (core 0.5.26): drawing for video_s from the match end, then ready
        (or failed); the window opens at the end, the seats go at end + grace, then the backend waits for the video."""
        import hashlib
        import threading
        from .base import await_series_video
        (w / "final.json").write_text(json.dumps({**final, "video_state": "drawing"}))

        def draw():
            time.sleep(self.video_s)
            if self.video_fail:
                info = {"video": False, "complete": False, "required": True,
                        "why": "no complete video after 3 attempt(s): 1: a render process failed"}
            else:
                data = b"\x00\x00\x00\x18ftypmp42" + b"fake-video" * 64
                (w / "replay.mp4").write_bytes(data)
                info = {"video": True, "complete": True, "required": True, "frames": 100, "file_frames": 100,
                        "fps": 10.0, "size": [848, 480], "source": "live", "k_end": 10,
                        "sha256": "sha256:" + hashlib.sha256(data).hexdigest()}
            (w / "video.json").write_text(json.dumps(info))
            tmp = w / "final.json.tmp"                  # atomically, as the Host writes it (the backend reads it)
            tmp.write_text(json.dumps({**final, "video_state": "failed" if self.video_fail else "ready",
                                       "video": bool(info["video"]), "video_info": info,
                                       "video_ready": time.time()}))
            tmp.replace(w / "final.json")
        t = threading.Thread(target=draw, daemon=True)
        t0 = time.time()
        t.start()
        h.events.add("post_match_open", after_match_s=0.0,
                     video=json.loads((w / "final.json").read_text()).get("video_state"))
        if self.grace_sleep:
            time.sleep(h.plan.grace_s)
        for s in h.plan.entries:
            h.events.add("seat_reclaimed", seat=s, after_match_s=round(h.plan.grace_s, 3))
        await_series_video(h.plan, h.events, lambda: json.loads((w / "final.json").read_text()),
                           lambda: True, lambda: None, pause=lambda x: time.sleep(min(x, 0.01)))
        t.join()
        h.events.add("collect_after_video", after_match_s=round(time.time() - t0, 3))

    def collect(self, h, run_dir):
        self.calls.append(("collect", h.plan.run_id))
        art = (h.plan.task.lock or {}).get("artifacts") or {} if not (h.plan.task.lock or {}).get("stub") else {}
        out = {"images": {"official_runtime": (art.get("official_runtime") or {}).get("digest") or "sha256:" + "0" * 64,
                          "seat_runtime": (art.get("seat_runtime") or {}).get("digest") or "sha256:" + "1" * 64},
               "world_env": {"OMP_NUM_THREADS": "1"}, "carry_out": {}, "events": list(h.events.rows)}
        for s in h.plan.entries:
            src = h.root / s / "app" / "output"
            dst = Path(run_dir) / "seats" / s / "output"
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            if h.plan.carry_out:
                exc = entmod.expand_home(h.plan.snapshot_paths[s]["exclude"], self.home)
                tmp = Path(run_dir) / "carry" / f"{s}.out.tar"
                man = carry.build(self._streams(h, s), exc, tmp, cap=h.plan.snapshot_cap)
                rec = {k: man[k] for k in ("digest", "bytes", "files", "excluded", "over_cap", "cap")}
                rec.update(home=self.home, taken_at=ids.utc_now())
                if man["digest"]:
                    h.plan.snapshot_store.put(tmp, man, h.plan.run_id, s)
                canon.write_json(Path(run_dir) / "carry" / f"{s}.out.json", rec)
                out["carry_out"][s] = rec
        return out

    def release(self, h):
        self.calls.append(("release", h.plan.run_id))
        if h.root.exists():
            shutil.rmtree(h.root)
        now = ids.utc_now()
        return {**self.delivered(h.plan), "released_at": now,
                "removed": {"at": now, "count": len(h.plan.entries) + 1, "leftover": 0}}

    @staticmethod
    def delivered(plan) -> dict:
        """What a faithful backend delivers for the Task (its TaskSpec's seat resources): disjoint cpusets of
        per_seat cpus logical CPUs on whole cores (two threads a core here), the declared memory and GPUs."""
        task = plan.task
        n = max(1, int(float(task.per_seat.get("cpus") or 1)))
        wn = max(1, int(float(task.world.get("cpus") or 2)))
        nxt = [0]

        def take(k: int) -> str:
            a = nxt[0]
            nxt[0] += k + (k % 2)                              # whole cores: an odd size keeps the spare sibling
            return f"{a}-{a + k - 1}" if k > 1 else str(a)
        world = {"cpuset": take(wn), "whole_cores": (wn + 1) // 2,
                 "memory": size_text(task.world.get("memory")) or "8GiB"}
        gpus = int(task.per_seat.get("gpus") or 0)
        seats = {}
        for i, s in enumerate(plan.entries):
            seats[s] = {"cpuset": take(n), "whole_cores": (n + 1) // 2,
                        "memory": size_text(task.per_seat.get("memory")) or "4GiB",
                        "gpu": ",".join(str(i * gpus + g) for g in range(gpus)) or None,
                        "pids": int(task.per_seat.get("pids") or 128), "network": "isolated"}
        return {"world": world, "seats": seats}
