#!/usr/bin/env python3
"""The framework conformance tests on a generated task's real compose stack (fw-v1; review-notes/handoff/
fw_code_design_zh.md "测试计划", framework_arch_zh.md "框架一致性测试"; from tools/pilot_check.py, pilot plan 2026-10-18
§三): the task's environment/docker-compose.yaml (sim, every seat, practice_<seat>; the seat images built locally; no
Harbor, no model: every seat in PLAYER_MODE oracle, the task's solution/ as each seat's program, or the check's own
synthetic program), one unique compose project per stack, always `docker compose down -v` by project name at the end.

    python3 tools/conformance.py --case P1 [--checks ready,barrier,...] [--out OUT] [--env K=V ...] [--seed N]
        [--remote host-3.example.org] [--keep]
    python3 tools/conformance.py --task DIR --sport SPORT ...        (any generated task, options by flag)
    python3 tools/conformance.py --list                              (the cases of tools/conformance.toml)

The cases (tasks, settings, the checks of this round per case) are tools/conformance.toml. --pilot is the old name of
--case. Three stacks at most per run, each only for its checks: the barrier check's (the start barrier on: RO_T0 =
barrier, the task's default), the synthetic programs' (rate, idempotency; no reference program) and the reference
programs' (ready, deploy, pool, obs, manifest); the last two run with RO_T0=service_start (no Harbor opens the seats'
sessions; core/taskspec.py records it as an override).

Checks (each one a row {check, pass, numbers, note}; pass null = not available yet, e.g. a feature of an unmerged line):
  limits  always with a stack: every started service has a cpu (cpus / cpuset), memory and pids limit in the compose
          file (a missing one is filled with a default in the override and the row fails)
  obs     from inside the seat container: the match's `game status` / `game observe` (preparation and running) against
          the practice service (/new, /step, /observe, /set, /observe, /step, /close at http://practice:8100): the same
          `now` key set (no key outside the match's, none of the match's missing), the same observation keys, the same
          image size (PNG header) and tiles; the /set reply carries nothing besides ok / now. pilot-d1's
          core.practice.compare_shapes (run in the sim container) is used when the task ships it.
  ready   the wall time of `game start` per seat (seats started --start-gap s apart) and of the reference program's
          `ready` calls at the first review (timed by a wrapper around ro_client.Seat.call), all < 1 s; when every seat is
          ready the world runs again < 1 s later (a status probe at 4 Hz in the last seat)
  deploy  mid-match seat A's program is replaced by v2 (the same code + a harmless change: a comment line and a file,
          so the program hash differs; the old process is killed by PID and v2 started); after --after-swap s the
          match is ended (SIGUSR1 to the sim's server, as Harbor's verifier.collect); final.json deploys[] must hold the
          new hash with effect_k after the swap, and every later command must come from the new process
  pool    a baseline window, then 12 bounded busy loops (`timeout 90`) in seat A's container: A's containers together
          stay <= the pool's cores (cgroup cpu.stat), the other seats' and the sim's CPU throughput (a 1 s loop
          benchmark inside them) and the sim's step rate (the probe) change < 5 %; then a bounded memory hog in seat A
          must hit A's cap (OOM in A only, nothing else killed)
  drill   tools/offline_eval.py --drill NAME on the final snapshot of seat A's /app/output (or the task's solution/)
  golden  tools/golden.py replay SPORT (every case bit-identical, else the differing ones)
  barrier (fw-v1, its own stack, the start barrier on) the seats open their sessions (`python3 -m ro_client --session`
          semantics: POST /<seat>/session, repeated until t0) `barrier_gap` s apart; the first seat's `start` before
          the last session is refused (409); every session returns at the same t0 = the last arrival (+- 1 s);
          final.json t0 {epoch, source barrier, arrivals} matches what the seats saw; the preparation counts from
          t0 (status deadlines.prepare_left_s); episode.jsonl has the t0 row
  rate    (fw-v1, the synthetic stack) a program in seat A reads /spec (limits, timing) and, while the world runs,
          sends one act per robot per control step (case `rate.act` to each of `rate.entities`; mode separate: one
          request per robot, batch: one batch per step) and observes 2 / s, for `rate.seconds` per mode: no 429, and
          >= 99 % of the acts take effect on time: core 0.4.0, effect step - received_step <= D + L (the delay
          counts from the server's receipt); an older core, took_effect.step - took_effect.seen_step <= max(D, 1) + 1;
          final.json reaction is reported too
  idempotency (fw-v1, the synthetic stack) the same request_id twice in a row and twice at once: the second reply
          says duplicate, episode.jsonl has one act_received and the act_duplicate rows for each id
  manifest (fw-v1, the reference stack's match) taskspec.json has every TaskSpec field and final.json taskspec.sha256
          is its hash; final.json has the ro-final/1 fields (t0, limits, seat_status, side_outcome); the task's
          verifier (tests/grade.py on the host) writes reward.json and verdict.json with their fields; the MatchRun
          record (scripts/olympiad/matchrun.py --no-harbor) has its fields
  numeric (no stack; a package-1 task) tools/practice_check.py TASK --numeric --build-seat (R2): the practice
          world in the seat image and in the official world's image within 1e-9, the public-only sandbox and the full
          code to the same state hash (a transitional cut may differ: reported)
The obs check also runs tools/pkg1_leakcheck.py in the seat container of a package-1 task (a practice sandbox).
A run writes OUT/results.json, OUT/results.md (a short table) and the run's files (OUT/data: final.json, episode.jsonl;
OUT/seat_<s>: the seat's /app/output, the call log, the probe; OUT/obs: the raw replies). Standard library only,
python >= 3.11, docker + docker compose v2 on the host that runs it (--remote: rsync this repo and the task to HOST,
run there, copy OUT back).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import docker_limits  # noqa: E402
import sportlib  # noqa: E402

ALL_CHECKS = ("obs", "ready", "deploy", "pool", "drill", "golden", "barrier", "rate", "idempotency", "manifest",
              "numeric")
STACK_CHECKS = {"obs", "ready", "deploy", "pool", "manifest"}          # the reference programs' stack
PLAY_CHECKS = {"ready", "deploy", "pool", "manifest"}
SYNTH_CHECKS = {"rate", "idempotency"}                                  # the synthetic programs' stack
BARRIER_CHECKS = {"barrier"}                                            # the start barrier's stack

CASES_FILE = REPO / "tools" / "conformance.toml"


def cases() -> dict:
    """tools/conformance.toml [case.<name>]: the task (an id generated into build/conformance/, or a directory), the
    sport, the checks of this round and the per-case settings (drill, /set body, practice opponents, the swap, the
    rate and idempotency acts)."""
    return tomllib.loads(CASES_FILE.read_text()).get("case", {})


PRACTICE_PORT = 8100
REMOTE_ROOT = "/data/user/conformance-remote"

# ------------------------------------------------------------------ the helper that runs inside a seat container
SEAT_PY = r'''
import base64, json, math, os, struct, sys, time, urllib.error, urllib.request
SEAT = os.environ.get("SEAT", "A")
SIM = os.environ.get("SIM_URL", "http://sim:8000").rstrip("/") + "/" + SEAT
PR = os.environ.get("PRACTICE_URL", "http://practice:%d").rstrip("/")

def call(url, body=None, timeout=600, method=None):
    t0 = time.time()
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, code = r.read(), r.status
        try:
            out = json.loads(raw)
        except ValueError:
            out = {"text": raw[:2000].decode("utf-8", "replace")}
    except urllib.error.HTTPError as e:
        try:
            out = json.load(e)
        except ValueError:
            out = {"error": str(e)}
        code = e.code
    except (OSError, ValueError) as e:
        out, code = {"error": "%%s: %%s" %% (type(e).__name__, e)}, -1
    if not isinstance(out, dict):
        out = {"value": out}
    return code, out, t0, time.time()

def png_size(b64):
    try:
        raw = base64.b64decode(b64[:48])
    except ValueError:
        return None
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return list(struct.unpack(">II", raw[16:24]))

def paths(x, pre=""):
    out = set()
    if isinstance(x, dict):
        for k, v in x.items():
            p = pre + "." + k if pre else k
            out.add(p)
            out |= paths(v, p)
    elif isinstance(x, list):
        for v in x[:50]:
            out |= paths(v, pre + "[]")
    return out

def now_of(out):
    for k in ("now", "state"):
        if isinstance(out.get(k), dict):
            return out[k]
    return out if "phase" in out else None      # /status: the state itself

def shape(name, code, out, t0, t1):
    now = now_of(out)
    ob = out.get("observation") if isinstance(out.get("observation"), dict) else {}
    tiles = [{k: t.get(k) for k in ("camera", "x", "y", "width", "height")} for t in ob.get("tiles") or []
             if isinstance(t, dict)]
    return {"name": name, "http": code, "dt": round(t1 - t0, 4), "t0": t0, "reply_keys": sorted(out),
            "now_keys": sorted(now or {}), "now_paths": sorted(paths(now)) if now else [], "obs_keys": sorted(ob),
            "image": png_size(ob["image_png_b64"]) if ob.get("image_png_b64") else None, "tiles": tiles,
            "error": out.get("error"), "phase": (now or {}).get("phase"), "world": (now or {}).get("world"),
            "step": (now or {}).get("step")}

def save(d, name, out):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".json"), "w") as f:
        json.dump(out, f)

def retry(url, body, tries=20):
    for i in range(tries):
        r = call(url, body)
        if r[0] != 429:
            return r
        time.sleep(0.2)
    return r

def cmd_spec(timeout):
    t = time.time()
    while time.time() - t < float(timeout):
        code, out, *_ = call(SIM + "/spec", None, 10)
        if code == 200:
            print(json.dumps({"ok": True, "protocol": out.get("protocol"), "s": round(time.time() - t, 1)}))
            return
        time.sleep(1)
    print(json.dumps({"ok": False}))

def cmd_match(d, tag):
    rows = []
    for ep, body in (("status", None), ("observe", {})):
        code, out, t0, t1 = retry(SIM + "/" + ep, body)
        save(d, "match_%%s_%%s" %% (tag, ep), out)
        rows.append(shape("match_%%s_%%s" %% (tag, ep), code, out, t0, t1))
    print(json.dumps(rows))

def cmd_practice(d, conf):
    conf = json.loads(conf)
    rows = []
    code, out, t0, t1 = call(PR + "/", None, 20)
    if code == -1:
        print(json.dumps({"available": False, "error": out.get("error")}))
        return
    rows.append(shape("practice_root", code, out, t0, t1))
    new = {"seed": conf.get("seed", 7), "opponent": conf.get("opponent", "none")}
    if conf.get("scene") is not None:
        new["scene"] = conf["scene"]
    code, out, t0, t1 = call(PR + "/new", new)
    save(d, "practice_new", out)
    rows.append(shape("practice_new", code, out, t0, t1))
    wid = out.get("id")
    seq = []
    if conf.get("acts") is not None:
        seq.append(("step", {"id": wid, "acts": conf["acts"], "n": conf.get("n", 5)}))
    seq.append(("observe", {"id": wid}))
    if not conf.get("noset"):
        seq.append(("set", dict(conf.get("set") or {}, id=wid)))
        seq.append(("observe_after_set", {"id": wid}))
        if conf.get("acts") is not None:
            seq.append(("step_after_set", {"id": wid, "acts": conf["acts"], "n": conf.get("n", 5)}))
    seq.append(("close", {"id": wid}))
    for name, body in seq:
        ep = name.split("_after")[0]
        code, out, t0, t1 = call(PR + "/" + ep, body)
        save(d, "practice_" + name, out)
        rows.append(shape("practice_" + name, code, out, t0, t1))
    print(json.dumps({"available": True, "id": wid, "rows": rows}))

def cmd_start():
    code, out, t0, t1 = call(SIM + "/start", {})
    now = now_of(out) or {}
    print(json.dumps({"seat": SEAT, "http": code, "t0": t0, "t1": t1, "dt": round(t1 - t0, 4),
                      "accepted": out.get("accepted"), "error": out.get("error"), "phase": now.get("phase"),
                      "world": now.get("world"), "step": now.get("step")}))

def cmd_probe(path, period, maxs):
    t = time.time()
    with open(path, "a") as f:
        while time.time() - t < float(maxs) and not os.path.exists(path + ".stop"):
            code, out, t0, t1 = call(SIM + "/status", None, 30)
            now = now_of(out) or {}
            f.write(json.dumps({"t": t0, "t1": t1, "http": code, "phase": now.get("phase"), "world": now.get("world"),
                                "step": now.get("step"), "done": now.get("done"), "ready": now.get("ready"),
                                "your_turn": now.get("your_turn"), "reason": now.get("reason")}) + "\n")
            f.flush()
            if now.get("done"):
                break
            time.sleep(max(0.0, float(period) - (time.time() - t0)))

def cmd_bench(secs):
    t, n = time.perf_counter(), 0
    end = t + float(secs)
    while time.perf_counter() < end:
        n += 1
    print(json.dumps({"t": time.time(), "n_per_s": n / float(secs)}))

def cmd_session(timeout):
    """POST /session until the match opens (t0), as `python3 -m ro_client --session` does."""
    t, calls, last = time.time(), 0, (None, {})
    while time.time() - t < float(timeout):
        code, out, t0, t1 = call(SIM + "/session", {}, 60)
        calls += 1
        last = (code, out)
        if code == 200 and out.get("t0") is not None:
            print(json.dumps({"seat": SEAT, "http": code, "t_first": t, "t_reply": t1, "t0": out.get("t0"),
                              "source": out.get("source"), "phase": out.get("phase"), "calls": calls,
                              "deadlines": out.get("deadlines")}))
            return
        if code != 200:
            time.sleep(1)
    print(json.dumps({"seat": SEAT, "http": last[0], "t_first": t, "t0": None, "calls": calls,
                      "error": last[1].get("error"), "reply": {k: last[1].get(k) for k in ("phase", "waiting_for")}}))

def cmd_status():
    code, out, t0, t1 = call(SIM + "/status", None, 30)
    now = now_of(out) or {}
    print(json.dumps({"http": code, "t": t1, "phase": now.get("phase"), "world": now.get("world"),
                      "deadlines": now.get("deadlines") or out.get("deadlines")}))

import threading

class Watch:
    """The synthetic program's shared state: the world's phase from a 2 / s status poll, the review answers."""
    def __init__(self):
        self.running, self.done, self.lock, self.calls = False, False, threading.Lock(), {"status": 0, "ready": 0}
        self.http = {}

    def count(self, code):
        with self.lock:
            self.http[str(code)] = self.http.get(str(code), 0) + 1

    def poll(self, stop):
        while not stop.is_set() and not self.done:
            code, out, t0, t1 = call(SIM + "/status", None, 30)
            self.count(code)
            self.calls["status"] += 1
            now = now_of(out) or {}
            self.running = now.get("world") == "running" or now.get("phase") == "running"
            self.done = bool(now.get("done")) or now.get("phase") == "over"
            due = now.get("ready")
            if now.get("phase") == "review" and isinstance(due, dict) and due.get(SEAT) is False:
                c, o, _, _ = call(SIM + "/ready", {"why": "conformance check", "plan": "unchanged"})
                self.count(c)
                self.calls["ready"] += 1
            time.sleep(max(0.0, 0.5 - (time.time() - t0)))

def wait_running(run, timeout=600):
    t = time.time()
    while time.time() - t < timeout and not run.running and not run.done:
        time.sleep(0.2)
    return run.running

def act_row(code, out, t0, t1, n):
    te = out.get("took_effect") or {}
    rows = []
    for r in (out.get("results") or [out]):
        e = r.get("took_effect") or te
        recv = r.get("received_step", out.get("received_step"))      # core 0.4.0: the step the server admitted it
        rows.append({"http": code, "dt": round(t1 - t0, 4), "step": e.get("step"), "seen": e.get("seen_step"),
                     "recv": recv, "w": e.get("wall_s_after_request"),
                     "D": e.get("reaction_delay_steps"), "error": (r.get("error") or out.get("error") or "")[:80] or None,
                     "n": n})
    return rows

def cmd_rate(conf):
    """The rate check's program: one act per robot per control step while the world runs (separate requests or one
    batch per step), status 2 / s (answering reviews), for `seconds` per mode."""
    conf = json.loads(conf)
    code, spec, *_ = call(SIM + "/spec", None, 30)
    tm = spec.get("timing") or {}
    period = float(tm.get("period_s") or float(tm.get("control_dt", 0.01)) * float(tm.get("slowdown", 10)))
    D = int(tm.get("reaction_delay_steps") or 0)
    L = int((spec.get("action") or {}).get("layer_delay_steps") or 0)     # core 0.4.0: e = r + D + L
    ents = list(conf.get("entities") or [])
    act = conf["act"]
    run, stop = Watch(), threading.Event()
    threading.Thread(target=run.poll, args=(stop,), daemon=True).start()
    c, o, _, _ = call(SIM + "/start", {})
    run.count(c)
    wait_running(run)
    out = {"limits": spec.get("request_limits"), "period_s": period, "D": D, "entities": ents, "start_http": c, "modes": {}}
    for mode in conf.get("modes") or ["separate"]:
        rows, lock = [], threading.Lock()
        end = time.time() + float(conf.get("seconds", 60))
        def sender(targets, n):
            k = 0
            while time.time() < end and not run.done:
                t_next = time.time() + period
                if run.running:
                    if mode == "batch" and len(targets) > 1:
                        body = {"acts": [dict(act, entity=e) for e in targets], "request_id": f"rate-{SEAT}-{k}"}
                    else:
                        body = dict(act, **({"entity": targets[0]} if targets and targets[0] else {}))
                        body["request_id"] = f"rate-{SEAT}-{targets[0] or 'x'}-{k}"
                    code, o, t0, t1 = call(SIM + "/act", body, 120)
                    run.count(code)
                    with lock:
                        rows.extend(act_row(code, o, t0, t1, len(targets)))
                    k += 1
                time.sleep(max(0.0, t_next - time.time()))
        groups = [ents] if mode == "batch" and len(ents) > 1 else [[e] for e in ents] or [[None]]
        th = [threading.Thread(target=sender, args=(g, len(g))) for g in groups]
        t_start = time.time()
        for x in th:
            x.start()
        for x in th:
            x.join()
        wall = time.time() - t_start
        # the lag in control steps: took_effect.step - seen_step; without a declared reaction delay (D = 0) the core
        # reports no seen_step, so the wall time from the request to the effect counts, in control periods (FWTEST
        # 10-19: before, a D = 0 task such as soccer v5 measured nothing and failed with within None)
        # core 0.4.0: the delay counts from the server's receipt: on time = effect step - received_step <= D + L
        ok = [r for r in rows if r["http"] == 200 and r["step"] is not None
              and (r.get("recv") is not None or r["seen"] is not None or (D == 0 and r.get("w") is not None))]
        new = all(r.get("recv") is not None for r in ok) and bool(ok)
        lag = sorted(r["step"] - r["recv"] if new else
                     r["step"] - r["seen"] if r["seen"] is not None else math.ceil(r["w"] / period - 1e-9)
                     for r in ok)
        within = [x for x in lag if x <= (D + L if new else max(D, 1) + 1)]
        out["modes"][mode] = {"acts": len(rows), "requests_per_s": round(len(rows) / wall, 2) if wall else None,
                              "rule": "effect - received <= D + L" if new else "effect - seen <= max(D, 1) + 1",
                              "http": dict(sorted({str(r["http"]): sum(1 for x in rows if x["http"] == r["http"])
                                                   for r in rows}.items())),
                              "n429": sum(1 for r in rows if r["http"] == 429), "measured": len(ok),
                              "within_share": round(len(within) / len(ok), 4) if ok else None,
                              "lag_p50": lag[len(lag) // 2] if lag else None,
                              "lag_p90": lag[int(len(lag) * 0.9)] if lag else None, "lag_max": lag[-1] if lag else None,
                              "errors": sorted({r["error"] for r in rows if r["error"]})[:5], "wall_s": round(wall, 1)}
    stop.set()
    out["status_calls"], out["ready_calls"], out["http_all"] = run.calls["status"], run.calls["ready"], run.http
    print(json.dumps(out))

def cmd_idle(secs):
    """A seat that only starts and answers its reviews (the other seats of the synthetic stack)."""
    run, stop = Watch(), threading.Event()
    threading.Thread(target=run.poll, args=(stop,), daemon=True).start()
    call(SIM + "/start", {})
    t = time.time()
    while time.time() - t < float(secs) and not run.done:
        time.sleep(1)
    stop.set()
    print(json.dumps({"seat": SEAT, "done": run.done, "calls": run.calls}))

def cmd_idem(conf):
    """The idempotency check's program: one act sent twice with the same request_id (in a row), then twice at once
    with another id."""
    conf = json.loads(conf)
    act = conf["act"]
    run, stop = Watch(), threading.Event()
    threading.Thread(target=run.poll, args=(stop,), daemon=True).start()
    call(SIM + "/start", {})
    wait_running(run)
    rid = f"idem-{SEAT}-seq"
    a = call(SIM + "/act", dict(act, request_id=rid), 120)
    b = call(SIM + "/act", dict(act, request_id=rid), 120)
    rid2 = f"idem-{SEAT}-par"
    got = {}
    def one(i):
        got[i] = call(SIM + "/act", dict(act, request_id=rid2), 120)
    th = [threading.Thread(target=one, args=(i,)) for i in (0, 1)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    stop.set()
    pick = lambda r: {"http": r[0], "request_id": r[1].get("request_id"), "duplicate": r[1].get("duplicate"),
                      "took_effect": (r[1].get("took_effect") or {}).get("step"), "error": r[1].get("error")}
    print(json.dumps({"seq": {"id": rid, "first": pick(a), "second": pick(b)},
                      "par": {"id": rid2, "replies": [pick(got[i]) for i in (0, 1)]}}))

if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    {"spec": cmd_spec, "match": cmd_match, "practice": cmd_practice, "start": cmd_start, "probe": cmd_probe,
     "bench": cmd_bench, "session": cmd_session, "status": cmd_status, "rate": cmd_rate, "idem": cmd_idem,
     "idle": cmd_idle}[c](*a)
''' % PRACTICE_PORT

# the reference program's wrapper (in the program directory, so a v2 edit changes the program's hash): ro_client's
# calls timed and logged with the process id; then the task's own oracle_play.py as __main__
WRAPPER = r'''"""pilot-check wrapper: the task's reference program (oracle_play.py) with every match call timed."""
import json, os, runpy, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import ro_client
LOG = os.environ.get("PILOT_CALLS", "/app/output/pilot_calls.jsonl")
_call = ro_client.Seat.call

def call(self, ep, body=None, tries=20):
    t0 = time.time()
    out = _call(self, ep, body, tries)
    if ep in ("start", "ready", "act", "spec"):
        now = out.get("now") or out.get("state") or {}
        row = {"ep": ep, "pid": os.getpid(), "t0": t0, "t1": time.time(), "http": out.get("http_status", 200),
               "accepted": out.get("accepted"), "error": (out.get("error") or "")[:120] or None,
               "phase": now.get("phase"), "step": now.get("step")}
        for k in ("effect_k", "k", "id", "act_id"):
            if k in out and not isinstance(out[k], (dict, list)):
                row[k] = out[k]
        with open(LOG, "a") as f:
            f.write(json.dumps(row) + "\n")
    return out

ro_client.Seat.call = call
MAIN = os.environ.get("PILOT_MAIN") or "oracle_play.py"     # the reference program's entry (default: oracle_play.py)
sys.argv = [os.path.join(HERE, MAIN)] + json.loads(os.environ.get("PILOT_ARGS") or "[]")
runpy.run_path(os.path.join(HERE, MAIN), run_name="__main__")
'''

MEM_HOG = r'''
import sys, time
lim, a = float(sys.argv[1]) * (1 << 30), []
while len(a) * (64 << 20) < lim:
    a.append(b"x" * (64 << 20))
    if len(a) %% 16 == 0:
        print(len(a) * 64, "MiB", flush=True)
print("reached", len(a) * 64, "MiB without being stopped", flush=True)
'''.replace("%%", "%")


# ------------------------------------------------------------------ small helpers
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def row(check, ok, numbers=None, note=""):
    return {"check": check, "pass": ok, "numbers": numbers or {}, "note": note}


def na(check, why):
    return row(check, None, {}, f"not available: {why}")


def slug(s: str, n: int = 24) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:n].strip("-")


def tree_hash(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(d)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def mem_bytes(v) -> int | None:
    if v in (None, "", 0, "0"):
        return None
    if isinstance(v, (int, float)):
        return int(v)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?", str(v).strip().lower())
    if not m:
        return None
    return int(float(m.group(1)) * 1024 ** " kmgt".index(m.group(2) or " "))


def cpuset_count(s: str) -> int:
    n = 0
    for part in str(s).split(","):
        if "-" in part:
            a, b = part.split("-")
            n += int(b) - int(a) + 1
        elif part.strip():
            n += 1
    return n


def load_json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def jsonl(p: Path) -> list[dict]:
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def minimal_env() -> dict:
    """The process environment for docker / compose: no credentials of the shell ever reach the compose variables."""
    keep = ("PATH", "HOME", "USER", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "XDG_RUNTIME_DIR", "LANG", "TMPDIR")
    return {k: os.environ[k] for k in keep if k in os.environ}


def sh(cmd, timeout=None, check=False, env=None, input=None) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env or minimal_env(), input=input)
    if check and r.returncode != 0:
        raise RuntimeError(f"rc {r.returncode}: {(r.stderr or r.stdout)[-700:]} [{' '.join(map(str, cmd))[-200:]}]")
    return r


# ------------------------------------------------------------------ the task
class Task:
    def __init__(self, path: Path, sport: str | None):
        self.path = path.resolve()
        self.env_dir = self.path / "environment"
        self.compose = self.env_dir / "docker-compose.yaml"
        tt = tomllib.loads((self.path / "task.toml").read_text())
        self.meta = tt.get("metadata", {})
        fam = self.meta.get("family", "")
        self.sport = sport or next((s for s in sorted(sportlib.names(), key=len, reverse=True)
                                    if fam.startswith(s + "_")), None)
        if not self.sport:
            raise SystemExit(f"cannot tell the sport of {self.path.name} (family {fam!r}): give --sport")
        self.turn = "turn" in self.meta.get("protocol", "")
        self.seats = [(s["name"], s["service"]) for s in tt.get("seats", [])]   # [(seat, service)]
        if not self.seats:
            self.seats = [("A", "player")]
        self.solution = self.path / "solution"

    def group(self, seat: str, services) -> list[str]:
        """The containers of a seat's pool: its seat service, practice_<s> / skill_<s> (single seat: practice / skill)."""
        svc = dict(self.seats)[seat]
        s = seat.lower()
        single = len(self.seats) == 1
        out = [svc]
        for n in services:
            if n == svc:
                continue
            if n.endswith("_" + s) and n.split("_")[0] in ("practice", "skill", "onboard", "seat", "ctrl"):
                out.append(n)
            elif single and n in ("practice", "skill", "onboard"):
                out.append(n)
        return out


# ------------------------------------------------------------------ the compose stack
class Stack:
    def __init__(self, task: Task, out: Path, env: dict, keep: bool = False):
        self.task, self.out, self.keep = task, out, keep
        self.project = f"pc-{slug(task.path.name, 28)}-{os.getpid()}-{int(time.time()) % 100000}"
        self.override = out / "compose.override.yaml"
        self.env_file = out / "compose.env"
        self.env = dict(env)
        self.pool_alloc = None
        if "RCB_POOL_CPUS_" in task.compose.read_text():     # D4: disjoint cpusets for this trial (scripts/pool_alloc.py)
            r = sh([sys.executable, str(REPO / "scripts" / "pool_alloc.py"), "alloc", "--trial", self.project,
                    "--compose", str(task.compose), "--json"], timeout=120)
            if r.returncode != 0:
                raise RuntimeError(f"pool_alloc: no room on this host ({(r.stderr or r.stdout).strip()[-300:]})")
            self.pool_alloc = json.loads(r.stdout)
            for k, v in self.pool_alloc.items():
                self.env.setdefault(k, v)
            log(f"pool cpusets: {self.pool_alloc}")
        self.env_file.write_text("".join(f"{k}={v}\n" for k, v in self.env.items()))
        self.services: dict = {}
        self.limit_rows: list = []
        self.up_ok = False

    def dc(self, *args, timeout=600, check=False, input=None, files=True) -> subprocess.CompletedProcess:
        cmd = ["docker", "compose", "-p", self.project, "--project-directory", str(self.task.env_dir),
               "--env-file", str(self.env_file)]
        if files and getattr(self, "lean_file", None):
            cmd += ["-f", str(self.lean_file)]
        elif files:
            cmd += ["-f", str(self.task.compose)] + (["-f", str(self.override)] if self.override.exists() else [])
        return sh(cmd + list(args), timeout=timeout, check=check, input=input)

    def config(self) -> dict:
        r = self.dc("config", "--format", "json", check=True, timeout=60)
        return json.loads(r.stdout)

    def prepare(self, default_cpus=2.0, default_mem="4g", default_pids=256):
        """The override: `main` (Harbor's agent container, idle here) disabled, every build service tagged by its
        context's content (built once, reused), a missing limit filled in (and reported)."""
        raw = {"services": {}}
        self.override.write_text(json.dumps({"services": {"main": {"image": "busybox", "profiles": ["harbor-main"]}}}))
        cfg = self.config()
        svcs = {n: s for n, s in cfg["services"].items() if n != "main"}
        builds = {}
        for n, s in svcs.items():
            o = raw["services"].setdefault(n, {})
            if s.get("build"):
                ctx = Path(s["build"]["context"])
                df = s["build"].get("dockerfile", "Dockerfile")
                tag = f"pilotcheck/{slug(self.task.path.name, 40)}-{slug(ctx.name, 12)}:{tree_hash(ctx)}"
                o["image"] = tag
                builds[tag] = (ctx, df)
            lim = s.get("deploy", {}).get("resources", {}).get("limits", {}) if s.get("deploy") else {}
            cpu = s.get("cpus") or lim.get("cpus") or s.get("cpuset") or s.get("cpu_quota")
            mem = s.get("mem_limit") or lim.get("memory")
            pids = s.get("pids_limit") or lim.get("pids")
            missing = [k for k, v in (("cpu", cpu), ("memory", mem), ("pids", pids)) if not v]
            for m in missing:
                o.update({"cpu": {"cpus": default_cpus}, "memory": {"mem_limit": default_mem},
                          "pids": {"pids_limit": default_pids}}[m])
            self.limit_rows.append({"service": n, "cpus": s.get("cpus") or lim.get("cpus"), "cpuset": s.get("cpuset"),
                                    "mem": mem, "pids": pids, "cgroup_parent": s.get("cgroup_parent"),
                                    "missing": missing})
        main = {"image": "busybox", "profiles": ["harbor-main"], "cpus": 0.1, "mem_limit": "64m", "pids_limit": 16}
        raw["services"]["main"] = main
        self.override.write_text(json.dumps(raw, indent=1))
        self.services = {n: s for n, s in self.config()["services"].items() if n != "main"}
        for tag, (ctx, df) in builds.items():
            if sh(["docker", "image", "inspect", tag]).returncode != 0:
                log(f"building {tag} from {ctx}")
                sh(["docker", "build", "-q", "-t", tag, "-f", str(ctx / df), str(ctx)], timeout=3600, check=True)
        for n, s in self.services.items():
            img = s.get("image")
            if img and not s.get("build") and sh(["docker", "image", "inspect", img]).returncode != 0:
                log(f"pulling {img}")
                sh(["docker", "pull", img], timeout=3600, check=True)

    def lean(self):
        """A flattened compose file without the networks only Harbor / a model needs (egress_<seat>: the agent's
        install; the sim's `default`: the model API): no-model runs need only the seat networks (net_<seat> / play)."""
        cfg = self.config()
        cfg.pop("name", None)
        drop = {n for n in cfg.get("networks", {}) if n == "default" or n.startswith("egress")}
        for n, svc in cfg["services"].items():
            nets = svc.get("networks")
            if isinstance(nets, dict):
                svc["networks"] = {k: v for k, v in nets.items() if k not in drop}
            elif isinstance(nets, list):
                svc["networks"] = [k for k in nets if k not in drop]
        cfg["networks"] = {k: v for k, v in cfg.get("networks", {}).items() if k not in drop}
        self.lean_file = self.out / "compose.lean.json"
        self.lean_file.write_text(json.dumps(cfg, indent=1))
        self.lean_dropped = sorted(drop)
        log(f"lean compose: dropped networks {sorted(drop)}")

    def limits_row(self) -> dict:
        bad = [r for r in self.limit_rows if r["missing"]]
        return row("limits", not bad, {"services": self.limit_rows},
                   "every service has cpu / memory / pids limits" if not bad else
                   "missing limits (filled with defaults for this run): " +
                   ", ".join(f"{r['service']}:{'/'.join(r['missing'])}" for r in bad))

    def up(self):
        log(f"compose up {self.project}: {', '.join(self.services)}")
        for i in range(3):                # a busy host may run out of network address pools for a moment: retry
            r = self.dc("up", "-d", "--no-build", "--pull", "never", *self.services, timeout=600)
            if r.returncode == 0:
                self.up_ok = True
                return
            log(f"compose up failed (try {i + 1}/3): {r.stderr.strip()[-400:]}")
            sh(["docker", "compose", "-p", self.project, "down", "-v", "--remove-orphans", "-t", "5"], timeout=300)
            if "address pools" in r.stderr and not getattr(self, "lean_file", None):
                self.lean()                   # the host is out of network subnets: drop the networks no check needs
                continue
            time.sleep(30)
        raise RuntimeError(f"compose up failed: {r.stderr.strip()[-700:]}")

    def down(self):
        if self.pool_alloc is not None and not self.keep:
            sh([sys.executable, str(REPO / "scripts" / "pool_alloc.py"), "release", "--trial", self.project], timeout=60)
        if self.keep:
            log(f"--keep: project {self.project} left running; stop it with: docker compose -p {self.project} down -v")
            return
        r = sh(["docker", "compose", "-p", self.project, "down", "-v", "--remove-orphans", "-t", "5"], timeout=300)
        if r.returncode != 0:     # the project's files may be gone; the project name alone is enough for down
            log("down:", r.stderr[-400:])
        left = sh(["docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={self.project}"]).stdout.split()
        for cid in left:
            sh(["docker", "rm", "-f", cid])

    def cid(self, svc) -> str | None:
        r = self.dc("ps", "-q", svc, timeout=60)
        ids = r.stdout.split()
        return ids[0] if ids else None

    def exec(self, svc, cmd: str, timeout=600, detach=False, env: dict | None = None) -> subprocess.CompletedProcess:
        e = [x for k, v in (env or {}).items() for x in ("-e", f"{k}={v}")]
        return self.dc("exec", *(["-d"] if detach else []), "-T", *e, svc, "sh", "-c", cmd, timeout=timeout)

    def cp_in(self, src, svc: str, dst: str, contents: bool = False):
        """docker compose cp; contents: the directory's contents into dst (SRC/.), not the directory itself."""
        self.dc("cp", f"{src}/." if contents else str(src), f"{svc}:{dst}", check=True, timeout=300)

    def cp_out(self, svc: str, src: str, dst: Path) -> bool:
        dst.parent.mkdir(parents=True, exist_ok=True)
        return self.dc("cp", f"{svc}:{src}", str(dst), timeout=300).returncode == 0

    def read(self, svc, path) -> str | None:
        r = self.exec(svc, f"cat {shlex.quote(path)} 2>/dev/null", timeout=60)
        return r.stdout if r.returncode == 0 else None

    def json_out(self, svc, cmd, timeout=600):
        r = self.exec(svc, cmd, timeout=timeout)
        for line in reversed(r.stdout.strip().splitlines()):
            try:
                return json.loads(line)
            except ValueError:
                continue
        return {"error": (r.stderr or r.stdout)[-600:], "rc": r.returncode}

    def cpu_usec(self, svc) -> float | None:
        out = self.read(svc, "/sys/fs/cgroup/cpu.stat")
        m = re.search(r"usage_usec (\d+)", out or "")
        return float(m.group(1)) if m else None

    def cpu_stall_usec(self, svc) -> float | None:
        """cgroup v2 PSI: the total time some task of the container waited for a CPU (cpu.pressure some total)."""
        m = re.search(r"some .*total=(\d+)", self.read(svc, "/sys/fs/cgroup/cpu.pressure") or "")
        return float(m.group(1)) if m else None

    def mem_events(self, svc) -> dict:
        out = self.read(svc, "/sys/fs/cgroup/memory.events") or ""
        return {k: int(v) for k, v in (l.split() for l in out.splitlines() if len(l.split()) == 2)}

    def running(self, svc) -> dict:
        cid = self.cid(svc)
        if not cid:
            return {"running": False, "oom": None}
        r = sh(["docker", "inspect", "-f", "{{.State.Running}} {{.State.OOMKilled}}", cid])
        a = (r.stdout.split() + ["?", "?"])[:2]
        return {"running": a[0] == "true", "oom": a[1] == "true"}


# ------------------------------------------------------------------ the run
class Interrupted(Exception):
    pass


class Run:
    def __init__(self, a, task: Task, out: Path):
        self.a, self.task, self.out = a, task, out
        self.case = getattr(a, "case_conf", None) or {}
        self.checks = a.checks
        self.rows: list[dict] = []
        self.seats = [s for s, _ in task.seats]
        self.svc = dict(task.seats)
        self.probe_seat = self.seats[-1]
        self.t_prog: dict = {}
        self.obs_rows: list = []
        self.stack: Stack | None = None
        self.final: dict | None = None

    # -- utilities on the stack
    def seat_py(self, seat, cmd, timeout=600):
        return self.stack.json_out(self.svc[seat], f"python3 /tmp/pilot_seat.py {cmd}", timeout=timeout)

    def probe_rows(self) -> list[dict]:
        txt = self.stack.read(self.svc[self.probe_seat], "/tmp/pilot_probe.jsonl") or ""
        out = []
        for line in txt.splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    def calls(self, seat) -> list[dict]:
        txt = self.stack.read(self.svc[seat], "/app/output/pilot_calls.jsonl") or ""
        return [json.loads(x) for x in txt.splitlines() if x.strip().startswith("{")]

    def launch(self, seat, v2: bool = False):
        """The seat's program (the wrapper around the task's reference entry, --prog / --prog-v2) from
        /app/output/prog, its PID in /tmp."""
        cmd = ("cd /app/output/prog && echo $$ > /tmp/pilot_prog.pid && "
               "exec python3 pilot_play.py >> /tmp/pilot_prog.log 2>&1")
        argv = shlex.split((self.a.prog_v2 if v2 and self.a.prog_v2 else self.a.prog) or "oracle_play.py")
        self.stack.exec(self.svc[seat], cmd, detach=True, timeout=60,
                        env={"SEAT": seat, "RO_PLAYER_SEED": str(self.a.player_seed), "PILOT_MAIN": argv[0],
                             "PILOT_ARGS": json.dumps(argv[1:])})
        self.t_prog.setdefault(seat, []).append(time.time())

    def prog_pid(self, seat) -> str | None:
        p = (self.stack.read(self.svc[seat], "/tmp/pilot_prog.pid") or "").strip()
        return p or None

    def wait_probe(self, pred, timeout, every=1.0):
        t = time.time()
        while time.time() - t < timeout:
            rows = self.probe_rows()
            if pred(rows):
                return rows
            if rows and rows[-1].get("done"):
                return rows
            time.sleep(every)
        return self.probe_rows()

    # -- the stack phases
    def run_stack(self):
        st = self.stack
        st.prepare()
        self.rows.append(st.limits_row())
        st.up()
        helper = self.out / "pilot_seat.py"
        helper.write_text(SEAT_PY)
        wrapper = self.out / "pilot_play.py"
        wrapper.write_text(WRAPPER)
        for seat in self.seats:
            st.cp_in(helper, self.svc[seat], "/tmp/pilot_seat.py")
        spec = self.seat_py(self.seats[0], "spec 240", timeout=300)
        if not spec.get("ok"):
            raise RuntimeError(f"the match service did not answer: {spec}")
        log(f"sim up ({spec.get('protocol')}, {spec.get('s')} s)")
        obs_dir = "/tmp/pilot_obs"
        if "obs" in self.checks:
            self.obs_rows += self.seat_py(self.seats[0], f"match {obs_dir} prep", timeout=300) or []
            self.practice = {}
            for i, opp in enumerate(self.a.opponent.split(",")):   # /set (the machine / launcher) with the first only
                conf = {"seed": self.a.practice_seed, "opponent": opp, "n": 5, "noset": i > 0,
                        "acts": None if self.task.turn and self.a.practice_acts is None else (self.a.practice_acts or []),
                        "set": self.a.set_body}
                self.practice[opp] = self.seat_py(
                    self.seats[0], f"practice {obs_dir}/opp_{opp} {shlex.quote(json.dumps(conf))}", timeout=900)
        if not (set(self.checks) & PLAY_CHECKS):
            if "obs" in self.checks:
                self.finish_obs()
            return
        # the programs: the task's solution + the wrapper in /app/output/prog of every seat
        for seat in self.seats:
            st.exec(self.svc[seat], "rm -rf /app/output/prog /app/output/pilot_calls.jsonl; mkdir -p /app/output/prog")
            st.cp_in(self.task.solution, self.svc[seat], "/app/output/prog", contents=True)
            st.cp_in(wrapper, self.svc[seat], "/app/output/prog/pilot_play.py")
            for spec in self.a.copy:          # e.g. skill=/app/output/skill: the on-board controller deployed
                src, _, dst = spec.partition("=")
                st.exec(self.svc[seat], f"rm -rf {shlex.quote(dst)} && mkdir -p {shlex.quote(dst)}")
                st.cp_in(self.task.solution / src, self.svc[seat], dst, contents=True)
        st.exec(self.svc[self.probe_seat], "rm -f /tmp/pilot_probe.jsonl*; exec python3 /tmp/pilot_seat.py probe "
                "/tmp/pilot_probe.jsonl 0.25 7200", detach=True)
        starts = {}
        if "ready" in self.checks:          # `game start` timed per seat, --start-gap s apart, then the programs
            for i, seat in enumerate(self.seats):
                if i:
                    time.sleep(self.a.start_gap)
                st.exec(self.svc[seat], "python3 /tmp/pilot_seat.py start > /tmp/pilot_start.json 2>&1", detach=True)
            t = time.time()
            while time.time() - t < 120 and len(starts) < len(self.seats):
                for seat in self.seats:
                    if seat not in starts:
                        txt = st.read(self.svc[seat], "/tmp/pilot_start.json")
                        if txt and txt.strip().startswith("{"):
                            starts[seat] = json.loads(txt.strip().splitlines()[-1])
                time.sleep(0.5)
        self.starts = starts
        for seat in self.seats:
            self.launch(seat)
        log("programs launched")
        rows = self.wait_probe(lambda r: any(x.get("world") == "running" or x.get("phase") == "running" or
                                             x.get("your_turn") is not None and x.get("phase") not in (None, "prepare")
                                             for x in r), 300)
        if "obs" in self.checks:
            self.obs_rows += self.seat_py(self.seats[0], f"match {obs_dir} run", timeout=300) or []
            self.finish_obs()
        if "ready" in self.checks or "deploy" in self.checks:
            self.wait_first_review()
        t_swap = None
        if "deploy" in self.checks:           # early (a short turn-based match may be over in two minutes)
            self.swap()
            t_swap = time.time()
        if "pool" in self.checks:
            self.pool()
        if t_swap is not None:
            time.sleep(max(0.0, self.a.after_swap - (time.time() - t_swap)))
        self.end_match()

    def finish_obs(self):
        d = self.out / "obs"
        self.stack.cp_out(self.svc[self.seats[0]], "/tmp/pilot_obs/.", d)
        per, oks, notes = {}, [], []
        for i, (opp, pr) in enumerate(self.practice.items()):
            flat = self.out / f"obs_{opp}"                  # the match's replies + this opponent's practice replies
            if flat.exists():
                shutil.rmtree(flat)
            flat.mkdir(parents=True)
            for f in list(d.glob("match_*.json")) + list((d / f"opp_{opp}").glob("*.json")):
                shutil.copy2(f, flat / f.name)
            self.practice_cur, self.set_sent = pr, i == 0
            r = self.obs_check(flat)
            per[opp] = r["numbers"]
            oks.append(r["pass"])
            if r["note"]:
                notes.append(f"{opp}: {r['note']}")
        ok = None if all(x is None for x in oks) else all(x is not False for x in oks) and None not in oks
        nums = per if len(per) > 1 else next(iter(per.values()), {})
        leak = self.leakcheck()
        if leak is not None:                       # package 1: tools/pkg1_leakcheck.py in the seat
            nums = {**nums, "leakcheck": leak}
            ok = (ok is not False) and leak["pass"]
            if not leak["pass"]:
                notes.append("pkg1_leakcheck: " + "; ".join(leak["problems"])[:300])
        self.rows.append(row("obs", ok, nums, "; ".join(notes)))

    def leakcheck(self) -> dict | None:
        """tools/pkg1_leakcheck.py against the first seat's container when it holds a practice sandbox (package 1),
        else None: no seed or salt in its environment, no simulator mount, other seats' and internal paths refused,
        /spec and /status without the seed, the sandbox without private files, the practice service's text without
        internal names (its own verdict when it gives one)."""
        svc = self.svc[self.seats[0]]
        if self.stack.exec(svc, "test -d /opt/practice", timeout=30).returncode != 0:
            return None
        cid = self.stack.cid(svc)
        r = sh([sys.executable, str(REPO / "tools" / "pkg1_leakcheck.py"), cid, "--task", str(self.task.path)],
               timeout=300)
        try:
            out = json.loads(r.stdout[r.stdout.index("{"):])          # one JSON object (possibly indented)
        except ValueError:
            return {"pass": False, "problems": [f"no JSON from pkg1_leakcheck: {(r.stderr or r.stdout)[-300:]}"]}
        if "ok" in out or "pass" in out:                              # its own verdict (R2: "ok", exit 0 = no leak)
            ok = bool(out.get("ok", out.get("pass"))) and r.returncode == 0
            return {"pass": ok, "problems": list(out.get("problems") or ([out["error"]] if out.get("error") else [])),
                    "result": {k: v for k, v in out.items() if k != "problems"}}
        bad = []
        bad += [f"seed / salt in the environment: {out['env_seed_names']}"] if out.get("env_seed_names") else []
        bad += [f"visible: {p}" for p, v in (out.get("mounts_visible") or {}).items() if v]
        if out.get("other_seat_status") == 200:
            bad.append("another seat's /status answered 200")
        bad += [f"internal path {p}: {c}" for p, c in (out.get("sim_internal_paths") or {}).items() if c == 200]
        bad += ["seed in /spec"] if out.get("spec_has_seed") else []
        bad += ["seed in /status"] if out.get("status_has_seed") else []
        bad += [f"sandbox: {k} {v[:3]}" for k, v in (out.get("sandbox_leaks") or {}).items() if v]
        bad += [f"practice text names {out['practice_root_internal_names']}"] if out.get("practice_root_internal_names") \
            else []
        return {"pass": not bad, "problems": bad, "result": out}

    def wait_first_review(self):
        """Until every due seat sent a ready at a review (the reference program's own calls) and the world ran again."""
        log("waiting for the first review")
        t = time.time()
        while time.time() - t < self.a.review_timeout:
            rv = {s: [c for c in self.calls(s) if c["ep"] == "ready"] for s in self.seats}
            rows = self.probe_rows()
            if rows and rows[-1].get("done"):
                break
            if any(rv.values()) and self.task.turn:      # turn-based: a ready after the first own action
                break
            if any(rv.values()):
                t_last = max(c["t1"] for v in rv.values() for c in v)
                if any(r["t"] > t_last and (r.get("world") == "running" or r.get("phase") == "running")
                       for r in rows):
                    break
            time.sleep(2)

    def end_match(self):
        st = self.stack
        # core 0.4.0: SIGUSR1 (the sessions ended) is only an event; the platform's stop is SIGUSR2 (a platform
        # fault the test requested: reason aborted, its code from /data/abort.json)
        log("ending the match (SIGUSR1: the sessions' end, then SIGUSR2: the platform's stop)")
        st.exec("sim", "kill -USR1 $(cat /data/server.pid)", timeout=60)
        st.exec("sim", "echo '{\"reason\": \"conformance_end\", \"where\": \"tools/conformance.py\"}' > "
                       "/data/abort.json && kill -USR2 $(cat /data/server.pid)", timeout=60)
        t = time.time()
        while time.time() - t < self.a.collect_timeout:
            txt = st.read("sim", "/data/final.json")
            try:
                fin = json.loads(txt or "")
            except ValueError:
                fin = None
            if fin and fin.get("reason") and fin.get("graded_ready", True):
                break
            time.sleep(3)
        st.exec(self.svc[self.probe_seat], "touch /tmp/pilot_probe.jsonl.stop", timeout=30)
        self.collect()

    def collect(self):
        st = self.stack
        data = self.out / "data"
        data.mkdir(parents=True, exist_ok=True)
        for f in ("final.json", "episode.jsonl", "server.log", "replay_check.json", "procs.jsonl"):
            st.cp_out("sim", f"/data/{f}", data / f)
        for seat in self.seats:
            sd = self.out / f"seat_{seat}"
            st.cp_out(self.svc[seat], "/app/output/.", sd / "output")
            for f in ("pilot_probe.jsonl", "pilot_prog.log", "pilot_start.json"):
                st.cp_out(self.svc[seat], f"/tmp/{f}", sd / f)
        try:
            self.final = json.loads((data / "final.json").read_text())
        except (OSError, ValueError):
            self.final = None
        if "manifest" in self.checks and self.final is not None:   # the task's verifier (tests/) in the sim container
            st.exec("sim", "rm -rf /tmp/ctests /tmp/cverifier && mkdir -p /tmp/ctests /tmp/cverifier", timeout=60)
            st.cp_in(self.task.path / "tests", "sim", "/tmp/ctests", contents=True)
            g = st.exec("sim", "cd /tmp/ctests && RCB_DATA=/data RCB_LOG=/tmp/cverifier python3 /tmp/ctests/grade.py "
                        "> /tmp/cverifier/grade.log 2>&1; echo rc=$?", timeout=600)
            self.grade_rc = (re.findall(r"rc=(\d+)", g.stdout) or [None])[-1]
            st.cp_out("sim", "/tmp/cverifier/.", self.out / "verifier")

    # -- obs
    def obs_check(self, d: Path) -> dict:
        pr = getattr(self, "practice_cur", None) or {}
        if not pr.get("available"):
            return na("obs", f"no practice service reachable from seat {self.seats[0]} "
                             f"(http://practice:{PRACTICE_PORT}: {pr.get('error') or pr})")
        prow = {r["name"]: r for r in pr["rows"]}
        mrows = [r for r in self.obs_rows if isinstance(r, dict) and r.get("http") == 200]
        if not mrows:
            return row("obs", False, {"match": self.obs_rows}, "no match status / observe reply")
        bad = {n: (r["http"], r.get("error")) for n, r in prow.items() if r["http"] != 200}
        p_now = [r for n, r in prow.items() if r["http"] == 200 and r["now_keys"] and n != "practice_root"]
        m_union = set().union(*(set(r["now_keys"]) for r in mrows))
        m_common = set.intersection(*(set(r["now_keys"]) for r in mrows))
        p_union = set().union(*(set(r["now_keys"]) for r in p_now)) if p_now else set()
        leak = sorted(p_union - m_union)
        missing = sorted(m_common - p_union)
        mp = set().union(*(set(r["now_paths"]) for r in mrows))
        pp = set().union(*(set(r["now_paths"]) for r in p_now)) if p_now else set()
        nested_extra = sorted(pp - mp)
        m_obs = [r for r in mrows if r["obs_keys"]]
        p_obs = [r for n, r in prow.items() if r["http"] == 200 and r["obs_keys"]]
        vol = {"obs_age_wall_s", "render_wall_s", "obs_id"}       # per-call bookkeeping, compared as keys only
        obs_diff = None
        img = {}
        if m_obs and p_obs:
            mk, pk = set(m_obs[-1]["obs_keys"]), set().union(*(set(r["obs_keys"]) for r in p_obs))
            obs_diff = {"practice_only": sorted(pk - mk), "match_only": sorted(mk - pk)}
            img = {"match": m_obs[-1]["image"], "practice": [r["image"] for r in p_obs],
                   "match_tiles": len(m_obs[-1]["tiles"]), "practice_tiles": [len(r["tiles"]) for r in p_obs]}
            tiles_same = all(r["tiles"] == m_obs[-1]["tiles"] for r in p_obs)
            img_same = all(r["image"] == m_obs[-1]["image"] for r in p_obs)
        else:
            tiles_same = img_same = False
        set_row = prow.get("practice_set") or {}
        set_extra = sorted(set(set_row.get("reply_keys", [])) - {"ok", "now", "id", "error", "http_status"} -
                           set(self.a.set_reply_keys))
        helper = self.compare_helper(d)
        set_leaks = self.set_leaks(d)
        ok = (not bad and not leak and not missing and obs_diff is not None and not obs_diff["practice_only"]
              and not obs_diff["match_only"] and img_same and tiles_same and not set_extra
              and not set_leaks)        # compare_shapes compares single replies (state-dependent keys, e.g. TT
                                         # serve_in_s): reported, the key unions above decide
        if self.set_sent and set_row.get("http") != 200:
            ok = False
        numbers = {"http_not_200": bad, "now_leak": leak, "now_missing": missing, "nested_extra": nested_extra[:40],
                   "obs_keys": obs_diff, "images": img, "tiles_same": tiles_same, "set_reply_extra": set_extra,
                   "set_http": set_row.get("http"), "match_samples": [r["name"] for r in mrows],
                   "practice_calls": {n: {"http": r["http"], "dt": r["dt"]} for n, r in prow.items()},
                   "set_value_leaks": set_leaks, "helper": helper, "ignored_volatile": sorted(vol)}
        note = []
        if helper.get("ok") is False:
            note.append("compare_shapes reports per-pair differences (single replies; see numbers.helper)")
        if nested_extra:
            note.append(f"{len(nested_extra)} nested key path(s) seen only in practice (state-dependent? see numbers)")
        if self.a.set_body is None and self.set_sent:
            note.append("/set tried with {} (no per-pilot body given)")
        return row("obs", ok, numbers, "; ".join(note))

    def set_leaks(self, d: Path) -> list:
        """The /set body's own numbers (3+ decimals, e.g. placed stone coordinates) found again in a practice reply
        after the /set (images left out): the reply must not echo derived world quantities."""
        nums = []
        def walk(x):
            if isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
            elif isinstance(x, float) and abs(x * 1000 - round(x * 1000)) > 1e-9:
                nums.append(x)
        walk(self.a.set_body or {})
        out = []
        for f in sorted(d.glob("practice_*.json")):
            if not any(k in f.stem for k in ("set", "after_set")):
                continue
            try:
                r = json.loads(f.read_text())
            except ValueError:
                continue
            if isinstance(r.get("observation"), dict):
                r["observation"] = {k: v for k, v in r["observation"].items() if not k.endswith("_b64")}
            found = [float(x) for x in re.findall(r"-?\d+\.\d+", json.dumps(r))]
            hit = sorted({n for n in nums for x in found if abs(x - n) < 5e-4})
            if hit:
                out.append({"reply": f.stem, "values": hit})
        return out

    def compare_helper(self, d: Path) -> dict:
        """pilot-d1's core.practice.compare_shapes, run in the sim container on the saved replies, when shipped."""
        sim_core = self.task.env_dir / "sim" / "core" / "practice.py"
        if not sim_core.exists() or "def compare_shapes" not in sim_core.read_text():
            return {"available": False}
        st = self.stack
        st.exec("sim", "rm -rf /tmp/pilot_obs && mkdir -p /tmp/pilot_obs", timeout=60)
        st.cp_in(d, "sim", "/tmp/pilot_obs", contents=True)
        code = ("import json, glob, os, sys\nsys.path.insert(0, '/srv')\nfrom core.practice import compare_shapes\n"
                "L = lambda n: json.load(open('/tmp/pilot_obs/' + n + '.json'))\n"
                "names = sorted(os.path.basename(p)[:-5] for p in glob.glob('/tmp/pilot_obs/*.json'))\n"
                "pick = lambda suf: ([n for n in names if n == 'match_run_' + suf] or\n"
                "                    [n for n in names if n.startswith('match_') and n.endswith('_' + suf)])[-1:]\n"
                "pairs = [(a, b) for a in pick('status') for b in names if b in ('practice_new', 'practice_set',\n"
                "         'practice_step', 'practice_step_after_set')]\n"
                "pairs += [(a, b) for a in pick('observe') for b in names if b.startswith('practice_observe')]\n"
                "res = {}\n"
                "for a, b in pairs:\n"
                "    try:\n"
                "        r = compare_shapes(L(a), L(b))\n"
                "    except Exception as e:\n"
                "        r = {'error': repr(e)}\n"
                "    res[a + ' vs ' + b] = r\n"
                "print(json.dumps(res, default=str))\n")
        r = st.exec("sim", f"cd /srv && python3 -c {shlex.quote(code)}", timeout=120)
        try:
            res = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"available": True, "ok": None, "error": (r.stderr or r.stdout)[-400:]}
        oks = []
        for v in res.values():          # a dict with ok / same / equal, a bool, or a list of differences
            if isinstance(v, bool):
                oks.append(v)
            elif isinstance(v, dict) and "error" not in v:
                oks.append(bool(v.get("ok", v.get("same", v.get("equal", not v.get("diff"))))))
            elif isinstance(v, list):
                oks.append(not v)
            else:
                oks.append(False)
        return {"available": True, "ok": all(oks) if oks else None, "result": res}

    # -- ready
    def ready_check(self) -> dict:
        starts = getattr(self, "starts", {})
        if not starts:
            return row("ready", False, {}, "no `game start` reply")
        probe = jsonl(self.out / f"seat_{self.probe_seat}" / "pilot_probe.jsonl") or self.probe_rows()
        rv = {s: [c for c in jsonl(self.out / f"seat_{s}" / "output" / "pilot_calls.jsonl") if c["ep"] == "ready"]
              for s in self.seats}
        running = lambda r: r.get("world") == "running" or (self.task.turn and r.get("phase") not in (None, "prepare"))
        t_last_start = max(s["t0"] for s in starts.values())
        t_run = next((r["t"] for r in probe if r["t"] >= t_last_start and running(r)), None)
        n = {"start_s": {s: v["dt"] for s, v in starts.items()},
             "start_reply": {s: v.get("accepted") or v.get("error") for s, v in starts.items()},
             "start_gap_s": self.a.start_gap,
             "resume_after_last_start_s": None if t_run is None else round(t_run - t_last_start, 3)}
        ok = all(v["dt"] < 1.0 and v.get("http") == 200 for v in starts.values()) and t_run is not None and \
            t_run - t_last_start < 1.0
        # the first review: its ready calls (the reference program's) and the world's resume after the last of them
        rev = [(r["t"], r) for r in probe if r.get("phase") == "review"]
        if self.task.turn:
            ready_dts = {s: [round(c["t1"] - c["t0"], 3) for c in v[:5]] for s, v in rv.items()}
            n["ready_s_first5"] = ready_dts
            ok = ok and all(dt < 1.0 for v in ready_dts.values() for dt in v) and any(ready_dts.values())
            return row("ready", ok, n, "turn-based: ready after each own action (first five per seat)")
        if not rev:
            n["review"] = None
            return row("ready", False if ok else ok, n, "no review seen by the probe (match ended or too short)")
        t_rev0 = rev[0][0]
        t_rev_end = next((r["t"] for r in probe if r["t"] > t_rev0 and running(r)), None)
        first = {s: [c for c in v if c["t0"] >= t_rev0 - 1 and (t_rev_end is None or c["t0"] <= t_rev_end)][:1]
                 for s, v in rv.items()}
        dts = {s: round(v[0]["t1"] - v[0]["t0"], 3) for s, v in first.items() if v}
        n["review_ready_s"] = dts
        n["review_ready_reply"] = {s: (v[0].get("accepted") or v[0].get("error")) for s, v in first.items() if v}
        if dts and t_rev_end is not None:
            t_last = max(v[0]["t0"] for v in first.values() if v)
            n["resume_after_last_ready_s"] = round(t_rev_end - t_last, 3)
            ok = ok and all(x < 1.0 for x in dts.values()) and t_rev_end - t_last < 1.0
        else:
            ok = False
        n["probe_period_s"] = 0.25
        return row("ready", ok, n, "resume times are probe-sampled (+-0.25 s)")

    # -- pool
    def pool(self):
        st, seat = self.stack, self.seats[0]
        groups = {s: self.task.group(s, st.services) for s in self.seats}
        group_a = groups[seat]
        others = [g for s, g in groups.items() if s != seat]
        cap, src = self.pool_cap(group_a)
        log(f"pool: A = {group_a}, cap {cap} cores ({src})")
        bench_svcs = ["sim"] + [self.svc[s] for s in self.seats[1:]]
        all_svcs = list(st.services)

        def window(secs):
            u0 = {s: st.cpu_usec(s) for s in all_svcs}
            p0 = {s: st.cpu_stall_usec(s) for s in all_svcs}
            t0 = time.time()
            bench = {s: [] for s in bench_svcs}
            while time.time() - t0 < secs:
                for s in bench_svcs:
                    b = st.json_out(s, "python3 -c " + shlex.quote(
                        "import time, json\nt=time.perf_counter(); n=0\nwhile time.perf_counter()-t<1.0: n+=1\n"
                        "print(json.dumps({'n_per_s': n}))"), timeout=60)
                    if "n_per_s" in b:
                        bench[s].append(b["n_per_s"])
            t1 = time.time()
            u1 = {s: st.cpu_usec(s) for s in all_svcs}
            p1 = {s: st.cpu_stall_usec(s) for s in all_svcs}
            cores = {s: round((u1[s] - u0[s]) / 1e6 / (t1 - t0), 3) for s in all_svcs
                     if u0.get(s) is not None and u1.get(s) is not None}
            stall = {s: round((p1[s] - p0[s]) / 1e6 / (t1 - t0), 4) for s in all_svcs
                     if p0.get(s) is not None and p1.get(s) is not None}
            med = lambda v: sorted(v)[len(v) // 2] if v else None
            return {"t0": t0, "t1": t1, "cores": cores, "stall": stall, "bench": {s: med(v) for s, v in bench.items()}}

        def fin_lag():
            try:
                return (json.loads(st.read("sim", "/data/final.json") or "{}").get("sim_lag")) or {}
            except ValueError:
                return {}

        lag0 = fin_lag()
        base = window(self.a.pool_window)
        lag1 = fin_lag()
        busy = ("echo $$ > /tmp/pilot_busy.pid; for i in $(seq 1 12); do timeout 90 sh -c 'while :; do :; done' & done; "
                "wait")
        st.exec(self.svc[seat], busy, detach=True)
        t_busy = time.time()
        time.sleep(5)
        stress = window(self.a.pool_window * 2)
        lag2 = fin_lag()
        # the memory hog in seat A, bounded by the cap + 2 GiB and 90 s
        mem_cap = self.mem_cap(group_a)
        limit_gib = (mem_cap or 16 << 30) / (1 << 30) + 2
        ev0 = {s: st.mem_events(s).get("oom_kill", 0) for s in all_svcs}
        hog = self.out / "pilot_memhog.py"
        hog.write_text(MEM_HOG)
        st.cp_in(hog, self.svc[seat], "/tmp/pilot_memhog.py")
        t = time.time()
        r = st.exec(self.svc[seat], f"timeout 90 python3 /tmp/pilot_memhog.py {limit_gib:.1f}; echo rc=$?", timeout=150)
        hog_s = time.time() - t
        rc = re.findall(r"rc=(\d+)", r.stdout)
        peak = st.read(self.svc[seat], "/sys/fs/cgroup/memory.peak")
        ev1 = {s: st.mem_events(s).get("oom_kill", 0) for s in all_svcs}
        alive = {s: st.running(s) for s in all_svcs}
        # wait for the busy loops to end (bounded by their timeout 90)
        time.sleep(max(0.0, 92 - (time.time() - t_busy)))
        probe = self.probe_rows()
        rate = {k: self.step_rate(probe, w["t0"], w["t1"]) for k, w in (("base", base), ("stress", stress))}
        live = {k: any(w["t0"] <= r["t"] <= w["t1"] and not r.get("done") and r.get("phase") not in (None, "over")
                       for r in probe) for k, w in (("base", base), ("stress", stress))}
        a_cores = {k: round(sum(w["cores"].get(s, 0) for s in group_a), 3) for k, w in (("base", base),
                                                                                      ("stress", stress))}
        # isolation: the sim's step rate (realtime) and the CPU stall share (PSI: the fraction of wall time some task
        # of the container waited for a CPU) of the sim and the other seats' containers. The 1 s loop benchmarks in
        # the sim and the other seats are reported only: they also move with the host's all-core clock (12 more busy
        # threads lower every core's turbo frequency) and the sim's own load (an opponent's planning)
        chg, info = {}, {}
        for s in bench_svcs:
            b0, b1 = base["bench"].get(s), stress["bench"].get(s)
            v = None if not b0 or not b1 else round(b1 / b0 - 1, 4)
            info[f"bench_{s}"] = v
        if rate["base"] and rate["stress"]:
            chg["sim_step_rate"] = round(rate["stress"] / rate["base"] - 1, 4)
        stall_up = {s: round(stress["stall"][s] - base["stall"][s], 4) for s in all_svcs if s not in group_a
                    and s in stress["stall"] and s in base["stall"]}
        cpu_ok = a_cores["stress"] <= cap * 1.05
        # the spec's measure for the sim is its step lateness (the step rate, realtime); its PSI stall only decides
        # where there is no step clock (turn-based). On a shared host a cpuset is not exclusive: A's saturated CPUs push
        # unpinned host load onto the others' CPUs, which shows in the sim's stall share (reported).
        crit = {k: v for k, v in stall_up.items() if k != "sim" or "sim_step_rate" not in chg}
        iso_ok = all(v is not None and abs(v) < 0.05 for v in chg.values()) and all(v < 0.05 for v in crit.values())
        warn = "sim CPU stall share +%.1f %% (step rate unchanged): host load moved onto the sim's CPUs; " % (
            100 * stall_up["sim"]) if stall_up.get("sim", 0) >= 0.05 and "sim" not in crit else ""
        oom_a = sum(ev1.get(s, 0) - ev0.get(s, 0) for s in group_a)
        oom_other = {s: ev1.get(s, 0) - ev0.get(s, 0) for s in all_svcs if s not in group_a
                     and ev1.get(s, 0) != ev0.get(s, 0)}
        mem_ok = (oom_a > 0 or (rc and rc[-1] == "137")) and not oom_other and \
            all(v["running"] for s, v in alive.items())
        self.pool_row = row("pool", cpu_ok and iso_ok and mem_ok, {
            "group_A": group_a, "others": others, "cap_cores": cap, "cap_source": src,
            "match_live": live, "A_cores": a_cores, "cores_by_service": {"base": base["cores"], "stress": stress["cores"]},
            "change": chg, "stall_share_increase": stall_up, "info_change": info,
            "stall_share": {"base": base["stall"], "stress": stress["stall"]}, "bench_n_per_s": {"base": base["bench"], "stress": stress["bench"]},
            "sim_step_rate_per_s": rate, "sim_lag_before_base": lag0, "sim_lag_after_base": lag1,
            "sim_lag_after_stress": lag2, "mem_cap_bytes": mem_cap, "hog_limit_gib": round(limit_gib, 1),
            "hog_rc": rc[-1] if rc else None, "hog_s": round(hog_s, 1), "hog_tail": r.stdout.strip()[-200:],
            "A_memory_peak": (peak or "").strip() or None, "oom_kill_A": oom_a, "oom_kill_others": oom_other,
            "alive_after": alive},
            warn + ("" if all(live.values()) else "the match was not running during a window (isolation measured on an idle "
             "sim); ") + f"cpu {'ok' if cpu_ok else 'over cap'}; isolation {'ok' if iso_ok else '>= 5 % change'}; "
            f"memory {'ok' if mem_ok else 'cap not hit in A only'}")

    def pool_cap(self, group) -> tuple[float, str]:
        svcs = self.stack.services
        sets = {svcs[s].get("cpuset") for s in group if svcs[s].get("cpuset")}
        if len(sets) == 1 and all(svcs[s].get("cpuset") for s in group):
            return float(cpuset_count(next(iter(sets)))), f"shared cpuset {next(iter(sets))}"
        parents = {svcs[s].get("cgroup_parent") for s in group}
        if len(parents) == 1 and None not in parents:
            return float(self.a.pool_cores), f"cgroup_parent {next(iter(parents))} (cap from --pool-cores)"
        tot = sum(float(svcs[s].get("cpus") or 0) for s in group)
        return tot, "sum of the group's cpus (no shared pool in the compose file)"

    def mem_cap(self, group) -> int | None:
        svcs = self.stack.services
        v = [mem_bytes(svcs[s].get("mem_limit")) for s in group]
        return v[0] if v and v[0] else None

    @staticmethod
    def step_rate(probe, t0, t1) -> float | None:
        """Steps per wall second while the world ran (consecutive probe samples both running, < 2 s apart)."""
        pts = [r for r in probe if t0 <= r["t"] <= t1 and r.get("step") is not None]
        dk = dt = 0.0
        for a, b in zip(pts, pts[1:]):
            if a.get("world") == b.get("world") == "running" and 0 < b["t"] - a["t"] < 2 and b["step"] >= a["step"]:
                dk += b["step"] - a["step"]
                dt += b["t"] - a["t"]
        return round(dk / dt, 3) if dt > 2 else None

    # -- deploy
    def swap(self):
        st, seat = self.stack, self.seats[0]
        svc = self.svc[seat]
        old = self.prog_pid(seat)
        probe = self.probe_rows()
        self.k_swap = next((r["step"] for r in reversed(probe) if r.get("step") is not None), None)
        self.t_swap = time.time()
        stamp = int(self.t_swap)
        edit = (f"printf '\\n# pilot-check v2 {stamp}\\n' >> /app/output/prog/pilot_play.py && "
                f"echo 'pilot-check v2 {stamp}' > /app/output/prog/PILOT_V2.txt")
        for m in self.a.swap.split(","):
            if m.startswith("onboard:"):
                rel = m.split(":", 1)[1]
                edit += f" && printf '\\n# pilot-check v2 {stamp}\\n' >> /app/output/{shlex.quote(rel)}"
        st.exec(svc, edit, timeout=60)
        if old:
            st.exec(svc, f"kill {old}; for i in $(seq 1 50); do kill -0 {old} 2>/dev/null || break; sleep 0.1; done",
                    timeout=60)
        self.launch(seat, v2=True)
        self.old_pid = old
        self.new_pid = None
        for _ in range(30):
            p = self.prog_pid(seat)
            if p and p != old:
                self.new_pid = p
                break
            time.sleep(0.5)
        log(f"swapped seat {seat}'s program: pid {old} -> {self.new_pid} at step {self.k_swap}")

    def deploy_check(self) -> dict:
        if not hasattr(self, "t_swap"):
            return row("deploy", False, {}, "no swap happened")
        fin = self.final or {}
        seat = self.seats[0]
        calls = jsonl(self.out / f"seat_{seat}" / "output" / "pilot_calls.jsonl")
        after = [c for c in calls if c["t0"] > self.t_swap and c["ep"] == "act"]
        old_after = [c for c in after if str(c.get("pid")) == str(self.old_pid)]
        n = {"k_swap": self.k_swap, "old_pid": self.old_pid, "new_pid": self.new_pid,
             "acts_after_swap_client": len(after), "acts_after_swap_from_old_pid_client": len(old_after),
             "final_reason": fin.get("reason")}
        if "deploys" not in fin:
            return row("deploy", None, n, "not available: final.json has no deploys[] (D3, pilot-d2d3, not merged)")
        dep = [d for d in fin.get("deploys") or [] if d.get("seat") == seat]
        n["deploys_A"] = dep
        shas = [d.get("program_sha") for d in dep]
        if len(set(shas)) < 2:
            return row("deploy", False, n, "deploys[] does not hold two program hashes for seat " + seat)
        new = [d for d in dep if d.get("program_sha") != shas[0] and d.get("source", "client") == "client"] or \
            [d for d in dep if d.get("program_sha") != shas[0]]
        new = new[-1]
        eff = new.get("effect_k")
        pid_ok = str((new.get("proc") or {}).get("pid")) == str(self.new_pid) if new.get("proc") else None
        n["new_row"] = {k: new.get(k) for k in ("n", "program_sha", "first_k", "effect_k", "acts", "source")}
        n["new_row_pid_is_v2"] = pid_ok
        old_rows = [d for d in dep if d.get("program_sha") == shas[0] and d.get("source", "client") == "client"]
        k_ref = self.k_swap if self.k_swap is not None else max((d.get("last_k") or 0 for d in old_rows), default=None)
        n["k_ref"] = k_ref
        ok = eff is not None and k_ref is not None and eff > k_ref and not old_after and pid_ok is not False
        # the server's side (episode.jsonl act_received rows carry `deploy` = the version's n): every act of seat A that
        # arrived after the new version's first act comes from it
        ep = jsonl(self.out / "data" / "episode.jsonl")
        rec = [r for r in ep if r.get("ev") == "act_received" and r.get("seat") == seat and "deploy" in r
               and isinstance(r.get("k"), int) and r["k"] >= (new.get("first_k") or 0)]
        if rec:
            stale = [r for r in rec if r.get("deploy") != new.get("n")]
            n["acts_after_new_first_k"] = len(rec)
            n["acts_after_new_first_k_other_version"] = len(stale)
            ok = ok and not stale
        else:
            n["acts_after_new_first_k"] = "no act_received rows with `deploy` in episode.jsonl; checked on the client side"
        onboard = [d for d in dep if d.get("source") == "onboard"]
        if onboard:
            n["onboard_rows"] = [{k: d.get(k) for k in ("n", "program_sha", "first_k", "effect_k", "acts")}
                                 for d in onboard]
        return row("deploy", ok, n, f"new hash {str(new.get('program_sha'))[:12]} effect_k {eff} vs swap step "
                                    f"{k_ref} ({'probe' if self.k_swap is not None else 'old version last_k'})")

    # -- the start barrier (its own stack: RO_T0 = barrier)
    def run_barrier(self):
        """Seat A opens its session; 5 s later its `start` must be refused (409); `barrier_gap` s after A the last
        seat opens its session; both return at t0 = the last arrival. Then each seat's status, the session end, the
        records. No request of any seat before its session: the sim's readiness is read inside the sim."""
        st = self.stack
        st.prepare()
        self.rows.append(st.limits_row())
        st.up()
        helper = self.out / "pilot_seat.py"
        helper.write_text(SEAT_PY)
        for seat in self.seats:
            st.cp_in(helper, self.svc[seat], "/tmp/pilot_seat.py")
        t = time.time()
        while time.time() - t < 300 and st.exec("sim", "test -f /data/server.pid", timeout=30).returncode != 0:
            time.sleep(1)
        time.sleep(3)                                  # the HTTP server listens just after the pid file
        gap = float(self.a.barrier_gap)
        b = {"t_session": {}, "early_start": None}
        for i, seat in enumerate(self.seats):
            if i:
                time.sleep(max(0.0, gap - 5.0) if i == 1 else gap)
            b["t_session"][seat] = time.time()
            st.exec(self.svc[seat], "python3 /tmp/pilot_seat.py session 900 > /tmp/pilot_session.json 2>&1", detach=True)
            if i == 0 and len(self.seats) > 1:         # before the last seat's session: start is refused
                time.sleep(5.0)
                b["early_start"] = self.seat_py(seat, "start", timeout=120)
        got, t = {}, time.time()
        while time.time() - t < 960 and len(got) < len(self.seats):
            for seat in self.seats:
                txt = st.read(self.svc[seat], "/tmp/pilot_session.json")
                if seat not in got and txt and txt.strip().startswith("{"):
                    got[seat] = json.loads(txt.strip().splitlines()[-1])
            time.sleep(0.5)
        b["sessions"] = got
        b["status"] = {seat: self.seat_py(seat, "status", timeout=120) for seat in self.seats}
        self.barrier_data = b
        self.end_match()

    def barrier_check(self) -> dict:
        b = getattr(self, "barrier_data", None)
        if not b:
            return row("barrier", False, {}, "the barrier stack did not run")
        fin = self.final or {}
        ses = b.get("sessions") or {}
        t0s = {s: v.get("t0") for s, v in ses.items()}
        last = max(b["t_session"].values())
        ft0 = fin.get("t0") or {}
        prep = (json.loads((self.task.env_dir / "sim" / "taskspec.json").read_text()).get("timing") or {}).get("prepare_s") \
            if (self.task.env_dir / "sim" / "taskspec.json").is_file() else None
        n = {"t_session": b["t_session"], "sessions": ses, "early_start": b.get("early_start"), "final_t0": ft0}
        same = len(set(t0s.values())) == 1 and None not in t0s.values() and len(t0s) == len(self.seats)
        t0 = next(iter(t0s.values()), None) if same else None
        n["t0_minus_last_session_s"] = None if t0 is None else round(t0 - last, 3)
        released = {s: round(v["t_reply"] - t0, 3) for s, v in ses.items() if t0 is not None and v.get("t_reply")}
        n["released_after_t0_s"] = released
        arr = ft0.get("arrivals") or {}
        n["arrival_vs_session_s"] = {s: round(arr[s] - b["t_session"][s], 3) for s in arr if s in b["t_session"]}
        left = {}                                      # the session reply's deadlines (from t0 on)
        for s, v in ses.items():
            dl = (v or {}).get("deadlines") or {}
            if prep is not None and t0 is not None and dl.get("prepare_left_s") is not None and v.get("t_reply"):
                left[s] = round(dl["prepare_left_s"] - (prep - (v["t_reply"] - t0)), 2)
        n["prepare_left_error_s"] = left
        ep = jsonl(self.out / "data" / "episode.jsonl")
        n["t0_rows"] = [{k: r.get(k) for k in ("epoch", "source", "arrivals")} for r in ep if r.get("ev") == "t0"]
        early = b.get("early_start")
        ok = (same and abs(t0 - last) <= 1.5 and all(x <= 1.5 for x in released.values())
              and ft0.get("source") == "barrier" and ft0.get("epoch") is not None and abs(ft0["epoch"] - t0) <= 0.01
              and all(abs(x) <= 1.5 for x in n["arrival_vs_session_s"].values()) and len(arr) == len(self.seats)
              and (early is None or early.get("http") == 409)
              and all(abs(x) <= 2.0 for x in left.values()) and bool(left) and bool(n["t0_rows"]))
        return row("barrier", ok, n, f"sessions {self.a.barrier_gap:g} s apart; t0 - last session "
                                     f"{n['t0_minus_last_session_s']} s; early start {early and early.get('http')}")

    # -- the synthetic programs (rate, idempotency; their own stack, no reference program)
    def run_synth(self):
        st = self.stack
        st.prepare()
        self.rows.append(st.limits_row())
        st.up()
        helper = self.out / "pilot_seat.py"
        helper.write_text(SEAT_PY)
        for seat in self.seats:
            st.cp_in(helper, self.svc[seat], "/tmp/pilot_seat.py")
        spec = self.seat_py(self.seats[0], "spec 240", timeout=300)
        if not spec.get("ok"):
            raise RuntimeError(f"the match service did not answer: {spec}")
        conf = self.case
        for seat in self.seats[1:]:                     # the other seats start and answer their reviews
            st.exec(self.svc[seat], "python3 /tmp/pilot_seat.py idle 7200 > /tmp/pilot_idle.json 2>&1", detach=True)
        if "rate" in self.checks:
            rc = conf.get("rate") or {}
            secs = float(rc.get("seconds", 60)) * len(rc.get("modes") or ["separate"])
            self.rate_data = self.seat_py(self.seats[0], "rate " + shlex.quote(json.dumps(rc)), timeout=secs + 900)
        if "idempotency" in self.checks:
            ic = conf.get("idempotency") or {"act": (conf.get("rate") or {}).get("act", {"type": "noop"})}
            self.idem_data = self.seat_py(self.seats[0], "idem " + shlex.quote(json.dumps(ic)), timeout=900)
        self.end_match()

    def rate_check(self) -> dict:
        r = getattr(self, "rate_data", None)
        if not r or "modes" not in r:
            return row("rate", False, {"program": r}, "the rate program did not report")
        fin = self.final or {}
        rx = (fin.get("reaction") or {}).get(self.seats[0]) if isinstance(fin.get("reaction"), dict) else None
        n = {**r, "final_reaction": rx, "slowdown": self.a.env_over.get("RCB_SLOWDOWN") or "task default"}
        modes = r["modes"]
        ok = bool(modes) and all(m["n429"] == 0 and m["measured"] > 0 and (m["within_share"] or 0) >= 0.99
                                 for m in modes.values())
        return row("rate", ok, n, "; ".join(f"{k}: {m['requests_per_s']} acts/s, 429 x{m['n429']}, within "
                                            f"{m['within_share']}" for k, m in modes.items()))

    def idempotency_check(self) -> dict:
        r = getattr(self, "idem_data", None)
        if not r or "seq" not in r:
            return row("idempotency", False, {"program": r}, "the idempotency program did not report")
        ep = jsonl(self.out / "data" / "episode.jsonl")
        n = {"replies": r}
        ok = True
        for key in ("seq", "par"):
            rid = r[key]["id"]
            rec = sum(1 for x in ep if x.get("ev") == "act_received" and x.get("request_id") == rid)
            dup = sum(1 for x in ep if x.get("ev") == "act_duplicate" and x.get("request_id") == rid)
            n[f"{key}_act_received"], n[f"{key}_act_duplicate"] = rec, dup
            replies = [r[key]["first"], r[key]["second"]] if key == "seq" else r[key]["replies"]
            ok = ok and rec == 1 and dup >= 1 and all(x["http"] == 200 for x in replies) and \
                sum(1 for x in replies if x.get("duplicate")) == 1 and len({x.get("took_effect") for x in replies}) == 1
        return row("idempotency", ok, n, "one act_received and its act_duplicate per request_id, in a row and at once")

    # -- the TaskSpec / final.json / verdict / MatchRun fields
    TASKSPEC_FIELDS = ("schema", "id", "variant_of", "arm", "sport", "revision", "core", "generator", "track", "format",
                       "seats", "sides", "level", "protocol", "resource", "timing", "options", "practice", "seed_cell")
    FINAL_FIELDS = ("schema", "taskspec", "t0", "limits", "seat_status", "side_outcome")
    VERDICT_FIELDS = ("status", "valid_trial", "failure", "taskspec_sha256", "overrides")
    REWARD_FLAGS = ("failure_agent", "failure_infrastructure", "failure_external", "void", "t0_barrier",
                    "technical_failure", "valid_trial")
    MATCHRUN_FIELDS = ("schema", "id", "taskspec", "agents", "sides", "first", "seed", "host", "pool", "harbor", "t0",
                       "rerun_of", "rerun_reason", "result", "failure", "files")

    def manifest_check(self) -> dict:
        n, bad = {}, []
        f = self.task.env_dir / "sim" / "taskspec.json"
        if not f.is_file():
            return row("manifest", False, {}, "the task has no environment/sim/taskspec.json")
        raw = f.read_bytes()
        spec = json.loads(raw)
        sha = hashlib.sha256(raw).hexdigest()
        bad += [f"taskspec.json lacks {k}" for k in self.TASKSPEC_FIELDS if k not in spec]
        tests = self.task.path / "tests" / "taskspec.json"
        if not tests.is_file() or tests.read_bytes() != raw:
            bad.append("tests/taskspec.json is not the same file")
        meta = tomllib.loads((self.task.path / "task.toml").read_text()).get("metadata", {}).get("taskspec") or {}
        if meta.get("sha256") != sha:
            bad.append("task.toml [metadata.taskspec] sha256 is not the file's")
        fin = self.final or {}
        bad += [f"final.json lacks {k}" for k in self.FINAL_FIELDS if k not in fin]
        if (fin.get("taskspec") or {}).get("sha256") != sha:
            bad.append(f"final.json taskspec.sha256 {(fin.get('taskspec') or {}).get('sha256')} != the file's {sha}")
        if fin.get("schema") != "ro-final/1":
            bad.append(f"final.json schema {fin.get('schema')!r}")
        ver = load_json(self.out / "verifier" / "verdict.json")
        rew = load_json(self.out / "verifier" / "reward.json")
        n["grade_rc"] = getattr(self, "grade_rc", None)
        if ver is None or rew is None:
            bad.append("the verifier wrote no verdict.json / reward.json")
        else:
            bad += [f"verdict.json lacks {k}" for k in self.VERDICT_FIELDS if k not in ver]
            bad += [f"verdict.json failure lacks {k}" for k in ("class", "reason", "evidence")
                    if k not in (ver.get("failure") or {})]
            if ver.get("taskspec_sha256") != sha:
                bad.append("verdict.json taskspec_sha256 is not the file's")
            bad += [f"reward.json lacks {k}" for k in self.REWARD_FLAGS if k not in rew]
            bad += [f"reward.json {k} is not a number" for k, v in rew.items() if not isinstance(v, (int, float))]
            n["verdict"] = ver
        job = self.out / "manifest_job"                 # the MatchRun of this match, as a run script writes it
        trial = job / f"{self.task.path.name[:32]}__conformance"
        (trial / "verifier").mkdir(parents=True, exist_ok=True)
        for src, dst in ((self.out / "data" / "final.json", "final.json"), (self.out / "data" / "episode.jsonl",
                                                                             "episode.jsonl"),
                         (self.out / "verifier" / "reward.json", "reward.json"),
                         (self.out / "verifier" / "verdict.json", "verdict.json")):
            if src.is_file():
                shutil.copy2(src, trial / "verifier" / dst)
        (trial / "trial.log").write_text("conformance: no Harbor\n")
        cmd = [sys.executable, str(REPO / "scripts" / "olympiad" / "matchrun.py"), "--job-dir", str(job), "--task",
               str(self.task.path), "--no-harbor", *[x for s in self.seats for x in ("--seat", f"{s}=oracle")]]
        r = sh(cmd, timeout=120)
        mr = load_json(trial / "matchrun.json")
        if mr is None:
            bad.append(f"matchrun.py wrote nothing: {(r.stderr or r.stdout)[-300:]}")
        else:
            bad += [f"matchrun.json lacks {k}" for k in self.MATCHRUN_FIELDS if k not in mr]
            if (mr.get("taskspec") or {}).get("sha256") != sha:
                bad.append("matchrun.json taskspec.sha256 is not the file's")
            n["matchrun"] = {k: mr.get(k) for k in ("id", "result", "failure", "t0", "seed")}
        n["taskspec_sha256"] = sha
        return row("manifest", not bad, n, "; ".join(bad)[:600] or "TaskSpec, final.json, verdict, MatchRun complete")

    # -- drill and golden (no stack)
    def drill(self) -> dict:
        name = self.a.drill
        if not name:
            return na("drill", "no drill named for this pilot (--drill NAME)")
        snap = Path(self.a.snapshot) if self.a.snapshot else self.out / f"seat_{self.seats[0]}" / "output"
        entry = shlex.split(self.a.prog or "oracle_play.py")
        if not (snap / "prog" / entry[0]).exists():
            snap = self.out / "drill_prog"
            if snap.exists():
                shutil.rmtree(snap)
            shutil.copytree(self.task.solution, snap / "prog")
        out = self.out / "drill"
        dtask = self.task.path
        if self.a.drill_task:                 # a sibling task the drill runs in (e.g. the format-match task of a duel)
            dtask = Path(self.a.drill_task)
            if not dtask.is_dir():
                gen = self.out / "drill_task"
                r = sh([sys.executable, str(REPO / "tools" / "generate.py"), "--out", str(gen), "--task",
                        self.a.drill_task, self.task.sport], timeout=600)
                if r.returncode != 0:
                    return row("drill", False, {}, f"generating {self.a.drill_task} failed: {r.stderr[-400:]}")
                dtask = gen / self.a.drill_task
        cmd = [sys.executable, str(REPO / "tools" / "offline_eval.py"), "--task", str(dtask), "--snapshot",
               str(snap), "--cmd", "python3 " + shlex.join(entry), "--cwd", "/app/output/prog", "--seeds",
               str(self.a.drill_seed), "--drill", name, "--out", str(out), "--timeout-s", str(self.a.drill_timeout)]
        if self.a.drill_n:
            cmd += ["--drill-n", str(self.a.drill_n)]
        if self.a.drill_cases:
            cmd += ["--drill-cases", self.a.drill_cases]
        log("drill:", " ".join(cmd[1:]))
        t = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=self.a.drill_timeout + 1200,
                           env={**minimal_env(), "PYTHONUNBUFFERED": "1"})
        (self.out / "drill.log").write_text(r.stdout + r.stderr)
        m = out / "metrics.json"
        if not m.exists():
            tail = (r.stderr or r.stdout)[-500:]
            if re.search(r"drill|unknown|RCB_DRILL", tail, re.I):
                return row("drill", None, {"rc": r.returncode}, f"not available / failed: {tail}")
            return row("drill", False, {"rc": r.returncode}, tail)
        met = json.loads(m.read_text())
        pooled = met.get("pooled", {})
        summ = (pooled.get("drill") or {})
        ok = r.returncode == 0 and any(v for v in summ.values())
        return row("drill", ok, {"drill": name, "task": dtask.name, "snapshot": str(snap), "summary": summ,
                                 "valid": pooled.get("valid"), "matches": pooled.get("matches"),
                                 "wall_s": round(time.time() - t, 1)},
                   "summary per seed (compare with the pilot's reference numbers)")

    def golden(self) -> dict:
        import golden as g
        orig = docker_limits.args

        def args(sport=None, pids=None, memory=None):        # every docker run with a cpu cap too (machine rule)
            out = orig(sport, pids, memory)
            return out if "--cpus" in out else out + ["--cpus", str(self.a.golden_cpus)]
        docker_limits.args = args
        t = time.time()
        try:
            res = g.replay(self.task.sport)
        finally:
            docker_limits.args = orig
        bad = [{"case": r["case"], "diff": r.get("diff"), "error": r.get("error")} for r in res if not r["ok"]]
        return row("golden", bool(res) and not bad, {"cases": len(res), "identical": len(res) - len(bad),
                                                     "differing": bad, "wall_s": round(time.time() - t, 1)},
                   "" if res else "no golden cases")

    # -- the whole run
    def main(self) -> list[dict]:
        groups = []                                     # (name, runner, extra compose variables, its checks)
        if set(self.checks) & BARRIER_CHECKS:
            groups.append(("barrier", self.run_barrier, {}, BARRIER_CHECKS))
        if set(self.checks) & SYNTH_CHECKS:
            groups.append(("synthetic", self.run_synth, {"RO_T0": "service_start"}, SYNTH_CHECKS))
        if set(self.checks) & STACK_CHECKS:
            groups.append(("programs", self.run_stack, {"RO_T0": "service_start"}, STACK_CHECKS))
        root = self.out
        for gname, runner, extra, gchecks in groups:
            self.out = root / gname if len(groups) > 1 else root
            self.out.mkdir(parents=True, exist_ok=True)
            self.final = None
            env = {"RCB_PLAYER_MODE": "oracle", "RCB_RENDER_VIDEO": "0", "RCB_BROADCAST": "0",
                   **{f"PLAYER_MODE_{s}": "oracle" for s in self.seats}, **extra, **self.a.env_over}
            try:
                self.stack = Stack(self.task, self.out, env, keep=self.a.keep)
            except RuntimeError as e:
                self.rows.append(row("stack", False, {"stack": gname}, str(e)))
                continue

            def stop(signum, _frame):          # SIGINT / SIGTERM / SIGHUP: the stack goes down, the rows are written
                raise Interrupted(signal.Signals(signum).name)
            old = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
            try:
                runner()
            except Exception as e:   # noqa: BLE001  (the stack goes down, the error becomes a row)
                log(f"{gname} stack run failed:", repr(e))
                self.rows.append(row("stack", False, {"stack": gname}, f"{type(e).__name__}: {str(e)[-800:]}"))
                self.interrupted = isinstance(e, Interrupted)
                try:
                    self.collect()
                except Exception:   # noqa: BLE001
                    pass
            finally:
                for s, h in old.items():
                    signal.signal(s, signal.SIG_IGN)
                self.stack.down()
                for s, h in old.items():
                    signal.signal(s, h)
            for name, fn in (("barrier", self.barrier_check), ("rate", self.rate_check),
                             ("idempotency", self.idempotency_check), ("ready", self.ready_check),
                             ("deploy", self.deploy_check), ("manifest", self.manifest_check)):
                if name in self.checks and name in gchecks:
                    self.rows.append(self.safe(fn, name))
            if "pool" in self.checks and "pool" in gchecks:
                self.rows.append(getattr(self, "pool_row", None) or row("pool", False, {}, "the pool test did not run"))
            if getattr(self, "interrupted", False):
                break
        self.out = root
        if getattr(self, "interrupted", False):
            return self.rows
        if "drill" in self.checks:
            self.rows.append(self.safe(self.drill, "drill"))
        if "golden" in self.checks:
            self.rows.append(self.safe(self.golden, "golden"))
        if "numeric" in self.checks:
            self.rows.append(self.safe(self.numeric, "numeric"))
        return self.rows

    def numeric(self) -> dict:
        """R2's numeric consistency tests of the fully open practice (tools/practice_check.py --numeric)."""
        sb = [p for p in (self.task.env_dir / "practice_sandbox", self.task.env_dir / "seat" / "practice_sandbox")
              if p.is_dir()]
        if not sb:
            return na("numeric", "no practice sandbox (practice.package api)")
        t = time.time()
        r = sh([sys.executable, str(REPO / "tools" / "practice_check.py"), str(self.task.path), "--numeric",
                "--build-seat"], timeout=7200)
        (self.out / "numeric.log").write_text(r.stdout + r.stderr)
        try:
            rep = json.loads(r.stdout[r.stdout.index("{"):])
        except ValueError:
            rep = {"tail": (r.stderr or r.stdout)[-600:]}
        return row("numeric", r.returncode == 0, {"report": rep, "wall_s": round(time.time() - t, 1)},
                   "seat vs sandbox within 1e-9; sandbox vs full code: the same state hash")

    def safe(self, f, name):
        try:
            return f()
        except Exception as e:   # noqa: BLE001
            return row(name, False, {}, f"check crashed: {type(e).__name__}: {e}")


# ------------------------------------------------------------------ output
def markdown(meta: dict, rows: list[dict]) -> str:
    mark = {True: "PASS", False: "FAIL", None: "n/a"}
    out = [f"# conformance {meta.get('case') or ''} {meta['task']}", "",
           f"{meta['started']} on {meta['host']}, branch {meta.get('branch')} {meta.get('commit')}, "
           f"checks {','.join(meta['checks'])}", "", "| check | result | key numbers | note |", "|---|---|---|---|"]
    for r in rows:
        nums = json.dumps(brief(r), ensure_ascii=False)
        out.append(f"| {r['check']} | {mark[r['pass']]} | {nums[:400].replace('|', '/')} | "
                   f"{r['note'][:300].replace('|', '/')} |")
    return "\n".join(out) + "\n"


def brief(r: dict) -> dict:
    n = r["numbers"]
    keys = {"limits": [], "obs": ["now_leak", "now_missing", "obs_keys", "images", "set_reply_extra"],
            "ready": ["start_s", "resume_after_last_start_s", "review_ready_s", "resume_after_last_ready_s"],
            "deploy": ["k_swap", "acts_after_swap_from_old_pid_client"],
            "pool": ["cap_cores", "A_cores", "change", "stall_share_increase", "hog_rc", "oom_kill_A", "oom_kill_others"],
            "drill": ["drill", "summary"], "golden": ["cases", "identical", "differing"],
            "barrier": ["t0_minus_last_session_s", "released_after_t0_s", "prepare_left_error_s"],
            "rate": ["limits", "period_s", "D"], "idempotency": ["seq_act_received", "seq_act_duplicate",
                                                                   "par_act_received", "par_act_duplicate"],
            "manifest": ["taskspec_sha256", "grade_rc"]}.get(r["check"], list(n)[:4])
    return {k: n[k] for k in keys if k in n}


def git_info() -> dict:
    if os.environ.get("CONFORMANCE_GIT"):          # --remote: the caller's checkout (the copy has no .git)
        b, _, c = os.environ["CONFORMANCE_GIT"].partition(" ")
        return {"branch": b, "commit": c}
    r = sh(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"])
    c = sh(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"])
    return {"branch": r.stdout.strip() or None, "commit": c.stdout.strip() or None}


def resolve_task(a) -> Path:
    if a.task:
        return Path(a.task).resolve()
    p = cases()[a.case]
    t = p["task"]
    if "/" in t:                          # a directory relative to the repo (the soccer pilot's own generator)
        d = (REPO / t)
        cands = [x for x in sorted(d.glob("*")) if (x / "task.toml").exists()] if d.is_dir() else []
        cands = [x for x in cands if x.name.endswith("-cpu")] or cands     # soccer v5: the CPU tier by default
        if len(cands) == 1:
            return cands[0]
        raise SystemExit(f"{a.case}: give --task (the case's task directory under {d}: {[c.name for c in cands]})")
    out = REPO / "build" / "conformance"
    r = sh([sys.executable, str(REPO / "tools" / "generate.py"), "--out", str(out), "--task", t, p["sport"]],
           timeout=600, env={**minimal_env()})
    if r.returncode != 0:
        raise SystemExit(f"generate failed: {r.stderr[-800:]}")
    return out / t


def remote(a, argv) -> int:
    """rsync the repo (without .git / tasks / build) and the task to HOST:REMOTE_ROOT, run there, copy OUT back."""
    host = a.remote
    task = resolve_task(a)
    rrepo = f"{REMOTE_ROOT}/{REPO.name}"
    try:
        rel = task.relative_to(REPO)
    except ValueError:
        rel = Path("build/conformance_ext") / task.name
    rtask = f"{rrepo}/{rel}"
    sh(["ssh", "-o", "BatchMode=yes", host, f"mkdir -p {rrepo} {Path(rtask).parent}"], check=True, timeout=60)
    sh(["rsync", "-a", "--delete", "--exclude", ".git", "--exclude", "/tasks/", "--exclude", "/build/",
        "--exclude", "__pycache__", f"{REPO}/", f"{host}:{rrepo}/"], check=True, timeout=1200)
    sh(["rsync", "-a", "--delete", f"{task}/", f"{host}:{rtask}/"], check=True, timeout=1200)
    rout = f"{REMOTE_ROOT}/out/{Path(a.out).name}"
    skip = {"--remote", "--task", "--out", "--snapshot"}
    extra = ""
    if a.snapshot:
        rsnap = f"{REMOTE_ROOT}/snap/{Path(a.out).name}"
        sh(["ssh", "-o", "BatchMode=yes", host, f"mkdir -p {rsnap}"], check=True, timeout=60)
        sh(["rsync", "-a", "--delete", f"{Path(a.snapshot).resolve()}/", f"{host}:{rsnap}/"], check=True, timeout=1200)
        extra = f" --snapshot {rsnap}"
    rest, it = [], iter(argv)
    for x in it:
        if x in skip:
            next(it, None)
        elif not any(x.startswith(s + "=") for s in skip):
            rest.append(x)
    py = ("PY=$(ls -d ~/.local/share/uv/python/cpython-3.1[1-9]*/bin/python3 2>/dev/null | sort -V | tail -1); "
          "[ -n \"$PY\" ] || PY=python3")
    g = git_info()
    gs = shlex.quote(f"{g['branch']} {g['commit']}")
    pidf = f"{REMOTE_ROOT}/{Path(a.out).name}.pid"
    cmd = (f"{py}; cd {rrepo} && echo $$ > {pidf} && CONFORMANCE_GIT={gs} "
           f"exec $PY tools/conformance.py {' '.join(map(shlex.quote, rest))} --task {rtask} "
           f"--out {rout}{extra}")
    log(f"remote run on {host}: {cmd}")
    proc = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", host, cmd])

    def stop(signum, _frame):            # forward the stop to the remote run (by its PID): it downs its stack
        sh(["ssh", "-o", "BatchMode=yes", host, f"kill -TERM $(cat {pidf})"], timeout=60)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    rc = proc.wait()
    while proc.poll() is None:
        rc = proc.wait()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    sh(["rsync", "-a", f"{host}:{rout}/", f"{a.out}/"], timeout=1200)
    if not (Path(a.out) / "results.md").exists():
        print("no results copied back")
    return rc


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    table = cases()
    ap.add_argument("--case", "--pilot", dest="case", choices=sorted(table),
                    help="a case of tools/conformance.toml (task, sport, its checks and settings)")
    ap.add_argument("--list", action="store_true", help="print the cases and their checks")
    ap.add_argument("--task", help="a generated task directory")
    ap.add_argument("--sport")
    ap.add_argument("--checks", default=None, help="comma-separated (default: the case's checks, else all)")
    ap.add_argument("--barrier-gap", type=float, default=None, help="barrier: seconds between the sessions (20)")
    ap.add_argument("--out")
    ap.add_argument("--env", action="append", default=[], help="K=V: a compose variable (e.g. RCB_SLOWDOWN=5)")
    ap.add_argument("--seed", type=int, default=None, help="the match seed (RCB_SEED / DUEL_SEED)")
    ap.add_argument("--player-seed", type=int, default=0)
    ap.add_argument("--practice-seed", type=int, default=7)
    ap.add_argument("--opponent", default=None, help="practice /new opponent(s), comma-separated (/set with the first)")
    ap.add_argument("--set-body", default=None, help="practice /set body (JSON, without id)")
    ap.add_argument("--set-reply-keys", default="queued,placed,launched",
                    help="keys a /set reply may carry besides ok / now (bookkeeping, not world state)")
    ap.add_argument("--practice-acts", default=None, help="practice /step acts (JSON list; turn-based: one action)")
    ap.add_argument("--start-gap", type=float, default=2.0)
    ap.add_argument("--review-timeout", type=float, default=None)
    ap.add_argument("--pool-window", type=float, default=20)
    ap.add_argument("--pool-cores", type=float, default=6)
    ap.add_argument("--prog", default=None, help="the program's entry + args in the solution (default oracle_play.py)")
    ap.add_argument("--prog-v2", default=None, help="the v2 process's entry + args (default: --prog)")
    ap.add_argument("--copy", action="append", default=None,
                    help="SRC=DST: also copy solution/SRC to DST in every seat before the start (e.g. skill=/app/output/skill)")
    ap.add_argument("--swap", default=None, help="inplace[,onboard:REL] (REL under /app/output)")
    ap.add_argument("--after-swap", type=float, default=30)
    ap.add_argument("--collect-timeout", type=float, default=900)
    ap.add_argument("--drill", default=None)
    ap.add_argument("--drill-n", type=int, default=None)
    ap.add_argument("--drill-cases", default=None, help="offline_eval --drill-cases (e.g. drone trial: 0)")
    ap.add_argument("--drill-seed", type=int, default=121)
    ap.add_argument("--drill-task", default=None, help="drill: a task id (generated here) or task dir to run it in")
    ap.add_argument("--snapshot", help="drill: a seat's /app/output with prog/ (default: this run's seat A, else solution/)")
    ap.add_argument("--drill-timeout", type=float, default=None)
    ap.add_argument("--golden-cpus", type=float, default=4)
    ap.add_argument("--keep", action="store_true", help="leave the stack up (debug)")
    ap.add_argument("--remote", help="run on this host (ssh + rsync), e.g. host-3.example.org")
    a = ap.parse_args(argv)
    if a.list:
        for name, c in sorted(table.items()):
            print(f"{name}  {c['task']}  ({c['sport']}): {', '.join(c.get('checks') or ALL_CHECKS)}")
        return 0
    if not a.task and not a.case:
        ap.error("give --case or --task")
    p = table.get(a.case or "", {})
    a.case_conf = p
    a.checks = a.checks or ",".join(p.get("checks") or ALL_CHECKS)
    a.barrier_gap = a.barrier_gap if a.barrier_gap is not None else float(p.get("barrier_gap", 20))
    a.sport = a.sport or p.get("sport")
    if a.drill is None:
        a.drill = p.get("drill")
    a.prog = a.prog or p.get("prog")
    a.opponent = a.opponent or p.get("opponent") or "none"
    a.review_timeout = a.review_timeout or p.get("review_timeout") or 900
    a.drill_timeout = a.drill_timeout or p.get("drill_timeout") or 3600
    a.copy = a.copy if a.copy is not None else list(p.get("copy") or [])
    a.swap = a.swap or p.get("swap") or "inplace"
    a.prog_v2 = a.prog_v2 or p.get("prog_v2")
    if a.drill_task is None:
        a.drill_task = p.get("drill_task")
    a.checks = [c.strip() for c in a.checks.split(",") if c.strip()]
    for c in a.checks:
        if c not in ALL_CHECKS:
            ap.error(f"unknown check {c}")
    a.set_body = json.loads(a.set_body) if a.set_body else p.get("set")
    a.set_reply_keys = [k for k in a.set_reply_keys.split(",") if k]
    a.practice_acts = json.loads(a.practice_acts) if a.practice_acts else p.get("acts")
    a.env_over = dict(kv.split("=", 1) for kv in a.env)
    if a.seed is not None:
        a.env_over.setdefault("RCB_SEED", str(a.seed))
        a.env_over.setdefault("DUEL_SEED", str(a.seed))
    if not a.out:
        a.out = str(REPO / "build" / "conformance_out" / f"{a.case or 'task'}-{time.strftime('%m%d-%H%M%S')}")
    if a.remote:
        return remote(a, argv)
    task = Task(resolve_task(a), a.sport)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = {"case": a.case, "task": task.path.name, "task_dir": str(task.path), "sport": task.sport,
            "seats": task.seats, "checks": a.checks, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "host": os.uname().nodename, **git_info(), "env": a.env_over}
    log(f"{task.path.name} ({task.sport}, seats {task.seats}) checks {a.checks} -> {out}")
    rows = Run(a, task, out).main()
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (out / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1, default=str))
    md = markdown(meta, rows)
    (out / "results.md").write_text(md)
    print(md)
    return 0 if all(r["pass"] is not False for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
