"""The probe of tools/prompt_smoke.py, run inside the sport's image next to the match service: checks that what the
seat instruction states is what the seat gets. Standard library only (python 3.8+). Writes /data/smoke.json.

Environment: SEATS (space-separated), SMOKE_S (how long to watch play), EXPECT (JSON: the values the instruction
states: latency_steps, control_dt_s, slowdown, review_window_s, layer_delay_steps, part_b), SIM_URL.
"""
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, "/seatpkg")
import ro_client  # noqa: E402

SIM = os.environ.get("SIM_URL", "http://127.0.0.1:8000")
SEATS = os.environ["SEATS"].split()
EXP = json.loads(os.environ["EXPECT"])
SMOKE_S = float(os.environ.get("SMOKE_S", "300"))
out = {"checks": {}, "samples": {}, "notes": []}


def check(name, ok, detail=""):
    out["checks"][name] = {"ok": bool(ok), "detail": detail}


def game(seat, *args, timeout=120):
    env = dict(os.environ, SEAT=seat, SIM_URL=SIM, RO_RULES="/rules/RULES.md", HOME="/tmp", PYTHONPATH="/seatpkg")
    t = time.monotonic()
    r = subprocess.run([sys.executable, "/seatpkg/game", *args], env=env, capture_output=True, text=True,
                       timeout=timeout)
    return r, time.monotonic() - t


seat0 = SEATS[0]
# 1. `game rules`: Part A, and Part B for a competition's fixture
r, _ = game(seat0, "rules")
txt = r.stdout
check("rules_part_a", "# Part A: the match rules" in txt, f"{len(txt)} chars")
if EXP.get("part_b"):
    check("rules_part_b", "# Part B: the competition rules" in txt and EXP["part_b"] in txt, EXP["part_b"])
else:
    check("rules_no_part_b", "# Part B" not in txt)
# 2. `game spec` and `game status` answer at once
r, dt = game(seat0, "spec")
check("spec_answers", r.returncode == 0 and len(r.stdout) > 100, f"{dt:.2f} s")
r, dt = game(seat0, "status")
check("status_at_once", r.returncode == 0 and dt < 5.0, f"{dt:.2f} s")
try:
    st0 = json.loads(r.stdout)
except ValueError:
    st0 = {}
check("phase_prepare_before_start", st0.get("phase") in ("prepare", "init"), str(st0.get("phase")))
# 3. `game program start | status | stop` in a session of its own
os.makedirs("/app/output", exist_ok=True)
r, _ = game(seat0, "program", "start", "sleep 300")
r2, _ = game(seat0, "program", "status")
running = '"running": true' in r2.stdout or '"alive": true' in r2.stdout or '"pid"' in r2.stdout
r3, _ = game(seat0, "program", "stop")
r4, _ = game(seat0, "program", "status")
check("program_start_status_stop", r.returncode == 0 and running and r3.returncode == 0,
      (r.stdout + r2.stdout + r3.stdout)[-400:])
out["samples"]["program_status_after_stop"] = r4.stdout[-300:]
# 4. play: the reference player on every seat; seat0's player talks through a proxy that swallows its reviews (a
# program that never reviews), so the first review window runs to its deadline; the probe watches seat0
import threading  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

swallowed = []


class Proxy(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _go(self, method):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        if self.path.rstrip("/").endswith(f"/{seat0}/ready"):
            swallowed.append(time.monotonic())
            data, code = json.dumps({"ok": True, "smoke": "review swallowed"}).encode(), 200
        else:
            req = urllib.request.Request(SIM + self.path, data=body, method=method,
                                         headers={k: v for k, v in self.headers.items()
                                                  if k.lower() not in ("host", "content-length", "connection")})
            try:
                with urllib.request.urlopen(req, timeout=900) as r:
                    data, code = r.read(), r.status
            except urllib.error.HTTPError as e:
                data, code = e.read(), e.code
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._go("GET")

    def do_POST(self):
        self._go("POST")


px = ThreadingHTTPServer(("127.0.0.1", 8099), Proxy)
threading.Thread(target=px.serve_forever, daemon=True).start()
procs = []
for s in SEATS:
    env = dict(os.environ, SEAT=s, SIM_URL="http://127.0.0.1:8099" if s == seat0 else SIM)
    procs.append(subprocess.Popen([sys.executable, "oracle_play.py"], cwd="/solution", env=env,
                                  stdout=open(f"/data/player_{s}.log", "w"), stderr=subprocess.STDOUT))
cl = ro_client.Seat(SIM, seat0, timeout=120)
obs_t, stat_t, phases, review, slow = [], [], [], {}, []
t_end = time.monotonic() + SMOKE_S
last_phase = None
while time.monotonic() < t_end:
    t = time.monotonic()
    st = cl.call("status")
    stat_t.append(time.monotonic() - t)
    ph = st.get("phase")
    if stat_t[-1] > 2.0:                       # a slow status: when (the phase before and after, the step)
        slow.append({"s": round(stat_t[-1], 2), "before": last_phase, "after": ph, "step": st.get("step")})
    if ph != last_phase:
        phases.append([round(time.monotonic(), 2), ph])
        if ph == "review" and "first_left_s" not in review:
            w = cl.call("wait", {"dt": 0.02})
            review["first_left_s"] = (w.get("deadlines") or {}).get("review_left_s")
            review["at"] = time.monotonic()
            t_end = max(t_end, review["at"] + float(EXP.get("review_window_s") or 0) + 30)   # see the window out
        if last_phase == "review" and "at" in review and "duration_s" not in review:
            review["duration_s"] = round(time.monotonic() - review["at"], 1)
        last_phase = ph
    if ph == "over" or st.get("done"):
        break
    if "duration_s" in review and time.monotonic() > review["at"] + review["duration_s"] + 60:
        break                                  # a full review window seen and a minute of play after it
    if ph == "running" and EXP.get("cameras") and len(obs_t) < 8:
        t = time.monotonic()
        o = cl.call("observe", {})
        el = time.monotonic() - t
        ob = o.get("observation") or {}
        if ob:
            obs_t.append({"wall_s": round(el, 3), "latency_steps": ob.get("latency_steps"),
                          "age_steps": (ob.get("delivered_step") or 0) - max([f.get("step", 0) for f in
                                                                               ob.get("frames") or []] or [0])})
    time.sleep(1.0)
for p in procs:
    p.terminate()
out["samples"].update({"observe": obs_t, "status_max_s": round(max(stat_t or [0]), 3), "phases": phases[:20],
                       "review": review})
out["samples"]["slow_status"] = slow
check("status_during_play_at_once", stat_t and max(stat_t) < 5.0,
      f"max {max(stat_t or [0]):.2f} s; calls over 2 s: {slow}")
L = EXP.get("latency_steps") or 0
if EXP.get("cameras") and L:                     # the instruction states a camera latency only when L > 0
    if obs_t:
        want = L * EXP["control_dt_s"] * EXP["slowdown"]
        ok = all(x["latency_steps"] == L for x in obs_t) and \
            all(x["wall_s"] <= want + 2.0 for x in obs_t) and \
            sorted(x["wall_s"] for x in obs_t)[len(obs_t) // 2] >= 0.5 * want - 0.05
        check("observe_returns_after_latency", ok, f"stated: up to {want:.2f} s after the call, {L} steps; got "
              + ", ".join(f"{x['wall_s']}s/{x['latency_steps']}" for x in obs_t))
    else:
        check("observe_returns_after_latency", None, "no observation during play")
if review:
    w = EXP.get("review_window_s")
    left = review.get("first_left_s")
    dur = review.get("duration_s")
    check("review_window", left is not None and w - 5 <= left <= w + 0.5 and dur is not None and
          w - 5 <= dur <= w + 10, f"stated up to {w} s; left at the freeze {left} s; the window (no review sent) "
          f"lasted {dur} s; reviews swallowed {len(swallowed)}")
else:
    out["notes"].append(f"no review window within {SMOKE_S:.0f} s of play")
# 5. act timing from the episode: e - r = L (the action layer's delay; at 0 the next control step)
rows = []
for f in sorted(glob.glob("/data/*.jsonl")):
    with open(f) as fh:
        for line in fh:
            if '"act_received"' in line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
diffs = sorted({int(x["effect_step"]) - int(x["received_step"]) for x in rows
                if x.get("effect_step") is not None and x.get("received_step") is not None})
want = EXP.get("layer_delay_steps", 0)
check("act_effect_step", rows and diffs == [want], f"{len(rows)} acts, effect - received in {diffs}, stated {want}")
json.dump(out, open("/data/smoke.json", "w"), indent=1)
print(json.dumps({k: v["ok"] for k, v in out["checks"].items()}))
