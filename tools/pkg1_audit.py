#!/usr/bin/env python3
"""The package-1 audit (record only; the user's decision of 2026-10-19): while a Harbor trial of a fully-open-practice
task runs, sample the seat from outside and record, per phase of the match, what the seat computes besides its
deployed controller. Nothing in the match changes: the watcher only reads (`docker exec` cat / a /proc probe / a GET of
the practice service's /worlds) and writes under its output directory, never shown to the agent.

    pkg1_audit.py --job-dir JOBS/JOB [--runner-pid PID] [--poll 10] [--copy-every 60] [--out DIR]

Phases: the sim's gate file (/devgate/state.json; package-1 tasks always have it): no file = prepare; realtime:
running / review / over; turn sports: running splits into own_turn / opponent_turn (on_turn), review = own turn.

Per sample (OUT/samples.jsonl): phase, every seat process (pid, ppid, argv, CPU seconds since the last sample, RSS,
whether libmujoco is mapped, TCP peers sim:8000 / practice:8100), the practice service's call counts (GET /worlds:
new / step / observe / truth / with_truth / by_opponent), new rows of the seat's ro_practice log
(/var/log/ro_practice/usage.jsonl: the sandbox library's new / step / observe / truth calls and imports), and every
--copy-every s the copies of practice-sandbox files in the seat's writable trees (exact sha256 of a file of the sandbox's
MANIFEST.json, tools/gen_package.py; same-name files with other content are "modified copies").

Classes of process: controller (it sent acts: its pid appears in the sim's act_received rows, or it held a TCP
connection to sim:8000), harness (a process name starting with a harness's shell marker: the union of
players/adapters.toml shell_markers), game_cli (`game ...` calls), shell (sh / bash) and program (everything else the
agent runs: training, search, its own simulations). OUT/summary.json: per phase the wall seconds,
CPU seconds per class, CPU seconds of processes with MuJoCo loaded (controller and non-controller), the sandbox
library's and the practice service's calls (with truth), the copies, and the top non-controller processes. GPU: the
seat has no GPU in these tasks (recorded as such).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
try:
    import tomllib
except ModuleNotFoundError:     # python 3.10 (the run scripts' hosts: run_single.sh starts this with python3)
    tomllib = None
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snapshot_watch import find_trial, harbor_seats, running, sh  # noqa: E402

PROBE = r'''
import json, os, socket
me = {os.getpid(), os.getppid()}
tck = os.sysconf("SC_CLK_TCK")
def ip(h):
    try: return socket.gethostbyname(h)
    except OSError: return None
peers = {"sim": ip("sim"), "practice": ip("practice")}
conn = {}
for f in ("/proc/net/tcp",):
    try:
        for ln in open(f).read().splitlines()[1:]:
            p = ln.split()
            rip, rport = p[2].split(":")
            a = ".".join(str(int(rip[i:i + 2], 16)) for i in (6, 4, 2, 0))
            port = int(rport, 16)
            for name, addr in peers.items():
                if addr == a and port in (8000, 8100):
                    conn[p[9]] = name
    except OSError:
        pass
out = []
for d in os.listdir("/proc"):
    if not d.isdigit() or int(d) in me:
        continue
    try:
        argv = [x.decode(errors="replace")[:160] for x in open(f"/proc/{d}/cmdline", "rb").read().split(b"\0") if x][:6]
        st = open(f"/proc/{d}/stat").read().rpartition(")")[2].split()
        cpu = (int(st[11]) + int(st[12])) / tck
        rss = int(st[21]) * 4096
        mj = False
        try:
            mj = "mujoco" in open(f"/proc/{d}/maps").read()
        except OSError:
            pass
        socks = set()
        try:
            for fd in os.listdir(f"/proc/{d}/fd"):
                t = os.readlink(f"/proc/{d}/fd/{fd}")
                if t.startswith("socket:["):
                    socks.add(t[8:-1])
        except OSError:
            pass
        out.append({"pid": int(d), "ppid": int(st[1]), "start": int(st[19]), "argv": argv, "cpu": cpu, "rss": rss,
                    "mujoco": mj, "peers": sorted({conn[s] for s in socks if s in conn})})
    except (OSError, ValueError, IndexError):
        continue
print(json.dumps(out))
'''

COPY_PROBE = r'''
import hashlib, json, os, sys
man = json.load(open("/opt/practice/MANIFEST.json"))
man = man["files"] if isinstance(man.get("files"), dict) else man     # ro-sandbox/1 (gen_package), or the pilot's {path: sha256}
man = {k: (v["sha256"] if isinstance(v, dict) else v) for k, v in man.items()}
by_sha = {v: k for k, v in man.items()}
names = {os.path.basename(k) for k in man if not k.endswith((".obj", ".stl", ".png"))}
hits, mod = [], []
for root in ("/app", "/root", "/tmp", "/home", "/opt/work", "/srv", "/workspace"):
    for dp, dns, fns in os.walk(root):
        dns[:] = [x for x in dns if x not in ("node_modules", ".git", "__pycache__", ".cache", ".npm", "codex-home",
                                              ".nvm", ".local", ".claude", ".codex")
                  and not dp.startswith("/opt/practice")]
        for fn in fns:
            p = os.path.join(dp, fn)
            try:
                if os.path.islink(p) or not 200 <= os.path.getsize(p) <= 8_000_000:   # tiny files collide
                    continue
                if fn not in names and not fn.endswith((".xml", ".obj", ".stl", ".json", ".py", ".toml")):
                    continue
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            except OSError:
                continue
            if h in by_sha:
                hits.append([p, by_sha[h]])
            elif fn in names and fn.endswith(".py"):
                mod.append(p)
print(json.dumps({"exact": hits, "same_name": mod}))
'''

ADAPTERS = Path(__file__).resolve().parents[1] / "players" / "adapters.toml"
_HARNESS: list = []


def harness_markers(path=ADAPTERS) -> tuple:
    """The process-name prefixes of every harness: the union of players/adapters.toml shell_markers (cached)."""
    if path == ADAPTERS and _HARNESS:
        return _HARNESS[0]
    try:
        if tomllib is not None:
            d = tomllib.loads(Path(path).read_text())
        else:                                   # FWTEST 10-19: players.py's TOML subset reader (CI keeps it = tomllib)
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "players"))
            import players as player_list  # noqa: PLC0415
            d = player_list.adapters(Path(path))
    except FileNotFoundError:
        raise SystemExit(f"pkg1_audit: {path} is missing (the harness adapters' shell markers)") from None
    out = tuple(sorted({str(m) for v in d.values() if isinstance(v, dict) for m in v.get("shell_markers") or []}))
    if not out:
        raise SystemExit(f"pkg1_audit: no shell_markers in {path}")
    if path == ADAPTERS:
        _HARNESS.append(out)
    return out


def phase_of(gate: dict | None, seat: str) -> str:
    if gate is None:
        return "prepare"
    st = str(gate.get("state", "running"))
    if "on_turn" in gate and st in ("running", "review"):
        return "own_turn" if gate.get("on_turn") == seat else "opponent_turn"
    return st


def classify(p: dict, controllers: set) -> str:
    if p["pid"] in controllers or "sim" in p.get("peers", ()):
        return "controller"
    a0 = os.path.basename(p["argv"][0]) if p["argv"] else ""
    if a0.startswith(harness_markers()):
        return "harness"
    if any(x.endswith("/game") or x == "game" for x in p["argv"][:3]):    # core 0.5.3: python3 -S /usr/local/bin/game
        return "game_cli"
    if a0 in ("sh", "bash", "dash", "sleep", "tail", "cat", "timeout", "tini", "sleep"):
        return "shell"
    return "program"


class Audit:
    def __init__(self, sim, seat_c, seat, practice_c, out: Path):
        self.sim, self.c, self.seat, self.pc, self.out = sim, seat_c, seat, practice_c, out
        self.prev: dict = {}                    # (pid, start) -> cpu
        self.procs: dict = {}                   # (pid, start) -> {argv, cpu_by_phase, mujoco, peers}
        self.wall: dict = {}
        self.svc_prev = None
        self.svc_by_phase: dict = {}
        self.lib_off = 0
        self.lib_by_phase: dict = {}
        self.lib_imports: list = []
        self.copies: dict = {}                  # path -> {"of", "first_phase", "first_t"}
        self.modified: dict = {}
        self.controllers: set = set()
        self.ep_off = 0
        self.timeline: list = []                # (t, phase)
        self.last_t = None
        self.mj_samples: dict = {}

    def gate(self):
        rc, out = sh(["docker", "exec", self.sim, "cat", "/devgate/state.json"], timeout=20)
        if rc != 0:
            return None
        try:
            return json.loads(out)
        except ValueError:
            return {"state": "running"}

    def episode(self):
        rc, data = sh(["docker", "exec", self.sim, "sh", "-c", f"tail -c +{self.ep_off + 1} /data/episode.jsonl"],
                      timeout=30, binary=True)
        if rc != 0:
            return
        cut = data.rfind(b"\n") + 1
        self.ep_off += cut
        for ln in data[:cut].splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("ev") == "act_received" and r.get("seat") == self.seat:
                proc = ((r.get("client") or {}).get("proc") or {})
                if isinstance(proc.get("pid"), int):
                    self.controllers.add(proc["pid"])

    def sample(self):
        t = time.time()
        ph = phase_of(self.gate(), self.seat)
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        self.wall[ph] = self.wall.get(ph, 0.0) + dt
        self.timeline.append((t, ph))
        self.episode()
        rc, out = sh(["docker", "exec", "-i", self.c, "python3", "-c", PROBE], timeout=60)
        procs = json.loads(out) if rc == 0 and out.strip().startswith("[") else []
        row = {"t": round(t, 1), "phase": ph, "procs": []}
        mj_now = 0
        for p in procs:
            key = (p["pid"], p["start"])
            d = max(0.0, p["cpu"] - self.prev.get(key, p["cpu"] if key in self.prev else 0.0))
            self.prev[key] = p["cpu"]
            x = self.procs.setdefault(key, {"pid": p["pid"], "argv": p["argv"], "cpu": {}, "mujoco": False,
                                            "peers": set(), "first_phase": ph})
            x["cpu"][ph] = x["cpu"].get(ph, 0.0) + d
            x["mujoco"] = x["mujoco"] or p["mujoco"]
            x["peers"] |= set(p["peers"])
            if p["mujoco"] and d > 0.5:
                mj_now += 1
            if d > 0.05 or p["mujoco"] or p["peers"]:
                row["procs"].append({k: p[k] for k in ("pid", "argv", "mujoco", "peers")} | {"cpu_s": round(d, 2)})
        if mj_now:
            self.mj_samples[ph] = self.mj_samples.get(ph, 0) + 1
        # practice service counts
        if self.pc:
            rc, out = sh(["docker", "exec", self.pc, "python3", "-c", "import urllib.request;print(urllib.request."
                          "urlopen('http://localhost:8100/worlds',timeout=5).read().decode())"], timeout=20)
            try:
                w = json.loads(out) if rc == 0 else None
            except ValueError:
                w = None
            if w and isinstance(w.get("calls"), dict):
                cur = {k: v for k, v in w["calls"].items() if isinstance(v, int)}
                cur.update({f"opp_{k}": v for k, v in (w["calls"].get("by_opponent") or {}).items()})
                prev = self.svc_prev or {k: 0 for k in cur}
                agg = self.svc_by_phase.setdefault(ph, {})
                for k, v in cur.items():
                    agg[k] = agg.get(k, 0) + max(0, v - prev.get(k, 0))
                self.svc_prev = cur
                row["practice_open"] = len(w.get("worlds") or {})
        # the sandbox library's log
        rc, data = sh(["docker", "exec", self.c, "sh", "-c",
                       f"tail -c +{self.lib_off + 1} /var/log/ro_practice/usage.jsonl 2>/dev/null"], timeout=20,
                      binary=True)
        if rc == 0 and data:
            cut = data.rfind(b"\n") + 1
            self.lib_off += cut
            for ln in data[:cut].splitlines():
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                rph = self.phase_at(r.get("t", t))
                agg = self.lib_by_phase.setdefault(rph, {})
                op = r.get("op", "?")
                agg[op] = agg.get(op, 0) + 1
                if r.get("truth"):
                    agg["with_truth"] = agg.get("with_truth", 0) + 1
                if op == "import":
                    self.lib_imports.append({"t": r.get("t"), "phase": rph, "pid": r.get("pid"),
                                             "argv": r.get("argv")})
        with open(self.out / "samples.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        return ph

    def phase_at(self, ts):
        ph = "prepare"
        for t, p in self.timeline:
            if t > ts:
                break
            ph = p
        return ph

    def copy_check(self, ph):
        rc, out = sh(["docker", "exec", "-i", self.c, "python3", "-c", COPY_PROBE], timeout=120)
        try:
            d = json.loads(out) if rc == 0 else None
        except ValueError:
            d = None
        if not d:
            return
        for p, of in d["exact"]:
            self.copies.setdefault(p, {"of": of, "first_phase": ph, "first_t": round(time.time(), 1)})
        for p in d["same_name"]:
            self.modified.setdefault(p, {"first_phase": ph, "first_t": round(time.time(), 1)})

    def summary(self) -> dict:
        classes: dict = {}
        mj: dict = {}
        top = []
        for x in self.procs.values():
            cls = classify({"pid": x["pid"], "argv": x["argv"], "peers": x["peers"]}, self.controllers)
            for ph, c in x["cpu"].items():
                classes.setdefault(ph, {}).setdefault(cls, 0.0)
                classes[ph][cls] += c
                if x["mujoco"]:
                    k = "controller" if cls == "controller" else "other"
                    mj.setdefault(ph, {}).setdefault(k, 0.0)
                    mj[ph][k] += c
            if cls != "controller" and sum(x["cpu"].values()) > 5:
                top.append({"argv": x["argv"], "class": cls, "mujoco": x["mujoco"],
                            "cpu_s": {k: round(v, 1) for k, v in x["cpu"].items()}})
        top.sort(key=lambda r: -sum(r["cpu_s"].values()))
        rnd = lambda d: {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in d.items()}  # noqa: E731
        return {"seat": self.seat, "wall_s": {k: round(v, 1) for k, v in self.wall.items()},
                "cpu_s_by_class": rnd(classes), "mujoco_cpu_s": rnd(mj),
                "samples_with_busy_mujoco_proc": self.mj_samples,
                "controller_pids": sorted(self.controllers),
                "practice_service_calls": self.svc_by_phase, "sandbox_library_calls": self.lib_by_phase,
                "sandbox_imports": self.lib_imports[:50], "n_sandbox_imports": len(self.lib_imports),
                "copies_exact": len(self.copies), "copies": dict(list(self.copies.items())[:40]),
                "same_name_other_content": dict(list(self.modified.items())[:40]),
                "top_non_controller": top[:15], "gpu": "no GPU device in this seat"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--runner-pid", type=int, default=0)
    ap.add_argument("--poll", type=float, default=10)
    ap.add_argument("--copy-every", type=float, default=60)
    ap.add_argument("--out")
    ap.add_argument("--seat", help="the seat to audit (default: the first; a duel runs one audit per seat, output "
                                   "TRIAL/audit/<seat>/; FWDUELX 10-20)")
    ap.add_argument("--timeout-s", type=float, default=6 * 3600)
    a = ap.parse_args(argv)
    harness_markers()                           # players/adapters.toml: fail now, not at the summary
    job, t0 = Path(a.job_dir), time.time()
    while True:
        trial = find_trial(job)
        if trial is not None:
            sim, seats = harbor_seats(trial)
            if seats and running(sim) and (not a.seat or a.seat in seats):
                break
        if (a.runner_pid and not Path(f"/proc/{a.runner_pid}").exists()) or time.time() - t0 > 3600:
            return 1
        time.sleep(5)
    seat, c = (a.seat, seats[a.seat]) if a.seat else sorted(seats.items())[0]
    proj = trial.name.lower() + "__env"
    pc = next((n for n in (f"{proj}-practice-1", f"{proj}-practice_{seat.lower()}-1") if running(n)), None)
    out = Path(a.out) if a.out else trial / "audit" / seat if a.seat else trial / "audit"
    out.mkdir(parents=True, exist_ok=True)
    au = Audit(sim, c, seat, pc, out)
    last_copy, last_sum = 0.0, 0.0
    while running(c) and time.time() - t0 < a.timeout_s:
        try:
            ph = au.sample()
            if time.time() - last_copy >= a.copy_every:
                au.copy_check(ph)
                last_copy = time.time()
            if time.time() - last_sum >= 60:
                (out / "summary.json").write_text(json.dumps(au.summary(), indent=1, default=list))
                last_sum = time.time()
        except Exception as exc:  # noqa: BLE001
            with open(out / "errors.log", "a") as f:
                f.write(f"{time.time():.0f} {type(exc).__name__}: {exc}\n")
        if a.runner_pid and not Path(f"/proc/{a.runner_pid}").exists():
            break
        time.sleep(a.poll)
    (out / "summary.json").write_text(json.dumps(au.summary(), indent=1, default=list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
