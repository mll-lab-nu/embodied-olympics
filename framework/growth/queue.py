"""The growth re-test's queue (framework/growth): run a plan's jobs (runjob.py, one process per job) on the sites of
a SITES file, at most `max` in flight per site, resumable.

SITES (JSON, re-read every loop; max 0 drains a site):
    {"<name>": {"site": "<apptainer site .toml>", "scheduler": "slurm" | "local", "max": N,
                "keep": "<cluster dir for the seats' outputs>", "rev": true (take jobs from the end of the list),
                "node_cores": "0-127", "ledger": "<file>" (local scheduler on a held node)}}
The site files are the apptainer backend's (framework/backends/apptainer_site.example.toml); nothing here names a
site. Work directory WORK: res/<job>.json (results), logs/<job>.log, logs/<job>.pid / .site, runs/<site>/ (the
replay Runs; their large raw files stay on the cluster with `keep`), entries/ (the snapshot entries, shared), STOP
(touch it: no new starts; running jobs finish).

A job is done when its result has no error and its verdict is valid (or valid_waived: under_resourced only); it is
retried up to MAX_TRIES times (INFRA_TRIES for infrastructure faults); a runjob.py that ends without writing a result
counts as a failed try. `run` returns 0 when every job is done, 1 when some failed after their tries, 2 (nothing
started) when WORK/res holds results of another plan under the same job ids (check_plan: a result counts only for
the job it records). Only this queue's own child processes are
ever signalled (by PID); a restarted queue adopts the live children recorded in logs/<job>.pid.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

MAX_TRIES = 3
INFRA_TRIES = 6
NOACT_TRIES = 2
INFRA = ("aborted_backend", "no_end", "world_stall", "render_deadline_miss", "world_lag", "late_step",
         "plan_deadline_miss")
RUNJOB = Path(__file__).resolve().parent / "runjob.py"


def jobs_of(files) -> list[dict]:
    out = []
    for f in files:
        out += [json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()]
    ov = {}
    for f in files:                                 # the operator's overrides (<jobs dir>/../job_overrides.json, as the status tool applies them
        p = Path(f).parent.parent / "job_overrides.json"   # to the job files each pass): applied here too, so a row is never started before them
        if p.is_file():
            ov = json.loads(p.read_text()); break
    return [override(j, ov) for j in out] if ov else out


def override(j: dict, o: dict) -> dict:
    j = dict(j)
    for k, v in (o.get("cap") or {}).items():
        if j.get(k) is not None and j[k] > v:
            j[k] = v
    for k, v in ((o.get("sport") or {}).get(j.get("sport")) or {}).items():
        j[k] = v
    for rw in o.get("rewrite") or []:
        if all(j.get(k) == v for k, v in rw["match"].items()):
            j.update(rw.get("set") or {})
            if rw.get("env"):
                j["env"] = dict(j.get("env") or {}, **rw["env"])
    return j


def waived(r: dict) -> bool:
    """A judged re-test whose only faults are the CPU seat (under_resourced) and the episode compressed on the cluster
    (evidence_missing "missing episode" with world/episode.jsonl.zst back): the measurement stands (runjob.py)."""
    if r.get("valid_waived"):
        return True
    if r.get("state") != "judged" or not r.get("wscores"):
        return False
    zst = r.get("episode_zst")
    if zst is None and r.get("run_dir"):
        zst = (Path(r["run_dir"]) / "world" / "episode.jsonl.zst").is_file()
    notes = list(zip(r.get("faults") or [], r.get("fault_notes") or []))
    return all(c == "under_resourced" or (c == "evidence_missing" and zst and "missing episode" in n)
               or (c == "resigned" and r.get("idle_cap"))
               or (c == "render_deadline_miss" and _render_miss(n) is not None
                   and _render_miss(n) <= float((r.get("job") or {}).get("render_miss_ok", RENDER_MISS_OK)))
               for c, n in notes)


RENDER_MISS_OK = 0.05      # a re-test world on CPU nodes renders a few camera frames late: up to 5 % is still measured
#                            (the match rule is 1 %); retest.toml render_miss_ok per sport (0 where a late camera
#                            crashes a racer: one reference flew 0.3 instead of 1.6); the result keeps the fault


def _render_miss(note: str):
    import re  # noqa: PLC0415
    m = re.search(r"render_miss_fraction ([0-9.]+)", note or "")
    return float(m.group(1)) if m else None


def ok(r: dict) -> bool:
    return not r.get("error") and not r.get("no_play") and bool(r.get("valid") or waived(r)) and \
        (r.get("job", {}).get("kind") == "reference" or bool(r.get("program_acted")))


def write_res(f: Path, r: dict, **dumps) -> None:
    """Write a job's result res/<id>.json through a tmp file + rename: `eo growth status` / `collect` may read res/
    while the queue still runs, and must never see a truncated file (runjob.py writes its result the same way)."""
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(r, indent=1, sort_keys=True, **dumps))
    os.replace(tmp, f)


# what a job measures: a result in res/<id>.json counts for a planned job only when the job it records (runjob.py
# writes it as `job`) agrees on these fields; the job id alone (plan._id) does not name the run dir or the seat size.
# The code tree is not compared (the same measurement from a moved checkout), and a match's run directory (`run`, and
# a team job's sides.*.seats.*.run) by its run id <fixture>/run-N, not its path (a moved runs archive). A field the
# recorded job lacks (a result written before the field existed) is not recorded, never a difference.
PLAN_KEYS = ("sport", "task", "kind", "line", "seat", "run", "which", "cp", "match", "plays_as", "state",
             "opponent", "tier", "level", "seed", "unit", "drill", "case", "reference", "sides", "seat_cpus",
             "seat_gpus")


def run_id(path) -> str | None:
    """<fixture>/run-N of a match's run directory (wherever the runs archive lies)."""
    if not path:
        return path
    p = Path(str(path))
    return f"{p.parent.name}/{p.name}"


def _plan_value(k: str, v):
    if k == "run":
        return run_id(v)
    if k == "sides" and isinstance(v, dict):
        return {side: dict(sp, seats={s: (dict(x, run=run_id(x["run"])) if isinstance(x, dict) and x.get("run")
                                          else x) for s, x in (sp.get("seats") or {}).items()})
                if isinstance(sp, dict) else sp for side, sp in v.items()}
    return v


class OtherPlan(ValueError):
    """WORK/res holds results written for other jobs under the same ids (a changed plan in a reused work directory)."""


def other_plan(work: Path, jobs) -> list[tuple[str, list[str]]]:
    """(job id, the fields that differ) for every result in WORK/res written for another job of the same id."""
    out = []
    for j in jobs:
        f = Path(work) / "res" / f"{j['id']}.json"
        try:
            got = json.loads(f.read_text()).get("job") if f.is_file() else None
        except (OSError, ValueError):
            continue
        if isinstance(got, dict):
            diff = [k for k in PLAN_KEYS if k in got and _plan_value(k, got[k]) != _plan_value(k, j.get(k))]
            if diff:
                out.append((j["id"], diff))
    return out


def check_plan(work: Path, jobs) -> None:
    """Refuse (OtherPlan, one sentence) to reuse or collect results of another plan."""
    bad = other_plan(work, jobs)
    if bad:
        jid, diff = bad[0]
        raise OtherPlan(f"{work}/res holds {len(bad)} result(s) recorded for other jobs under this plan's job ids "
                        f"(e.g. {jid}, other {', '.join(diff)}): give the jobs file these results were run from, or "
                        "use a new --work directory for the changed plan")


def status(work: Path, j: dict) -> tuple[str, int]:
    f = work / "res" / f"{j['id']}.json"
    if not f.is_file():
        return "todo", 0
    r = json.loads(f.read_text())
    tries = int(r.get("tries", 1))
    if ok(r):
        return "done", tries
    infra = any(str(x).startswith(INFRA) for x in r.get("faults") or [])
    limit = INFRA_TRIES if infra else MAX_TRIES
    if r.get("state") == "judged" and not r.get("program_acted") and not r.get("error"):
        limit = NOACT_TRIES                         # a judged match whose frozen program never acted: a crash repeats, one retry is enough
    return ("failed" if tries >= limit else "retry"), tries


def order_key(j: dict) -> tuple:
    """Which pending job starts first: earlier checkpoints of every line before later ones (a rolling re-test fills each
    sport's curve from its start), the sports named in $EO_GROWTH_LAST_SPORTS (comma list) after all others."""
    last = {x for x in os.environ.get("EO_GROWTH_LAST_SPORTS", "").split(",") if x}
    ext = 1 if ".L1." in str(j.get("id")) else 2 if ".L3." in str(j.get("id")) else 0   # the extra opponent tiers (11-08):
    return (ext, j.get("sport") in last, int(j.get("match") or 0), str(j.get("sport")), str(j.get("id")))   # min plan, then L1, then L3


def argv_of(j: dict, work: Path, name: str, sc: dict, python: str) -> list[str]:
    jf = work / "jobs" / f"{j['id']}.json"
    jf.parent.mkdir(parents=True, exist_ok=True)
    jf.write_text(json.dumps(j, sort_keys=True))
    a = [python, str(RUNJOB), "--tree", j["tree"], "--job", str(jf), "--site", str(Path(sc["site"]).resolve()),
         "--scheduler", sc.get("scheduler", "slurm"), "--runs-dir", str(work / "runs" / name),
         "--entries-dir", str(work / "entries"), "--out", str(work / "res" / f"{j['id']}.json")]
    if sc.get("node_cores"):
        a += ["--node-cores", sc["node_cores"]]
    if sc.get("ledger"):
        a += ["--ledger", sc["ledger"]]
    if sc.get("keep"):
        a += ["--keep-root", sc["keep"]]
    if sc.get("docker_map"):
        a += ["--docker-map", sc["docker_map"]]
    return a


def summary(work: Path, files) -> dict:
    n = {}
    for j in jobs_of(files):
        s = status(work, j)[0]
        n[s] = n.get(s, 0) + 1
    return n


def run(files, work, sites_file, python=None, poll_s=30, start_gap_s=10, log=print) -> int:
    work = Path(work)
    python = python or os.environ.get("EO_PYTHON") or sys.executable
    for d in ("res", "logs", "jobs"):
        (work / d).mkdir(parents=True, exist_ok=True)
    try:
        check_plan(work, jobs_of(files))
    except OtherPlan as e:
        log(f"refused: {e}")
        return 2
    running: dict = {}

    class Adopted:                                  # a child of an earlier queue process, still running
        def __init__(self, pid):
            self.pid, self.returncode = pid, None

        def poll(self):
            try:
                with open(f"/proc/{self.pid}/cmdline", "rb") as f:
                    if RUNJOB.name.encode() not in f.read():
                        raise ProcessLookupError
                return None
            except (ProcessLookupError, FileNotFoundError, PermissionError):
                self.returncode = -1
                return -1
    for j in jobs_of(files):
        pf = work / "logs" / f"{j['id']}.pid"
        if pf.is_file():
            ad = Adopted(int(pf.read_text().strip()))
            if ad.poll() is None:
                sf = work / "logs" / f"{j['id']}.site"
                running[j["id"]] = (ad, sf.read_text().strip() if sf.is_file() else "?")
                log(f"adopted {j['id']} pid {ad.pid}")
    while True:
        sites = json.loads(Path(sites_file).read_text())
        jobs = jobs_of(files)
        for jid, (p, site) in list(running.items()):
            if p.poll() is None:
                continue
            del running[jid]
            f = work / "res" / f"{jid}.json"
            prev = work / "res" / f"{jid}.prev.json"
            tries = json.loads(prev.read_text()).get("tries", 1) + 1 if prev.is_file() else 1
            if f.is_file():
                r = json.loads(f.read_text())
                r["tries"], r["site"] = tries, site
                if not r.get("slimmed"):            # a job started before runjob marked it: same protection
                    r.update(slimmed=True, slim_pending=True)
                write_res(f, r)
                log(f"done {jid} on {site}: ok {ok(r)} scores {r.get('wscores')} faults {r.get('faults')} "
                    f"gateway_cut_ok {r.get('gateway_cut_ok')} err {(r.get('error') or '')[:160]}")
            else:                                   # a failed attempt like any other (MAX_TRIES), never relaunched
                log(f"done {jid} on {site}: rc {p.returncode}, no result")   # without limit
                write_res(f, {"error": f"runjob.py exited with rc {p.returncode} and wrote no result", "tries": tries,
                              "site": site, "job": next((j for j in jobs if j["id"] == jid), None)})
        pending = [j for j in jobs if j["id"] not in running and status(work, j)[0] in ("todo", "retry")]
        pending.sort(key=order_key)
        if not pending and not running:
            n = summary(work, files)
            log(f"all jobs done: {n}" if not n.get("failed") else
                f"all jobs ended, {n['failed']} failed after their tries (res/<id>.json error / faults): {n}")
            return 1 if n.get("failed") else 0
        started = False
        if not (work / "STOP").exists():
            while pending:
                name = next((n for n, c in sites.items()
                             if sum(1 for _, s in running.values() if s == n) < int(c.get("max", 0))), None)
                if name is None:
                    break
                sc = sites[name]
                caps = json.loads((work / "caps.json").read_text()) if (work / "caps.json").is_file() else {}
                inflight = {}                       # WORK/caps.json {sport: N}: at most N of a sport in flight (pending in Slurm counts), so
                for jid in running:                 # large jobs the scheduler cannot place do not hold every slot
                    sp = jid.split(".")[0]
                    inflight[sp] = inflight.get(sp, 0) + 1
                order = range(len(pending) - 1, -1, -1) if sc.get("rev") else range(len(pending))
                i = next((k for k in order if inflight.get(pending[k].get("sport"), 0) < int(caps.get(pending[k].get("sport"), 10 ** 6))), None)
                if i is None:
                    break
                j = pending.pop(i)
                f = work / "res" / f"{j['id']}.json"
                if f.is_file():
                    f.replace(work / "res" / f"{j['id']}.prev.json")
                lf = open(work / "logs" / f"{j['id']}.log", "a")
                p = subprocess.Popen(argv_of(j, work, name, sc, python), stdout=lf, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
                (work / "logs" / f"{j['id']}.pid").write_text(str(p.pid))
                (work / "logs" / f"{j['id']}.site").write_text(name)
                running[j["id"]] = (p, name)
                log(f"start {j['id']} on {name} pid {p.pid}")
                time.sleep(start_gap_s)
                started = True
                break                               # one start per loop: the next job is read fresh from its file
        elif not running:
            log("STOP and nothing running")
            return 0
        if not started:
            time.sleep(poll_s)
