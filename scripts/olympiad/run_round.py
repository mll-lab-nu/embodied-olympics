#!/usr/bin/env python3
"""One round of a sport's Olympiad experiments (one seed for everything), scheduled over model-account lanes.

    python3 scripts/olympiad/run_round.py <round 1|2|3> [--sport tabletennis] [--results DIR] [--dry] [--missing]
                                          [--lanes opus,fable,astra,luna] [--slowdown S]
                                          [--players opus,fable,astra,luna]

The sport's `EXPERIMENT` (scripts/olympiad/<sport>/spec.py) gives the tasks and official seeds. Round r uses, for every
level, the level's r-th official seed and the r-th duel seed. Matches:
  * single player: every level x players opus, fable, astra, luna;
  * duels: every pair of the four players, both seat orders (the first player/receiver is seat A);
  * team matches (a sport whose EXPERIMENT has `team`, e.g. soccer): every pair, both orders, two seats per model;
  * multi-car races (a sport whose EXPERIMENT has `race`, e.g. racing): one race per round with one car per player of
    --race-players (default --players), in that seat order (the grid rotates over the heats).
Real-time sports run at --slowdown (default 10, the main experiment); turn-based sports have none.
Lanes and accounts: dispatch.py with accounts.json (a lane per limiting account, `workers` matches at once per host;
Claude accounts are probed for headroom before each match). Run the lanes of one round on several hosts by splitting
--lanes. A match that ends as a technical failure (or without a
result) is run once more. One line per finished match in <results>/<sport>-round<r>.jsonl (outside the repository:
PROTOCOL D3). --missing runs only the matches without a valid result in that file yet. A match whose model calls were
refused with HTTP 429 (an account limit) waits 30 minutes and is run again without counting the attempt (at most
8 hours). Needs HARBOR (the multi-seat Harbor) in the environment or on PATH.
"""
import argparse
import ast
import importlib.util
import itertools
import json
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dispatch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
PLAYERS = ["opus", "fable", "astra", "luna"]
LOCK = threading.Lock()
DISPATCH = dispatch.Dispatcher(log=lambda *a, **k: _log(*a, **k))
LANES = DISPATCH.lanes()


def _log(*a, **k):
    with LOCK:
        print(*a, **k)


def experiment(sport):
    """The sport's EXPERIMENT dict (its spec.py, imported with the sport directory and scripts/olympiad on the path)."""
    here = ROOT / "scripts/olympiad"
    sys.path[:0] = [str(here / sport), str(here)]
    spec = importlib.util.spec_from_file_location(f"olympiad_{sport}_spec", here / sport / "spec.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.EXPERIMENT


def lane_of(players):
    return DISPATCH.lane_of(players)


def matches(r, sport, slowdown, players=PLAYERS, race_players=None):
    ex = experiment(sport)
    single, duel = ex["single"], ex["duel"]
    sd = ["--slowdown", str(slowdown)] if single.get("slowdowns") else []
    dsd = ["--slowdown", str(slowdown)] if duel.get("slowdowns") else []
    out = []
    for level, seeds in sorted(single["seeds"].items()):
        seed = seeds[r - 1]
        for p in players:
            out.append(dict(sport=sport, kind="single", player=p, level=level, seed=seed, lane=lane_of([p]),
                            cmd=["scripts/olympiad/run_single.sh", "--task", single["task"], "--agent", p,
                                 "--level", str(level), *sd, "--seed", str(seed), "--tag", f"r{r}"]))
    dseed = duel["seeds"][r - 1]
    for x, y in itertools.combinations(players, 2):
        for a, b in ((x, y), (y, x)):
            out.append(dict(sport=sport, kind="duel", a=a, b=b, seed=dseed, lane=lane_of([a, b]),
                            cmd=["scripts/olympiad/run_duel.sh", "--task", duel["task"], "--a", a, "--b", b, *dsd,
                                 "--seed", str(dseed), "--first", "A", "--tag", f"r{r}"]))
    team = ex.get("team")                 # one agent per robot (soccer): team A = two agents of model a, team B of b
    if team:
        tsd = ["--slowdown", str(slowdown)] if team.get("slowdowns") else []
        tseed = team["seeds"][r - 1]
        for x, y in itertools.combinations(players, 2):
            for a, b in ((x, y), (y, x)):
                out.append(dict(sport=sport, kind="team", a=a, b=b, seed=tseed, lane=lane_of([a, b]),
                                cmd=["scripts/olympiad/run_team.sh", "--task", team["task"], "--a", a, "--b", b, *tsd,
                                     "--seed", str(tseed), "--first", "A", "--tag", f"r{r}"]))
    race = ex.get("race")                 # one agent per car (racing): players listed per seat
    rp = list(race_players or players)
    if race and race["cars_range"][0] <= len(rp) <= race["cars_range"][1]:
        rsd = ["--slowdown", str(slowdown)] if race.get("slowdowns") else []
        rseed = race["seeds"][r - 1]
        out.append(dict(sport=sport, kind="race", players=rp, seed=rseed, lane=lane_of(rp),
                        cmd=["scripts/olympiad/run_race.sh", "--task", race["task"], "--players", ",".join(rp), *rsd,
                             "--seed", str(rseed), "--first", "A", "--tag", f"r{r}"]))
    return out


def key(m):
    k = (m["kind"], m.get("player"), m.get("level"), m.get("a"), m.get("b"), m["seed"])
    return k + (tuple(m["players"]),) if m["kind"] == "race" else k


def rate_limited(job):
    """Whether a model call of this job was refused with HTTP 429 (an account limit, not the player's fault)."""
    for f in (ROOT / "jobs" / job).glob("*/artifacts/data/think_calls*.jsonl"):
        for line in open(f):
            if '"status": 429' in line:
                return True
    return False


# ---- accounts: dispatch.py and accounts.json (outside Harbor; PROTOCOL D11) ----------------------------------------
# A match starts only when every Claude player has an account with headroom (dispatch.Dispatcher.claude_env). Without
# --skip-no-quota it waits and probes again every 10 minutes; with it, the match is skipped for a later --missing pass.
SKIP_NO_QUOTA = False        # --skip-no-quota


def run(m, log):
    """Play a match unless another runner on this host is already playing it (a lock file next to the results)."""
    lockdir = pathlib.Path(log).parent / ".running"
    lockdir.mkdir(exist_ok=True)
    lock = lockdir / ("_".join(str(x) for x in (m["sport"], *key(m))) + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            os.kill(int(lock.read_text() or 0), 0)
            _log(time.strftime("%H:%M:%S"), "already running elsewhere:", " ".join(m["cmd"][-10:]), "- skipped", flush=True)
            return
        except (ProcessLookupError, ValueError):     # a stale lock: its runner is gone
            lock.unlink(missing_ok=True)
            return run(m, log)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        return _run(m, log)
    finally:
        lock.unlink(missing_ok=True)


def _run(m, log):
    attempt, waits = 0, 0
    while attempt < 2:
        attempt += 1
        players = ([m["player"]] if m["kind"] == "single" else [m["a"], m["a"], m["b"], m["b"]] if m["kind"] == "team"
                   else list(m["players"]) if m["kind"] == "race"
                   else [m["a"], m["b"]])          # a team match holds two seats per model; a race one per listed player
        while True:                   # every Claude player of the match needs an account with headroom
            got = DISPATCH.claude_env(players)
            if got is not None:
                break
            _log(time.strftime("%H:%M:%S"), "no Claude quota for", " ".join(m["cmd"][-10:]),
                 "- skipped" if SKIP_NO_QUOTA else "- waiting", flush=True)
            if SKIP_NO_QUOTA:
                return
            time.sleep(600)
        acc, accounts = got
        t0 = time.time()
        DISPATCH.hold(accounts)
        try:
            p = subprocess.run(m["cmd"], cwd=ROOT, capture_output=True, text=True, env={**os.environ, **acc})
        finally:
            DISPATCH.release(accounts)
        line = (p.stdout.strip().splitlines() or [""])[-1]
        job, _, res = line.partition(": ")
        try:
            reward = ast.literal_eval(res) if res.startswith("{") else None   # the run script prints a dict literal
        except Exception:  # noqa: BLE001
            reward = None
        rec = {k: v for k, v in m.items() if k != "cmd"} | dict(attempt=attempt, job=job, reward=reward,
                                                                 minutes=round((time.time() - t0) / 60, 1))
        with LOCK:
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if reward and reward.get("valid_trial") == 1:
            return
        logf = ROOT / "jobs" / f"{job}.log"
        if job and logf.exists() and "address pools have been fully subnetted" in logf.read_text(errors="ignore") \
                and waits < 48:
            waits += 1                # docker ran out of network address pools (busy shared host): wait, don't count
            attempt -= 1
            time.sleep(300)
            continue
        if job and logf.exists() and "Could not resolve container for compose service" in logf.read_text(errors="ignore") \
                and waits < 48:
            waits += 1                # the environment did not come up (docker race on a busy host): wait, don't count
            attempt -= 1
            time.sleep(120)
            continue
        if job and rate_limited(job) and SKIP_NO_QUOTA:
            return                    # an account limit: a later --missing pass plays it once there is quota
        if job and rate_limited(job) and waits < 16:      # account limit: wait for the reset, don't count the attempt
            waits += 1
            attempt -= 1
            time.sleep(1800)
        # otherwise a technical failure (or no result): once more


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("round", type=int, choices=(1, 2, 3))
    ap.add_argument("--results", default=str(ROOT.parent / "olympiad_results"))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--missing", action="store_true")
    ap.add_argument("--lanes", default=",".join(LANES), help="run only these lanes")
    ap.add_argument("--sport", default="tabletennis")
    ap.add_argument("--slowdown", type=int, default=10, help="real-time sports only")
    ap.add_argument("--players", default=",".join(PLAYERS), help="the players of this sport (singles and their duels)")
    ap.add_argument("--completed-results", action="append", default=[],
                    help="additional read-only result directories used with --missing (other hosts)")
    ap.add_argument("--concurrency", type=int, default=None,
                    help="cap workers per selected lane, for example 1 for a presentation")
    ap.add_argument("--kind", choices=("single", "duel", "team", "race"),
                    help="only singles, only duels (Season 1 plan A), only team matches (soccer, one agent per robot) "
                         "or only multi-car races (racing)")
    ap.add_argument("--race-players", default=None,
                    help="the cars of a multi-car race, one player per seat in order (default --players)")
    ap.add_argument("--skip-no-quota", action="store_true",
                    help="skip matches whose Claude player has no quota now instead of waiting (use with --missing passes)")
    a = ap.parse_args()
    global SKIP_NO_QUOTA
    SKIP_NO_QUOTA = a.skip_no_quota
    if a.concurrency is not None and a.concurrency < 1:
        ap.error("--concurrency must be at least 1")
    ms = [m for m in matches(a.round, a.sport, a.slowdown, a.players.split(","),
                             a.race_players.split(",") if a.race_players else None) if m["lane"] in a.lanes.split(",")
          and (not a.kind or m["kind"] == a.kind)]
    log = os.path.join(a.results, f"{a.sport}-round{a.round}.jsonl")
    if a.missing:
        done = set()
        for result_dir in [a.results, *a.completed_results]:
            result_file = pathlib.Path(result_dir) / f"{a.sport}-round{a.round}.jsonl"
            if not result_file.exists():
                continue
            for line in result_file.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if (r.get("reward") or {}).get("valid_trial") == 1:
                    done.add(key(r))
        ms = [m for m in ms if key(m) not in done]
    if a.dry:
        for m in ms:
            print(m["lane"], " ".join(m["cmd"]))
        print(len(ms), "matches")
        return
    os.makedirs(a.results, exist_ok=True)
    qs = {lane: queue.Queue() for lane in LANES}
    for m in ms:
        qs[m["lane"]].put(m)

    def worker(lane):
        while True:
            try:
                m = qs[lane].get_nowait()
            except queue.Empty:
                return
            run(m, log)
            time.sleep(20)            # stagger starts (image builds, model logins)

    threads = [threading.Thread(target=worker, args=(lane,))
               for lane, n in LANES.items() if lane in a.lanes.split(",")
               for _ in range(min(n, a.concurrency) if a.concurrency else n)]
    for i, t in enumerate(threads):
        t.start()
        time.sleep(15)
    for t in threads:
        t.join()
    print(f"round {a.round} done: {log}")


if __name__ == "__main__":
    main()
