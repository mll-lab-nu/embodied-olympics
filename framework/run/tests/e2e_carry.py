#!/usr/bin/env python3
"""End-to-end check of the persistent carry (fw_pattern_1020.md §3.7) on a real backend: two fixtures of one line.

  match 1  carry_in empty. While it runs, each seat gets a workspace file, a memory file in the agent's home, a session
           file in a harness state dir outside the home (/logs/agent/sessions, as Claude Code keeps it), credential
           files at the paths its Entry declares (one inside the state dir) and a package cache the Entry declares
           reinstallable (an oracle entry frozen with a model harness's kind of declarations). After the match the
           seat is stopped and snapshotted: the snapshot must hold the workspace, the memory and the session file and
           must NOT hold the credentials or the cache (reported as reinstallable); the Run is valid, so the snapshot
           becomes advanceable.
  match 2  carry_in = match 1's snapshots (from_run = match 1's Run). Before the entries start, the backend loads the
           snapshot and re-reads the seat: the loaded state's digest must equal the carry-in digest, the files must be
           there and the credentials absent; a declared state dir the seat never had (as Codex's /tmp/codex-home/
           sessions after a session that ended on its own) is not made. The Run records carry.in = the digest; the
           Judge's carry check passes.

    python3 framework/run/tests/e2e_carry.py --task TASK [--backend compose] [--runs DIR] [--adapter]
--adapter: the reference player through its seat adapter (OracleSeat) on ComposeBackend too, i.e. the model-seat path
(seat driver: the carry-in before the install, the carry-out from the seat reclaimed at match end + grace).
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import docker as dk, make  # noqa: E402
from framework.run import canon, carry, entries, fixture as fx, runner, tasks  # noqa: E402

CRED_PATHS = ["$HOME/.agentcfg/credentials.json", "$HOME/.agentcfg.json",   # a harness's login files
              "/logs/agent/sessions/.credentials.json"]
STATE_DIR = "/logs/agent/sessions"                                           # a harness state dir outside the home
ABSENT_DIR = "/tmp/eo-carry-absent/state"     # a declared state dir the seat never has (Codex's /tmp/codex-home/sessions
                                              # after a session that ended on its own): not made at the carry-in
SKIP_PATHS = ["$HOME/.npm"]                                                  # a reinstallable package cache


def carry_entry(runs: Path, backend: str, adapter: bool = False) -> entries.EntryView:
    """The reference player frozen with credential declarations (so the exclusion is exercised); on
    HarborBackend (or with `adapter`) through our OracleSeat adapter (Harbor's own oracle cannot load a snapshot)."""
    rec = dict(entries.resolve("oracle").record)
    rec.pop("entry_digest")
    rec["entry_id"], rec["entrant"], rec["display_name"] = "oracle-carry@v1", "oracle-carry", "oracle (carry test)"
    rec["persistence"] = {"snapshot_include": ["/app/output", "$HOME", STATE_DIR, ABSENT_DIR],
                          "snapshot_exclude": CRED_PATHS,
                          "snapshot_skip": SKIP_PATHS}
    if backend == "harbor" or adapter:
        from framework.backends.harbor import ORACLE_SEAT  # noqa: PLC0415
        rec["entry_id"], rec["entrant"] = "oracle-seat-carry@v1", "oracle-seat-carry"
        rec["harness"] = dict(rec["harness"], adapter={"ref": ORACLE_SEAT, "digest": canon.file_digest(
            REPO / "players" / "harnesses" / "oracle_seat.py")})
    p = runs / f"{rec['entrant']}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1))
    ev = entries.resolve(str(p))
    entries.keep(ev, runs / "_entries")
    return ev


def seat_cid(h, seat: str, wait_s: float = 600) -> str:
    """The seat's container on either backend (Harbor brings it up after the call to start())."""
    import time  # noqa: PLC0415
    svc = h.plan.task.services[seat]
    t = time.time()
    while time.time() - t < wait_s:
        if hasattr(h, "p"):
            cid = h.p.cid(svc)
        elif getattr(h, "project", None):
            r = dk.sh(["docker", "ps", "-q", "--filter", f"label=com.docker.compose.project={h.project}",
                       "--filter", f"label=com.docker.compose.service={svc}"], timeout=60)
            cid = (r.stdout.split() or [None])[0]
        else:
            cid = None
        if cid and (hasattr(h, "p") or any(e["ev"] == "match_start" for e in h.events.rows)):
            return cid                                   # Harbor: after its setup (the carry-in) and the start
        if getattr(h, "proc", None) is not None and h.proc.poll() is not None:
            raise RuntimeError(f"Harbor ended before seat {seat} was up")   # e.g. the environment never came up
        time.sleep(2)
    raise RuntimeError(f"no container for seat {seat}")


HOMES: dict = {}


def node_path(h, seat: str, path: str) -> str:
    """ApptainerBackend: a seat path where it is on the site (the seat's writable directories in the Run directory)."""
    home = HOMES.get(seat) or "/home/player"
    if path == home or path.startswith(home + "/"):
        return f"{h.rdir}/seats/{seat}/home" + path[len(home):]
    return f"{h.rdir}/seats/{seat}/fs" + path


def plant_node(backend, h):
    """plant() on ApptainerBackend: the same files written where the seat's directories are (the seat runs as the job
    user, so the files are the seat's own)."""
    for s in h.plan.entries:
        HOMES[s] = h.homes.get(s) or "/home/player"
        home = HOMES[s]
        files = {"/app/output/HANDOFF.md": f"next match: aim deeper ({s})\n",
                 f"{home}/notes/memory.md": f"opponent serves short to the backhand ({s})\n",
                 f"{STATE_DIR}/projects/-app/s1.jsonl": f'{{"type": "user", "text": "match one ({s})"}}\n',
                 f"{home}/.agentcfg/credentials.json": '{"token": "FAKE-SECRET-NOT-REAL"}\n',
                 f"{STATE_DIR}/.credentials.json": '{"token": "FAKE-SECRET-NOT-REAL"}\n',
                 f"{home}/.npm/cache.bin": "\0" * 300000,
                 f"{home}/.agentcfg.json": '{"account": "fake"}\n'}
        for path, text in files.items():
            backend.tr.write(node_path(h, s, path), text, mode="644")


def seat_files_node(backend, h, out: dict):
    import shlex  # noqa: PLC0415
    for s in h.plan.entries:
        home = HOMES.get(s) or h.homes.get(s) or "/home/player"
        q = lambda p: shlex.quote(node_path(h, s, p))  # noqa: E731
        cmd = (f"cat {q('/app/output/HANDOFF.md')} {q(home + '/notes/memory.md')} "
               f"{q(STATE_DIR + '/projects/-app/s1.jsonl')}; "
               f"for f in {q(home + '/.agentcfg/credentials.json')} {q(home + '/.agentcfg.json')} "
               f"{q(STATE_DIR + '/.credentials.json')} {q(home + '/.npm/cache.bin')}; do "
               "ls \"$f\" 2>&1 | sed 's/^/LS /'; done; echo WRITABLE")
        out[s] = (backend.tr.run(cmd).stdout or b"").decode(errors="replace")


def plant(backend, h):
    """In every seat: a workspace file, a memory file, and fake credentials at the declared paths (in the home of the
    seat image's user: /root, or /home/player for a gen-2 seat image), written as that user."""
    if backend.kind == "apptainer":
        return plant_node(backend, h)
    for s in h.plan.entries:
        cid = seat_cid(h, s)
        cmd = ('mkdir -p /app/output "$HOME/.agentcfg" "$HOME/notes" "$HOME/.npm" '
               f'{STATE_DIR}/projects/-app && '
               f"echo 'next match: aim deeper ({s})' > /app/output/HANDOFF.md && "
               f"echo 'opponent serves short to the backhand ({s})' > \"$HOME/notes/memory.md\" && "
               f"echo '{{\"type\": \"user\", \"text\": \"match one ({s})\"}}' > {STATE_DIR}/projects/-app/s1.jsonl && "
               "echo '{\"token\": \"FAKE-SECRET-NOT-REAL\"}' > \"$HOME/.agentcfg/credentials.json\" && "
               f"echo '{{\"token\": \"FAKE-SECRET-NOT-REAL\"}}' > {STATE_DIR}/.credentials.json && "
               "head -c 300000 /dev/zero > \"$HOME/.npm/cache.bin\" && "
               "echo '{\"account\": \"fake\"}' > \"$HOME/.agentcfg.json\" && printf %s \"$HOME\"")
        r = dk.sh(["docker", "exec", cid, "sh", "-c", cmd], timeout=60)
        assert r.returncode == 0, r.stderr
        HOMES[s] = r.stdout.strip() or "/root"


def seat_files(backend, h, out: dict):
    if backend.kind == "apptainer":
        return seat_files_node(backend, h, out)
    for s in h.plan.entries:
        cid = seat_cid(h, s)
        r = dk.sh(["docker", "exec", cid, "sh", "-c",
                   f'cat /app/output/HANDOFF.md; cat "$HOME/notes/memory.md"; cat {STATE_DIR}/projects/-app/s1.jsonl; '
                   f'ls "$HOME/.agentcfg/credentials.json" "$HOME/.agentcfg.json" {STATE_DIR}/.credentials.json '
                   '"$HOME/.npm/cache.bin" 2>&1 | sed "s/^/LS /"; '
                   f'touch /app/output/HANDOFF.md "$HOME/notes/memory.md" {STATE_DIR}/projects/-app/s1.jsonl '
                   f'&& echo WRITABLE; test -e {ABSENT_DIR} && echo ABSENT-MADE || echo ABSENT-NOT-MADE'],
                   timeout=60)
        out[s] = r.stdout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="a two-seat task (directory name or task_key)")
    ap.add_argument("--backend", default="compose")
    ap.add_argument("--site", default=None, help="apptainer: the site file")
    ap.add_argument("--scheduler", default=None, help="apptainer: slurm | local")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--grace", type=float, default=10)
    ap.add_argument("--adapter", action="store_true", help="the reference player through OracleSeat on compose too")
    a = ap.parse_args(argv)
    runner.stop_on_signals()                   # SIGTERM / SIGINT: the Run in flight is cleaned up and sealed
    runs = Path(a.runs).resolve() if a.runs else runner.runs_root()
    tv = tasks.resolve(a.task)
    if "persistent" not in tv.continuity:          # a Task may fix `fresh` (gen-2 TaskSpec): the mechanism is tested
        print(f"note: {tv.key} declares continuity {tv.continuity}; testing a persistent line of it anyway")
        tv.continuity = ("fresh", "persistent")
        real = tasks.resolve
        tasks.resolve = lambda ref: tv if str(ref).split("@", 1)[0] in (tv.key, a.task) else real(ref)
    ev = carry_entry(runs, a.backend, a.adapter)
    be = make(a.backend, site=a.site, scheduler=a.scheduler) if a.backend == "apptainer" else make(a.backend)
    r = runner.Runner(be, runs_dir=runs, options={"grace_s": a.grace})
    seats = {s: ev for s in tv.seats}
    f1 = fx.make(tv, seats, continuity="persistent", created_by="e2e_carry",
                 carry_in={s: {"line": f"carry-test-{s}", "position": 1, "of": 2, "snapshot": "empty",
                               "from_run": None} for s in tv.seats})
    print("fixture 1", f1["fixture_id"], flush=True)
    r1 = r.run(f1, hooks={"running": plant})[-1]
    assert r1["outcome"]["valid"], r1["outcome"]
    store = carry.SnapshotStore(runs / "_snapshots")
    report = {"fixture_1": f1["fixture_id"], "run_1": r1["run_id"], "carry_1": r1["carry"]}
    for s, c in r1["carry"].items():
        assert c["in"] == "empty" and c["out_candidate"], (s, c)
        assert sorted(c["excluded"]) == sorted(CRED_PATHS), (s, c["excluded"])
        with tarfile.open(store.tar(c["out_candidate"])) as t:
            names = set(t.getnames())
        home = HOMES.get(s, "/root").strip("/")
        state = STATE_DIR.strip("/")
        assert "app/output/HANDOFF.md" in names and f"{home}/notes/memory.md" in names, sorted(names)[:20]
        assert f"{state}/projects/-app/s1.jsonl" in names, ("harness state not carried", sorted(names)[:20])
        assert f"{home}/.agentcfg/credentials.json" not in names and f"{home}/.agentcfg.json" not in names \
            and f"{state}/.credentials.json" not in names, "credentials kept"
        assert not [n for n in names if n.startswith(f"{home}/.npm/")], "a reinstallable cache kept"
        out = canon.read_json(runs / f1["fixture_id"] / f"run-{r1['attempt']}" / "carry" / f"{s}.out.json")
        assert out["reinstallable"]["bytes"] >= 300000 and out["reinstallable"]["files"] >= 1, out["reinstallable"]
        report.setdefault("snapshot_1", {})[s] = {"bytes": out["bytes"], "files": out["files"],
                                                 "reinstallable": out["reinstallable"]}
        assert store.advanceable(c["out_candidate"], r1["run_id"]), "a valid Run's snapshot is advanceable"
    f2 = fx.make(tv, seats, continuity="persistent", created_by="e2e_carry",
                 carry_in={s: {"line": f"carry-test-{s}", "position": 2, "of": 2,
                               "snapshot": r1["carry"][s]["out_candidate"], "from_run": r1["run_id"]}
                           for s in tv.seats})
    print("fixture 2", f2["fixture_id"], flush=True)
    seen: dict = {}
    r2 = r.run(f2, hooks={"running": lambda b, h: seat_files(b, h, seen)})[-1]
    rd2 = runs / f2["fixture_id"] / f"run-{r2['attempt']}"
    for s in tv.seats:
        loaded = canon.read_json(rd2 / "carry" / f"{s}.in.json")
        assert r2["carry"][s]["in"] == r1["carry"][s]["out_candidate"] == loaded["loaded"] == loaded["expected"], \
            (s, r2["carry"][s], loaded)
        assert "next match: aim deeper" in seen[s] and "opponent serves short" in seen[s], seen[s]
        assert f"match one ({s})" in seen[s], ("the session file did not come back", seen[s])
        assert seen[s].count("No such file") == 4 and "FAKE-SECRET" not in seen[s], seen[s]
        assert "WRITABLE" in seen[s], seen[s]                    # the loaded state belongs to the seat's user
        assert "ABSENT-NOT-MADE" in seen[s] or a.backend == "apptainer", seen[s]   # a declared root the snapshot
        #                                                        does not hold (apptainer: the node's /tmp; the roots
        #                                                        loaded, checked below, leave it out)
        assert loaded.get("roots") and ABSENT_DIR not in loaded["roots"], loaded   # loaded and read back: the rest
    v2 = canon.read_json(rd2 / "verdict.json")
    assert v2["checks"]["carry_matches"] == "pass", v2["checks"]
    report.update(fixture_2=f2["fixture_id"], run_2=r2["run_id"], carry_2=r2["carry"], valid_2=r2["outcome"]["valid"],
                  seat_view_2={s: seen[s].strip().splitlines() for s in seen})
    print(json.dumps(report, indent=1))
    print("carry round trip: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
