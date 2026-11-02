"""Core 0.5.16 (REPLAYOOM): the fresh-process replay streams the episode file. EpisodeRows reads the replayed rows one
line at a time and skips the diagnostic rows unparsed; replay() walks its rows twice and never holds them, folding
commands_sha and the reaction report in as it goes. These tests hold the new replay to the old in-memory one (copied
below as it was in core 0.5.15) on the realtime and turn fixtures, on files whose steps go back, on rows after the end,
and check that the live Episode no longer keeps its command rows. Standard library + numpy; run in the sim image:

    python3 core/tests/test_replay_stream.py
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
import time
import traceback
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import local  # noqa: E402
from core import episode as E  # noqa: E402
from core.outcome import decide  # noqa: E402
from core.sport import FINISHED, MatchConfig, sha_json  # noqa: E402

PLUGIN = str(Path(__file__).resolve().parent / "fixture" / "plugin.py")
SPORT = E.load_plugin(PLUGIN)


def old_replay(sport, rows: list[dict]) -> dict:
    """core 0.5.15's replay() (every row in memory), the reference the streamed one must equal."""
    head = next(r for r in rows if r["ev"] == "header")
    cfg = E.header_cfg(head)
    match = sport.build(cfg)
    rep = [r for r in rows if r["ev"] in E.REPLAYED and r["ev"] != "header"]
    end = next((r for r in rep if r["ev"] == "end"), None)
    forfeits: list = []
    retired: list = []
    if sport.protocol == "turn":
        for r in rep:
            E._dispatch(match, r, forfeits, retired)
    else:
        at: dict = {}
        for r in rep:
            at.setdefault(int(r["k"]), []).append(r)
        k_end = int(end["k"]) if end else max(at, default=0)
        while True:
            for r in at.pop(match.k, []):
                E._dispatch(match, r, forfeits, retired)
            if match.phase().state == FINISHED or match.k >= k_end:
                break
            match.step()
        if at:
            raise ValueError(f"rows after the end of the match at steps {sorted(at)[:5]}")
    fo = forfeits[0] if forfeits else None
    out = decide(match, fo["seat"] if fo else None, fo["why"] if fo else None, cfg.side_list(), cfg.side_of,
                 retired, draw_after=cfg.draws)
    return {"state_sha": match.state_digest(), "scores": match.scores(), "winner": out.winner,
            "ranking": out.ranking, "decided_by": out.decided_by, "k": match.k,
            "finished": match.phase().state == FINISHED,
            "commands_sha": sha_json([{k: v for k, v in r.items() if k not in ("ts", "wall")} for r in rep]),
            "source_sha": head.get("source_sha"), "revision": head.get("revision"), "cfg": head["cfg"],
            "continuous": None,
            "reaction": None if sport.protocol == "turn" else
            E.reaction_report(rep, cfg.seats, *(int((head.get("timing") or {}).get(k) or 0)
                                                for k in ("effect_delay_steps", "layer_delay_steps")))}


class Mover:
    def __init__(self, seed):
        self.rnd = random.Random(seed)

    def act(self, view):
        return {"type": "move", "entity": "e0", "v": round(self.rnd.uniform(-0.3, 0.3), 3)}


def episode(seed=1, every=1) -> Path:
    d = Path(tempfile.mkdtemp(prefix="core-test-stream-"))
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=seed, slowdown=1.0)
    local.play(SPORT, cfg, {"A": Mover(seed), "B": Mover(seed + 7)}, data=d, render=False, plugin=PLUGIN, every=every)
    # the live service's command rows carry seen / received_step (local play's do not): add them, some None
    rnd, out = random.Random(seed), []
    for line in (d / "episode.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["ev"] == "cmd":
            r["seen"] = None if rnd.random() < 0.05 else int(r["k"]) - rnd.randint(0, 4)
            r["received_step"] = None if rnd.random() < 0.05 else int(r["k"]) - rnd.randint(0, 2)
        out.append(json.dumps(r) + "\n")
    (d / "episode.jsonl").write_text("".join(out))
    return d / "episode.jsonl"


def test_streamed_replay_equals_the_old_one():
    for seed, every in ((1, 1), (2, 5), (3, 3)):
        path = episode(seed, every)
        rows = E.read_rows(path)
        ref = old_replay(SPORT, rows)
        for got in (E.replay(SPORT, rows), E.replay(SPORT, E.EpisodeRows(path))):
            assert {k: got[k] for k in ref} == ref
        assert ref["reaction"]["by_seat"]["A"]["acts"] > 0


def test_episode_rows_skip_diagnostics_unparsed_and_keep_the_replayed_rows():
    path = episode(4)
    rows = E.read_rows(path)
    want = [r for r in rows if r["ev"] in E.REPLAYED]
    assert list(E.EpisodeRows(path)) == want
    assert list(E.EpisodeRows(path)) == want                       # every iteration reads the file again
    # a diagnostic line is never parsed (a torn one does not stop the replay); an odd line is parsed for its kind
    odd = Path(tempfile.mkdtemp(prefix="core-test-stream-")) / "episode.jsonl"
    lines = path.read_text().splitlines()
    extra = ['{"ev": "observe", "torn', "", '{"k": 0, "ev": "observe"}', '{"ev": "act\\u005freceived", "k": 1}']
    odd.write_text("\n".join(lines[:3] + extra + lines[3:]) + "\n")
    assert list(E.EpisodeRows(odd)) == want
    assert E.replay(SPORT, E.EpisodeRows(odd))["state_sha"] == old_replay(SPORT, rows)["state_sha"]


def test_steps_that_go_back_and_rows_after_the_end_as_before():
    path = episode(5)
    rows = E.read_rows(path)
    rep = [r for r in rows if r["ev"] == "cmd"]
    # the same rows, two of them moved ahead of rows of earlier steps (never written so by the service)
    a, b = rep[40], rep[3]
    moved = [r for r in rows if r is not a and r is not b]
    i = moved.index(rep[2])
    moved[i:i] = [a, b]
    ref, got = old_replay(SPORT, moved), E.replay(SPORT, moved)
    assert {k: got[k] for k in ref} == ref
    # rows after the end row's step (before it in the file: steps go back; after it: streamed): the same error
    end = next(r for r in rows if r["ev"] == "end")
    i_end = rows.index(end)
    late = [dict(rep[-1], k=int(end["k"]) + 5), dict(rep[-1], k=int(end["k"]) + 9)]
    for bad in (rows[:i_end] + late + rows[i_end:], rows + late):
        errs = []
        for f in (old_replay, E.replay):
            try:
                f(SPORT, bad)
                errs.append(None)
            except ValueError as exc:
                errs.append(str(exc))
        assert errs[0] is not None and errs[0].startswith("rows after the end") and errs[0] == errs[1], errs


def test_live_episode_keeps_no_command_rows():
    """Episode keeps the digest, the count and the reaction report's four fields (32 bytes a row), not the rows."""
    d = Path(tempfile.mkdtemp(prefix="core-test-stream-"))
    ep = E.Episode(d / "episode.jsonl")
    rnd = random.Random(9)
    big = {"type": "robot_control",
           "commands": [{"id": i, "move": [rnd.random() for _ in range(3)]} for i in range(11)]}
    tracemalloc.start()
    for k in range(4000):
        for seat in "AB":
            ep.write("cmd", k=k, seat=seat, cmd=big, seen=k - rnd.randint(0, 3), received_step=k - rnd.randint(0, 2))
        ep.write("act_received", seat="A", k=k, decision=big)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert not hasattr(ep, "commands") and ep.n_commands == 8000 and len(ep.reactions) == 8000
    assert peak < 2_000_000, peak                                   # was ~8000 rows x ~3 kB
    rows = [r for r in E.read_rows(d / "episode.jsonl") if r["ev"] == "cmd"]
    assert E.reaction_report(ep.reactions.copy().rows(), ("A", "B"), 0, 1) == E.reaction_report(rows, ("A", "B"), 0, 1)
    assert ep.commands_sha() == sha_json([{k: v for k, v in r.items() if k not in ("ts", "wall")} for r in rows])


def test_streaming_holds_one_row_at_a_time():
    """Walking EpisodeRows over a file of large diagnostic and command rows allocates about one row at a time."""
    d = Path(tempfile.mkdtemp(prefix="core-test-stream-"))
    pad = [round(0.001 * i, 6) for i in range(150)]
    with open(d / "episode.jsonl", "w") as f:
        f.write(json.dumps({"ev": "header", "cfg": {}}) + "\n")
        for k in range(20000):
            f.write(json.dumps({"ev": "act_received", "k": k, "decision": pad}) + "\n")
            f.write(json.dumps({"ev": "cmd", "k": k, "seat": "A", "cmd": pad}) + "\n")
    tracemalloc.start()
    n = sum(1 for _ in E.EpisodeRows(d / "episode.jsonl"))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert n == 20001 and peak < 1_000_000, (n, peak)                # the file is ~60 MB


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
