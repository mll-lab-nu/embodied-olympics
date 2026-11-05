"""Core 0.5.36 (Chi 11-05, "save everything"): the practice service's operation journal (core/practicelog.py).

Unit part (standard library): new / set / step batches / end / refused records, the batch rules (another operation
of the world, done, BATCH_S, BATCH_CALLS), the hash chain (verify(); a changed or dropped line breaks it), a restarted
service going on with the file's chain, a long scene cut with its sha256, an unwritable path never failing a call.
Service part (the realtime fixture core/tests/fixture; numpy + MuJoCo, run in the sim image as core/tests/
test_practice.py): the HTTP service writes the journal for every POST (new, refused new, step, observe, close).

    python3 core/tests/test_practice_journal.py           (repository root)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import practicelog  # noqa: E402


def lines(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x]


def test_records_and_chain():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "j", "journal.jsonl")
        j = practicelog.Journal(p, "A")
        j.start(opponents=["none", "practice_player"])
        j.new({"seed": 4, "opponent": "practice_player", "scene": {"ball": [1, 2]}, "first": "you"}, 200,
              {"id": "w1", "seats": ["A"]})
        j.new({"seed": 5, "opponent": "L1"}, 400, {"error": "opponent must be one of [...]"})
        for k in range(3):
            j.call("step", "w1", {"id": "w1", "acts": [{"v": 1}, {"v": 2}], "n": 5}, 200,
                   {"now": {"t": 0.1 * (k + 1), "score": [0, k], "pos": [1, 2, 3]}})
        j.call("observe", "w1", {"id": "w1", "truth": True}, 200, {"now": {"t": 0.3}})
        j.set({"id": "w1", "speed": 3}, 200, {"ok": True})              # flushes the batch first
        j.call("step", "w1", {"id": "w1", "acts": [], "n": 2}, 200, {"now": {"t": 0.5}, "done": True,
                                                                     "result": {"winner": "A"}})
        j.call("rt:A/act", "w2", None, 200, None)
        j.refused("step", 409, "paused")
        j.end("w1", "close")
        j.close_all("service_stop")
        recs = lines(p)
        ops = [r["op"] for r in recs]
        assert ops == ["start", "new", "new", "steps", "set", "steps", "refused", "end", "steps", "stop"], ops
        assert recs[0]["format"] == practicelog.FORMAT and recs[0]["seat"] == "A"
        assert recs[1]["scene"] == {"ball": [1, 2]} and recs[1]["opponent"] == "practice_player"
        assert recs[2]["code"] == 400 and "opponent" in recs[2]["error"]
        b = recs[3]
        assert (b["calls"], b["steps"], b["acts"], b["observes"], b["truths"]) == (4, 15, 6, 1, 1), b
        assert b["last"]["now"] == {"t": 0.3}
        assert recs[5]["last"]["done"] is True and recs[5]["last"]["result"] == {"winner": "A"}   # done: written
        assert recs[7]["last"]["done"] is True                         # end carries the last summary
        assert recs[8]["world"] == "w2" and recs[8]["rt"] == {"A/act": 1}
        assert "pos" not in json.dumps(recs[3]["last"])                # generic keys only
        assert practicelog.verify(p) == {"lines": 10, "ok": True}
        raw = Path(p).read_text().splitlines()
        Path(p).write_text("\n".join(raw[:4] + raw[5:]) + "\n")       # a dropped line
        assert practicelog.verify(p)["ok"] is False
        Path(p).write_text("\n".join(raw).replace('"seed": 4', '"seed": 9') + "\n")   # a changed line
        assert practicelog.verify(p)["ok"] is False


def test_batches_by_time_and_count_and_resume():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "journal.jsonl")
        j = practicelog.Journal(p, "B")
        j.start()
        old = practicelog.BATCH_CALLS
        practicelog.BATCH_CALLS = 10
        try:
            for _ in range(25):
                j.call("step", "w", {"n": 1}, 200, {})
        finally:
            practicelog.BATCH_CALLS = old
        assert [r.get("calls") for r in lines(p) if r["op"] == "steps"] == [10, 10]
        j.batches["w"]["t_first"] -= practicelog.BATCH_S + 1       # an old batch: the reaper's tick writes it
        j.tick()
        assert [r.get("calls") for r in lines(p) if r["op"] == "steps"] == [10, 10, 5]
        j2 = practicelog.Journal(p, "B")                           # the service restarted: the chain goes on
        j2.start()
        j2.new({"seed": 1}, 200, {"id": "x"})
        assert practicelog.verify(p)["ok"] is True
        assert lines(p)[-1]["i"] == len(lines(p)) - 1


def test_cut_and_unwritable():
    big = {"heights": list(range(20000))}
    c = practicelog._cut(big)
    assert set(c) == {"cut", "sha256", "bytes"} and len(c["cut"]) == practicelog.FIELDS_MAX
    j = practicelog.Journal("/proc/nonexistent/x/journal.jsonl", "A")
    j.start()
    j.new({"seed": 1}, 200, {"id": "w"})                          # no exception: a journal never fails a call
    assert j.failed


def test_http_service_writes_the_journal():
    try:
        from core import practice
        from core.sport import MatchConfig
    except ImportError as e:                                       # the host without numpy / MuJoCo
        print("skip (run in the sim image):", e)
        return
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=7, slowdown=1.0, action_level="low")
    decl = {"devworld": {"opponents": ["none", "self"], "max_worlds": 2}}
    plugin = str(ROOT / "core" / "tests" / "fixture" / "plugin.py")
    worlds = practice.Worlds(plugin, cfg, "A", decl)
    with tempfile.TemporaryDirectory() as td:
        jp = os.path.join(td, "journal.jsonl")
        worlds.journal = practicelog.Journal(jp, "A")
        worlds.journal.start()
        srv = practice.make_server(worlds, practice.help_text(decl, worlds), 0)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        def call(ep, body):
            req = urllib.request.Request(f"http://127.0.0.1:{port}/{ep}", data=json.dumps(body).encode())
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())
        c, w = call("new", {"seed": 1, "first": "A"})
        assert c == 200, w
        assert call("new", {"seed": 1, "opponent": "L9"})[0] == 400
        assert call("step", {"id": w["id"], "acts": [{"type": "move", "v": 1, "entity": "e0"}], "n": 3})[0] == 200
        assert call("observe", {"id": w["id"]})[0] == 200
        assert call("close", {"id": w["id"]})[0] == 200
        srv.shutdown()
        recs = lines(jp)
        ops = [r["op"] for r in recs]
        assert ops == ["start", "new", "new", "steps", "end"], ops
        assert recs[1]["world"] == w["id"] and recs[1]["first"] == "A" and recs[1]["seats"] == ["A"]
        assert recs[2]["code"] == 400 and recs[2]["opponent"] == "L9"
        assert (recs[3]["steps"], recs[3]["acts"], recs[3]["observes"]) == (3, 1, 1)
        assert recs[3]["last"]["now"]["step"] == 3
        assert recs[4]["why"] == "close"
        assert practicelog.verify(jp)["ok"]


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        try:
            fn()
            print("ok  ", name, flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print("FAIL", name, flush=True)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} practice journal tests passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
