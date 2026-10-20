"""The seat's spec (IMPL-CORE item 7; eo-seat/1 9.8, instruction_design_1020.md §6): `game spec` names the opponents
and teammates by the fixture's anonymous pseudonyms only (RO_FIXTURE `codes`, else RO_SEAT_CODES; empty when the
Run gives none), never a model or harness (versions.players is gone), and a platform opponent by its category;
`game rules` prints the seat's RULES.md (RO_RULES, default /opt/rules/RULES.md) without the network; `game resign`.
Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_seat_spec.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import test_core as tc  # noqa: E402

from core import taskspec  # noqa: E402


class env:
    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kw}
        for k, v in self.kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        taskspec.reset()

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        taskspec.reset()


def test_spec_names_opponents_by_pseudonym_only():
    with env(RO_SEAT_CODES="A=Opponent-7,B=Opponent-12", RO_PLAYER_CONFIG_A="opus-cc@v3",
             RO_PLAYER_CONFIG_B="astra-codex@v2"):
        svc, post = tc.service(["A", "B"], fmt="duel")
    try:
        spec = svc.spec("A")[1]
        sl = spec["slots"]
        assert sl["you"] == {"seat": "A", "side": "A", "robots": ["e0", "e1"]}, sl["you"]
        assert sl["teammates"] == [] and sl["opponents"] == [
            {"side": "B", "kind": "entrant", "seats": [{"seat": "B", "code": "Opponent-12"}], "robots": ["e0", "e1"]}]
        text = json.dumps(spec)
        assert "astra" not in text and "opus" not in text and "players" not in spec["versions"], spec["versions"]
        assert svc.versions["players"] == {"A": "opus-cc@v3", "B": "astra-codex@v2"}      # kept for the records
        assert spec["continuity"] == {"mode": "fresh"} and spec["first"] is None
    finally:
        svc.end("collected")
        tc.finish(svc)


def test_spec_teammates_from_a_fixture_file_and_no_codes_left_empty():
    d = Path(tempfile.mkdtemp(prefix="spec-fx-"))
    (d / "fixture.json").write_text(json.dumps({
        "schema": "eo-fixture/1", "fixture_id": "F-0009", "codes": {"A1": "Opponent-3", "A2": "Opponent-3",
                                                                    "B1": "Opponent-5", "B2": "Opponent-8"},
        "continuity": "persistent", "carry_in": {"A1": {"line": "x", "position": 2, "snapshot": "empty",
                                                        "from_run": None}}}))
    sides = {"A1": "home", "A2": "home", "B1": "away", "B2": "away"}
    with env(RO_FIXTURE=str(d / "fixture.json")):
        svc, post = tc.service(list(sides), sides)
    try:
        sl = svc.spec("A1")[1]["slots"]
        assert sl["teammates"] == [{"seat": "A2", "code": "Opponent-3", "robots": ["e0", "e1"]}], sl
        assert sl["opponents"][0]["seats"] == [{"seat": "B1", "code": "Opponent-5"},
                                               {"seat": "B2", "code": "Opponent-8"}], sl
        assert svc.spec("A1")[1]["continuity"] == {"mode": "persistent", "position": 2}
        assert svc.spec("B1")[1]["continuity"] == {"mode": "persistent"}
    finally:
        svc.end("collected")
        tc.finish(svc)
    svc, post = tc.service(["A", "B"], fmt="duel")                  # no codes from the Run: left empty
    try:
        assert svc.spec("B")[1]["slots"]["opponents"][0]["seats"] == [{"seat": "A", "code": ""}]
    finally:
        svc.end("collected")
        tc.finish(svc)


def test_spec_platform_opponent_by_category():
    svc, post = tc.turn_service(["A"], fmt="single")
    try:
        opp = svc.spec("A")[1]["slots"]["opponents"]
        assert [o["kind"] for o in opp] == (["platform"] if svc.m.tiebreaks() else []), opp
    finally:
        svc.end("collected")
        tc.finish(svc)
    from core.service import platform_category
    assert platform_category({"kind": "scripted", "level": "L1"}) == \
        "a scripted player built into the world (level L1)"
    assert platform_category({"kind": "policy"}) == "a reinforcement-learned player built into the world"


def game(*args, **envs):
    """Run core/game.py as the seat's `game` command (ro_client and ro_taskspec next to it)."""
    import shutil
    work = Path(tempfile.mkdtemp(prefix="spec-game-"))
    (work / "game").write_text((ROOT / "core" / "game.py").read_text().replace("@@COMMANDS@@", "{}")
                               .replace("@@SHORTCUTS@@", ""))
    shutil.copy(ROOT / "core" / "client.py", work / "ro_client.py")
    shutil.copy(ROOT / "core" / "taskspec.py", work / "ro_taskspec.py")
    return subprocess.run([sys.executable, str(work / "game"), *args], capture_output=True, text=True, timeout=60,
                          env={**os.environ, **envs}, cwd=work)


def test_game_rules_prints_the_seat_rules_file():
    d = Path(tempfile.mkdtemp(prefix="spec-rules-"))
    (d / "RULES.md").write_text("# Rules\n\n- first to 5 points\n")
    r = game("rules", RO_RULES=str(d / "RULES.md"))
    assert r.returncode == 0 and r.stdout == "# Rules\n\n- first to 5 points\n", (r.stdout, r.stderr)
    r = game("rules", RO_RULES=str(d / "missing.md"))
    assert r.returncode != 0 and "game rules" in r.stderr, (r.returncode, r.stderr)


def test_game_resign_over_http():
    from core.http import make_server
    import socket
    import threading
    svc, post = tc.service(["A", "B"], fmt="duel")
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    srv = make_server(svc, ("A", "B"), {}, port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for s in "AB":
            post["start"](s, {})
        t = time.time()
        while svc.phase != "running" and time.time() - t < 10:
            time.sleep(0.01)
        r = game("resign", SIM_URL=f"http://127.0.0.1:{port}", SEAT="B")
        out = json.loads(r.stdout)
        assert out["accepted"] == "resign" and out["effect"] == "side_loses", r.stdout
        fin = tc.finish(svc)
        assert fin["reason"] == "resigned" and fin["match_winner"] == "A", fin
    finally:
        srv.shutdown()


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
