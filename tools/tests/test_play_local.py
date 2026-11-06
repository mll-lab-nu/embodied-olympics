"""tools/play_local.py: the README's first match (hello, in process) runs and its episode replays in a fresh process.
No camera images (the random players do not look), so no GL is needed.
    python3 tools/tests/test_play_local.py"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_hello_duel_plays_and_replays():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "hello-duel"
        p = subprocess.run([sys.executable, str(REPO / "tools/play_local.py"), "hello", "--format", "duel", "--seed",
                            "3", "--players", "random", "--no-render", "--out", str(out)],
                           capture_output=True, text=True, cwd=REPO, timeout=600)
        assert p.returncode == 0, p.stderr[-2000:]
        r = json.loads(p.stdout)
        assert r["winner"] in ("A", "B") and set(r["scores"]) == {"A", "B"} and (out / "episode.jsonl").is_file()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / "framework"),
                                                           str(REPO / "sports/hello")]))
        q = subprocess.run([sys.executable, "-m", "core.episode", "sports/hello/plugin.py", str(out)],
                           capture_output=True, text=True, cwd=REPO, env=env, timeout=600)
        assert q.returncode == 0, q.stderr[-2000:]
        got = json.loads((out / "replay_check.json").read_text())
        assert got["state_sha"] == r["digest"] and got["scores"] == r["scores"], (got, r)


def test_unknown_sport_and_bad_players_refused():
    for args in (["no_such_sport"], ["hello", "--players", "nobody"]):
        p = subprocess.run([sys.executable, str(REPO / "tools/play_local.py"), *args], capture_output=True, text=True,
                           cwd=REPO, timeout=120)
        assert p.returncode == 2, (args, p.stderr[-500:])


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
