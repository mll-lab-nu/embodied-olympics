"""soccer_ssl: the post-match analysis (sports/soccer_ssl/diagnose.py, core/diagnose.py diag/1) on a short in-process
match of the camera reference against L2. Not an exploit test (tools/check does not run it; the analysis is never in
the simulator). Run in the sport's image from the repository root (about 2 minutes):
    docker run --rm -v $PWD:/w -w /w -e MUJOCO_GL=osmesa ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 \\
        python3 sports/soccer_ssl/tests/test_diagnose.py
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
PLUGIN = str(HERE / "plugin.py")
for p in (str(ROOT), str(HERE), str(HERE / "screen")):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_roll_distance_matches_the_ball_model():
    import diagnose as DG

    # sliding 3.4 m/s^2 down to 5/7 of the launch speed, then rolling 0.45 m/s^2 (sport.toml S8)
    v0 = 3.0
    v1 = 3.0 * 5 / 7
    want = (v0 ** 2 - v1 ** 2) / (2 * 3.4) + v1 ** 2 / (2 * 0.45)
    assert abs(DG._roll_distance(v0) - want) < 1e-9


def test_reference_diagnosis_short_match():
    import diag_play

    d = Path(tempfile.mkdtemp(prefix="diag-ssl-"))
    # diagnose.py reads the Division B field and team (5 v 5): the B match format
    res = diag_play.play("ref", 2, 101, str(d), half=None, max_steps=1500, fmt="match_b")
    assert res["k"] == 1500
    r = subprocess.run([sys.executable, "-m", "core.diagnose", PLUGIN, str(d)], cwd=ROOT, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((d / "diag" / "summary.json").read_text())
    assert not s["errors"] and s["units"] > 0 and s["claims"] > 0, s
    claims = [json.loads(x) for x in (d / "diag" / "claims.jsonl").read_text().splitlines()]
    meet = [c for c in claims if c["quantity"] == "meet"]
    assert meet
    for c in meet:      # a meet claim's implied point lies within 0.25 m of the true ball path, its truth on it
        assert math.hypot(c["implied"][0] - c["truth"][0], c["implied"][1] - c["truth"][1]) <= 0.25 + 1e-3
        assert c["k_obs"] == c["k_cmd"] - __import__("diagnose").D_STEPS    # in-process: every act takes effect D steps later
    m = s["metrics"]["A"]
    assert m["a1_jitter"]["capability"] == "A1" and m["b3_swarm"]["capability"] == "B3"
    assert s["linkage"]["A"]["with_observation"] == s["linkage"]["A"]["acts"] > 0


if __name__ == "__main__":
    test_roll_distance_matches_the_ball_model()
    test_reference_diagnosis_short_match()
    print("ok")
