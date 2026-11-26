"""core 0.5.41: soccer_ssl's golden matches replay identically on the native path and on the Python path, step for
step (world state + every seat's observation bytes), in the portable float mode, over the first STEPS steps of each
case (tools/realtime/replay_identity.py; whole matches: tools/realtime/release_gate.sh).
    python3 sports/soccer_ssl/tests/test_native_replay.py [STEPS]     (in the sim image; default 3000)"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CASES = ("duel-s1-A-reference", "match-L2-s1-reference")


def test_golden_slices(steps=3000):
    required = (os.environ.get("EO_NATIVES_REQUIRED") or "").strip() == "1" or os.path.isfile("/opt/eo-native/natives.json")
    for case in CASES:
        ep = REPO / "sports" / "soccer_ssl" / "golden" / case / "episode.jsonl.gz"
        cmd = [sys.executable, str(REPO / "tools" / "realtime" / "replay_identity.py"), str(ep), "--steps", str(steps)]
        p = subprocess.run(cmd + ([] if required else ["--allow-python"]), capture_output=True, text=True)
        print(case, p.stdout[-600:], p.stderr[-2000:])
        assert p.returncode == 0, f"{case}: rc {p.returncode}"


if __name__ == "__main__":
    test_golden_slices(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
    print("ok")
