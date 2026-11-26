"""core 0.5.41: delta observation replies rebuild exactly the plain replies' objects over the first STEPS steps of
soccer_ssl's golden duel, with a hidden dummy seed and with a public one (tools/realtime/wire_identity.py; the whole
match: tools/realtime/release_gate.sh).
    python3 sports/soccer_ssl/tests/test_wire_identity.py [STEPS]     (in the sim image; default 2000)"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def test_golden_duel_slice(steps=2000):
    ep = REPO / "sports" / "soccer_ssl" / "golden" / "duel-s1-A-reference" / "episode.jsonl.gz"
    for mode in ("hidden", "dev"):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "wire.json"
            p = subprocess.run([sys.executable, str(REPO / "tools" / "realtime" / "wire_identity.py"), str(ep), mode,
                                str(out), str(steps)], capture_output=True, text=True)
            assert p.returncode == 0, p.stderr[-3000:]
            res = json.loads(out.read_text())
            print(mode, res["counts"], res["wire_stats"])
            assert res["identical"] and res["packets_changed_while_shown"] == 0 and res["counts"]["compared"] > steps


if __name__ == "__main__":
    test_golden_duel_slice(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
    print("ok")
