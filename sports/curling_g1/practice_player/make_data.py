"""Makes data.json beside this file, the practice player's release model, from the seat's toolkit alone: every command
of lower.Hands (both spins, delivery angles ANGLES, push speeds PUSH) rehearsed by lib/slide.py (the match's delivery
bit for bit), and the stone's state at the release recorded.

    python3 sports/curling_g1/practice_player/make_data.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lower  # noqa: E402

ANGLES = [-5.0, 0.0, 5.0]
PUSH = [round(1.4 + 0.1 * i, 2) for i in range(21)] + [lower.PUSH_MAX]


def main():
    H = lower.Hands()
    out = {"about": "the practice player's release model (make_data.py): per spin, [angle][push] the stone at the "
                    "release of lower.Hands.command(push, angle, spin), rehearsed by the toolkit's lib/slide.py",
           "angles": ANGLES, "push": PUSH}
    for spin in ("ccw", "cw"):
        tab = {k: [] for k in ("speed", "dir_off", "x_off", "y", "omega")}
        for a in ANGLES:
            row = {k: [] for k in tab}
            for p in PUSH:
                c = H.command(p, a, spin)
                pl = c["plan"]
                r = H.R.run(c["accel"], a, rows=pl["rows"], k0=pl["k0"], tau=pl["tau"], release_s=c["release_s"])
                if r["fault"] or r["touched_stone"] or r["spin"] != spin:
                    raise SystemExit(f"{spin} angle {a} push {p}: {r['fault']} touched {r['touched_stone']} "
                                     f"spin {r['spin']}")
                row["speed"].append(round(r["speed"], 6))
                row["dir_off"].append(round(r["direction_deg"] - a, 6))
                row["x_off"].append(round(r["x"] - r["y"] * math.tan(math.radians(a)), 6))
                row["y"].append(round(r["y"], 6))
                row["omega"].append(round(r["omega"], 4))
                print(spin, a, p, {k: v[-1] for k, v in row.items()}, flush=True)
            for k in tab:
                tab[k].append(row[k])
        out[spin] = tab
    (HERE / "data.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
