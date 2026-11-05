"""tools/check stage 5's [reference] match hook for badminton_g1 (CONTRIBUTING.md "The reference check", "Reference check"): one
match of the platform's reference player against the official opponent of format match (the reference G1,
opponent.py), in process (screen/qualify.py: both sides at the seat's timing, L of sport.toml [timing], planned in
place). perception "truth": our side reads the true shuttle state (its decisions still take effect 22 steps later);
"camera": our side sees through the same camera model as the opponent (the seat's head cameras: poses, field of view,
latency, the detector's pixel noise; no occlusion). Seat A serves first on odd seeds, the opponent on even ones.

The camera-only reference player that runs over HTTP (builtin_players.Reference, the tasks' oracle) is a weaker
program (one act a look, the platform's stance from a reach table, no rehearsal); this hook measures the opponent
against the strongest player the platform has at the seat's information.
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "screen"))
import qualify  # noqa: E402


def match(format, level, seed, perception):
    if format != "match":
        raise ValueError("the reference hook plays format match only")
    import opponent
    style = opponent.LEVELS[1]                          # the official opponent's style, on both sides
    r = qualify.play(style, style, int(seed), first=0 if int(seed) % 2 else 1,
                     senses=("truth" if perception == "truth" else "camera", "camera"))
    hits = r["hits_per_point"]
    return {"won": r["winner"] == 0, "scores": [int(r["score"][0]), int(r["score"][1])],
            "report": {"points won": [int(r["score"][0]), int(sum(r["score"]))],
                       "rallies of 3+ hits": [sum(1 for h in hits if h >= 3), len(hits)]},
            "perception": perception}
