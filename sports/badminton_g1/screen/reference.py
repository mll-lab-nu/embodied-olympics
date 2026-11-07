"""tools/check stage 5's [reference] match hook for badminton_g1 (CONTRIBUTING.md "The reference check", "Reference check"): one
match of the platform's reference player (the reference G1's centre-safe style, the official opponent until 11-06)
against format match's official opponent at a level, in process: the Engineer track's (the released one; a
joint-layer program, opponent.CAMERA_LEVELS: screen/ladder.py, the opponent at the Engineer task's timing; our
side's decisions at the skill layer's L) or, with REFERENCE_TRACK=athlete, the Athlete track's (a style of the
reference G1, opponent.LEVELS: screen/qualify.py, both sides at the skill layer's L). perception "truth": our side reads the true shuttle state (its decisions still take effect L steps later);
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

REF_STYLE = "safe"                                      # the platform's reference player (the centre-safe style)


def match(format, level, seed, perception):
    if format != "match":
        raise ValueError("the reference hook plays format match only")
    import opponent
    first = 0 if int(seed) % 2 else 1
    if os.environ.get("REFERENCE_TRACK", "engineer") == "engineer":   # the released track: the joint-layer levels
        import ladder                                   # (opponent.CAMERA_LEVELS, screen/ladder.py, in place)
        r = ladder.play("Rt" if perception == "truth" else "S1", f"L{int(level or 1)}", int(seed), first)
    else:                                               # the Athlete track: the reference G1's styles (opponent.LEVELS)
        r = qualify.play(REF_STYLE, opponent.LEVELS[int(level or 1)], int(seed), first=first,
                         senses=("truth" if perception == "truth" else "camera", "camera"))
    hits = r["hits_per_point"]
    return {"won": r["winner"] == 0, "scores": [int(r["score"][0]), int(r["score"][1])],
            "report": {"points won": [int(r["score"][0]), int(sum(r["score"]))],
                       "rallies of 3+ hits": [sum(1 for h in hits if h >= 3), len(hits)]},
            "perception": perception}
