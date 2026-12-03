"""B9 of tennis_g1 (the feasibility gate; release plan 4.2 item 1: an upper-bound player under the real limits returns
at least 90 % of the legal serves): the record tests/b9_record.json is built from the evidence in tests/b9/ (gzipped,
copies of the result JSONs of the runs below, with the run hosts' working-directory prefixes in
their arguments written as <work>/) by this module, and test_tennis_g1.py recomputes it.

The player: two G1s driven by our trained controller (trained/weights.toml: rally_f3 for the rally and the return since
tennis_g1-6, rally_c3 before; serve_s1c2 for the drop serve) through this world's joint interface, judged by this world's referee (sim/referee.py),
on the default venue (sim/court.py "red_g1") with the drop serve (D13); the controller reads the ball's true state (an
upper bound, information only). The runs live outside the repository (the training harness, eo/train/harness/):

  ladder     eo/train/harness/sweep.sh, court "11.0x5.5_n080 5.5 2.75 0.80" (2026-10-26): the venue set in memory on
             the tennis-g1 worktree's world (identical to this revision's default), reaction delay 0:
             g1game_drive.py --points 20 --seed 21 (the 20-point referee game), g1world_rally.py --seed 101 / 102 (one
             robot rallying in this world's ball model), court_eval.py serve --seed 361 / 362 (the drop serve in the
             training harness's physics)
  release    eo/tennis_rel/b9/run_b9.sh (2026-10-27): eo/tennis_rel/b9/g1game_drive_rel.py = g1game_drive.py on THIS
             worktree's default venue and rules (REPO_VENUE=1: no in-memory venue, no DROP_SERVE override) with the
             seat's reaction delay (B9_DELAY=1: a command takes effect one control step after the state it answers);
             seeds 21-24, 20 points each; plus seed 21 at delay 0 (it reproduces the ladder's game point for point);
             revision 4 (D = 2): the same at B9_DELAY=2 (release_games_d2, the gate set of revisions 4-5)
  tennis_g1-6 (core 0.5, robot library g1-7; agent T6, 2026-10-31): the T6 copy of that driver (outside the repository:
             t6/b9/g1game_drive_t6.py) reads the joints through the sensors as a seat does (arbiter.measured: bodies/
             sensing.py's quantum and noise, World(sensing_seed=seed)) with F3 (the reference program's network) +
             S1C2: at B9_DELAY=0 (no reaction delay, core 0.5.0) release_games_d0_sensing_f3 FAILED the gate (65/80:
             the drop serve lands 0.4 m deeper from the left half); with the trained players' own timing of option 1
             (every command, the toss included, 2 steps after its state: B9_DELAY=2 B9_TOSS_DELAY=1, as the levels
             and the reference program since tennis_g1-6) release_games_p2_f3, the gate set of tennis_g1-6..9
  tennis_g1-10 (2026-11-05, a 48-vCPU CPU VM): the receiver placed at the centre of the serve's
             service court (sim/court.py) and the trained players' home rule (GAME_RECV_HOME=1: the receiver's home
             moves to the ready spot once its return is struck); the same driver (its harness's ATHLETE metadata read
             from trained/meta.json, equal to the m14_11 ONNX's: no onnxruntime on the VM), REPO_VENUE=1 B9_DELAY=2
             B9_TOSS_DELAY=1, seeds 21-24, 20 points, with level 3's rally network c8 (level 4 until tennis_g1-10) (release_games_p2_c8_p05, the
             gate set) and with F3 (release_games_p2_f3_p05, for comparison)

To rerun (CPU, about 30 min a game; the harness needs its own venv with onnxruntime for ATHLETE's m14_11 ONNX metadata):
    REPO_VENUE=1 B9_DELAY=2 B9_TOSS_DELAY=1 TG_SPORT=sports/tennis_g1 PYTHONPATH=. MUJOCO_GL=egl python -B t6/b9/g1game_drive_t6.py \
        --points 20 --seed 21 --rally sports/tennis_g1/trained/F3.npz --serve sports/tennis_g1/trained/S1C2.npz \
        --target-x 2.5 --out G.json            (tennis_g1-6; the earlier sets: eo/tennis_rel/b9/g1game_drive_rel.py)
then  python3 sports/tennis_g1/tests/b9.py summary G.json   (and copy G.json gzipped into tests/b9/, `record`).

    python3 tests/b9.py summary FILE.json[.gz] ...    the numbers of referee games
    python3 tests/b9.py record                        rewrite tests/b9_record.json from tests/b9/
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "b9"
RECORD = HERE / "b9_record.json"
GATE = 0.90                                         # returns of serve in / points with a good serve

LADDER_GAME = "ladder_game_11.0x5.5_n080_s21_d0.json.gz"
LADDER_RALLY = ("ladder_rally_11.0x5.5_n080_s101.json.gz", "ladder_rally_11.0x5.5_n080_s102.json.gz")
LADDER_SERVE = ("ladder_serve_11.0x5.5_n080_s361.json.gz", "ladder_serve_11.0x5.5_n080_s362.json.gz")
LARGER_GAME = "ladder_game_12.8x6.1_n838_s21_d0.json.gz"
RELEASE_GAMES = tuple(f"game_red_g1_d1_s{s}.json.gz" for s in (21, 22, 23, 24))
RELEASE_GAMES_D2 = tuple(f"game_red_g1_d2_s{s}.json.gz" for s in (21, 22, 23, 24))   # revision 4: D = 2
RELEASE_GAMES_D0N_F3 = tuple(f"game_red_g1_d0n_f3_s{s}.json.gz" for s in (21, 22, 23, 24))   # tennis_g1-6: D = 0,
                                                                                            # the joint sensors, F3
RELEASE_GAMES_P2_F3 = tuple(f"game_red_g1_p2_f3_s{s}.json.gz" for s in (21, 22, 23, 24))     # + the players' 2 steps
RELEASE_GAMES_P2_C8_P05 = tuple(f"game_red_g1_p2_c8_p05_s{s}.json.gz" for s in (21, 22, 23, 24))   # tennis_g1-10: the
RELEASE_GAMES_P2_F3_P05 = tuple(f"game_red_g1_p2_f3_p05_s{s}.json.gz" for s in (21, 22, 23, 24))   # box-centre placement
REPRO_GAME = "game_red_g1_d0_s21.json.gz"


def load(name) -> dict:
    p = Path(name) if Path(name).is_file() else EVIDENCE / name
    raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
    return json.loads(raw)


def sha256_of(name) -> str:
    p = EVIDENCE / name
    return hashlib.sha256(gzip.decompress(p.read_bytes())).hexdigest()


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 3), round(c + h, 3)]


def shot_outcomes(ev, half_w, half_l):
    """Per hit of a point's referee events: (index from 1, side, outcome in | out | net | not_over | volleyed | none)
    (the training harness's analyze_game.py, unchanged)."""
    out = []
    hits = [i for i, e in enumerate(ev) if e["kind"] == "hit"]
    for n, i in enumerate(hits):
        s = ev[i]["side"]
        res = "none"
        for e in ev[i + 1:]:
            if e["kind"] == "net":
                res = "net"
                break
            if e["kind"] == "bounce":
                y_opp = e["y"] if s == "A" else -e["y"]          # > 0: the opponent's half seen from the hitter
                res = "not_over" if y_opp <= 0 else ("in" if abs(e["x"]) <= half_w and y_opp <= half_l else "out")
                break
            if e["kind"] == "hit":
                res = "volleyed"
                break
        out.append((n + 1, s, res))
    return out


def game_numbers(games: list[dict]) -> dict:
    """Serves, returns of serve (the receiver's shot lands in), rally shots from the third hit on, hits, falls, lets
    and the self-contact peak over referee games (g1game_drive.py JSONs)."""
    pts = [p for g in games for p in g["points"]]
    ret_n = ret_in = 0
    r3 = Counter()
    for g in games:
        v = g["summary"]["venue"]
        for p in g["points"]:
            sh = shot_outcomes(p["events"], v["court_x"], v["court_y"])
            if any(s["verdict"] == "good" for s in p["serves"]):
                ret_n += 1
                ret_in += any(x[0] == 2 and x[2] == "in" for x in sh)
            r3.update(x[2] for x in sh if x[0] >= 3)
    n3 = sum(r3.values())
    sm = [g["summary"] for g in games]
    return dict(points=len(pts), serves_good=sum(s["serves_good"] for s in sm),
                serves_total=sum(s["serves_total"] for s in sm),
                return_of_serve=dict(n=ret_n, in_=ret_in, rate=round(ret_in / ret_n, 4) if ret_n else None,
                                     wilson95=wilson(ret_in, ret_n)),
                rally_from_hit3=dict(n=n3, in_=r3["in"], rate=round(r3["in"] / n3, 4) if n3 else None,
                                     wilson95=wilson(r3["in"], n3), outcomes=dict(sorted(r3.items()))),
                hits_per_point=round(sum(p["hits"] for p in pts) / max(len(pts), 1), 2),
                lets=sum(s["lets"] for s in sm), points_with_a_fall=sum(bool(p["falls"]) for p in pts),
                self_contact_peak_n=round(max(s["self_peak_max"] for s in sm), 1),
                reaction_delay_steps=sorted({int(s.get("reaction_delay_steps", 0)) for s in sm}))


def rally_numbers(runs: list[dict]) -> dict:
    """One robot rallying in this world's ball model (g1world_rally.py): its shots from the third on in the court."""
    s = [x for r in runs for x in r["shots"] if x["depth"] >= 3]
    k = sum(bool(x["in_court"]) for x in s)
    return dict(shots=len(s), in_=k, rate=round(k / len(s), 4), wilson95=wilson(k, len(s)),
                falls=sum(r["summary"]["falls"] for r in runs))


def serve_numbers(runs: list[dict]) -> dict:
    """The drop serve in the training harness's physics (court_eval.py serve --d13): in the service box."""
    s = [x for r in runs for x in r["shots"]]
    k = sum(bool(x["in_box"]) for x in s)
    return dict(serves=len(s), in_box=k, rate=round(k / len(s), 4), wilson95=wilson(k, len(s)),
                foot_faults=sum(bool(x["foot_fault"]) for x in s), falls=sum(bool(x["fell"]) for x in s))


def build() -> dict:
    rec = json.loads(RECORD.read_text()) if RECORD.is_file() else {}
    files = [LADDER_GAME, *LADDER_RALLY, *LADDER_SERVE, LARGER_GAME]
    rec["sets"] = {
        "ladder_game": dict(game_numbers([load(LADDER_GAME)]), source=LADDER_GAME),
        "ladder_rally": dict(rally_numbers([load(f) for f in LADDER_RALLY]), source=list(LADDER_RALLY)),
        "ladder_serve": dict(serve_numbers([load(f) for f in LADDER_SERVE]), source=list(LADDER_SERVE)),
        "larger_court_12.8x6.1_n838": dict(game_numbers([load(LARGER_GAME)]), source=LARGER_GAME),
    }
    rel = [f for f in RELEASE_GAMES if (EVIDENCE / f).is_file()]
    if rel:
        rec["sets"]["release_games_d1"] = dict(game_numbers([load(f) for f in rel]), source=rel)
        files += rel
    rel2 = [f for f in RELEASE_GAMES_D2 if (EVIDENCE / f).is_file()]
    if rel2:
        rec["sets"]["release_games_d2"] = dict(game_numbers([load(f) for f in rel2]), source=rel2)
        files += rel2
    rel6 = [f for f in RELEASE_GAMES_D0N_F3 if (EVIDENCE / f).is_file()]
    if rel6:
        rec["sets"]["release_games_d0_sensing_f3"] = dict(game_numbers([load(f) for f in rel6]), source=rel6)
        files += rel6
    relp = [f for f in RELEASE_GAMES_P2_F3 if (EVIDENCE / f).is_file()]
    if relp:
        rec["sets"]["release_games_p2_f3"] = dict(game_numbers([load(f) for f in relp]), source=relp)
        files += relp
    relc = [f for f in RELEASE_GAMES_P2_C8_P05 if (EVIDENCE / f).is_file()]
    if relc:
        rec["sets"]["release_games_p2_c8_p05"] = dict(game_numbers([load(f) for f in relc]), source=relc)
        files += relc
    relf = [f for f in RELEASE_GAMES_P2_F3_P05 if (EVIDENCE / f).is_file()]
    if relf:
        rec["sets"]["release_games_p2_f3_p05"] = dict(game_numbers([load(f) for f in relf]), source=relf)
        files += relf
    if (EVIDENCE / REPRO_GAME).is_file():
        a, b = load(REPRO_GAME)["points"], load(LADDER_GAME)["points"]
        rec["reproduction"] = dict(source=REPRO_GAME, points=len(a), identical_points_to_ladder_game=a == b)
        files.append(REPRO_GAME)
    rec["gate_set"] = ("release_games_p2_c8_p05" if relc else "release_games_p2_f3" if relp else "release_games_d0_sensing_f3" if rel6 else
                       "release_games_d2" if rel2 else "release_games_d1" if rel else "ladder_game")
    rec["evidence_sha256"] = {f: sha256_of(f) for f in files}     # of the uncompressed originals
    return rec


def main(argv):
    if argv[:1] == ["summary"]:
        for f in argv[1:]:
            print(f, json.dumps(game_numbers([load(f)])))
        return 0
    if argv[:1] == ["record"]:
        RECORD.write_text(json.dumps(build(), indent=1) + "\n")
        print(f"wrote {RECORD}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
