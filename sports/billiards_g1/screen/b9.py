"""B9 for billiards_g1 (feasibility A: every turn has at least one playable stroke). Over the turns of real racks, the
share of turns in which the robot has a stroke whose first contact is legal for the player at the table.

The racks: both sides the scripted planner (eightball_opponent.plan_decision with the former level 2's settings,
FORMER_L2 (billiards_g1-12 dropped that level; env LEVEL: an official level instead), the true positions) with
eightball.REACH = skill.reachable and the speed top at the robot's fastest stroke, as plugin.py sets them; each stroke
by the cue machine (the request at the contact, no robot physics) at the speed skill.max_speed allows for the first
bridge that reaches it (plugin.execute's order), so a stroke neither bridge reaches is a foul. Fixed seeds, the
breaker by the seed's parity.

A turn is feasible when one stroke passes all of:
  reach     skill.feasible(pos, phi, bridge) for either bridge: some template of the reach model clears the table and
            every ball (the clearance rule), and skill.max_speed(pos, phi, bridge) >= V_MIN (the cap: the posture's
            measured V_MAX and the backswing's run_cap); the stroke at V = min(that cap, V_PLAY), no spin, the
            template's elevation;
  legal     pooltool (eightball.simulate) from the turn's table: the first ball the cue ball hits is one the player may
            hit first (Game.targets; above the head string with ball in hand there: a ball on or below the head string,
            or any after the cue ball crossed it, WPA 3.11), at phi and at phi +- AIM_TOL_DEG (the strict landing's
            aim band: the robot's stroke lands within it);
  kinds     a direct hit (the ball's centre and cuts across it) or a one-cushion kick (the mirror image in each
            cushion, scanned +- 3 deg); then the scripted planner's own stroke of that turn (its search is wider:
            cut angles, kicks and safeties at its speeds), at its speed within the cap;
  in hand   with ball in hand, some legal placement (eightball.placement_error) gives such a stroke: the default spot,
            then spots around each target ball (anywhere) or across the area above the head string (the kitchen);
  break     the break turn: the cloth bridge at (W/2, BREAK_CUE_Y) towards the apex ball, reached at a speed >= V_MIN.
The share is over the turns after the break (the play); the break turns are counted apart (an illegal break
re-racks the same seed: a rack still unbroken after MAX_BREAKS breaks is left, and "racks" counts the racks played).
Each feasible turn's stroke is also planned with skill.plan (the whole-body IK on the real table): the record gives
the share the planner confirms.

    python3 screen/b9.py run SEED0 SEED1 OUT.jsonl   # racks SEED0..SEED1-1: one line per turn (state, verdict)
    python3 screen/b9.py record DIR...               # the jsonl files -> tests/b9_record.json (share, Wilson 95 % CI)

In the sport's image (pooltool): docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad-billiards-g1:0.1.0
python3 sports/billiards_g1/screen/b9.py run 0 2 /w/_out/b9/a.jsonl
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
ROOT = SPORT.parents[1]
for _p in (ROOT / "_site_tools" / "kitlink", ROOT / "framework", ROOT, SPORT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "numba-b9"))

import numpy as np  # noqa: E402

import eightball as E8  # noqa: E402
import eightball_opponent as EO  # noqa: E402
import skill as SK  # noqa: E402

RECORD = SPORT / "tests" / "b9_record.json"
LEVEL = int(os.environ["LEVEL"]) if os.environ.get("LEVEL") else None   # an official level; unset: FORMER_L2
FORMER_L2 = {"aim_sigma_deg": 0.35, "speed_err": 0.03, "select": "plan", "search": "base"}   # the record's planner:
                                                # level 2 before billiards_g1-12 (tests/b9_record.json "level": 2)
V_MIN, V_PLAY = E8.V_RANGE[0], 1.2              # m/s: the slowest stroke the rules take; the speed tried (or the cap)
AIM_TOL_DEG = 0.5                               # the strict landing's aim band (screen/measure_stroke.py STRICT)
CUTS = (0.0, 0.35, -0.35, 0.7, -0.7, 0.9, -0.9)     # the aim across the ball: x 2R off its centre
KICK_SCAN_DEG = (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 3.0, -3.0)
MAX_TURNS = 150
MAX_BREAKS = 8                                  # a rack whose break keeps failing (re-racked: the same seed) is left
PLAN = os.environ.get("PLAN", "1") == "1"       # confirm each feasible turn's stroke with skill.plan
R, W, L = E8.R, E8.W, E8.L
CUSHIONS = ((0, R), (0, W - R), (1, R), (1, L - R))   # (axis, the ball centre's line at the cushion)


def setup() -> None:
    """eightball as plugin.py configures it (without importing the plugin: no camera, no framework)."""
    E8.REACH = SK.reachable
    E8.V_RANGE = (E8.V_RANGE[0], max(SK.speed_cap(b) for b in SK.BRIDGES))


def cue_machine(p: int, pos: dict, dec: dict) -> dict:
    """Game.execute for the racks: the request at the contact for the first bridge that reaches it, its speed within
    that stroke's cap (plugin.execute's order and clip); neither: no stroke (a foul)."""
    for b in SK.BRIDGES:
        if SK.feasible(pos, dec["aim_deg"], b):
            V = min(float(dec["speed"]), SK.max_speed(pos, dec["aim_deg"], b))
            return {"contact": True, "V0": max(V, 0.01), "phi": float(dec["aim_deg"]), "theta": 0.0,
                    "a": float(dec.get("spin_x", 0.0)), "b": float(dec.get("spin_y", 0.0)), "bridge": b}
    return {"contact": False, "infeasible": "neither bridge reaches the stroke"}


# ---------------------------------------------------------------- one turn
def _dir(a, b) -> float:
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 360.0


def _seg_clear(a, b, balls: dict, skip: tuple, gap: float = 2 * R - 0.002) -> bool:
    """The cue ball's centre from a to b passes no ball (but skip) closer than gap."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = float(d @ d)
    for k, q in balls.items():
        if k in skip:
            continue
        t = 0.0 if n == 0.0 else min(1.0, max(0.0, float((np.asarray(q) - a) @ d) / n))
        if float(np.linalg.norm(a + t * d - q)) < gap:
            return False
    return True


def directions(pos: dict, targets: list) -> list:
    """Candidate strokes (phi, kind, target), the likeliest first: direct hits (the centre, then cuts) on the nearest
    targets, then one-cushion kicks (the mirror image of the target in each cushion, scanned)."""
    cue = np.asarray(pos["cue"], float)
    balls = {k: v for k, v in pos.items() if k != "cue"}
    order = sorted(targets, key=lambda t: float(np.linalg.norm(np.asarray(balls[t]) - cue)))
    out = []
    for t in order:
        q = np.asarray(balls[t], float)
        u = q - cue
        dist = float(np.linalg.norm(u))
        n = np.array([-u[1], u[0]]) / dist
        for s in CUTS:
            ghost = q + s * 2 * R * n - 2 * R * u / dist * math.sqrt(max(0.0, 1.0 - s * s))
            if _seg_clear(cue, ghost, balls, (t,)):
                out.append((_dir(cue, q + s * 2 * R * n), "direct", t))
    for t in order:
        q = np.asarray(balls[t], float)
        for axis, line in CUSHIONS:
            m = q.copy()
            m[axis] = 2 * line - q[axis]
            phi0 = _dir(cue, m)
            if abs(m[axis] - cue[axis]) < 1e-6:
                continue
            f = (line - cue[axis]) / (m[axis] - cue[axis])
            if not 0.0 < f < 1.0:
                continue
            hit = cue + f * (m - cue)                         # where the cue ball meets the cushion
            if min(float(np.linalg.norm(hit - c)) for c in E8.POCKETS.values()) < 0.09:
                continue                                      # (into a pocket's mouth)
            if _seg_clear(cue, hit, balls, ()) and _seg_clear(hit, q, balls, (t,)):
                out.extend(((phi0 + d) % 360.0, f"kick{axis}{int(line > 0.5)}", t) for d in KICK_SCAN_DEG)
    return out


def _first_legal(pos: dict, phi: float, V: float, theta: float, targets: list, kitchen: bool) -> tuple:
    """(legal first contact?, facts) of one stroke on pooltool from pos."""
    s, out, _ = E8.simulate_guarded(pos, phi, V, 0.0, 0.0, theta, head_check=kitchen)
    if s is None:
        return False, {"engine": out}
    f = out["first_hit"]
    ok = f is not None and f in targets
    if ok and kitchen and pos[f][1] < E8.HEAD_STRING_Y and not out["crossed_head_string"]:
        ok = False
    clean = ok and "cue" not in out["pocketed"] and (bool([x for x in out["pocketed"] if x != "cue"])
                                                     or out["cushion_after_first"])
    return ok, {"first_hit": f, "clean": bool(clean)}


def robot_stroke(pos: dict, phi: float):
    """(bridge, V, theta) of the first bridge that reaches phi at a speed >= V_MIN, or None."""
    for b in SK.BRIDGES:
        cands = SK.candidates(pos, phi, b, first=True)
        if cands:
            cap = SK.max_speed(pos, phi, b)
            if cap >= V_MIN:
                return b, min(cap, V_PLAY), float(cands[0]["theta"])
    return None


def stroke_at(pos: dict, targets: list, kitchen: bool, extra: tuple = ()) -> dict | None:
    """The first candidate stroke the robot reaches whose first contact is legal across the aim band; None. extra:
    (phi, kind, target, V) strokes tried after the search (V: at most this speed)."""
    for phi, kind, t, *v in list(directions(pos, targets)) + list(extra):
        rs = robot_stroke(pos, phi)
        if rs is None:
            continue
        b, V, theta = rs
        if v:
            V = min(SK.max_speed(pos, phi, b), max(float(v[0]), V_MIN))
        ok, facts = _first_legal(pos, phi, V, theta, targets, kitchen)
        if not ok:
            continue
        if all(_first_legal(pos, (phi + d) % 360.0, V, theta, targets, kitchen)[0] for d in (AIM_TOL_DEG, -AIM_TOL_DEG)):
            return {"phi": phi, "V": V, "bridge": b, "kind": kind, "target": t,
                    "clean": facts["clean"]}
    return None


def placements(g: E8.Game, targets: list) -> list:
    """Where the cue ball may go with ball in hand, the likeliest first: the default spot, then around each target
    (anywhere) or across the area above the head string (the kitchen); only legal spots."""
    balls = {k: v for k, v in g.pos.items() if k != "cue"}
    kitchen = g.ball_in_hand == "kitchen"
    spots = [E8.kitchen_spot(balls) if kitchen else E8.free_spot(balls, *E8.HEAD_SPOT)]
    if kitchen:
        spots += [(float(x), float(y)) for y in (0.42, 0.3, 0.15) for x in np.linspace(0.1, W - 0.1, 7)]
    else:
        for t in targets:
            q = np.asarray(balls[t], float)
            spots += [(float(q[0] + d * math.cos(a)), float(q[1] + d * math.sin(a)))
                      for d in (0.25, 0.45) for a in np.radians(np.arange(0.0, 360.0, 30.0))]
    return [s for s in spots if E8.placement_error(balls, s, kitchen) is None]


def planned(g: E8.Game) -> dict:
    """The scripted planner's decision for the player at the table (play() shoots it)."""
    if LEVEL is not None:
        return EO.opponent_decision(g, g.turn, LEVEL, np.random.default_rng([g.seed, 104729, g.k]))
    EO.LEVELS["_b9"] = FORMER_L2                     # (for this call only: never an official level)
    try:
        return EO.opponent_decision(g, g.turn, "_b9", np.random.default_rng([g.seed, 104729, g.k]))
    finally:
        EO.LEVELS.pop("_b9", None)


def verdict(g: E8.Game, dec: dict | None = None) -> dict:
    """Does the player at the table have a playable stroke with a legal first contact? {feasible, how, stroke, ...}.
    dec: the planner's decision (planned(g)), tried last."""
    p = g.turn
    balls = {k: v for k, v in g.pos.items() if k != "cue"}
    if not g.break_done:
        apex = min(balls.values(), key=lambda v: v[1])
        pos = dict(balls, cue=(W / 2, E8.BREAK_CUE_Y))
        phi = _dir(pos["cue"], apex)
        ok = SK.feasible(pos, phi, "cloth") and SK.max_speed(pos, phi, "cloth") >= V_MIN
        return {"feasible": bool(ok), "how": "break", "stroke": {"phi": round(phi, 3), "bridge": "cloth"}}
    targets = g.targets(p)
    kitchen = g.ball_in_hand == "kitchen"
    dec = dec or planned(g)
    extra = ((float(dec["aim_deg"]) % 360.0, "planner", None, float(dec["speed"])),)
    if g.ball_in_hand:
        spots = placements(g, targets) + [tuple(g.placement(dec))]       # the planner's spot last
        for i, xy in enumerate(spots):
            st = stroke_at(dict(balls, cue=xy), targets, kitchen, extra if i == len(spots) - 1 else ())
            if st is not None:
                return {"feasible": True, "how": f"in hand ({g.ball_in_hand})", "placed": [round(v, 4) for v in xy],
                        "placement_tries": i + 1, "stroke": st}
        return {"feasible": False, "how": f"in hand ({g.ball_in_hand})"}
    st = stroke_at(dict(g.pos), targets, False, extra)
    return {"feasible": st is not None, "how": "at the table", "stroke": st}


def confirm(g: E8.Game, v: dict) -> str | None:
    """skill.plan on the verdict's stroke (None: planned; else why not)."""
    st = v.get("stroke") or {}
    if not v["feasible"] or "V" not in st:
        return None
    pos = dict({k: x for k, x in g.pos.items() if k != "cue"}, cue=tuple(v.get("placed") or g.pos["cue"]))
    try:
        SK.plan(pos, st["phi"], st["V"], 0.0, 0.0, st["bridge"])
        return None
    except SK.Infeasible as e:
        return str(e)[:160]


def why_infeasible(g: E8.Game) -> dict:
    """For an infeasible turn at the table: how many candidate strokes are legal without the robot (pooltool at
    V_PLAY), and how many of the directions either bridge reaches."""
    pos, targets = dict(g.pos), g.targets(g.turn)
    cands = directions(pos, targets)
    reach = sum(robot_stroke(pos, phi) is not None for phi, _, _ in cands)
    legal = sum(_first_legal(pos, phi, V_PLAY, 0.0, targets, False)[0] for phi, _, _ in cands[:40])
    cue = pos["cue"]
    return {"candidates": len(cands), "robot_reaches": reach, "legal_of_first_40": legal,
            "cushion_m": round(min(cue[0], W - cue[0], cue[1], L - cue[1]) - R, 3)}


# ---------------------------------------------------------------- racks
def play(seed: int, log) -> None:
    g = E8.Game(seed, seed % 2)
    g.execute = cue_machine
    voids = breaks = 0
    while not g.done and g.k < MAX_TURNS:
        p = g.turn
        t0 = time.perf_counter()
        dec = planned(g)
        v = verdict(g, dec)
        row = {"seed": seed, "k": g.k, "player": p, "break": not g.break_done, "in_hand": g.ball_in_hand,
               "group": dict(g.group), "targets": g.targets(p), "pos": {k: list(xy) for k, xy in g.pos.items()}, **v}
        if v["feasible"] and PLAN and "V" in (v.get("stroke") or {}):
            row["plan"] = confirm(g, v) or "ok"
        if not v["feasible"] and v["how"] == "at the table":
            row["why"] = why_infeasible(g)
        row["eval_s"] = round(time.perf_counter() - t0, 2)
        if g.check(p, dec) and "cue_xy" in dec:
            dec = {k: x for k, x in dec.items() if k != "cue_xy"}
        if g.check(p, dec) and dec.get("call") not in (None, "safety"):
            dec = dict(dec, call="safety")
        rec = g.shoot(p, dec)
        voids = voids + 1 if rec.get("void") else 0
        breaks = breaks + 1 if row["break"] else 0
        row["shot"] = {k: rec.get(k) for k in ("requested", "stroke", "first_hit", "potted", "foul", "keeps_turn")}
        log(row)
        if voids > 20 or breaks >= MAX_BREAKS:
            break


def run(seed0: int, seed1: int, out: str) -> None:
    setup()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if Path(out).exists():                                 # resume: racks already written are skipped
        rows = [json.loads(x) for x in Path(out).read_text().splitlines() if x.strip()]
        done = {r["seed"] for r in rows if r.get("rack_end")}
    with open(out, "a") as f:
        def log(row):
            f.write(json.dumps(row) + "\n")
            f.flush()
        for seed in range(seed0, seed1):
            if seed in done:
                continue
            t0 = time.perf_counter()
            play(seed, log)
            log({"seed": seed, "rack_end": True, "s": round(time.perf_counter() - t0, 1)})
            print(f"rack {seed}: {time.perf_counter() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- the record
def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 4), round(c + h, 4)]


def record(paths: list) -> dict:
    rows = []
    for p in paths:
        for f in sorted(Path(p).glob("*.jsonl")) if Path(p).is_dir() else [Path(p)]:
            rows += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    racks = sorted({r["seed"] for r in rows if r.get("rack_end")})
    every = [r for r in rows if "feasible" in r and r["seed"] in racks]
    breaks = [r for r in every if r["break"]]
    turns = [r for r in every if not r["break"]]
    played = sorted({r["seed"] for r in turns})
    k = sum(r["feasible"] for r in turns)
    by = {}
    for r in turns:
        b = by.setdefault(r["how"], {"turns": 0, "feasible": 0})
        b["turns"] += 1
        b["feasible"] += r["feasible"]
    kinds = {}
    for r in turns:
        if r["feasible"] and r.get("stroke") and "kind" in r["stroke"]:
            kd = "kick" if r["stroke"]["kind"].startswith("kick") else "direct"
            kinds[kd] = kinds.get(kd, 0) + 1
    planned = [r for r in turns if "plan" in r]
    rec = {
        "what": "B9 of billiards_g1 (feasibility A; screen/b9.py): over the turns of real racks, the share of turns in "
                "which the robot has at least one playable stroke whose first contact is legal for the player.",
        "definition": __doc__.split("    python3")[0].strip(),
        "level": LEVEL if LEVEL is not None else 2, "racks": len(played), "racks_never_broken": len(racks) - len(played),
        "seeds": [racks[0], racks[-1]] if racks else [],
        "turns": len(turns), "feasible": k, "share": round(k / len(turns), 4) if turns else 0.0,
        "ci95": wilson(k, len(turns)), "by_situation": by, "feasible_by_kind": kinds,
        "breaks": {"turns": len(breaks), "feasible": sum(r["feasible"] for r in breaks)},
        "clean_share": round(sum(bool((r.get("stroke") or {}).get("clean")) for r in turns) / max(len(turns), 1), 4),
        "planned": {"turns": len(planned), "ok": sum(r["plan"] == "ok" for r in planned)},
        "infeasible": [{k2: r.get(k2) for k2 in ("seed", "k", "how", "in_hand", "targets", "why")} | {
            "cue": r["pos"].get("cue")} for r in turns if not r["feasible"]][:60],
        "replay": [next(r for r in turns if f(r)) for f in REPLAY if any(f(r) for r in turns)],
    }
    return rec


REPLAY = (lambda r: r["how"] == "at the table" and r["feasible"] and r["stroke"]["kind"] == "direct",
          lambda r: r["how"] == "at the table" and r["feasible"] and r["stroke"]["kind"] != "direct",
          lambda r: r["how"].startswith("in hand") and r["feasible"],
          lambda r: not r["feasible"])                 # the record's turns that tests/test_b9.py replays


def game_at(row: dict) -> E8.Game:
    """A game in the state of a recorded turn."""
    g = E8.Game(row["seed"], row["seed"] % 2)
    g.pos = {k: tuple(v) for k, v in row["pos"].items()}
    g.turn, g.ball_in_hand, g.break_done, g.k = row["player"], row["in_hand"], not row["break"], row["k"]
    g.group = {int(k): v for k, v in row["group"].items()}
    return g


def replay(row: dict) -> bool:
    """The verdict of a recorded turn, computed again, is the recorded one."""
    v = verdict(game_at(row))
    return (v["feasible"], v.get("stroke"), v.get("placed")) == (row["feasible"], row.get("stroke"), row.get("placed"))


def main() -> None:
    a = sys.argv[1:]
    if a and a[0] == "run":
        run(int(a[1]), int(a[2]), a[3])
    elif a and a[0] == "record":
        rec = record(a[1:])
        rec["date"] = time.strftime("%Y-%m-%d")
        RECORD.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: rec[k] for k in ("racks", "turns", "feasible", "share", "ci95", "by_situation")}))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
