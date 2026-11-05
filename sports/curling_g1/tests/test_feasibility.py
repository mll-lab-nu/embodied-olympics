"""curling_g1's B9 feasibility rate (robot and mode rule 2, [modes] b9_test): how often the platform's G1 delivery
(skill.py through delivery.py, real MuJoCo) delivers a legal shot request as well as the ideal release would.

The rate: the share of shot requests for which the robot's noiseless delivery has the same outcome as the ideal
release of the same throw, within a tolerance. The requests, drawn from the seed (SEED, i), one kind after the other:
  draw     a rest point uniform in the house (centre within HOUSE_R of the tee);
  guard    a rest point uniform in the free guard zone (fully beyond the far hog line, short of the tee line, outside
           the house, clear of the side lines);
  takeout  an opposition stone at a point uniform in the house (touching it counts), hit at a contact offset uniform in
           +-R from its centre at a speed uniform in 0.5-3.0 m/s where it lies (the faster ones beyond 3.2 m/s at the
           release are drawn again);
both spins, the ice's kd at the range's ends and 1.0 in turn. The throw is Master.aim's (the planners' and the scripted team's
aim); a request is legal when the throw lies in the high level's ranges (0.5-3.2 m/s, |angle| <= 5 deg) and its ideal
release (curling.release_state, then the ice) does what the shot asks (draw: at rest in the house; guard: at rest in
the zone; takeout: the target out of the house); otherwise the request is drawn again from the same stream.
A request is delivered when the robot's delivery has no delivery fault and
  draw, guard  the stone comes to rest within TOL_REST of the ideal release's rest point;
  takeout      the target ends out of the house.
TOL_REST = 0.10 m is below one sigma of the declared execution scatter at the house (about 0.16 m in length).
Noiseless: the declared execution scatter is the same for every player and level whoever delivers (the robot puts it
on its push-off and angle, the ideal release model on its release speed and angle), so it adds the same spread to both
sides and says nothing of the platform; without it the rate measures the platform's skill and robot alone, and the
test is deterministic (bit-exact).

test_b9_feasibility_rate runs N_TEST requests (about 2-3 min) and first the range corners
(test_delivery.test_b9_every_throw_request_is_feasible), so the one [modes] b9_test covers both. The big sample:
    python3 sports/curling_g1/tests/test_feasibility.py --n 300 --jobs 6 [--out rate.json]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
for _p in (HERE, HERE / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import curling as C  # noqa: E402
import delivery as D  # noqa: E402
import skill as K  # noqa: E402

SEED = 7900
N_TEST = 60                      # requests in the test (20 per kind)
RATE_MIN = 0.9                   # robot and mode rule 2
TOL_REST = 0.10                  # m: the rest point against the ideal release's
KINDS = ("draw", "guard", "takeout")
KDS = (C.KD_RANGE[0], 1.0, C.KD_RANGE[1])
TARGET, SHOT = 0, 1              # stone ids: the takeout's target (the opposition's), the delivered stone


def legal(speed: float, angle: float) -> bool:
    return K.SPEED_RANGE[0] <= speed <= K.SPEED_RANGE[1] and abs(angle) <= C.ANGLE_MAX_DEG


def rest(stones: list, kd: float, state: dict) -> dict:
    """The stones' rest points {id: (x, y)} (in play only) after the stone SHOT released in `state` on Sheet(kd)."""
    sheet = C.Sheet(kd)
    sheet.stones = [dict(s) for s in stones]
    sheet.throw_from(SHOT, 0, state)
    return {s["id"]: (s["x"], s["y"]) for s in sheet.stones}


def does_the_shot(kind: str, out: dict) -> bool:
    if kind == "takeout":
        return TARGET not in out or not C.in_house(*out[TARGET])
    if SHOT not in out:
        return False
    x, y = out[SHOT]
    if kind == "draw":
        return C.in_house(x, y)
    return y >= C.HOG_Y + C.R and y < C.TEE_Y and not C.in_house(x, y)


def request(i: int) -> dict:
    """Request i: kind, kd, the stones on the sheet, the throw (speed, angle, spin) and its ideal outcome."""
    rng = np.random.default_rng([SEED, i])
    kind, kd = KINDS[i % 3], KDS[(i // 3) % 3]
    for _ in range(500):
        spin = K.SPINS[int(rng.integers(2))]
        stones, v_at = [], 0.0
        if kind == "guard":
            w = C.HALF_W - C.R - 0.05
            tx, ty = rng.uniform(-w, w), rng.uniform(C.HOG_Y + C.R, C.TEE_Y)
            if C.in_house(tx, ty):
                continue
        else:
            r = (C.HOUSE_R + (C.R if kind == "takeout" else 0.0)) * math.sqrt(rng.random())
            a = 2 * math.pi * rng.random()
            tx, ty = r * math.cos(a), C.TEE_Y + r * math.sin(a)
        if kind == "takeout":
            stones = [{"id": TARGET, "team": 1, "x": tx, "y": ty, "vx": 0.0, "vy": 0.0, "w": 0.0, "a": 0.0}]
            tx, v_at = tx + rng.uniform(-C.R, C.R), rng.uniform(0.5, 3.0)
        aim = C.master(spin, kd).aim(tx, ty, v_at)
        if aim is None or not legal(*aim):
            continue
        ideal = rest(stones, kd, C.release_state(aim[0], aim[1], spin))
        if does_the_shot(kind, ideal):
            return {"i": i, "kind": kind, "kd": kd, "stones": stones, "speed": aim[0], "angle": aim[1],
                    "spin": spin, "ideal": ideal}
    raise RuntimeError(f"request {i}: no legal {kind} in 500 draws")


def deliver(req: dict) -> dict:
    """The robot's noiseless delivery of the request's throw and whether it is delivered (the module docstring)."""
    r = D.shared().deliver(K.command(req["speed"], req["angle"], req["spin"]))
    row = {k: req[k] for k in ("i", "kind", "kd", "speed", "angle", "spin")}
    row.update(fault=r["fault"], d_speed=r["speed"] - req["speed"], d_dir_deg=r["direction_deg"] - req["angle"],
               d_x=r["x"] - D.Y_RELEASE * math.tan(math.radians(req["angle"])), rest_err=None)
    if r["fault"] is not None:
        return {**row, "ok": False}
    out = rest(req["stones"], req["kd"], {k: r[k] for k in ("x", "y", "vx", "vy", "w")})
    if req["kind"] == "takeout":
        return {**row, "ok": does_the_shot("takeout", out)}
    ok = SHOT in out
    if ok:
        row["rest_err"] = math.dist(out[SHOT], req["ideal"][SHOT])
        ok = row["rest_err"] <= TOL_REST
    return {**row, "ok": ok}


def run(i: int) -> dict:
    return deliver(request(i))


def summary(rows: list) -> dict:
    out = {"n": len(rows), "rate": sum(r["ok"] for r in rows) / len(rows),
           "faults": sum(r["fault"] is not None for r in rows),
           "failed": [{k: r[k] for k in ("i", "kind", "speed", "angle", "spin", "fault", "rest_err")}
                      for r in rows if not r["ok"]]}
    for kind in KINDS:
        k = [r for r in rows if r["kind"] == kind]
        errs = [r["rest_err"] for r in k if r["rest_err"] is not None]
        out[kind] = {"n": len(k), "rate": sum(r["ok"] for r in k) / len(k),
                     "speed": [min(r["speed"] for r in k), max(r["speed"] for r in k)],
                     "rest_err_p50_p95_max": [float(np.percentile(errs, q)) for q in (50, 95, 100)] if errs else None}
    for key in ("d_speed", "d_dir_deg", "d_x"):
        out[f"max_abs_{key}"] = max(abs(r[key]) for r in rows)
    return out


def test_b9_feasibility_rate():
    """Robot and mode rule 2: the range corners are feasible (test_delivery), and of N_TEST legal shot requests
    (draws into the house, guards in the free guard zone, takeouts of stones in the house) the G1's noiseless
    delivery delivers at least RATE_MIN as the ideal release would (draws and guards at rest within TOL_REST of the
    ideal's rest point, takeouts out of the house)."""
    import test_delivery
    test_delivery.test_b9_every_throw_request_is_feasible()
    s = summary([run(i) for i in range(N_TEST)])
    assert s["rate"] >= RATE_MIN, s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_TEST)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.jobs) as pool:
            rows = pool.map(run, range(a.n), chunksize=4)
    else:
        rows = [run(i) for i in range(a.n)]
    s = summary(rows)
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": s, "rows": rows}, indent=1))
    print(json.dumps(s, indent=1))
