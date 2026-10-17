"""Calibrates our throw (builtin_players.ThrowSkill) in the toolkit's practice simulator (/opt/ro/lib/g1_practice.py;
in the repository seat/lib/), only with the toolkit (rule 4):

  1. for a grid of waist angles x shoulder speeds w: the skill's own procedure with that waist and w and no release
     (aim, wind-up, the swing plan); the ball's velocity at every millisecond after the swing plan's start: speed,
     elevation, azimuth relative to the torso's heading when the swing plan is sent;
  2. the grid: for elevations, waist angles and speeds, the w whose swing reaches the speed at the elevation (the two
     neighbouring w, interpolated), the time t_e it does, and the azimuth there; a swing that slips or falls before
     t_e does not count;
  3. writes the grid into builtin_players.py (GRID_B64, npz + base64) and copies that file beside throw.py;
  1-3 twice: the swing 0.2 s after the robot is placed (GRID_B64: a check ball's throw) and after it stood 3 s
  (GRID_SETTLED_B64: a settled G1 sits about 2 cm lower, the waist leaning forward; the same swing is 2-3 % slower).

    python3 calibrate.py [TOOLKIT_LIB]      (default: /opt/ro/lib, else ../../seat/lib)
"""

import base64
import io
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPORT = HERE.parents[1]
LIB = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else (Path("/opt/ro/lib") if Path("/opt/ro/lib").is_dir() else SPORT / "seat" / "lib")
)
sys.path.insert(0, str(LIB))
sys.path.insert(0, str(SPORT))
from g1_practice import SPEC, Practice  # noqa: E402

import builtin_players as BP  # noqa: E402

WS = [
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
    11.0,
    12.0,
    13.0,
    14.0,
    14.5,
    15.0,
    15.5,
    16.0,
    16.5,
    17.0,
    17.5,
    18.0,
    18.5,
    19.0,
    19.5,
    20.0,
    21.0,
    22.0,
    24.0,
    26.0,
    30.0,
    37.0,
]
WAISTS = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
E_AXIS = [float(x) for x in np.arange(14.0, 66.1, 2.0)]
S_AXIS = [round(float(x), 2) for x in np.arange(1.8, 7.61, 0.2)]


def run(waist, w, settle=10):
    P = Practice()
    P.step(settle)
    sk = BP.ThrowSkill(forced=(waist, w))
    spec = {"robot": SPEC}
    st = P.state()
    assert not P.act(sk.throw(5.0, 45.0, 0.0, state=st, spec=spec))
    n0, torso0 = None, None
    rec, fall_t = [], None
    for _ in range(150):
        P.step(1)
        st = P.state()
        cmd = sk.step(state=st, spec=spec)
        if cmd and sk.req["phase"] == "swing" and n0 is None:
            n0, torso0 = P.n, sk.req["torso0"]
            assert not P.act(cmd)

            def each(p):
                t = (p.n - n0) * 0.001
                _, v = p.ball()
                rec.append(
                    (
                        round(t, 4),
                        round(float(np.linalg.norm(v)), 4),
                        round(math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))), 3),
                        round((math.degrees(math.atan2(v[1], v[0]) - torso0) + 180) % 360 - 180, 3),
                    )
                )

            P.step(int(0.6 / 0.02), each=each)
            break
        elif cmd:
            assert not P.act(cmd)
    if P.fallen:
        fall_t = rec[-1][0] if rec else 0.0
    out, started = [], False
    for r in rec:
        if r[1] > 0.5 and r[2] > -30:
            started = True
        if started:
            if r[2] >= 80.0:
                break
            out.append(r)
    slip = None if P.release is None else round(P.release["t"] - n0 * 0.001, 4)
    return {"waist": waist, "w": w, "trace": out, "slip_t": slip, "fall_t": fall_t}


def _unused_at(runs, speed, e):
    cands = []
    for row in runs:
        tr = np.array(row["trace"])
        if len(tr) < 2:
            continue
        el = tr[:, 2]
        k = np.nonzero((el[:-1] < e) & (el[1:] >= e))[0]
        if len(k) == 0:
            continue
        i = int(k[0])
        f = (e - el[i]) / max(el[i + 1] - el[i], 1e-9)
        t_e = tr[i, 0] + f * (tr[i + 1, 0] - tr[i, 0])
        if (row["slip_t"] is not None and row["slip_t"] <= t_e + 0.005) or (
            row["fall_t"] is not None and row["fall_t"] <= t_e + 0.5
        ):
            continue
        cands.append(
            (row["w"], t_e, tr[i, 1] + f * (tr[i + 1, 1] - tr[i, 1]), tr[i, 3] + f * (tr[i + 1, 3] - tr[i, 3]))
        )
    cands.sort()
    for a, b in zip(cands, cands[1:]):
        if a[2] <= speed <= b[2]:
            f = (speed - a[2]) / (b[2] - a[2]) if b[2] != a[2] else 0.0
            return [
                round(a[0] + f * (b[0] - a[0]), 3),
                round(a[1] + f * (b[1] - a[1]), 4),
                round(a[3] + f * (b[3] - a[3]), 3),
            ]
    return None


def main():
    for name, settle in (("GRID_B64", 10), ("GRID_SETTLED_B64", 150)):
        write_grid(name, settle)
    shutil.copy2(SPORT / "builtin_players.py", HERE / "builtin_players.py")


def write_grid(name, settle):
    runs = []
    for waist in WAISTS:
        for w in WS:
            r = run(waist, w, settle)
            runs.append(r)
            tr = r["trace"] or [(0, 0, 0, 0)]
            print(
                f"waist {waist:+.1f} w {w:5.1f}: {len(tr)} ms, speed {tr[0][1]:.2f}..{tr[-1][1]:.2f}, az "
                f"{tr[0][3]:.1f}..{tr[-1][3]:.1f}, slip {r['slip_t']}, fall {r['fall_t']}",
                flush=True,
            )
    keep = []
    for r in runs:
        tr = [x for x in r["trace"] if 12.0 <= x[2] <= 66.0][::2]  # every 2 ms
        if len(tr) < 2:
            continue
        keep.append(
            {
                "waist": r["waist"],
                "w": r["w"],
                "slip_t": r["slip_t"],
                "fall_t": r["fall_t"],
                "t": [round(x[0], 3) for x in tr],
                "s": [round(x[1], 2) for x in tr],
                "e": [round(x[2], 1) for x in tr],
                "a": [round(x[3], 1) for x in tr],
            }
        )
    grid = {"runs": keep, "made_by": "lowlevel/reference/calibrate.py in the toolkit's practice simulator"}
    buf = io.BytesIO()  # npz (deflate inside numpy): the camera-only reference player imports no zlib
    np.savez_compressed(buf, grid=np.frombuffer(json.dumps(grid, separators=(",", ":")).encode(), np.uint8))
    blob = base64.b64encode(buf.getvalue()).decode()
    src = SPORT / "builtin_players.py"
    text = src.read_text()
    lines = text.split("\n")
    tag = "(grid)" if name == "GRID_B64" else "(settled)"
    i = next(k for k, ln in enumerate(lines) if ln.startswith(f"{name} = "))
    j = next(k for k in range(i, len(lines)) if lines[k].rstrip().endswith(tag))
    new = (
        [f"{name} = ("]
        + [f'    "{blob[k : k + 112]}"' for k in range(0, len(blob), 112)]
        + [f")  # npz + base64 JSON written by lowlevel/reference/calibrate.py {tag}"]
    )
    src.write_text("\n".join(lines[:i] + new + lines[j + 1 :]))
    print(f"{name}:", len(blob), "bytes,", len(keep), "swings")


if __name__ == "__main__":
    main()
