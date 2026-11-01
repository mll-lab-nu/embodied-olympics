"""stuntcar: the seeded course generator (every seed a different course; the hidden official seeds as usual) and the
course geometry the world, the referee and the platform's skills read.

Formats (sport.toml [formats]):
  bigair      one kicker, a row of parked vehicles, a flat landing deck (levels 1, 2) or a landing hill (3, 4)
  precision   one kicker, a low row (levels 2-4), a landing pad at a seeded distance and lateral offset (rocket-style
              recovery: land on the pad)
  slopestyle  two jumps in a line (kicker + row + deck, then kicker + row + deck or hill) on ONE tank of air
  standard    = bigair, one scored run (the First Exam form)
  trick       (gen-2, flat ground) the trick show: a flat-ground take-off (no kicker) over a seeded row of parked
              vehicles (levels 1-2: 2-5 cars crosswise; level 3: a 3.5-4.5 m truck with 0-2 sedans in front), a flat
              landing deck; every run filled to the rated 690 bar
  trickopen   (gen-2 variant of trick, 10-22) the same courses; 2 practice + 3 scored runs (Chi 11-01, the FIS Big Air
              rule); the total = the best two scored jumps of different tricks, judged by novelty (the full rules are
              stated; the objective is open: score as high as possible). Task A since 10-23
  distanceflight (gen-2, flat ground) the distance flight: a take-off line on the flat floor, a seeded row beyond it,
              a long landing deck that ends in a stop line; distance = from the take-off line to the first touchdown

What the seed draws (per level ranges in LEVEL): kicker angle and radius, the row (vehicle types, number, gaps, gap
before it), the landing (deck, or a hill shaped round a nominal path), the pad (distance, lateral offset, size), the
second jump's distance; per run (stunt.conditions): air fill and its temperature, head and cross wind, friction, the
start offset and heading error. Levels L1-L4 rank the course difficulty and how tight the air is.
"""
from __future__ import annotations

import math

import numpy as np

G = 9.81
VEHICLES = {"truck": (2.60, 4.00, 7.0, "truck"), "sedan": (1.85, 1.45, 4.7, "car"), "hatch": (1.80, 1.50, 4.2, "car"), "suv": (1.95, 1.75, 4.8, "car"),
            "van": (2.00, 2.30, 5.2, "car"), "pickup": (2.00, 1.90, 5.6, "car"), "semi": (2.60, 4.00, 16.0, "semi")}
PAINTS = [(0.20, 0.32, 0.55, 1), (0.55, 0.55, 0.58, 1), (0.75, 0.40, 0.18, 1), (0.12, 0.12, 0.13, 1), (0.85, 0.85, 0.82, 1),
          (0.45, 0.10, 0.12, 1), (0.18, 0.40, 0.25, 1)]
LEVEL = {
    1: dict(n=(2, 3), pool=["sedan", "hatch", "suv"], semi=False, gap=(0.8, 1.2), hill=False, theta=(15.0, 18.0),
            air=(230.0, 250.0), cross=1.5, head=3.0, gust=0.6, pad=(14.0, 8.0), pad_y=1.0, pad_row=0),
    2: dict(n=(4, 5), pool=["sedan", "hatch", "suv", "van", "pickup"], semi=True, gap=(0.8, 1.5), hill=False, theta=(15.0, 19.0),
            air=(210.0, 250.0), cross=3.0, head=4.0, gust=1.0, pad=(8.0, 5.0), pad_y=2.0, pad_row=2),
    3: dict(n=(5, 5), pool=["sedan", "suv", "van", "pickup"], semi=True, gap=(1.0, 1.5), hill=True, theta=(15.0, 20.0),
            air=(175.0, 215.0), cross=4.0, head=5.0, gust=1.5, pad=(6.5, 4.5), pad_y=2.5, pad_row=3),
    4: dict(n=(5, 6), pool=["suv", "van", "pickup"], semi=True, gap=(1.2, 2.0), hill=True, theta=(16.0, 20.0),
            air=(150.0, 190.0), cross=5.0, head=5.0, gust=2.0, pad=(5.0, 4.0), pad_y=3.0, pad_row=3),
}
# gen-2 flat-ground formats (trick, distanceflight): the row by level and the run conditions (the fill is FILL_BAR, the rated 690 bar
# for every run; the conditions draw wind, gusts, friction and the start pose as for the ramp formats)
FLAT_LEVEL = {
    1: dict(n=(2, 3), pool=["sedan", "hatch", "suv"], truck=False, n_sedans=(0, 0), gap=(0.8, 1.2), cross=1.5, head=3.0,
            gust=0.6, row_gap=(6.0, 8.0)),
    2: dict(n=(4, 5), pool=["sedan", "hatch", "suv", "van", "pickup"], truck=False, n_sedans=(0, 0), gap=(0.8, 1.5),
            cross=3.0, head=4.0, gust=1.0, row_gap=(6.0, 8.0)),
    3: dict(n=(0, 0), pool=[], truck=True, n_sedans=(0, 2), gap=(0.25, 0.25), cross=4.0, head=5.0, gust=1.5,
            row_gap=(6.0, 8.0)),
}
FLAT_FORMATS = ("trick", "distanceflight", "trickopen")
FILL_BAR = 690.0                     # flat formats (Chi 11-01, final): every run is filled to the rated 690 bar (10,000 psi, the
                                     # official tank rating; ~321-333 kg of nitrogen at 273-303 K); the unveiling's demo used
                                     # about 250 kg, a full fill keeps the trick space (the flips need ~190 kg of gas)
# the course draw's stream label per format: trickopen flies the trick show's courses; the distance flight keeps the
# label of its first name (longjump), so that its seeded courses stay the same worlds
COURSE_STREAM = {"trickopen": "trick", "distanceflight": "longjump"}
FLAT_START = {"trick": -18.0, "distanceflight": -40.0, "trickopen": -18.0}
FLIGHT_ROW_X = (24.0, 30.0)        # the distance flight's row: its near face this far beyond the take-off line
LONGJUMP_ZONE_END = 170.0            # the stop line: the car must have stopped before it (a run-off for ~25 m/s landings)
RUNUP = 110.0
CORRIDOR = 4.0                       # landing corridor half width (m)
KICK_W = 5.0
# the nominal flight a hill is shaped round (point mass): 22 m/s off the lip, the lift's 56 kN for 0.2 s at 85 %
NOMINAL = dict(v=22.0, boost_s=0.20, F=56e3, eff=0.85, m=2330.0)


def rng_for(seed, name, sport="stuntcar"):
    import hashlib
    h = hashlib.sha256(f"{sport}|{int(seed)}|{name}".encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(h[:16], "little")))


def kicker_pts(x0, R, theta, n=14):
    a = np.linspace(0.0, theta, n + 1)
    return [(float(x0 + R * math.sin(t)), float(R * (1 - math.cos(t)))) for t in a]


def _row(rng, x, lv, prefix=""):
    p = LEVEL[lv]
    n = int(rng.integers(p["n"][0], p["n"][1] + 1))
    names = [str(rng.choice(p["pool"])) for _ in range(n)]
    if p["semi"]:
        names[min(2, n - 1)] = "semi"
    out = []
    for i, nm in enumerate(names):
        w, h, ln, kind = VEHICLES[nm]
        out.append(dict(name=f"{prefix}{nm}_{len(out) + 1}", type=nm, x_min=round(x, 3), x_max=round(x + w, 3), height=h, length_y=ln,
                        kind=kind, rgba=PAINTS[int(rng.integers(0, len(PAINTS)))],
                        y_extent=[-ln / 2, ln / 2] if kind != "semi" else [-ln / 2, ln / 2 + 1.5]))
        x += w + float(rng.uniform(*p["gap"]))
    return out


def nominal_path(lip_xz, theta, nom=NOMINAL, dt=0.01):
    """The point-mass nominal path off the lip: [(x, z, angle_deg)] while descending."""
    x, z = lip_xz
    vx, vz = nom["v"] * math.cos(theta), nom["v"] * math.sin(theta)
    t, out = 0.0, []
    a_b = nom["F"] * nom["eff"] / nom["m"]
    while z > 0.0 and t < 6.0:
        az = -G + (a_b if t < nom["boost_s"] else 0.0)
        vz += az * dt
        x += vx * dt
        z += vz * dt
        t += dt
        if vz < 0:
            out.append((x, z, math.degrees(math.atan2(vz, vx))))
    return out


def hill_from_path(path, beta_q=18.0, d0=1.3, d1=0.3, span=8.0, R=50.0, h_cg=0.48, n_curve=8):
    """A ski-jump landing hill under a nominal path: d below its wheel line, shrinking from d0 at the knuckle to d1 at
    the design point Q (path angle beta_q), straight on at that angle, then a concave arc of radius R to the floor."""
    P = np.array(path)
    iq = int(np.argmin(np.abs(P[:, 2] + beta_q)))
    xq = P[iq, 0]
    x0 = xq - span
    xs = np.linspace(x0, xq, n_curve + 1)
    zw = np.interp(xs, P[:, 0], P[:, 1]) - h_cg - 0.07
    d = d0 + (d1 - d0) * (xs - x0) / span
    pts = [(float(a), float(b)) for a, b in zip(xs, zw - d)]
    b = math.radians(-P[iq, 2])
    h_arc = R * (1 - math.cos(b))
    if pts[-1][1] > h_arc:
        xs_end = xq + (pts[-1][1] - h_arc) / math.tan(b)
        pts.append((xs_end, h_arc))
    else:
        xs_end = xq
    x_arc0 = pts[-1][0]
    z0 = pts[-1][1]
    for k in range(1, 13):
        a = b * (1 - k / 12)
        pts.append((x_arc0 + R * (math.sin(b) - math.sin(a)), max(0.0, z0 - (R * (math.cos(a) - math.cos(b))))))
    return [(round(float(a), 3), round(max(float(b), 0.0), 3)) for a, b in pts]


def _jump(rng, lv, x0, with_row=True, landing="auto", prefix=""):
    p = LEVEL[lv]
    theta = math.radians(float(rng.uniform(*p["theta"])))
    R = float(rng.uniform(36.0, 44.0))
    kp = kicker_pts(x0, R, theta)
    lip = kp[-1]
    row = _row(rng, lip[0] + float(rng.uniform(5.0, 7.0)), lv, prefix) if with_row else []
    row_end = row[-1]["x_max"] if row else lip[0] + 4.0
    hill = None
    use_hill = p["hill"] if landing == "auto" else landing == "hill"
    if use_hill:
        path = nominal_path(lip, theta)
        hill = hill_from_path(path)
        if hill[0][0] < row_end + 2.0:            # keep the knuckle behind the row
            sh = row_end + 2.0 - hill[0][0]
            hill = [(round(a + sh, 3), b) for a, b in hill]
        zone = dict(x0=hill[0][0], x1=round(float(hill[-1][0]) + 40.0, 3))
    else:
        zone = dict(x0=round(row_end + 4.0, 3), x1=round(row_end + 60.0, 3))
    return dict(kicker=dict(x0=x0, R=round(R, 3), theta_deg=round(math.degrees(theta), 3), pts=kp, lip=list(lip), w=KICK_W),
                row=row, hill=hill, zone=zone)


def _flat_row(rng, lv, x):
    """The flat formats' row: cars crosswise (levels 1-2) or a truck (3.5-4.5 m) with 0-2 sedans parked in front (3)."""
    p = FLAT_LEVEL[lv]
    out = []
    if p["truck"]:
        ns = int(rng.integers(p["n_sedans"][0], p["n_sedans"][1] + 1))
        names = ["sedan"] * ns + ["truck"]
    else:
        n = int(rng.integers(p["n"][0], p["n"][1] + 1))
        names = [str(rng.choice(p["pool"])) for _ in range(n)]
    for nm in names:
        w, h, ln, kind = VEHICLES[nm]
        if nm == "truck":
            h = round(float(rng.uniform(3.5, 4.5)), 3)
        out.append(dict(name=f"{nm}_{len(out) + 1}", type=nm, x_min=round(x, 3), x_max=round(x + w, 3), height=h, length_y=ln,
                        kind=kind, rgba=PAINTS[int(rng.integers(0, len(PAINTS)))], y_extent=[-ln / 2, ln / 2]))
        x += w + float(rng.uniform(*p["gap"]))
    return out


def generate_flat(seed, lv, fmt):
    """trick / distanceflight (gen-2): a flat floor, no kicker. The jump's `kicker` is a flat marker: `lip` = where a jump may
    start counting (just past the start), `takeoff_line` (distanceflight) = the line the car must leave the floor before."""
    if lv not in FLAT_LEVEL:
        raise ValueError("level must be 1, 2 or 3")
    rng = rng_for(seed, f"course/{COURSE_STREAM.get(fmt, fmt)}/{lv}")
    start = FLAT_START[fmt]
    if fmt in ("trick", "trickopen"):
        row = _flat_row(rng, lv, float(rng.uniform(*FLAT_LEVEL[lv]["row_gap"])))
        zone = dict(x0=round(row[-1]["x_max"] + 2.5, 3), x1=round(row[-1]["x_max"] + 90.0, 3))
        line = None
    else:
        row = _flat_row(rng, lv, float(rng.uniform(*FLIGHT_ROW_X)))
        zone = dict(x0=round(row[-1]["x_max"] + 2.5, 3), x1=LONGJUMP_ZONE_END)
        line = 0.0
    kick = dict(x0=start + 1.0, R=0.0, theta_deg=0.0, pts=[], lip=[start + 1.0, 0.0], w=0.0, flat=True, takeoff_line=line)
    jumps = [dict(kicker=kick, row=row, hill=None, zone=zone)]
    end = zone["x1"]
    return dict(format=fmt, level=lv, start_x=start, runup=-start, jumps=jumps, pad=None, x_end=round(end + 25.0, 3),
                corridor_half_w=CORRIDOR, flat=True, takeoff_line=line, fill_bar=FILL_BAR,
                arena=dict(x0=round(start - 40.0, 1), x1=round(end + 45.0, 1), half_w=45.0, height=38.0))


def generate(seed, level, fmt):
    """The course of (seed, level, format): {format, level, start_x, jumps: [...], pad, x_end, arena, corridor}."""
    lv = int(level)
    if fmt in FLAT_FORMATS:
        return generate_flat(seed, lv, fmt)
    if lv not in LEVEL:
        raise ValueError("level must be 1, 2, 3 or 4")
    rng = rng_for(seed, f"course/{fmt}/{lv}")
    kind = "bigair" if fmt == "standard" else fmt
    jumps, pad = [], None
    if kind == "bigair":
        jumps.append(_jump(rng, lv, 0.0))
    elif kind == "precision":
        p = LEVEL[lv]
        j = _jump(rng, lv, 0.0, with_row=p["pad_row"] > 0, landing="deck")
        if j["row"]:
            j["row"] = j["row"][:p["pad_row"]]
            j["row"] = [v for v in j["row"] if v["kind"] != "semi"] or j["row"][:1]
        row_end = j["row"][-1]["x_max"] if j["row"] else j["kicker"]["lip"][0] + 4.0
        lx, ly = p["pad"]
        xc = row_end + float(rng.uniform(10.0, 30.0)) + lx / 2
        yc = float(rng.uniform(-p["pad_y"], p["pad_y"]))
        pad = dict(xc=round(xc, 3), yc=round(yc, 3), lx=lx, ly=ly)
        j["zone"] = dict(x0=round(xc - lx / 2, 3), x1=round(xc + lx / 2 + 50.0, 3))
        jumps.append(j)
    elif kind == "slopestyle":
        j1 = _jump(rng, max(1, lv - 1), 0.0, landing="deck")
        j1["row"] = [v for v in j1["row"] if v["kind"] != "semi"][:3] or j1["row"][:1]
        x2 = (j1["row"][-1]["x_max"] if j1["row"] else 20.0) + float(rng.uniform(55.0, 70.0))
        j1["zone"]["x1"] = round(x2 - 25.0, 3)
        j2 = _jump(rng, lv, round(x2, 3), prefix="j2_")
        jumps += [j1, j2]
    else:
        raise ValueError(f"unknown format {fmt}")
    last = jumps[-1]
    end = float(max(last["zone"]["x1"], (last["hill"][-1][0] if last["hill"] else 0.0) + 40.0))
    return dict(format=fmt, level=lv, start_x=-RUNUP + 5.0, runup=RUNUP, jumps=jumps,
                pad=pad, x_end=round(end + 70.0, 3), corridor_half_w=CORRIDOR,
                arena=dict(x0=-140.0, x1=round(end + 100.0, 1), half_w=45.0, height=38.0))


# ------------------------------------------------------------------------------------------------ geometry queries
def ground_height(c, x):
    """The riding surface at x (kickers, landing hills; the floor elsewhere), parked vehicles excluded."""
    for j in c["jumps"]:
        kp = j["kicker"]["pts"]
        if kp and kp[0][0] < x < kp[-1][0]:
            return float(np.interp(x, [p[0] for p in kp], [p[1] for p in kp]))
        hp = j["hill"]
        if hp and hp[0][0] <= x <= hp[-1][0]:
            return float(np.interp(x, [p[0] for p in hp], [p[1] for p in hp]))
    return 0.0


def obstacle_height(c, x, margin=2.5):
    h = ground_height(c, x)
    for j in c["jumps"]:
        for v in j["row"]:
            if v["x_min"] - margin < x < v["x_max"] + margin:
                h = max(h, v["height"])
    return h


def slope(c, x):
    for j in c["jumps"]:
        hp = j["hill"]
        if hp and hp[0][0] <= x <= hp[-1][0]:
            d = (ground_height(c, x - 0.05) - ground_height(c, x + 0.05)) / 0.1
            return math.atan(max(d, 0.0))
    return 0.0


def jump_of(c, x):
    """Index of the jump whose take-off (lip) is the last one behind x."""
    k = 0
    for i, j in enumerate(c["jumps"]):
        if x >= j["kicker"]["lip"][0] - 2.5:
            k = i
    return k
