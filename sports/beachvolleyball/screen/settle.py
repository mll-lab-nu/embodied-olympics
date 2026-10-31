"""How soon the camera reference (builtin_players.Reference: its ball detection in the rendered tiles, its rays, its
trajectory fit, its wind read off the windsocks) knows where a service comes down: after the service hit, the time
until its prediction of where the ball comes down through palm height (PALM) stays within 0.3 m (0.5 m) of the
truth. Adapted from the fit study's receive_react.py to this court and its cameras.

Setting: the match's own world and views (core.local.Views: the head cameras of seat A's two robots, the sideline
camera and, with cams=new, the end camera behind A's half; drawn with the venue's looks as a player gets them), a look
every EVERY control steps, the frames delivered at once (the declared camera latency is added to the times reported:
latency=L); legal services as the fit study's (b9.services: D12, any wind up to wind_max; apex APEX m, coming down past
the service line, at most V_MAX m/s) mirrored to come from x > 0 into A's half, A's
robots waiting at the receivers' spots (plugin RECEIVERS_X, RECEIVERS_Y) facing the net, the other two parked behind
the far end line. Before the service the reference reads the windsocks for PRE_LOOKS looks. The truth: the service
flown by the world's own law (court.Ball, 1 ms steps).

    cd sports/beachvolleyball
    MUJOCO_GL=egl PYTHONPATH=../..:../../framework python screen/settle.py N SHARD NSHARDS OUT.jsonl [cams=new|old]
        [every=5] [palm=1.0] [latency=0] [seed=11] [log=1]
    python screen/settle.py summary OUT.jsonl ...      median and p90 of the settle times per cams
log=1 also records every look's estimate (`est`: s after the hit, the true ball's position and velocity then, the
reference's fit's position and velocity at its last sighting or None, the ball's distance to the end camera, the
sideline camera and the nearer head camera): the data of the peer levels' perception model (scripted.py EYES).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SB = HERE.parent
for p in (SB, SB.parents[1], SB.parents[1] / "framework"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

PRE_LOOKS = 12
APEX, V_MAX = (4.0, 14.0), 18.6                  # m, m/s: the fit study's services (receive_model.sample_services)
PARK = 6.7                                       # m from the net: the other two robots, behind the far end line
                                                 # (2.5 m: court.HALF_L 4.2)


def settle(looks, t_down, tol):
    """The first time from which every later look's prediction (until the ball comes down) is within tol."""
    last = None
    for t, e in reversed([x for x in looks if x[0] <= t_down]):
        if e is None or e > tol:
            break
        last = t
    return last


def main(argv):
    n, shard, shards, out = int(argv[0]), int(argv[1]), int(argv[2]), argv[3]
    opt = dict(a.split("=") for a in argv[4:])
    every, palm, lat = int(opt.get("every", 5)), float(opt.get("palm", 1.0)), int(opt.get("latency", 0))
    cams = opt.get("cams", "new")
    import b9
    import court
    import plugin as PL
    import referee as R
    from builtin_players import Reference
    from core import spec as spec_mod
    from core.local import Views, seat_spec
    from core.sport import MatchConfig
    from plugin import PIN
    if cams == "old":                                # the cameras before the end camera: heads and sideline
        full = PL.Volley.cameras
        PL.Volley.cameras = lambda self, seat, query=None: [c for c in full(self, seat, query) if c["name"] != "end"]
    plugin = str(SB / "plugin.py")
    sport, decl, S = PL.SPORT, spec_mod.load(plugin), PL.S
    ball = S["ball"] | {"air_density_kg_m3": S["air_density_kg_m3"]}
    svs = [s for s in b9.services(4 * n, int(opt.get("seed", 11)), ball, S["wind_max_m_s"],
                                  (court.SERVICE_LINE, court.HALF_L - 0.2), APEX) if np.linalg.norm(s[1]) <= V_MAX][:n]
    mirror = np.array([-1.0, 1.0, 1.0])
    with open(out, "a") as f:
        for j, (p0, v0, wind, _, _) in enumerate(svs):
            if j % shards != shard:
                continue
            cfg = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=500 + j, first="A",
                              action_level="low", level=1, params=PIN)
            m = sport.build(cfg)
            p0, v0, wind = p0 * mirror, v0 * mirror, wind * mirror        # from x > 0 into A's half (x < 0)
            m.W.wind = wind
            mine, h = m.robots_of("A"), m.half["A"]
            for i, y in zip(mine, (PL.RECEIVERS_Y, -PL.RECEIVERS_Y)):
                m.W.place(i, h * PL.RECEIVERS_X, y, 0.0 if h < 0 else math.pi)
            for i, y in zip([k for k in range(4) if k not in mine], (2.5, -2.5)):
                m.W.place(i, -h * PARK, y, 0.0 if h > 0 else math.pi)
            views = Views(sport, cfg, m, decl, True, plugin)
            ref = Reference(seat_spec(sport, cfg, "A", m=m, plugin=plugin), "A", cfg.seed)
            for k in range(PRE_LOOKS * every):                         # the windsocks read before the service
                m.W.step()
                if k % every == every - 1:
                    v = views.view("A", {})
                    ref.see(v, v["state"], v["state"]["time_s"])
            b = court.Ball(m.W.spec)                                    # the truth, by the world's law
            b.p, b.v, truth, t_down = p0.copy(), v0.copy(), None, None
            for k in range(8000):
                pz, prev = b.p[2], b.p.copy()
                b.fly(0.001, wind)
                if pz >= palm > b.p[2] and b.v[2] < 0:
                    truth, t_down = prev + (pz - palm) / (pz - b.p[2]) * (b.p - prev), (k + 1) * 0.001
                    break
            m.W.ball.held, m.W.ball.p, m.W.ball.v = None, p0.copy(), v0.copy()
            r = m.rally
            r.tossed = True
            R.start_play(r, {"robot": r.server, "t": float(m.W.data.time), "part": "palm", "side": -h})
            t_hit = float(m.W.data.time)
            ref.track = type(ref.track)(ref.flight)                     # the service is a new flight
            looks, est = [], []
            cam_at = {c["name"]: np.array(c["pos"], float) for c in m.cameras("A")}
            for k in range(int((t_down + 0.2) / 0.01)):
                m.W.step()
                if k % every != every - 1:
                    continue
                v = views.view("A", {})
                t = v["state"]["time_s"]
                ref.see(v, v["state"], t)
                fit, err = ref.track.fit(), None
                if fit is not None:
                    got = ref.flight.down_through(ref.flight.path(fit[1], fit[2], t_max=6.0, floor=palm - 1.0), palm)
                    if got is not None:
                        err = float(np.linalg.norm(got[1][:2] - truth[:2]))
                looks.append((round(t - t_hit + lat * 0.01, 3), None if err is None else round(err, 3)))
                if opt.get("log") == "1":
                    bp_, rnd = m.W.ball.p, lambda x: [round(float(y), 4) for y in x]
                    d = {n: float(np.linalg.norm(bp_ - c)) for n, c in cam_at.items()}
                    est.append([round(t - t_hit, 3), rnd(bp_), rnd(m.W.ball.v), None if fit is None else rnd(fit[1]),
                                None if fit is None else rnd(fit[2]), round(d.get("end", 0.0), 3),
                                round(d.get("sideline", 0.0), 3), round(min(d.get("head1", 99.0), d.get("head2", 99.0)), 3),
                                None if fit is None else round(float(fit[0] - t), 3)])
                if t - t_hit > t_down:
                    break
            rec = {"j": j, "cams": cams, "every": every, "palm": palm, "latency": lat, "t_down": round(t_down, 3),
                   "wind": [round(float(x), 2) for x in wind[:2]],
                   "wind_read": [round(float(x), 2) for x in ref.flight.wind[:2]],
                   "first_fit": next((t for t, e in looks if e is not None), None),
                   "t_03": settle(looks, t_down + lat * 0.01, 0.3), "t_05": settle(looks, t_down + lat * 0.01, 0.5),
                   "looks": looks, **({"est": est} if est else {})}
            f.write(json.dumps(rec) + "\n")
            f.flush()


def summary(files):
    rows = [json.loads(line) for f in files for line in open(f)]
    for cams in sorted({r["cams"] for r in rows}):
        rs = [r for r in rows if r["cams"] == cams]
        out = {"cams": cams, "n": len(rs)}
        for k in ("t_03", "t_05", "first_fit"):
            v = np.array([r[k] if r[k] is not None else np.inf for r in rs])
            out[k] = {"median": round(float(np.median(v)), 2), "p90": round(float(np.percentile(v, 90)), 2),
                      "never": int(np.isinf(v).sum())}
        out["t_down_median"] = round(float(np.median([r["t_down"] for r in rs])), 2)
        out["wind_err_median"] = round(float(np.median([math.dist(r["wind"], r["wind_read"]) for r in rs])), 2)
        print(json.dumps(out))


if __name__ == "__main__":
    summary(sys.argv[2:]) if sys.argv[1] == "summary" else main(sys.argv[1:])
