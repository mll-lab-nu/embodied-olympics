"""Round Y diagnostics (pictures and measurements only; stage and skill run unchanged).

    MUJOCO_GL=osmesa PYTHONPATH=<repo> python3 sports/billiards_g1/screen/diag_y.py snap --bridge hand --shot break \
        --tag hand_closed --out DIR [--sport DIR]
    PYTHONPATH=<repo> python3 sports/billiards_g1/screen/diag_y.py sway \
        --out docs/screening/billiards_g1/diag/rest_sway.json

snap: plays one shot (stage.run, recorded) and renders the stage at the address (the cue in the bridge, the last
control step before the backswing) from the top and from the side, with the robot's 25k meshes (the same state in a
copy of the world built with lod="25k"); writes <out>/shot_<tag>_{top,side,detail}.png (detail: the bridge up
close) and prints the address geometry.
--sport: the sport folder whose stage.py and skill.py play the shot (this one by default; a scratch copy of an older
commit for the old open-V hand bridge). --shot: "break" (the opponent's break: the hand bridge, the cue ball at
(W/2, 0.15) before a rack, phi 90 deg, 1.65 m/s) or "seed2:<i>" (draw i of round Y's protocol, this code only).
sway: replays round Y's rest shots that missed sideways (seed 2) and records, every 10 ms from 0.1 s before the
backswing to the contact, where the cue's dome, the rest's notch, the rest's head on the cloth, the hands and the
pelvis go (see SERIES).
params: the landing (round Y's strict bar) and the rest's sway at contact on round Y's draws (seeds 2, 6, 7) for
LEVELS of the rest's head friction on the cloth and its mass (stage.REST_HEAD_MU, BRIDGE_M["rest"], REST_HEAD_M).
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SERIES = {"dome_mm": "the cue's dome, sideways from the aim line",
          "notch_mm": "the rest's notch, sideways from the aim line",
          "head_slide_side_mm": "the rest's head on the cloth, sideways move since the backswing start",
          "head_slide_x_mm": "... its move in world x", "head_slide_y_mm": "... in world y",
          "left_hand_side_mm": "the left hand (the rest's butt), sideways move since the backswing start",
          "hand_turn_at_head_mm": "the head's sideways move from the left hand turning (rigid rest)",
          "grip_give_at_head_mm": "the head's sideways move from the rest turning in the hand (the weld's give)",
          "rest_bend_mm": "the rest's own bending (0: it is one rigid body)",
          "cue_in_notch_mm": "the cue's axis sideways from the notch's seat",
          "cue_angle_at_dome_mm": "the cue's turn from the aim, times the notch-to-dome length",
          "right_hand_side_mm": "the right hand (the grip), sideways move since the backswing start",
          "pelvis_yaw_at_notch_mm": "the pelvis' yaw since the backswing start, times its distance to the notch",
          "head_load_N": "the head's feet's load on the cloth"}


def load(sport: Path):
    sys.path[:0] = [str(sport), str(ROOT)]
    import skill as SK
    import stage as ST
    return ST, SK


def rack(ST) -> dict:
    """15 balls in a triangle, apex on the foot spot (W/2, 3L/4), 0.1 mm apart."""
    out, k, d = {}, 1, 2 * ST.R + 1e-4
    for row in range(5):
        for j in range(row + 1):
            out[str(k)] = (ST.W / 2 + (j - row / 2) * d, 3 * ST.L / 4 + row * d * math.sqrt(3) / 2)
            k += 1
    return out


def play(ST, SK, pos, phi, V, a, b, bridge, controller_wrap=None):
    """plan + stage.run (recorded); the plan and the outcome. Works with this code (controller) and phase 1's
    (replan)."""
    p = SK.plan(pos, phi, V, a, b, bridge)
    kw = dict(qd=p["qd"], kp=p["kp"], kd=p["kd"], tau=p["tau"], grip_m=p["grip_m"], ext_m=p["ext_m"], record=True)
    if "controller" in p:
        kw["controller"] = controller_wrap(p["controller"]) if controller_wrap else p["controller"]
    else:
        kw["replan"] = p["replan"]
    return p, ST.run(pos, bridge, p["stance"], p["rows"], **kw)


def dome_and_frame(ST, W):
    """(dome centre, cue axis) of the world's current state."""
    import mujoco
    mujoco.mj_kinematics(W.m, W.d)
    return W.d.geom_xpos[W.m.geom("cue_dome").id].copy(), W.d.xmat[W.m.body("cue").id].reshape(3, 3)[:, 0].copy()


def address_index(ST, W, frames, c, u) -> int:
    """The last recorded step before the backswing: the dome's distance behind the contact point peaks at the
    backswing's end; before that the address hold keeps it near its least; the last step there within 2 mm."""
    s = []
    for q in frames:
        W.d.qpos[:] = q
        s.append(float((c - dome_and_frame(ST, W)[0]) @ u))
    s = np.array(s)
    peak = int(np.argmax(s[-200:])) + len(s) - 200
    hold = s[max(peak - 150, 0):peak]
    return int(np.nonzero(hold <= hold.min() + 0.002)[0][-1]) + max(peak - 150, 0)


def render(ST, W, bridge, q, c, u, out: Path, tag: str, focus: str = "bridge"):
    import mujoco
    mount = ST.BODY.mount
    ST.BODY.mount = functools.partial(mount, lod="25k")
    try:
        m = mujoco.MjModel.from_xml_string(ST.world_xml(bridge, W.ext))
    finally:
        ST.BODY.mount = mount
    assert m.nq == W.m.nq
    d = mujoco.MjData(m)
    d.qpos[:] = q
    d.mocap_pos[:] = W.d.mocap_pos
    loop = getattr(W, "loop", None)
    if loop is not None:
        m.geom_pos[loop] = W.m.geom_pos[loop]
    mujoco.mj_forward(m, d)
    g = d.xpos[m.body("bridge").id]
    hand = d.xpos[m.body("right_wrist_yaw_link").id]
    pts = np.array([c, g, hand])
    look = pts.mean(axis=0)
    span = float(np.max(np.linalg.norm(pts[:, :2] - look[:2], axis=1))) * 2.6 + 0.3
    r = mujoco.Renderer(m, 800, 1280)
    phi = math.degrees(math.atan2(u[1], u[0]))
    side = np.cross(u, (0.0, 0.0, 1.0)) @ (d.xpos[m.body("pelvis").id] - c)      # > 0: the robot on the right
    views = {"top": (look, span, phi + 180.0, -89.9),                              # the camera on the robot's far side
             "side": (np.array([g[0], g[1], ST.CLOTH_Z + 0.05]), 0.45 * span, phi + (-90.0 if side > 0 else 90.0),
                      -8.0),
             "detail": (g.copy(), 0.12, phi + (-60.0 if side > 0 else 60.0), -20.0)}   # the bridge up close
    if focus == "rhand":                              # the right hand's grip up close, and the whole robot
        rh = d.xpos[m.body("right_wrist_yaw_link").id] + d.xmat[m.body("right_wrist_yaw_link").id].reshape(3, 3) @ \
            np.array([0.07, 0.0, 0.0])
        pel = d.xpos[m.body("pelvis").id]
        views = {"robot": (np.array([pel[0], pel[1], 0.75]), 1.9, phi + (-90.0 if side > 0 else 90.0) + 180.0, -5.0),
                 "robot_front": (np.array([pel[0], pel[1], 0.75]), 1.9, phi + 180.0, -10.0),
                 "grip": (rh, 0.3, math.degrees(math.atan2(*(pel - rh)[1::-1])) + 30.0, -25.0)}   # from outside
    if focus == "lhand":                              # the left hand and what it holds: top, side, up close
        lh = d.xpos[m.body("left_wrist_yaw_link").id] + d.xmat[m.body("left_wrist_yaw_link").id].reshape(3, 3) @ \
            np.array([0.08, 0.0, 0.0])
        mid = 0.5 * (lh + g)
        views = {"top": (mid, max(0.5, 1.4 * float(np.linalg.norm((lh - g)[:2]))), phi + 180.0, -89.9),
                 "side": (mid, max(0.45, 1.2 * float(np.linalg.norm((lh - g)[:2]))),
                          phi + (-90.0 if side > 0 else 90.0), -10.0),
                 "closeup": (lh, 0.28, phi + (-150.0 if side > 0 else 150.0), -35.0) if bridge == "hand" else
                 (lh, 0.4, phi, -15.0)}              # (the rest's hand behind the body: from behind it)
    for name, (at, dist, az, el) in views.items():
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = at, dist / 0.83, az, el
        r.update_scene(d, camera=cam)
        from PIL import Image
        Image.fromarray(r.render()).save(out / f"shot_{tag}_{name}.png")
    r.close()


def snap(args):
    ST, SK = load(Path(args.sport))
    if args.shot == "break":
        pos = dict(rack(ST), cue=(ST.W / 2, 0.15))
        phi, V, a, b, bridge = 90.0, 1.65, 0.0, 0.0, "hand"
        label = "the opponent's break: cue ball (W/2, 0.15) behind a rack, phi 90 deg, 1.65 m/s"
    else:
        sys.path.insert(0, str(HERE))
        import measure_stroke as M
        i = int(args.shot.split(":")[1])
        dr = M.draws(i + 1, 2, M.CAPS_Y)[i]
        pos, phi, V, a, b, bridge = (dr[k] for k in ("pos", "phi", "V", "a", "b", "bridge"))
        label = (f"round Y seed-2 draw {i}: cue ball ({pos['cue'][0]:.2f}, {pos['cue'][1]:.2f}), phi {phi:.1f} deg, "
                 f"{V:.2f} m/s, {len(pos) - 1} other balls, D {M.back_distance(*pos['cue'], phi):.2f} m")
    p, o = play(ST, SK, pos, phi, V, a, b, bridge)
    W = ST.world(bridge, p["ext_m"])
    c, u, _, _ = SK.shot_frame(pos["cue"], phi, p["theta"], a, b)
    frames = o["frames"]
    i = address_index(ST, W, frames, c, u)
    W.d.qpos[:] = frames[i]
    dome, ax = dome_and_frame(ST, W)
    g = W.d.xpos[W.m.body("bridge").id].copy()
    feet = g + W.d.xmat[W.m.body("bridge").id].reshape(3, 3) @ np.array([-0.004, 0.0, -ST.HEAD_H])
    render(ST, W, bridge, frames[i], c, u, Path(args.out), args.tag, args.focus)
    R = W.d.xmat[W.m.body("left_wrist_yaw_link").id].reshape(3, 3)       # the rubber hand: fingers +x, thumb +z,
    right = np.cross(u, (0.0, 0.0, 1.0))                                   # palm -y (screen: diag_y hand frame)
    right /= np.linalg.norm(right)
    def ang(a, b):
        return round(math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0)))), 1)
    hand = {"palm_from_down_deg": ang(-R[:, 1], np.array([0.0, 0.0, -1.0])),
            "fingers_from_shot_deg": ang(R[:, 0], u), "fingers_up_deg": round(math.degrees(math.asin(R[2, 0])), 1),
            "thumb_from_up_deg": ang(R[:, 2], np.array([0.0, 0.0, 1.0])),
            "thumb_toward": "the cue's right" if R[:, 2] @ right > 0 else "the cue's left",
            "palm_faces": max((("down", -R[:, 1] @ np.array([0.0, 0, -1])), ("up", -R[:, 1] @ np.array([0.0, 0, 1])),
                               ("the player", -R[:, 1] @ -u), ("the ball", -R[:, 1] @ u),
                               ("the cue's right", -R[:, 1] @ right), ("the cue's left", -R[:, 1] @ -right)),
                              key=lambda t: t[1])[0],
            "left_wrist_qpos": [round(float(W.d.qpos[W.arb.qadr[j]]), 3) for j in (19, 20, 21)]}
    on_rail = not (0.0 < g[0] < ST.W and 0.0 < g[1] < ST.L)
    info = {"tag": args.tag, "shot": label, "address_t_s": round(i * 0.01, 2), "contact": o["contact"],
            "da": None if not o["contact"] else round(o["a"] - a, 3),
            "dphi_deg": None if not o["contact"] else round((o["phi"] - phi + 180) % 360 - 180, 3),
            "cue_elevation_deg": round(math.degrees(math.asin(-ax[2])), 1),
            "notch_xyz": [round(float(v), 3) for v in g], "notch_over": "the rail" if on_rail else "the cloth",
            "notch_above_cloth_m": round(float(g[2] - ST.CLOTH_Z), 3),
            "rest_feet_above_cloth_m": round(float(feet[2] - ST.CLOTH_Z), 3) if bridge == "rest" else None,
            "notch_behind_contact_m": round(float((c - g) @ u), 3), "dome_behind_contact_m":
            round(float((c - dome) @ u), 3), "loop_closed_s": o.get("loop_closed_s"),
            "stance": [round(float(v), 3) for v in p["stance"]], "grip_m": p["grip_m"], "left_hand": hand}
    print(json.dumps(info))


class Recorder:
    """Wraps the plan's StrokeController (called on its own steps, so the run is unchanged) and records every
    control step what SERIES lists."""
    period = 1

    def __init__(self, ST, SK, inner, c, u):
        self.ST, self.SK, self.inner, self.c, self.u = ST, SK, inner, np.asarray(c), np.asarray(u)
        self.right = np.cross(u, (0.0, 0.0, 1.0))
        self.right /= np.linalg.norm(self.right)
        self.rows, self.ref = [], None

    def step(self, s):
        k = int(s["step"])
        out = self.inner.step(s) if k % self.inner.period == 0 else None
        self.rows.append((k, self.state()))
        return out

    def state(self):
        import mujoco
        ST, W = self.ST, self.ST.world("rest", 0.0)
        m, d = W.m, W.d
        b, hl, hr = m.body("bridge").id, m.body("left_wrist_yaw_link").id, m.body("right_wrist_yaw_link").id
        Rb = d.xmat[b].reshape(3, 3)
        feet = d.xpos[b] + Rb @ np.array([-0.004, 0.0, -ST.HEAD_H])
        cue_o, cue_ax = d.qpos[W.cq:W.cq + 3].copy(), d.xmat[m.body("cue").id].reshape(3, 3)[:, 0].copy()
        o = Rb.T @ (cue_o - d.xpos[b])
        w = Rb.T @ cue_ax
        seat = o - (o[0] / w[0]) * w                  # where the cue's axis crosses the notch's plane (bridge frame)
        dome = d.geom_xpos[m.geom("cue_dome").id].copy()
        load = 0.0
        f6 = np.zeros(6)
        feet_g = {m.geom(n).id for n in ("bridge_foot_l", "bridge_foot_r", "bridge_head")}
        for i in range(d.ncon):
            con = d.contact[i]
            g = {int(con.geom[0]), int(con.geom[1])}
            if g & feet_g and g & set(W.table):
                mujoco.mj_contactForce(m, d, i, f6)
                load += f6[0]
        q = d.qpos[W.root + 3:W.root + 7]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return {"notch": d.xpos[b].copy(), "feet": feet, "hl": d.xpos[hl].copy(), "Rl": d.xmat[hl].reshape(3, 3).copy(),
                "hr": d.xpos[hr].copy(), "dome": dome, "cue_ax": cue_ax, "seat_y": float(seat[1]), "load": load,
                "yaw": yaw, "pelvis": d.qpos[W.root:W.root + 3].copy()}


def sway(args):
    ST, SK = load(HERE.parent)
    sys.path.insert(0, str(HERE))
    import measure_stroke as M
    res = json.loads((M.OUT_Y / "results.json").read_text())
    ds = M.draws(60, 2, M.CAPS_Y)
    picks = [i for i, s in enumerate(res["shots"]) if s["posture"] == "rest" and s.get("contact")
             and not s["lands"] and abs(s["da"]) > M.STRICT["ab"]][:args.n]
    out = {"what": SERIES, "shots": []}
    for i in picks:
        dr = ds[i]
        pos, phi, V, a, b = (dr[k] for k in ("pos", "phi", "V", "a", "b"))
        box = {}

        def wrap(inner, box=box):
            box["rec"] = Recorder(ST, SK, inner, inner.ctx["c"], inner.ctx["u"])
            return box["rec"]
        p, o = play(ST, SK, pos, phi, V, a, b, "rest", controller_wrap=wrap)
        rec, ctl = box["rec"], box["rec"].inner
        k_bs = ctl.k0 + ctl.plan["settled_row"]       # the backswing's first step
        k_c = int(round(o["t_contact_s"] / 0.01))
        r = rec.right
        base = dict(rec.rows)[k_bs]
        lever = float(np.linalg.norm((base["notch"] - base["pelvis"])[:2]))
        ser = {k: [] for k in ["t_s"] + list(SERIES)}
        for k, st in rec.rows:
            if k < k_bs - 10 or k > k_c:
                continue
            pred = st["hl"] + st["Rl"] @ base["Rl"].T @ (base["feet"] - base["hl"])   # the head if the rest were
            dn = float(np.linalg.norm(st["dome"] - st["notch"]))                      # fixed in the hand
            vals = {"t_s": round((k - k_c) * 0.01, 2),
                    "dome_mm": (st["dome"] - rec.c) @ r, "notch_mm": (st["notch"] - rec.c) @ r,
                    "head_slide_side_mm": (st["feet"] - base["feet"]) @ r,
                    "head_slide_x_mm": st["feet"][0] - base["feet"][0],
                    "head_slide_y_mm": st["feet"][1] - base["feet"][1],
                    "left_hand_side_mm": (st["hl"] - base["hl"]) @ r,
                    "hand_turn_at_head_mm": (pred - base["feet"] - (st["hl"] - base["hl"])) @ r,
                    "grip_give_at_head_mm": (st["feet"] - pred) @ r, "rest_bend_mm": 0.0,
                    "cue_in_notch_mm": -st["seat_y"],
                    "cue_angle_at_dome_mm": dn * float(st["cue_ax"] @ r),
                    "right_hand_side_mm": (st["hr"] - base["hr"]) @ r,
                    "pelvis_yaw_at_notch_mm": ((st["yaw"] - base["yaw"] + math.pi) % (2 * math.pi) - math.pi) * lever}
            for key, v in vals.items():
                ser[key].append(v if key == "t_s" else round(float(v) * 1000, 2))
            ser["head_load_N"].append(round(st["load"], 2))
        at = {key: v[-1] for key, v in ser.items() if key != "t_s"}
        at0 = {key: v[ser["t_s"].index(round((k_bs - k_c) * 0.01, 2))] for key, v in ser.items() if key != "t_s"}
        out["shots"].append({"index": i, "cue": list(pos["cue"]), "phi": phi, "V": V, "a": a, "b": b,
                             "D": M.back_distance(*pos["cue"], phi), "grip_m": p["grip_m"],
                             "xi_g": p["template"]["xi_g"], "da_roundY": res["shots"][i]["da"],
                             "da": o["a"] - a, "dphi_deg": (o["phi"] - phi + 180) % 360 - 180,
                             "backswing_t_s": round((k_bs - k_c) * 0.01, 2), "contact_t_s": 0.0,
                             "at_backswing_start": at0, "at_contact": at, "series": ser})
        print(i, "da", round(o["a"] - a, 3), "(round Y", res["shots"][i]["da"], ")", json.dumps(at), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")


LEVELS = (("current: mu 1.0, 0.30 kg spread along the shaft", None, 0.30, 0.0),
          ("friction at the real top: mu 0.5", 0.5, 0.30, 0.0),
          ("mass at the real top: 0.5 kg, head 0.15 kg", None, 0.5, 0.15),
          ("both at the real top: mu 0.5, 0.5 kg, head 0.15 kg", 0.5, 0.5, 0.15),
          ("beyond the real range: mu 1.0, 1.5 kg, head 0.45 kg", 1.0, 1.5, 0.45),
          ("the real low end: mu 0.2, 0.2 kg, head 0.05 kg", 0.2, 0.2, 0.05),
          ("low friction, heavy head: mu 0.2, 0.5 kg, head 0.15 kg", 0.2, 0.5, 0.15))


def set_rest(ST, SK, mu, kg, head_kg):
    """The rest's head friction on the cloth and its mass (stage's constants) for every model built from here on."""
    ST.REST_HEAD_MU, ST.BRIDGE_M["rest"], ST.REST_HEAD_M = mu, kg, head_kg
    for f in (ST.world, SK.kin_model, SK.kin, SK.carry_feet):
        f.cache_clear()


def land(ST, SK, M, d):
    """One draw: lands (round Y's strict bar)? and, for the rest, the notch's sideways offset at contact and the
    head's sideways slide since the backswing start (mm)."""
    pos, phi, V, a, b, br = (d[k] for k in ("pos", "phi", "V", "a", "b", "bridge"))
    box = {}

    def wrap(inner):
        box["rec"] = Recorder(ST, SK, inner, inner.ctx["c"], inner.ctx["u"]) if br == "rest" else inner
        return box["rec"]
    try:
        p, o = play(ST, SK, pos, phi, V, a, b, br, controller_wrap=wrap)
    except SK.Infeasible:
        return {"bridge": br, "lands": False, "planned": False}
    r = {"bridge": br, "planned": True, "contact": o["contact"]}
    if o["contact"]:
        e = {"dphi": (o["phi"] - phi + 180) % 360 - 180, "dV": (o["V0"] - V) / V, "da": o["a"] - a, "db": o["b"] - b}
        r.update(e)
        r["lands"] = bool(not o["fell"] and not o["touched"] and abs(e["dphi"]) <= M.STRICT["dphi_deg"]
                          and abs(e["dV"]) <= M.STRICT["dV_rel"] and abs(e["da"]) <= M.STRICT["ab"]
                          and abs(e["db"]) <= M.STRICT["ab"])
    else:
        r["lands"] = False
    rec = box.get("rec")
    if br == "rest" and o["contact"] and isinstance(rec, Recorder) and rec.inner.plan:
        rows = dict(rec.rows)
        k_bs, k_c = rec.inner.k0 + rec.inner.plan["settled_row"], max(rows)
        if k_bs in rows:
            r["notch_mm"] = float((rows[k_c]["notch"] - rec.c) @ rec.right) * 1000
            r["slide_mm"] = float((rows[k_c]["feet"] - rows[k_bs]["feet"]) @ rec.right) * 1000
            r["head_load_N"] = float(np.mean([v["load"] for k, v in rows.items() if k_bs <= k <= k_c]))
    return r


def summarise(rows):
    rest = [r for r in rows if r["bridge"] == "rest"]
    sw = [r for r in rest if "notch_mm" in r]
    f = lambda xs: (round(float(np.std(xs)), 2), round(float(np.max(np.abs(xs))), 2)) if xs else (None, None)
    return {"n": len(rows), "lands": sum(r["lands"] for r in rows),
            "lands_pct": round(100.0 * sum(r["lands"] for r in rows) / len(rows), 1),
            "rest_n": len(rest), "rest_lands": sum(r["lands"] for r in rest),
            "rest_planned": sum(r["planned"] for r in rest),
            "notch_at_contact_sd_max_mm": f([r["notch_mm"] for r in sw]),
            "head_slide_sd_max_mm": f([r["slide_mm"] for r in sw]),
            "head_load_mean_N": round(float(np.mean([r["head_load_N"] for r in sw])), 2) if sw else None}


def params(args):
    ST, SK = load(HERE.parent)
    sys.path.insert(0, str(HERE))
    import measure_stroke as M
    sets = {sd: M.draws(60, sd, M.CAPS_Y) for sd in args.seeds}
    out = {"real_range_estimates": {"head_friction": [0.2, 0.5], "rest_kg": [0.2, 0.5], "head_kg": [0.05, 0.15],
                                    "note": "estimates: no measured head-cloth friction; listings give a ~0.2 kg "
                                            "brass-headed rest, heads 9.5 x 6 cm"},
           "levels": []}
    if Path(args.out).exists():                       # (levels measured before are kept, not run again)
        out["levels"] = json.loads(Path(args.out).read_text())["levels"]
    done = {lv["name"] for lv in out["levels"]}
    for name, mu, kg, head in LEVELS:
        if name in done:
            continue
        set_rest(ST, SK, mu, kg, head)
        lv = {"name": name, "head_friction": 1.0 if mu is None else mu, "rest_kg": kg, "head_kg": head}
        allrows = []
        for sd, ds in sets.items():
            rows = [land(ST, SK, M, d) for d in ds]
            lv[f"seed{sd}"] = summarise(rows)
            allrows += rows
            print(name, "seed", sd, json.dumps(lv[f"seed{sd}"]), flush=True)
        lv["all"] = summarise(allrows)
        out["levels"].append(lv)
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    set_rest(ST, SK, None, 0.30, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("snap", "sway", "params"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 6, 7])
    ap.add_argument("--sport", default=str(HERE.parent))
    ap.add_argument("--bridge", default="hand")
    ap.add_argument("--shot", default="break")
    ap.add_argument("--tag", default="hand_closed")
    ap.add_argument("--out", default=".")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--focus", default="bridge", choices=("bridge", "lhand", "rhand"))
    args = ap.parse_args()
    {"snap": snap, "sway": sway, "params": params}[args.what](args)


if __name__ == "__main__":
    main()
