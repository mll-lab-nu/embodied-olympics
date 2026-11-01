"""Every physical number of the twin, read from the configuration the official world uses (never a copy).

Sources (the official world's own files, found next to this package in the repository, in a task's practice tree
/opt/practice, or under SSLTWIN_SPORT_DIR / SSLTWIN_BODIES_DIR):
  * bodies/ssl_robot/body.toml: base limits (speed, acceleration, braking, jerk, yaw), geometry, kicker, dribbler,
    the dribbler's capped grip, the command timeout, the control and setpoint rates;
  * bodies/ssl_robot/body.py: layout() (the ball's rest point at the bar), RatePlanarBase.KP / KV (the setpoint
    generator's gains at 100 Hz);
  * sim/ball.py: radius, mass, sliding and rolling deceleration, the carpet / wall contact (solref -> restitution);
  * sim/field.py + sim/division.py: the field of a division (lines, walls, goals, defense areas, foam solref);
  * sim/vision.py, sim/camera.py, sim/world.py: SSL-Vision's noise (ER-Force RC2021), frame period, delay, the
    tracker's alpha / beta, the cameras' height and quadrant centres;
  * sim/referee.py: the rulebook numbers the minimal referee uses (6.5 m/s ball speed, 1.5 m/s crash speed).

Derived numbers say how they are derived (restitution from a contact's solref). Nothing here imports MuJoCo or torch.
"""
from __future__ import annotations

import dataclasses
import importlib
import math
import os
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _find_dirs():
    """(sport_dir, root_dir): the directory with sim/ and lowlevel_api.py, and the one with bodies/ssl_robot."""
    cands = []
    if os.environ.get("SSLTWIN_SPORT_DIR"):
        cands.append(Path(os.environ["SSLTWIN_SPORT_DIR"]))
    cands += [HERE.parent.parent, HERE.parent, Path("/opt/practice/sport")]
    sport = next((c for c in cands if (c / "sim" / "ball.py").is_file()), None)
    if sport is None:
        raise ImportError("ssltwin: the official world's sim/ not found (set SSLTWIN_SPORT_DIR to the directory holding "
                          "sim/ball.py, e.g. /opt/practice/sport)")
    rc = []
    if os.environ.get("SSLTWIN_BODIES_DIR"):
        rc.append(Path(os.environ["SSLTWIN_BODIES_DIR"]))
    rc += [sport.parent.parent, sport.parent, sport, Path("/opt/practice")]
    root = next((c for c in rc if (c / "bodies" / "ssl_robot" / "body.toml").is_file()), None)
    if root is None:
        raise ImportError("ssltwin: bodies/ssl_robot/body.toml not found (set SSLTWIN_BODIES_DIR to its parent)")
    return sport, root


def official_modules():
    """the official world's modules this twin reads (ball, field, division, vision constants, referee constants,
    the robot's body module); imports only numpy-level code."""
    sport, root = _find_dirs()
    for p in (str(root), str(sport)):
        if p not in sys.path:
            sys.path.insert(0, p)
    mods = {}
    for name in ("sim.ball", "sim.field", "sim.division", "sim.camera", "sim.vision", "sim.referee"):
        mods[name.split(".")[1]] = importlib.import_module(name)
    mods["body"] = importlib.import_module("bodies.ssl_robot.body")
    mods["sport_dir"], mods["root_dir"] = sport, root
    return mods


def restitution_from_solref(solref) -> float:
    """MuJoCo's soft contact as a damped spring: direct solref (-k, -b) or (timeconst, dampratio). The restitution of
    a damped oscillator released at contact, exp(-zeta pi / sqrt(1 - zeta^2)); 0 when critically or over-damped."""
    a, b = float(solref[0]), float(solref[1])
    if a < 0:                                         # direct: stiffness k, damping b (reference acceleration units)
        k, c = -a, -b
        zeta = c / (2.0 * math.sqrt(k))
    else:
        zeta = b
    if zeta >= 1.0:
        return 0.0
    return math.exp(-zeta * math.pi / math.sqrt(1.0 - zeta * zeta))


@dataclasses.dataclass
class TwinParams:
    # time
    control_dt: float
    setpoint_dt: float
    ball_substeps: int
    # field
    division: str
    half_l: float
    half_w: float
    wall_x: float
    wall_y: float
    wall_h: float
    goal_w: float
    goal_d: float
    goal_h: float
    goal_t: float
    goal_x0: float
    out_x: float
    out_y: float
    line_w: float
    center_r: float
    da_depth: float
    da_width: float
    max_robots: int
    # ball
    ball_r: float
    ball_m: float
    g: float
    slide_decel: float
    roll_decel: float
    mu_slide: float
    e_ground: float
    e_wall: float
    e_foam: float
    chip_spin: float
    # robot
    robot_r: float
    robot_h: float
    front: float
    cavity_hw: float
    x_ball_rest: float
    beam_x: float
    beam_h: float
    e_hull: float
    e_front: float
    speed: float
    accel: float
    brake: float
    jerk: float
    yaw_rate: float
    yaw_accel: float
    yaw_jerk: float
    kp: float
    kv: float
    cmd_timeout: float
    mass: float
    yaw_inertia: float
    kp_base: tuple
    kd_base: tuple
    drive_force: float
    drive_torque: float
    resync_m: float
    com_x: float
    mu_hull: float
    mu_face: float
    soft_travel: float
    x_ball_min: float
    face_k: float
    face_b: float
    face_d: float
    x_cav: float
    hull_soft: bool
    hull_k: float
    hull_b: float
    hull_d: float
    hull_stick: float
    mu_bounce: float
    spin_keep: float
    mu_wall: float
    com_y: float
    physics_dt: float
    # kicker
    flat_max: float
    chip_max: float
    chip_angle: float
    kick_sigma_rel: float
    kick_sigma_dir: float
    kick_delay_flat: float
    kick_delay_chip: float
    charge_rate: float
    use_max: float
    # dribbler
    rpm_max: float
    grip_on: bool
    grip_force: float
    grip_k: float
    grip_c: float
    grip_catch: float
    grip_back: float
    grip_side: float
    grip_turn: float
    grip_zone: float
    # vision
    vision_delay_steps: int
    frame_dt: float
    sd_ball: float
    sd_robot: float
    sd_phi: float
    miss_ball: float
    track_alpha: float
    track_beta: float
    ball_lost_s: float
    cam_h: float
    cam_xy: tuple
    # referee
    ball_speed_max: float
    crash_dv: float
    goal_height_max: float
    sources: dict

    def table(self) -> dict:
        return {k: v for k, v in dataclasses.asdict(self).items() if k != "sources"}


CALIB = HERE / "calib.json"


def calibration() -> dict | None:
    """calib.json (written by `python -m ssltwin.calib`): the contact numbers measured in the official world (the
    restitutions MuJoCo's soft contacts give at 1 ms steps, the bounce friction, the spin a vertical contact keeps, the
    chip's backspin), with the official world's revision they were measured on."""
    if not CALIB.is_file():
        return None
    import json
    return json.loads(CALIB.read_text())


def load(division: str = "A", ball_substeps: int = 5, overrides: dict | None = None,
         use_calibration: bool = True) -> TwinParams:
    """the twin's parameters for one division, read from the official world's configuration. overrides: a dict of
    field -> value (documented calibration or ablation; never needed for the default twin)."""
    M = official_modules()
    B, F, D, V, C, R, body = (M[k] for k in ("ball", "field", "division", "vision", "camera", "referee", "body"))
    d = D.DIVISIONS[division.upper()]
    F.configure(d)                                   # pure: the field's globals for this division
    decl = tomllib.loads((M["root_dir"] / "bodies" / "ssl_robot" / "body.toml").read_text())
    Lb, Lk, Ld = decl["limits"]["base"], decl["limits"]["kicker"], decl["limits"]["dribbler"]
    G, Ctl, Pa, Dr, Bm = decl["geometry"], decl["controller"], decl["dribbler_assist"], decl["drive"], decl["dribbler_model"]
    Km = decl["kicker_model"]
    Lg = body.layout(G)
    cams = C.camera_defs("ssl4", field_handles=dict(wall_x=F.WALL_X, wall_y=F.WALL_Y))
    p = TwinParams(
        control_dt=float(Ctl["control_dt_s"]),
        setpoint_dt=float(Ctl.get("setpoint_dt_s", Ctl["control_dt_s"])),
        ball_substeps=int(ball_substeps),
        division=d["name"], half_l=F.HALF_L, half_w=F.HALF_W, wall_x=F.WALL_X, wall_y=F.WALL_Y, wall_h=F.WALL_H,
        goal_w=F.GOAL_W, goal_d=F.GOAL_D, goal_h=F.GOAL_H, goal_t=F.GOAL_T, goal_x0=F.GOAL_X0, out_x=F.OUT_X,
        out_y=F.OUT_Y, line_w=F.LINE_W, center_r=F.CENTER_R, da_depth=F.DA_DEPTH, da_width=F.DA_WIDTH,
        max_robots=int(d["max_robots"]),
        ball_r=B.RADIUS, ball_m=B.MASS, g=B.G, slide_decel=B.SLIDE_DECEL, roll_decel=B.ROLL_DECEL, mu_slide=B.MU_SLIDE,
        e_ground=restitution_from_solref(B.SOLREF), e_wall=restitution_from_solref(B.SOLREF),
        e_foam=restitution_from_solref((-5000.0, -300.0)),   # sim/field.py _walls_and_goals (an inline literal)
        chip_spin=0.0,                                # the chip shovel's backspin (rolling-velocity units / horizontal speed)
        robot_r=float(G["radius"]), robot_h=float(G["height"]), front=float(G["front"]),
        cavity_hw=float(G["cavity_half_width"]), x_ball_rest=float(Lg["x_ball_rest"]), x_cav=float(Lg["x_cav"]), x_ball_min=float(Lg["x_ball_min"]), beam_x=float(G["beam_x"]),
        beam_h=float(G["beam_height"]),
        e_hull=restitution_from_solref(B.SOLREF),        # the ball's geom has priority 1 on the hull (ball.py)
        e_front=restitution_from_solref(Bm["bar_solref"]),   # the bar owns the contact (priority 3), critically damped
        speed=float(Lb["speed_m_s"]), accel=float(Lb["accel_m_s2"]), brake=float(Lb["brake_m_s2"]),
        jerk=float(Lb["jerk_m_s3"]), yaw_rate=float(Lb["yaw_rate_rad_s"]), yaw_accel=float(Lb["yaw_accel_rad_s2"]),
        yaw_jerk=float(Lb["yaw_jerk_rad_s3"]), kp=float(body.RatePlanarBase.KP), kv=float(body.RatePlanarBase.KV),
        cmd_timeout=float(Dr["command_timeout_s"]),
        mass=float(decl["body"]["mass_kg"]),
        yaw_inertia=0.5 * float(decl["body"]["mass_kg"]) * float(G["radius"]) ** 2,   # DERIVED: a uniform disc (the
        # official model's mass matrix gives 0.0104 kg m^2, body.toml [controller] kp_base's comment)
        kp_base=tuple(float(x) for x in Ctl["kp_base"]), kd_base=tuple(float(x) for x in Ctl["kd_base"]),
        drive_force=float(Lb["drive_force_n"]), drive_torque=float(Lb["drive_torque_nm"]),
        resync_m=float(Ctl["resync_m"]), physics_dt=float(Ctl["physics_dt_s"]),
        com_x=0.0, com_y=0.0,                 # the base CoM offset: calib.json "model" (the official model)
        hull_soft=False, hull_k=0.0, hull_b=0.0, hull_d=0.0,   # the hull's soft contact: calib.json "model"
        mu_face=float(decl["kicker_model"]["face_friction"][0]),   # the plunger's face
        # the plunger's face: mjsolref (time constant, damping ratio) -> reference acceleration d (k pen - b v_n), MuJoCo's
        # b = 2 / (dmax tc), k = 1 / (dmax^2 tc^2 ratio^2), d = solimp's dmax
        soft_travel=float(decl["kicker_model"]["soft_travel_m"]),
        face_d=float(decl["kicker_model"]["face_solimp"][1]),
        face_b=2.0 / (float(decl["kicker_model"]["face_solimp"][1]) * float(decl["kicker_model"]["face_solref"][0])),
        face_k=1.0 / (float(decl["kicker_model"]["face_solimp"][1]) ** 2 * float(decl["kicker_model"]["face_solref"][0]) ** 2
                      * float(decl["kicker_model"]["face_solref"][1]) ** 2),
        mu_hull=0.3, hull_stick=2.0 / 7.0,     # hull_stick: calib.json (measured; 2/7 a rigid solid sphere)
        mu_bounce=float(M["ball"].MU_SLIDE), spin_keep=1.0,   # calib.json (measured on the official bounces)
                                 # the hull geoms' sliding friction: calib.json "model" (body.py, priority 2)
        mu_wall=float(M["ball"].MU_SLIDE),     # walls and goals: the ball's own friction decides (priority 1, sim/ball.py)
        flat_max=float(Lk["flat_speed_max_m_s"]), chip_max=float(Lk["chip_speed_max_m_s"]),
        chip_angle=math.radians(float(Lk["chip_angle_deg"])), kick_sigma_rel=float(Lk["speed_sigma_rel"]),
        kick_sigma_dir=math.radians(float(Lk["direction_sigma_deg"])),
        # the solenoid's soft range (kicker.py): the part travels soft_travel_m at soft_start_n before the strong pulse
        kick_delay_flat=min(float(Km["soft_max_s"]), math.sqrt(2.0 * float(Km["soft_travel_m"]) * float(Km["plunger_mass_kg"])
                                                            / float(Km["soft_start_n"]))),
        kick_delay_chip=min(float(Km["soft_max_s"]), math.sqrt(2.0 * float(Km["soft_travel_m"]) * float(Km["chip_mass_kg"])
                                                            / float(Km["soft_start_n"]))),
        charge_rate=1.0 / float(Lk["charge_full_s"]),
        use_max=float(Lk["recharge_after_max_s"]) / float(Lk["charge_full_s"]),
        rpm_max=float(Ld["speed_max_rpm"]), grip_on=bool(Pa.get("enabled", True)), grip_force=float(Pa["hold_force_n"]),
        grip_k=float(Pa["stiffness_n_m"]), grip_c=float(Pa["damping_n_s_m"]), grip_catch=float(Pa["catch_speed_m_s"]),
        grip_back=float(Pa["back_speed_m_s"]), grip_side=float(Pa["side_speed_m_s"]),
        grip_turn=float(Pa["turn_rate_rad_s"]), grip_zone=float(Pa["zone_m"]),
        vision_delay_steps=int(V.DELAY_STEPS), frame_dt=float(V.FRAME_DT), sd_ball=float(V.REALISM["stddev_ball_p"]),
        sd_robot=float(V.REALISM["stddev_robot_p"]), sd_phi=float(V.REALISM["stddev_robot_phi"]),
        miss_ball=float(V.REALISM["missing_ball_detections"]), track_alpha=float(V.TRACK_ALPHA),
        track_beta=float(V.TRACK_BETA), ball_lost_s=float(V.BALL_LOST_S), cam_h=float(C.CAMERA_HEIGHT),
        cam_xy=tuple((float(c["pos"][0]), float(c["pos"][1])) for c in cams),
        ball_speed_max=float(R.BALL_SPEED_MAX), crash_dv=float(R.CRASH_DV), goal_height_max=float(R.GOAL_HEIGHT_MAX),
        sources=dict(sport_dir=str(M["sport_dir"]), root_dir=str(M["root_dir"]),
                     body_revision=decl["body"]["revision"], kicker_model_calibrated=bool(Km.get("calib_flat_v"))),
    )
    cal = calibration()
    if cal and cal.get("model"):              # measured in the official model (not fitted): ssltwin.official model
        mm = cal["model"]
        p.mass, p.yaw_inertia = float(mm["base_mass"]), float(mm["base_inertia"])
        p.com_x, p.com_y = float(mm["base_com_x"]), float(mm["base_com_y"])
        p.mu_hull = float(mm.get("hull_friction", p.mu_hull))
        if mm.get("hull_solref") and mm["hull_solref"][0] < 0:      # direct stiffness / damping
            p.hull_soft = True
            p.hull_k, p.hull_b = -float(mm["hull_solref"][0]), -float(mm["hull_solref"][1])
            p.hull_d = float(mm["hull_solimp"][1])                   # the impedance beyond solimp's width
        p.sources["model"] = dict(file=str(CALIB), **{k: mm[k] for k in mm if k != "note"})
    if cal and use_calibration:
        for k, v in cal["values"].items():
            setattr(p, k, type(getattr(p, k))(v))
        p.sources["calibration"] = dict(file=str(CALIB), official=cal.get("official"), fitted=sorted(cal["values"]))
    for k, v in (overrides or {}).items():
        if not hasattr(p, k):
            raise KeyError(f"ssltwin params: no field {k!r}")
        setattr(p, k, type(getattr(p, k))(v))
    return p
