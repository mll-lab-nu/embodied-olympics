"""SSL-Vision for the players: the detection data real SSL teams receive (soccer_ssl-3, Chi 10-22: the main perception
of Division A), and the tracker output the automatic referees publish.

What real teams get (rulebook 2026-09-19 §2.3.1 "Vision"; github.com/RoboCup-SSL/ssl-vision, messages_robocup_ssl_
detection.proto / _geometry.proto / _wrapper.proto; the tracker protocol messages_robocup_ssl_wrapper_tracked.proto):
  * per camera and frame an SSL_WrapperPacket with an SSL_DetectionFrame: frame_number, t_capture, t_sent,
    camera_id, balls [confidence, area, x, y, z, pixel_x, pixel_y], robots_yellow / robots_blue [confidence, robot_id,
    x, y, orientation, pixel_x, pixel_y, height]; positions in millimetres in the vision (world) frame, angles in
    radians; every camera sends a packet every frame, empty or not;
  * now and then the geometry (SSL_GeometryData: the field and each camera's calibration);
  * the tracker of an automatic referee (TIGERs AutoReferee, the game controller's input) publishes
    TrackerWrapperPacket / TrackedFrame: filtered balls (pos x, y, z and vel in metres) and robots (pos, orientation,
    vel, vel_angular, visibility); the rulebook says it "is meant to be used by the game controller and by teams that
    do not yet have their own sophisticated filter" - so both are standard in 2026; strong teams filter the raw
    detections themselves.

Realism (deviation S2): the ER-Force simulator's "RC2021" realism preset (github.com/robotics-erlangen/framework,
config/simulator-realism/RC2021.txt; src/amun/simulator/simulator.cpp, simball.cpp), the configuration the SSL
uses for its simulated competitions, read 2026-10-22:
  stddev_ball_p 0.0010 m, stddev_robot_p 0.0013 m, stddev_robot_phi 0.01 rad, missing_ball_detections 0.05,
  missing_robot_detections 0, enable_invisible_ball (a ball hidden by a robot from a camera's view disappears from
  that camera below 0.4 of its area visible), camera_overlap 1 m (a camera reports an object when its Manhattan
  distance to the camera's centre is within 2 x overlap of the nearest camera's), dribbler_ball_detections 0.02 per
  second and robot (false balls at a robot's dribbler: the break beam's light), vision_delay 35 ms after capture,
  vision_processing_time 10 ms (t_sent - t_capture), a frame every 15 ms (66.7 Hz; ER-Force sends every third 5 ms
  tick); a ball above the carpet is reported where the camera ray through it meets the carpet (SSL-Vision assumes
  balls on the ground: a chipped ball's x, y are displaced away from the camera, z is not measured).
The occlusion is ER-Force's positionOfVisiblePixels (simball.cpp): rays from a 15 x 15 grid on the ball's disc facing
the camera, tested against the robots' real solid (robot_shape: the chassis outline cut by the front chord, the
dribbler opening under its cover open; ER-Force ray-tests its robot meshes the same way); the camera reports the centre
of the visible part. A ball held at a dribbler (at most 19.8 % of it inside the robot's outline seen from above,
rulebook 3.2.4) is therefore seen by the cameras in front of its holder (soccer_ssl-9; up to soccer_ssl-8 every robot
was a full 0.09 m cylinder here, so a held ball, whose centre is 0.089 m from the robot's, was hidden from all cameras).
Here, on the platform's 10 ms control steps: a frame is captured at the first control step at or after each 15 ms
tick (alternately 10 and 20 ms apart, 66.7 Hz on average), and the players get it 40 ms after its capture (4 control
steps: the 35 ms vision delay rounded up to the control step; t_capture is the true capture time, t_sent = t_capture
+ 10 ms). The four cameras are the overhead cameras of sim/camera.py (4.0 m above the quadrant centres).

The tracker (`tracked`, TrackedFrame-shaped, metres): an alpha-beta filter over the delivered detections per robot and
for the ball (the closest detection to the prediction), a ball not seen for 0.5 s is dropped; ESTIMATE: the TIGERs
tracker is a Kalman filter with chip and kick detection; this one is 2-D (z = 0) and has no kicked_ball.

Deterministic: the noise, the missed detections and the false balls come from the core.rng stream "vision" of the
seed; nothing here touches the physics.
"""
from __future__ import annotations

import math
import os
from collections import deque

import numpy as np

from . import camera as CAM
from . import field as F

FRAME_DT = 0.015             # ER-Force: a vision frame every 15 ms (66.7 Hz)
DELAY_STEPS = 4              # 35 ms vision delay -> delivered 4 control steps (40 ms) after the capture
PROCESSING_S = 0.010         # ER-Force vision_processing_time: t_sent - t_capture
REALISM = dict(              # ER-Force RC2021 (config/simulator-realism/RC2021.txt)
    stddev_ball_p=0.0010,
    stddev_robot_p=0.0013,
    stddev_robot_phi=0.01,
    stddev_ball_area=6.5,
    enable_invisible_ball=True,
    ball_visibility_threshold=0.4,
    camera_overlap=1.0,
    dribbler_ball_detections=0.02,
    missing_ball_detections=0.05,
    missing_robot_detections=0.0,
)
ROBOT_HEIGHT = 0.148         # the robots' height (bodies/ssl_robot); SSL-Vision's configured robot height
IMAGE_PX = (1280, 1024)      # the calibration's image size (ESTIMATE: an SSL shared camera, Basler 1.3 MP class)
DRIBBLER_FALSE_X = 0.08      # where a false ball appears: 8 cm ahead of a robot's centre (its dribbler)
TRACK_ALPHA, TRACK_BETA = 0.6, 0.15
BALL_LOST_S = 0.5


def _mm(v):
    return round(float(v) * 1000.0, 2)


SAMPLE_R = 7                 # ER-Force positionOfVisiblePixels: sampleRadius 7, a (2 x 7 + 1)^2 grid on the ball's disc
_DISC: dict = {}


def robot_shape(body=None) -> dict:
    """the robots' solid for the occlusion test (robot frame, metres): the chassis outline (a circle of `radius` cut by
    the front chord at `front`) from `z0` up to `height`, less the dribbler opening (x in [cav_x, front],
    |y| <= cav_w, below cav_top: the ball's room under the cover). From the library robot's declaration
    (bodies/ssl_robot body.toml [geometry]: the hull pieces body.py _hull_pieces builds); the stand-in robot
    (sim/stub_robot.py) is a plain 0.09 m cylinder."""
    if body is None:
        try:
            body = F.default_body()
        except ImportError:
            body = None
    if body is not None and hasattr(body, "load_decl"):
        G = body.load_decl()["geometry"]
        return dict(radius=float(G["radius"]), front=float(G["front"]), z0=float(G["ground_clearance"]),
                    height=float(G["height"]), cav_x=float(G["front"] - G["cavity_depth"]),
                    cav_w=float(G["cavity_half_width"]), cav_top=float(G["cavity_top"]))
    rad = float(getattr(body, "RADIUS", 0.09))
    return dict(radius=rad, front=rad, z0=0.0, height=float(getattr(body, "HEIGHT", ROBOT_HEIGHT)), cav_x=rad,
                cav_w=0.0, cav_top=0.0)


def _disc_samples(r):
    """the grid points (x, y) of ER-Force's sample plane inside the ball's radius (before turning to the camera)."""
    if r not in _DISC:
        g = np.arange(-SAMPLE_R, SAMPLE_R + 1) * (r / SAMPLE_R)
        X, Y = np.meshgrid(g, g, indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel()], axis=1)
        _DISC[r] = pts[np.hypot(pts[:, 0], pts[:, 1]) < r]
    return _DISC[r]


def _turn_up_to(off, d):
    """the horizontal offsets (n, 2) turned with the rotation that takes the up axis onto the unit vector d
    (Rodrigues; ER-Force: offset.rotate(up x d, angle(up, d)))."""
    k = np.array([-d[1], d[0], 0.0])                           # up x d
    sn = float(np.linalg.norm(k))
    v = np.column_stack([off, np.zeros(len(off))])
    if sn < 1e-12:
        return v
    k /= sn
    cs = float(d[2])
    return v * cs + np.cross(k, v) * sn + np.outer(v @ k, k) * (1.0 - cs)


def _ray_hits_robot(px, py, pz, dx, dy, dz, S):
    """for rays p + s d, s in [0, 1] (robot frame, arrays): does the ray pass through the robot's solid (the outline
    prism less the dribbler opening)?"""
    eps = 1e-9
    lo = np.zeros_like(px)
    hi = np.ones_like(px)
    with np.errstate(divide="ignore", invalid="ignore"):
        # height: z0 <= z <= height (the camera is above: dz > 0)
        up = dz > eps
        lo = np.where(up, np.maximum(lo, (S["z0"] - pz) / np.where(up, dz, 1.0)), np.where(pz >= S["z0"], lo, 2.0))
        hi = np.where(up, np.minimum(hi, (S["height"] - pz) / np.where(up, dz, 1.0)),
                      np.where(pz <= S["height"], hi, -1.0))
        # behind the front chord: x <= front
        f = (S["front"] - px) / np.where(np.abs(dx) > eps, dx, 1.0)
        hi = np.where(dx > eps, np.minimum(hi, f), hi)
        lo = np.where(dx < -eps, np.maximum(lo, f), lo)
        hi = np.where((np.abs(dx) <= eps) & (px > S["front"]), -1.0, hi)
        # inside the circle
        a = dx * dx + dy * dy
        b = px * dx + py * dy
        c = px * px + py * py - S["radius"] ** 2
        disc = b * b - a * c
        ok = (a > eps) & (disc >= 0.0)
        sq = np.sqrt(np.where(ok, disc, 0.0))
        aa = np.where(a > eps, a, 1.0)
        lo = np.where(ok, np.maximum(lo, (-b - sq) / aa), lo)
        hi = np.where(ok, np.minimum(hi, (-b + sq) / aa), np.where((a <= eps) & (c <= 0.0), hi, -1.0))
        solid = hi > lo + eps
        if S["cav_w"] <= 0.0:
            return solid
        # the dribbler opening: cav_x <= x <= front, |y| <= cav_w, z <= cav_top
        clo = np.zeros_like(px) - 1.0
        chi = np.ones_like(px) + 1.0
        for p0, dd, a0, a1 in ((px, dx, S["cav_x"], S["front"]), (py, dy, -S["cav_w"], S["cav_w"])):
            moving = np.abs(dd) > eps
            ddd = np.where(moving, dd, 1.0)
            t0, t1 = (a0 - p0) / ddd, (a1 - p0) / ddd
            clo = np.where(moving, np.maximum(clo, np.minimum(t0, t1)), np.where((p0 >= a0) & (p0 <= a1), clo, 2.0))
            chi = np.where(moving, np.minimum(chi, np.maximum(t0, t1)), np.where((p0 >= a0) & (p0 <= a1), chi, -2.0))
        chi = np.where(up, np.minimum(chi, (S["cav_top"] - pz) / np.where(up, dz, 1.0)),
                       np.where(pz <= S["cav_top"], chi, -2.0))
        in_opening = (clo <= lo + eps) & (chi >= hi - eps)
    return solid & ~in_opening


class Vision:
    """The shared vision system of one match: frames from the world (World.step calls capture() every control step),
    delivered packets for the players (packets(k)), the geometry (geometry()), the tracker (tracked(k)).

    proc (a VisionProc, SSLX1 10-31): the frames are drawn in that process (this object's noise stream moves there),
    off the world thread; a frame is delivered DELAY_STEPS after its capture, so its packets are back long before a
    reader needs them (packets / tracked wait for them if not). The same code on the same inputs with the same stream:
    the packets are those drawn here, bit for bit (tests/test_vision.py)."""

    def __init__(self, rng, realism=None, delay_steps=DELAY_STEPS, frame_dt=FRAME_DT, proc=None):
        self.rng = rng
        self.R = dict(REALISM, **(realism or {}))
        self.delay = int(delay_steps)
        self.frame_dt = float(frame_dt)
        self.cams = CAM.camera_defs()                       # the configured division's four cameras
        self.cam_xyz = [tuple(float(v) for v in c["pos"]) for c in self.cams]
        self.frame_no = [0] * len(self.cams)
        self.frames: deque = deque()                        # (k_capture, [packet per camera])
        self.next_tick = 0
        self.trk = _Tracker()
        self.trk_k = -1
        self.shape = None                                   # the robots' solid (robot_shape), from the world's body
        self.proc, self.sid = proc, None
        self.pending = 0                                    # frames still being drawn in proc

    def __getstate__(self):
        """what drawing frames needs (the stream's generator, settings, calibration, frame numbers, the robots' solid)
        and the frames: a copy (copy.deepcopy, VisionProc's process) draws the same packets; never the process"""
        if self.proc is not None:
            self._resolve(self.frames[-1][0] if self.frames else -1)
        st = dict(self.__dict__)
        st.update(proc=None, sid=None, pending=0, frames=deque(self.frames))
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)

    # ------------------------------------------------------------------------------------------- capture
    def capture(self, w):
        """called after control step w.k: capture a frame when a 15 ms tick has passed."""
        t = w.k * 0.01
        if self.shape is None:
            self.shape = robot_shape(getattr(w, "body", None))
        if t + 1e-9 < self.next_tick * self.frame_dt:
            return
        while self.next_tick * self.frame_dt <= t + 1e-9:
            self.next_tick += 1
        poses = w.robot_poses() if hasattr(w, "robot_poses") else {rid: w.robot_pose(rid)[0] for rid in w.ids}
        rob = [(rid[0], rid[1], *poses[rid]) for rid in w.ids if w.on_field[rid]]   # off the field: not on the carpet
        bx, by, bz = (float(v) for v in w.ball.pos[:3])
        if self.proc is not None:
            if self.sid is None:
                self.proc.add(self)
            self.proc.submit(self, w.k, t, rob, (bx, by, bz))
            self.frames.append((w.k, None))                 # drawn in proc (_resolve)
            self.pending += 1
        else:
            self.frames.append((w.k, self._draw(t, rob, (bx, by, bz))))
        horizon = w.k - self.delay - 100                    # keep 1 s of delivered frames
        while self.frames and self.frames[0][0] < horizon:
            if self.frames[0][1] is None:
                self._resolve(self.frames[0][0])
            self.frames.popleft()

    def _draw(self, t, rob, b):
        return [self._frame(i, t, rob, b) for i in range(len(self.cams))]

    def _resolve(self, k):
        """the packets of every frame captured by step k that proc still draws (waits for them)"""
        if not self.pending:
            return
        todo = [i for i, (kc, pk) in enumerate(self.frames) if pk is None and kc <= k]
        for i in todo:
            kc = self.frames[i][0]
            self.frames[i] = (kc, self.proc.result(self, kc))
            self.pending -= 1

    def _sees(self, i, x, y):
        """ER-Force checkCameraID: Manhattan distance to the camera centre within 2 x overlap of the nearest one."""
        d = [abs(c[0] - x) + abs(c[1] - y) for c in self.cam_xyz]
        return d[i] <= min(d) + 2.0 * self.R["camera_overlap"]

    def _pixel(self, i, x, y, z=0.0):
        cx, cy, cz = self.cam_xyz[i]
        cam = self.cams[i]
        f = CAM.focal_px(cam) * IMAGE_PX[0] / float(cam["width"])
        s = f / max(1e-6, cz - z)
        return round(IMAGE_PX[0] / 2 + (x - cx) * s, 2), round(IMAGE_PX[1] / 2 - (y - cy) * s, 2)

    def _visibility(self, i, b, rob):
        """the fraction of the ball camera i sees past the robots (see _visible_part)."""
        return self._visible_part(i, b, rob)[0]

    def _visible_part(self, i, b, rob):
        """(the visible fraction of the ball, the offset of the visible part's centre) for camera i, as the ER-Force
        simulator computes it (simball.cpp positionOfVisiblePixels): a (2 x 7 + 1)^2 grid of sample points on the
        ball's disc turned towards the camera, a ray from each to the camera, a sample is seen when no robot is in the
        way; the camera reports the centre of the seen samples (moved back into the horizontal plane). The robots are
        their real solid (sim robot_shape: the chassis' outline, a circle cut by the front chord, up to the top, with
        the dribbler opening under its cover left open), so a ball held at a robot's dribbler (at most 20 % of it
        inside the robot's outline seen from above, rulebook 3.2.4) is seen by every camera in front of the robot and
        hidden only where the camera looks at it across a robot (its holder from behind, or another robot)."""
        if self.shape is None:
            self.shape = robot_shape()
        S = self.shape
        cx, cy, cz = self.cam_xyz[i]
        bx, by, bz = b
        r = F.BALL_R
        if bz - r >= S["height"]:
            return 1.0, (0.0, 0.0)
        hx, hy = cx - bx, cy - by
        hd = math.hypot(hx, hy)
        ux, uy = (hx / hd, hy / hd) if hd > 1e-9 else (1.0, 0.0)
        zl = max(0.0, bz - r)
        reach = hd * (S["height"] - zl) / max(1e-6, cz - zl) + r   # how far the rays stay below the robots' tops
        near = []
        for _, _, x, y, yaw in rob:
            s = min(max((x - bx) * ux + (y - by) * uy, 0.0), reach)
            if math.hypot(x - bx - ux * s, y - by - uy * s) <= S["radius"] + r:
                near.append((x, y, yaw))
        if not near:
            return 1.0, (0.0, 0.0)
        off = _disc_samples(r)                                  # (n, 2): the grid in the horizontal plane
        d = np.array([cx - bx, cy - by, cz - bz], float)
        d /= np.linalg.norm(d)
        P = np.array([bx, by, bz]) + _turn_up_to(off, d)        # the samples on the disc facing the camera
        D = np.array([cx, cy, cz]) - P
        hit = np.zeros(len(P), bool)
        for x, y, yaw in near:
            c, s = math.cos(yaw), math.sin(yaw)
            qx, qy = P[:, 0] - x, P[:, 1] - y
            hit |= _ray_hits_robot(qx * c + qy * s, -qx * s + qy * c, P[:, 2],
                                   D[:, 0] * c + D[:, 1] * s, -D[:, 0] * s + D[:, 1] * c, D[:, 2], S)
        seen = ~hit
        n = int(seen.sum())
        if n == 0:
            return 0.0, (0.0, 0.0)
        mx, my = off[seen].mean(axis=0)
        return n / len(P), (float(mx), float(my))

    def _frame(self, i, t, rob, b):
        R, g = self.R, self.rng
        det = {"frame_number": self.frame_no[i], "t_capture": round(t, 4), "t_sent": round(t + PROCESSING_S, 4),
               "camera_id": i, "balls": [], "robots_yellow": [], "robots_blue": []}
        self.frame_no[i] += 1
        bx, by, bz = b
        # balls (simulator.cpp createVisionPacket, simball.cpp addDetection)
        if self._sees(i, bx, by) and not (R["missing_ball_detections"] > 0
                                          and g.uniform() <= R["missing_ball_detections"]):
            vis, (ox, oy) = self._visible_part(i, b, rob) if R["enable_invisible_ball"] else (1.0, (0.0, 0.0))
            if vis >= R["ball_visibility_threshold"]:
                cx, cy, cz = self.cam_xyz[i]
                hz = min(0.9 * cz, max(0.0, bz - F.BALL_R))     # the ground projection of a ball in the air
                px = (bx + ox - cx) * (cz / (cz - hz)) + cx + g.normal(0.0, R["stddev_ball_p"])
                py = (by + oy - cy) * (cz / (cz - hz)) + cy + g.normal(0.0, R["stddev_ball_p"])
                area = vis * max(0.0, 78.0 + g.normal(0.0, R["stddev_ball_area"]))
                pxl = self._pixel(i, px, py)
                det["balls"].append({"confidence": 1.0, "area": round(area, 1), "x": _mm(px), "y": _mm(py),
                                     "pixel_x": pxl[0], "pixel_y": pxl[1]})
        # robots (simulator.cpp createRobotDetection)
        for team, num, x, y, yaw in rob:
            if not self._sees(i, x, y):
                continue
            if R["missing_robot_detections"] > 0 and g.uniform() <= R["missing_robot_detections"]:
                continue
            nx = x + g.normal(0.0, R["stddev_robot_p"])
            ny = y + g.normal(0.0, R["stddev_robot_p"])
            nphi = (yaw + g.normal(0.0, R["stddev_robot_phi"]) + math.pi) % (2 * math.pi) - math.pi
            pxl = self._pixel(i, nx, ny, ROBOT_HEIGHT)
            det["robots_blue" if team == "blue" else "robots_yellow"].append(
                {"confidence": 1.0, "robot_id": int(num), "x": _mm(nx), "y": _mm(ny), "orientation": round(nphi, 4),
                 "pixel_x": pxl[0], "pixel_y": pxl[1], "height": _mm(ROBOT_HEIGHT)})
            # the break beam's light seen as a ball at the dribbler (dribbler_ball_detections per second and robot)
            if R["dribbler_ball_detections"] > 0 and g.uniform() <= R["dribbler_ball_detections"] * self.frame_dt:
                fx, fy = x + DRIBBLER_FALSE_X * math.cos(yaw), y + DRIBBLER_FALSE_X * math.sin(yaw)
                pxl = self._pixel(i, fx, fy)
                det["balls"].append({"confidence": 1.0, "area": 40.0, "x": _mm(fx), "y": _mm(fy),
                                     "pixel_x": pxl[0], "pixel_y": pxl[1]})
        if len(det["balls"]) > 1:                              # simulator.cpp: shuffle several balls
            order = g.permutation(len(det["balls"]))
            det["balls"] = [det["balls"][j] for j in order]
        return {"detection": det}

    # ------------------------------------------------------------------------------------------- delivery
    def packets(self, k, window_steps=10):
        """the SSL_WrapperPackets delivered in the last `window_steps` control steps up to step k (delivery = capture
        + DELAY_STEPS), oldest first."""
        self._resolve(k - self.delay)
        out = []
        for kc, pk in self.frames:
            kd = kc + self.delay
            if k - window_steps < kd <= k:
                out.extend(pk)
        return out

    def latest_capture(self, k):
        """the capture step of the newest frame delivered by step k (None before the first)."""
        best = None
        for kc, _ in self.frames:
            if kc + self.delay <= k:
                best = kc
        return best

    def tracked(self, k, sign_note=None):
        """the tracker's TrackedFrame after every frame delivered up to step k (incremental; deterministic)."""
        self._resolve(k - self.delay)
        for kc, pk in self.frames:
            if kc <= self.trk_k or kc + self.delay > k:
                continue
            self.trk.update(kc * 0.01, pk)
            self.trk_k = kc
        return self.trk.frame()

    # ------------------------------------------------------------------------------------------- geometry
    def geometry(self) -> dict:
        """SSL_GeometryData (millimetres): the field (the GC / ssl-vision field size message) and the calibration."""
        field = {
            "field_length": _mm(F.FIELD_LENGTH), "field_width": _mm(F.FIELD_WIDTH), "goal_width": _mm(F.GOAL_W),
            "goal_depth": _mm(F.GOAL_D), "boundary_width": _mm(F.MARGIN_Y),
            "penalty_area_depth": _mm(F.DA_DEPTH), "penalty_area_width": _mm(F.DA_WIDTH),
            "center_circle_radius": _mm(F.CENTER_R), "line_thickness": _mm(F.LINE_W),
            "goal_center_to_penalty_mark": _mm(F.PENALTY_DIST), "goal_height": _mm(F.GOAL_H),
            "ball_radius": _mm(F.BALL_R), "max_robot_radius": _mm(F.ROBOT_R),
            "field_lines": [], "field_arcs": [],
        }
        calib = []
        for i, (cx, cy, cz) in enumerate(self.cam_xyz):
            f = CAM.focal_px(self.cams[i]) * IMAGE_PX[0] / float(self.cams[i]["width"])
            calib.append({"camera_id": i, "focal_length": round(f, 3), "principal_point_x": IMAGE_PX[0] / 2,
                          "principal_point_y": IMAGE_PX[1] / 2, "distortion": 0.0, "q0": 0.0, "q1": 1.0, "q2": 0.0,
                          "q3": 0.0, "tx": 0.0, "ty": 0.0, "tz": _mm(cz), "derived_camera_world_tx": _mm(cx),
                          "derived_camera_world_ty": _mm(cy), "derived_camera_world_tz": _mm(cz),
                          "pixel_image_width": IMAGE_PX[0], "pixel_image_height": IMAGE_PX[1]})
        return {"field": field, "calib": calib}


class VisionProc:
    """A process that draws the SSL-Vision frames of one match's Vision streams (sim/vision_proc.py; SSLX1 10-31: up to
    ~1 ms per stream and frame, two streams in a match with the scripted team, off the world thread). A stream's noise
    generator and settings move into the process when it first captures (Vision.__getstate__); a frame's inputs (the
    robots on the carpet, the ball) go there at its capture, and its packets come back with the generator's state and
    the frame numbers after it, so if the process fails the frames it still owes are drawn here, in order, from the
    last state it returned: the packets never depend on where they were drawn. A process of its own (python -m
    sim.vision_proc, cwd the sport's directory), not a multiprocessing child: a spawned child re-imports the caller's
    main script. It ends when the match process closes the connection."""

    WAIT_S = 30.0                        # a frame not back after this long: the process counts as failed

    def __init__(self):
        import socket
        import subprocess
        import sys
        import threading
        from multiprocessing.connection import Connection
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the sport's directory (sim/ in it)
        a, b = socket.socketpair()
        self.p = subprocess.Popen([sys.executable, "-m", "sim.vision_proc", str(b.fileno())], pass_fds=[b.fileno()],
                                  cwd=here)
        b.close()
        self.conn = Connection(a.detach())
        self.streams: list = []
        self.owed: dict = {}                 # (sid, k) -> the frame's inputs, until its packets are back
        self.got: dict = {}                  # (sid, k) -> packets
        self.cv = threading.Condition()      # an RLock: _fail may run from result()
        self.dead = False
        self.drawn_here = 0                  # frames drawn in this process after a failure
        threading.Thread(target=self._recv, daemon=True).start()

    def __deepcopy__(self, memo):            # a copy of the match (core/diagnose.py fork) draws its frames itself
        return None

    def add(self, v):
        with self.cv:
            v.sid = len(self.streams)
            self.streams.append(v)
            self._send(("new", v.sid, v.__getstate__()))

    def submit(self, v, k, t, rob, b):
        with self.cv:
            if self.dead:
                self.got[(v.sid, k)] = v._draw(t, rob, b)
                self.drawn_here += 1
                return
            self.owed[(v.sid, k)] = (t, rob, b)
        self._send(("cap", v.sid, k, t, rob, b))             # the capturing thread only (never under cv)

    def _send(self, msg):
        try:
            self.conn.send(msg)
        except (OSError, EOFError, ValueError):
            self._fail()

    def _recv(self):
        while True:
            try:
                sid, k, packets, state, frame_no = self.conn.recv()
            except (OSError, EOFError, ValueError, TypeError):
                self._fail()
                return
            with self.cv:
                if self.dead:
                    return
                v = self.streams[sid]
                v.rng.bit_generator.state = state   # the stream after this frame: where a fallback starts
                v.frame_no = list(frame_no)
                self.owed.pop((sid, k), None)
                self.got[(sid, k)] = packets
                self.cv.notify_all()

    def _fail(self):
        """the process is gone: the frames it still owed are drawn here, in capture order per stream"""
        with self.cv:
            if self.dead:
                return
            self.dead = True
            for (sid, k) in sorted(self.owed, key=lambda key: (key[1], key[0])):
                t, rob, b = self.owed[(sid, k)]
                self.got[(sid, k)] = self.streams[sid]._draw(t, rob, b)
                self.drawn_here += 1
            self.owed.clear()
            self.cv.notify_all()
        try:
            self.p.kill()
        except OSError:
            pass

    def result(self, v, k):
        """the packets of stream v's frame captured at step k (waits for the process)"""
        import time
        with self.cv:
            end = time.monotonic() + self.WAIT_S
            while (v.sid, k) not in self.got:
                self.cv.wait(0.5)
                if (v.sid, k) not in self.got and (self.p.poll() is not None or time.monotonic() > end):
                    self._fail()
            return self.got.pop((v.sid, k))

    def close(self):
        try:
            self.conn.send(None)
        except (OSError, ValueError):
            pass


def serve(conn):
    """sim/vision_proc.py's loop: ("new", sid, state) adds a stream, ("cap", sid, k, t, rob, b) draws a frame and
    answers (sid, k, packets, the generator's state, the frame numbers); None or a closed connection ends it."""
    vs = {}
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg is None:
            return
        if msg[0] == "new":
            v = Vision.__new__(Vision)
            v.__setstate__(msg[2])
            vs[msg[1]] = v
            continue
        _, sid, k, t, rob, b = msg
        v = vs[sid]
        packets = v._draw(t, rob, b)
        conn.send((sid, k, packets, v.rng.bit_generator.state, v.frame_no))


class _Tracker:
    """a minimal AutoReferee-style tracker over the raw detections (alpha-beta per robot and for the ball)."""

    def __init__(self):
        self.robots = {}                                     # (team, id) -> [x, y, phi, vx, vy, w, t, seen]
        self.ball = None                                     # [x, y, vx, vy, t, t_seen]
        self.frame_number = 0
        self.t = 0.0

    def update(self, t, packets):
        self.frame_number += 1
        self.t = t
        meas = {}
        balls = []
        for p in packets:
            d = p["detection"]
            for team, key in (("BLUE", "robots_blue"), ("YELLOW", "robots_yellow")):
                for r in d[key]:
                    meas.setdefault((team, r["robot_id"]), []).append((r["x"] / 1000, r["y"] / 1000, r["orientation"]))
            balls += [(b["x"] / 1000, b["y"] / 1000) for b in d["balls"]]
        for key, ms in meas.items():
            x = sum(m[0] for m in ms) / len(ms)
            y = sum(m[1] for m in ms) / len(ms)
            phi = math.atan2(sum(math.sin(m[2]) for m in ms), sum(math.cos(m[2]) for m in ms))
            s = self.robots.get(key)
            if s is None or t - s[6] > 0.5:
                self.robots[key] = [x, y, phi, 0.0, 0.0, 0.0, t, t]
                continue
            dt = max(1e-3, t - s[6])
            px, py, pp = s[0] + s[3] * dt, s[1] + s[4] * dt, s[2] + s[5] * dt
            ex, ey = x - px, y - py
            ep = math.atan2(math.sin(phi - pp), math.cos(phi - pp))
            s[0], s[1], s[2] = px + TRACK_ALPHA * ex, py + TRACK_ALPHA * ey, pp + TRACK_ALPHA * ep
            s[3] += TRACK_BETA * ex / dt
            s[4] += TRACK_BETA * ey / dt
            s[5] += TRACK_BETA * ep / dt
            s[6] = s[7] = t
        b = self.ball
        if balls:
            if b is not None and t - b[5] <= BALL_LOST_S:
                dt = max(1e-3, t - b[4])
                px, py = b[0] + b[2] * dt, b[1] + b[3] * dt
                mx, my = min(balls, key=lambda q: (q[0] - px) ** 2 + (q[1] - py) ** 2)
                if math.hypot(mx - px, my - py) < 0.5:
                    ex, ey = mx - px, my - py
                    b[0], b[1] = px + TRACK_ALPHA * ex, py + TRACK_ALPHA * ey
                    b[2] += TRACK_BETA * ex / dt
                    b[3] += TRACK_BETA * ey / dt
                    b[4] = b[5] = t
                    return
            mx, my = (sum(q[0] for q in balls) / len(balls), sum(q[1] for q in balls) / len(balls))
            self.ball = [mx, my, 0.0, 0.0, t, t]
        elif b is not None and t - b[5] > BALL_LOST_S:
            self.ball = None

    def frame(self):
        """TrackedFrame (messages_robocup_ssl_wrapper_tracked.proto, metres)."""
        balls = []
        if self.ball is not None:
            b = self.ball
            dt = self.t - b[4]
            balls.append({"pos": {"x": round(b[0] + b[2] * dt, 4), "y": round(b[1] + b[3] * dt, 4), "z": 0.0},
                          "vel": {"x": round(b[2], 3), "y": round(b[3], 3), "z": 0.0},
                          "visibility": 1.0 if b[5] >= self.t - 1e-9 else 0.0})
        robots = []
        for (team, rid), s in sorted(self.robots.items()):
            if self.t - s[7] > 0.5:
                continue
            robots.append({"robot_id": {"id": rid, "team": team}, "pos": {"x": round(s[0], 4), "y": round(s[1], 4)},
                           "orientation": round(s[2], 4), "vel": {"x": round(s[3], 3), "y": round(s[4], 3)},
                           "vel_angular": round(s[5], 3), "visibility": 1.0 if s[7] >= self.t - 1e-9 else 0.0})
        return {"frame_number": self.frame_number, "timestamp": round(self.t, 4), "balls": balls, "robots": robots}
