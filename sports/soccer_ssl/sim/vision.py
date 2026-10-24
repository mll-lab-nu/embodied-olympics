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


class Vision:
    """The shared vision system of one match: frames from the world (World.step calls capture() every control step),
    delivered packets for the players (packets(k)), the geometry (geometry()), the tracker (tracked(k))."""

    def __init__(self, rng, realism=None, delay_steps=DELAY_STEPS, frame_dt=FRAME_DT):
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

    # ------------------------------------------------------------------------------------------- capture
    def capture(self, w):
        """called after control step w.k: capture a frame when a 15 ms tick has passed."""
        t = w.k * 0.01
        if t + 1e-9 < self.next_tick * self.frame_dt:
            return
        while self.next_tick * self.frame_dt <= t + 1e-9:
            self.next_tick += 1
        rob = []
        for rid in w.ids:
            if not w.on_field[rid]:
                continue                                    # taken off the field: no robot on the carpet
            p, _ = w.robot_pose(rid)
            rob.append((rid[0], rid[1], p[0], p[1], p[2]))
        bx, by, bz = (float(v) for v in w.ball.pos[:3])
        packets = [self._frame(i, t, rob, (bx, by, bz)) for i in range(len(self.cams))]
        self.frames.append((w.k, packets))
        horizon = w.k - self.delay - 100                    # keep 1 s of delivered frames
        while self.frames and self.frames[0][0] < horizon:
            self.frames.popleft()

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
        """the fraction of the ball a camera sees past the robots (simball.cpp positionOfVisiblePixels, simplified:
        the robots as 0.09 m cylinders 0.148 m high; the ray from the ball's centre to the camera)."""
        cx, cy, cz = self.cam_xyz[i]
        bx, by, bz = b
        if bz >= ROBOT_HEIGHT:
            return 1.0
        hx, hy = cx - bx, cy - by
        hd = math.hypot(hx, hy)
        if hd < 1e-6:
            return 1.0
        ux, uy = hx / hd, hy / hd
        reach = hd * (ROBOT_HEIGHT - bz) / max(1e-6, cz - bz)   # how far towards the camera the ray stays below the tops
        r = F.BALL_R
        vis = 1.0
        for _, _, x, y, _ in rob:
            s = (x - bx) * ux + (y - by) * uy
            if s < -F.ROBOT_R or s > reach + F.ROBOT_R:
                continue
            lat = abs(-(x - bx) * uy + (y - by) * ux)
            vis = min(vis, max(0.0, min(1.0, (lat - (F.ROBOT_R - r)) / (2 * r))))
        return vis

    def _frame(self, i, t, rob, b):
        R, g = self.R, self.rng
        det = {"frame_number": self.frame_no[i], "t_capture": round(t, 4), "t_sent": round(t + PROCESSING_S, 4),
               "camera_id": i, "balls": [], "robots_yellow": [], "robots_blue": []}
        self.frame_no[i] += 1
        bx, by, bz = b
        # balls (simulator.cpp createVisionPacket, simball.cpp addDetection)
        if self._sees(i, bx, by) and not (R["missing_ball_detections"] > 0
                                          and g.uniform() <= R["missing_ball_detections"]):
            vis = self._visibility(i, b, rob) if R["enable_invisible_ball"] else 1.0
            if vis >= R["ball_visibility_threshold"]:
                cx, cy, cz = self.cam_xyz[i]
                hz = min(0.9 * cz, max(0.0, bz - F.BALL_R))     # the ground projection of a ball in the air
                px = (bx - cx) * (cz / (cz - hz)) + cx + g.normal(0.0, R["stddev_ball_p"])
                py = (by - cy) * (cz / (cz - hz)) + cy + g.normal(0.0, R["stddev_ball_p"])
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
