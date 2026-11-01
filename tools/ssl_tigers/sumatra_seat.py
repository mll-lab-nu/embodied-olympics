"""TIGERs Mannheim's Sumatra as a player of soccer_ssl INSIDE our world: a seat program that speaks the world's seat
protocol (eo-seat/1 over HTTP, Engineer track: the low action level) on one side and the RoboCup SSL network
protocols on the other, so an unmodified Sumatra (the SSL Division A champions' AI) plays our robots.

    world (core.serve, x5)  <- HTTP observe / act ->  this adapter  <- UDP, SSL protobuf ->  Sumatra (Java, headless)

What goes to Sumatra (exactly what the seat observes; nothing else):
  * vision: every SSL-Vision detection packet of the observation (`vision.packets`: one SSL_WrapperPacket per camera
    and frame, millimetres, the vision frame, the platform's RC2021 realism), each sent once, as protobuf, to
    Sumatra's vision port; now and then an SSL_GeometryData packet built from /spec `vision_geometry`;
  * referee: the observation's `gc` (the game controller's Referee message the platform rebuilds every control step)
    as an SSL Referee protobuf, every iteration, to Sumatra's referee port;
  * robot feedback: Sumatra's simulator client asks for RobotControlResponse; the adapter answers each RobotControl
    with the robots' break beams (state.robots[N].ball_in_beam -> dribbler_ball_contact).
  Time: Sumatra's filters and AI run on the packets' timestamps (t_capture, packet_timestamp), never on the wall
  clock, so the world's game time (t_capture + T_OFFSET_S) drives it; the x5 slowdown is invisible to it.

What comes back: Sumatra's SSL Simulation Protocol RobotControl (ssl_simulation_robot_control.proto), one per world
frame it computes, for its team, mapped per robot onto the Engineer track's commands (sports/soccer_ssl/
lowlevel_api.py), which ARE the SSL radio commands:
  move_command.local_velocity (forward, left, angular)  -> vel(vx, vy, omega, hold_s = 0.1)   (clipped to the ranges)
  move_command.wheel_velocity                           -> wheels (front_right, front_left, back_left, back_right)
  move_command.global_velocity                          -> vel, turned into the robot's frame by its own pose
  kick_speed > 0, kick_angle (0 flat / > 0 chip)        -> kick(speed, flat | chip, armed_for = ARM_S), renewed while
                                                           Sumatra keeps asking (the SSL kicker semantics: kick when
                                                           the ball reaches the kicker); kick_speed 0 after an armed
                                                           kick -> kick(0) (disarm)
  dribbler_speed (rpm, the protocol's unit)              -> dribble(rpm), clipped to the bar's 17000 rpm (the 10-23
                                                           adapter read it as the bar's surface speed in m/s, so every
                                                           dribble request ran the bar at full speed)
One batch act per control step at most (the service refuses a second act for the same effect step); the batch takes
effect D = 2 steps after the observation it answers, as for every seat.

Licence: Sumatra is TIGERs Mannheim's software under their own licence (educational, research and non-commercial use
only; no sale, no commercial use). It is never stored in this repository and never shipped with a task: it is built
from its public source at image build time (tools/ssl_tigers/docker/Dockerfile) and talks to this adapter over UDP
sockets only. The SSL .proto files (GPL-3.0 repositories) are compiled at image build time too.

Environment (set by run_game.py): SIM_URL, SEAT (core/client.py); SUMATRA_VISION_PORT, SUMATRA_REFEREE_PORT (where
Sumatra listens), SUMATRA_TEAM_PORT (where this adapter listens for Sumatra's RobotControl), SUMATRA_LOG (a JSON-lines
log of the adapter's counters).
"""
from __future__ import annotations

import http.client
import json
import math
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import ssl_gc_referee_message_pb2 as REF  # noqa: N811  (generated at image build time, never in the repository)
import ssl_simulation_robot_control_pb2 as RC  # noqa: N811
import ssl_simulation_robot_feedback_pb2 as RF  # noqa: N811
import ssl_vision_wrapper_pb2 as VIS  # noqa: N811
from google.protobuf import json_format

T_OFFSET_S = 1000.0          # Sumatra drops frames with a timestamp <= 0: game time + this offset
ARM_S = 0.1                  # a kick request stays armed this long unless Sumatra renews it
HOLD_S = 0.1                 # vel hold (the firmware's command timeout, lowlevel_api HOLD_DEFAULT)
BAR_DIAMETER_M = 0.014       # bodies/ssl_robot: TIGERs' flat 14 mm dribbling bar (TDP 2024 §1)
SUMATRA_THINK_S = float(os.environ.get("SUMATRA_THINK_S", "0"))   # legacy x5 lockstep wait (s); 0 at x1
TRACE_EVERY = 2              # SUMATRA_TRACE: a row every this many control steps
GEOMETRY_EVERY = 120         # a geometry packet every this many detection packets (and at the start)
VEL_MAX, OMEGA_MAX, WHEEL_MAX = 3.0, 20.0, 150.0
FLAT_MAX, CHIP_MAX, RPM_MAX = 8.5, 5.5, 17000.0

STAGES = {s: s for s in REF.Referee.Stage.keys()}
COMMANDS = set(REF.Referee.Command.keys())


class Http:
    """A keep-alive JSON client of one seat (one per thread); no client-side pacing: the adapter keeps within the
    seat's request limits by itself (one observe per control step, at most one act per step)."""

    def __init__(self, base, seat, timeout=120.0):
        u = base.split("://", 1)[-1].rstrip("/")
        self.host, _, port = u.partition(":")
        self.port, self.seat, self.timeout, self.conn = int(port or 80), seat, timeout, None

    def call(self, ep, body=None):
        data = json.dumps(body or {}).encode()
        for i in range(5):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
                self.conn.request("POST", f"/{self.seat}/{ep}", body=data, headers={"Content-Type": "application/json"})
                r = self.conn.getresponse()
                raw = r.read()
                if r.status == 429 and not raw:
                    time.sleep(0.05 * (i + 1))
                    continue
                out = json.loads(raw) if raw else {}
                if r.status >= 400:
                    out["http_status"] = r.status
                return out
            except (OSError, http.client.HTTPException):
                self.conn = None
                time.sleep(0.2 * (i + 1))
        raise RuntimeError(f"{ep}: the match service did not answer")


def _clip(v, m):
    return max(-m, min(m, float(v)))


def referee_proto(gc: dict) -> bytes:
    """the platform's GC message (plugin.GCState.message, the SSL_Referee fields) as an SSL Referee protobuf."""
    m = dict(gc)
    m.pop("game_events", None)           # the platform gives event types only; the SSL GameEvent needs its details
    if not m.get("next_command") or m["next_command"] not in COMMANDS:
        m.pop("next_command", None)
    if m.get("stage") not in STAGES:
        m.pop("stage", None)
    if m.get("command") not in COMMANDS:
        m["command"] = "STOP"
    off = int(T_OFFSET_S * 1e6)
    m["packet_timestamp"] = int(m.get("packet_timestamp", 0)) + off
    m["command_timestamp"] = int(m.get("command_timestamp", 0)) + off
    for t in ("yellow", "blue"):
        ti = dict(m[t])
        ti["yellow_card_times"] = [max(0, int(x)) for x in ti.get("yellow_card_times", [])]
        m[t] = ti
    msg = json_format.ParseDict(m, REF.Referee(), ignore_unknown_fields=True)
    msg.source_identifier = "eao-platform-gc"
    return msg.SerializeToString()


def detection_proto(pk: dict) -> bytes:
    """one platform packet (sim/vision.py: SSL_DetectionFrame fields as JSON) as an SSL_WrapperPacket; the proto's
    integer fields (frame_number, camera_id, robot_id, area) as integers."""
    d = pk["detection"]
    w = VIS.SSL_WrapperPacket()
    f = w.detection
    f.frame_number = int(d["frame_number"])
    f.t_capture = float(d["t_capture"]) + T_OFFSET_S
    f.t_sent = float(d["t_sent"]) + T_OFFSET_S
    f.camera_id = int(d["camera_id"])
    for b in d.get("balls") or []:
        f.balls.add(confidence=float(b.get("confidence", 1.0)), area=max(0, int(round(float(b.get("area", 0))))),
                    x=float(b["x"]), y=float(b["y"]), z=float(b.get("z", 0.0)),
                    pixel_x=float(b.get("pixel_x", 0.0)), pixel_y=float(b.get("pixel_y", 0.0)))
    for key, lst in (("robots_yellow", f.robots_yellow), ("robots_blue", f.robots_blue)):
        for r in d.get(key) or []:
            lst.add(confidence=float(r.get("confidence", 1.0)), robot_id=int(r["robot_id"]), x=float(r["x"]),
                    y=float(r["y"]), orientation=float(r.get("orientation", 0.0)),
                    pixel_x=float(r.get("pixel_x", 0.0)), pixel_y=float(r.get("pixel_y", 0.0)),
                    height=float(r.get("height", 0.0)))
    return w.SerializeToString()


def geometry_proto(geo: dict, field_extra: dict) -> bytes:
    """/spec vision_geometry (sim/vision.py Vision.geometry: millimetres) as SSL_GeometryData; integers where the
    proto has int32."""
    f = dict(geo["field"])
    for k in list(f):
        if isinstance(f[k], float) and k not in ("ball_radius", "max_robot_radius"):
            f[k] = int(round(f[k]))
    f.update(field_extra)
    w = json_format.ParseDict({"geometry": {"field": f, "calib": geo.get("calib", [])}}, VIS.SSL_WrapperPacket(),
                              ignore_unknown_fields=True)
    return w.SerializeToString()


class SumatraSeat:
    """the adapter; core/client.py runs play(seat) after the session and start."""

    def __init__(self, spec, seat, seed=0):
        self.spec, self.seat = spec, seat
        self.colour = spec.get("team_color") or (spec.get("team") or {}).get("colour")
        self.vision_addr = ("127.0.0.1", int(os.environ["SUMATRA_VISION_PORT"]))
        self.referee_addr = ("127.0.0.1", int(os.environ["SUMATRA_REFEREE_PORT"]))
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.tx.bind(("127.0.0.1", 0))
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("127.0.0.1", int(os.environ["SUMATRA_TEAM_PORT"])))
        self.rx.settimeout(0.5)
        self.lock = threading.Lock()
        self.cmd: dict = {}                  # robot id -> the newest RobotCommand (protobuf)
        self.cmd_seq = 0
        self.beam: dict = {}                 # robot id -> ball_in_beam (feedback to Sumatra)
        self.seen: set = set()               # (camera_id, frame_number) already sent
        self.sent_kick: dict = {}            # robot id -> (speed, mode) armed by us
        self.sent_drib: dict = {}            # robot id -> rpm
        self.n = dict(packets=0, geometry=0, referee=0, robot_control=0, acts=0, act_refused=0, act_errors=0,
                      act_skipped_busy=0, unknown_move=0, kicks=0, reviews=0)
        geo = spec.get("vision_geometry") or {}
        fg = spec.get("field_geometry") or {}
        extra = {}
        if isinstance(fg, dict) and fg.get("wall_x") is not None and fg.get("half_length") is not None:
            extra["boundary_width_goal_line"] = int(round((float(fg["wall_x"]) - float(fg["half_length"])) * 1000))
        self.geometry = geometry_proto(geo, extra) if geo.get("field") else None
        self.log_path = os.environ.get("SUMATRA_LOG")
        tp = os.environ.get("SUMATRA_TRACE")                 # what the seat saw (tracker frame), every TRACE_EVERY steps
        self.trace = open(tp, "a") if tp else None
        self.stop = False
        threading.Thread(target=self._receiver, daemon=True).start()

    # ------------------------------------------------------------------------------- Sumatra -> adapter
    def _receiver(self):
        while not self.stop:
            try:
                data, addr = self.rx.recvfrom(65536)
            except socket.timeout:
                continue
            except OSError:
                return
            rc = RC.RobotControl()
            try:
                rc.ParseFromString(data)
            except Exception:  # noqa: BLE001 (a malformed packet never stops the adapter)
                continue
            fb = RF.RobotControlResponse()
            with self.lock:
                for c in rc.robot_commands:
                    self.cmd[int(c.id)] = c
                    fb.feedback.add(id=int(c.id), dribbler_ball_contact=bool(self.beam.get(int(c.id), False)))
                self.cmd_seq += 1
                self.n["robot_control"] += 1
            if getattr(self, "new_cmd", None) is not None:
                self.new_cmd.set()
            try:
                self.rx.sendto(fb.SerializeToString(), addr)
            except OSError:
                pass

    # ------------------------------------------------------------------------------- adapter -> world
    def _commands(self, robots: dict) -> list:
        """the newest Sumatra commands as one Engineer batch (vel every time; kick and dribble when they change)."""
        out = []
        with self.lock:
            cmds = dict(self.cmd)
        for rid, c in sorted(cmds.items()):
            r = robots.get(str(rid))
            if r is None or not r.get("on_field", True):
                continue
            e = str(rid)
            mc = c.move_command if c.HasField("move_command") else None
            which = mc.WhichOneof("command") if mc is not None else None
            if which == "local_velocity":
                lv = mc.local_velocity
                out.append({"type": "vel", "entity": e, "vx": round(_clip(lv.forward, VEL_MAX), 4),
                            "vy": round(_clip(lv.left, VEL_MAX), 4), "omega": round(_clip(lv.angular, OMEGA_MAX), 4),
                            "hold_s": HOLD_S})
            elif which == "global_velocity":
                gv = mc.global_velocity
                yaw = float((r.get("pose") or [0, 0, 0])[2])
                # the observation's pose is in our team's frame; the SSL global frame is the vision frame
                sign = int(self.attack_sign or 1)
                gx, gy = gv.x * sign, gv.y * sign
                c_, s_ = math.cos(yaw), math.sin(yaw)
                out.append({"type": "vel", "entity": e, "vx": round(_clip(c_ * gx + s_ * gy, VEL_MAX), 4),
                            "vy": round(_clip(-s_ * gx + c_ * gy, VEL_MAX), 4),
                            "omega": round(_clip(gv.angular, OMEGA_MAX), 4), "hold_s": HOLD_S})
            elif which == "wheel_velocity":
                wv = mc.wheel_velocity
                out.append({"type": "wheels", "entity": e, "hold_s": HOLD_S,
                            "rad_s": [round(_clip(x, WHEEL_MAX), 3) for x in (wv.front_right, wv.front_left,
                                                                             wv.back_left, wv.back_right)]})
            elif mc is not None:
                self.n["unknown_move"] += 1
            ks = float(c.kick_speed) if c.HasField("kick_speed") else 0.0
            if ks > 0:
                mode = "chip" if c.HasField("kick_angle") and c.kick_angle > 1.0 else "flat"
                sp = min(ks, CHIP_MAX if mode == "chip" else FLAT_MAX)
                out.append({"type": "kick", "entity": e, "speed": round(sp, 3), "mode": mode, "armed_for": ARM_S})
                self.sent_kick[rid] = (sp, mode)
                self.n["kicks"] += 1
            elif self.sent_kick.get(rid):
                out.append({"type": "kick", "entity": e, "speed": 0.0})
                self.sent_kick[rid] = None
            if c.HasField("dribbler_speed"):
                # ssl_simulation_robot_control.proto: dribbler_speed in rpm (Sumatra SimulationControlModule:
                # setDribblerSpeed(action.getDribbleRpm())); our bar turns at the motor speed (1:1, body.toml)
                rpm = min(RPM_MAX, max(0.0, float(c.dribbler_speed)))
                rpm = round(rpm, -1)
                if self.sent_drib.get(rid) != rpm:
                    out.append({"type": "dribble", "entity": e, "rpm": rpm})
                    self.sent_drib[rid] = rpm
        return out

    def _act(self, body, step):
        try:
            h = getattr(self.tls, "http", None)
            if h is None:
                h = self.tls.http = Http(self.base, self.seat_id)
            out = h.call("act", body)
        except Exception as exc:  # noqa: BLE001
            with self.lock:
                self.n["act_errors"] += 1
            self._log({"act_error": f"{type(exc).__name__}: {str(exc)[:200]}", "step": step})
            return
        with self.lock:
            if out.get("http_status"):
                self.n["act_refused"] += 1
                if self.n["act_refused"] <= 20:
                    self._log({"act_refused": out.get("http_status"), "step": step, "reply": str(out)[:400]})
            else:
                self.n["acts"] += 1

    def _trace(self, now, step):
        """one compact row: step, the GC command, the score, the tracker's ball and robots (vision frame, metres)."""
        tf = ((now.get("tracked") or {}).get("tracked_frame")) or {}
        gc = now.get("gc") or {}
        b = (tf.get("balls") or [None])[0]
        row = {"k": step, "c": gc.get("command"), "s": [(gc.get("blue") or {}).get("score"),
                                                     (gc.get("yellow") or {}).get("score")],
               "b": None if b is None else [b["pos"]["x"], b["pos"]["y"]],
               "r": [[r["robot_id"]["team"][0], r["robot_id"]["id"], r["pos"]["x"], r["pos"]["y"],
                      round(r["orientation"], 3)] for r in tf.get("robots") or []]}
        self.trace.write(json.dumps(row, separators=(",", ":")) + "\n")

    def _log(self, row):
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(row) + "\n")

    # ------------------------------------------------------------------------------- the loop
    def _forward(self, now):
        """the observation's new SSL-Vision packets and the GC message, to Sumatra (each packet once)."""
        robots = now.get("robots") or {}
        with self.lock:
            for k, r in robots.items():
                self.beam[int(k)] = bool(r.get("ball_in_beam"))
            self.robots = robots
        for p in ((now.get("vision") or {}).get("packets")) or []:
            d = p.get("detection") or {}
            key = (d.get("camera_id"), d.get("frame_number"))
            if key in self.seen:
                continue
            self.seen.add(key)
            if self.geometry is not None and self.n["packets"] % GEOMETRY_EVERY == 0:
                self.tx.sendto(self.geometry, self.vision_addr)
                self.n["geometry"] += 1
            self.tx.sendto(detection_proto(p), self.vision_addr)
            self.n["packets"] += 1
        if len(self.seen) > 20000:
            self.seen = set(list(self.seen)[-5000:])
        gc = now.get("gc")
        if gc:
            self.tx.sendto(referee_proto(gc), self.referee_addr)
            self.n["referee"] += 1

    def _control(self):
        """the control thread (real time): every new RobotControl from Sumatra goes out as one batch act at once
        (blocking: the reply comes when it took effect, so at most one act per control step and robot)."""
        h = Http(self.base, self.seat_id)
        last = -1
        while not self.stop:
            self.new_cmd.wait(0.05)
            self.new_cmd.clear()
            if self.stop or not self.running:
                continue
            with self.lock:
                seq, robots = self.cmd_seq, dict(self.robots)
            if seq == last:
                continue
            last = seq
            cmds = self._commands(robots)
            if not cmds:
                continue
            try:
                out = h.call("act", {"type": "batch", "commands": cmds})
            except Exception as exc:  # noqa: BLE001
                self.n["act_errors"] += 1
                self._log({"act_error": f"{type(exc).__name__}: {str(exc)[:200]}"})
                continue
            if out.get("http_status"):
                self.n["act_refused"] += 1
                if self.n["act_refused"] <= 20:
                    self._log({"act_refused": out.get("http_status"), "reply": str(out)[:400]})
            else:
                self.n["acts"] += 1

    def play(self, seat):
        """real time (x1; also any slowdown): the observe thread (this one) forwards every new frame to Sumatra as it
        arrives; the control thread acts on every new Sumatra command. SUMATRA_THINK_S (legacy x5 lockstep) waits
        that long after each frame before the commands are collected; 0 (default) = no lockstep."""
        self.base, self.seat_id = seat.base, seat.seat
        self.http = Http(self.base, self.seat_id)
        self.robots, self.running = {}, False
        self.new_cmd = threading.Event()
        period = float(((self.spec.get("timing") or {}).get("period_s")) or 0.01)
        ctl = threading.Thread(target=self._control, daemon=True, name="control")
        ctl.start()
        last_step = -1
        self.attack_sign = 1
        t_log = time.monotonic()
        end = {}
        while True:
            v = self.http.call("observe", {})
            now = v.get("now") or {}
            if now.get("done"):
                end = now
                break
            step = int(now.get("step", -1))
            if now.get("world") == "frozen" and now.get("phase") == "review" and not (now.get("ready") or {}).get(
                    seat.seat):
                self.running = False
                self.http.call("ready", {"why": "TIGERs Sumatra: a fixed program, no review", "plan": "same program"})
                self.n["reviews"] += 1
                time.sleep(0.2)
                continue
            if now.get("world") != "running" or step == last_step:
                self.running = now.get("world") == "running"
                time.sleep(period * 0.2)
                continue
            last_step = step
            self.running = True
            self.attack_sign = int((now.get("frame") or {}).get("attack_sign") or 1)
            self._forward(now)
            if self.trace is not None and step % TRACE_EVERY == 0:
                self._trace(now, step)
            if SUMATRA_THINK_S > 0:
                time.sleep(SUMATRA_THINK_S)
            time.sleep(period * 0.8)       # core/client.py: after a new frame wait ~0.8 control periods
            if time.monotonic() - t_log > 30:
                t_log = time.monotonic()
                self._log({"step": step, "t_sim": now.get("t_sim"), **self.n})
        self.stop = True
        self.new_cmd.set()
        ctl.join(timeout=5)
        if self.trace is not None:
            self.trace.close()
        self._log({"end": True, "step": last_step, **self.n})
        return end


def factory(spec, seat, seed=0):
    return SumatraSeat(spec, seat, seed)
