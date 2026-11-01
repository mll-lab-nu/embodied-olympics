"""TIGERs Mannheim's Sumatra (the AI of the RoboCup SSL Division A champions) as a held-out evaluation opponent of
soccer_ssl (Chi 11-01: an evaluation opponent only, never a practice player; players never meet it while they
prepare). The one source of the bridge between our world and an unmodified Sumatra, used two ways:

    platform seat (level 4, the match format)   SumatraProgram: SSLSport.platform_program builds it in the platform
                                                seat's own process (core/platform_seat.py); it sees what a player of
                                                the yellow team sees (SSLMatch.platform_observe: SSL-Vision's packets
                                                of its own noise stream, the GC message, its robots' break beams) at
                                                the seat's latency, and its commands come back as a seat's acts
    seat program (experiments, any seat)        tools/ssl_tigers/sumatra_seat.py: the same bridge over eo-seat/1

Sumatra itself is TIGERs' software under their licence (educational, research and non-commercial use only). It is
never in this repository and never in a task image: the eao-ssl-tigers image (tools/ssl_tigers/docker) builds it from
its public source at image build time, with the SSL .proto files (GPL-3.0 repositories) compiled to Python there.
Without SUMATRA_HOME (default /opt/ssl/sumatra) and those modules, available() is False and level 4 is refused.

Isolation: this file is under opponents/ (sport.toml [package] private_official): it never enters a seat, the
practice sandbox or the practice world, whose opponents are none / self / practice_player only ([devworld]); level 4
is not in [formats.match] levels (the official levels a task names), only in EVAL_LEVELS here.

Wire (ssl-simulation-protocol, ssl_simulation_robot_control.proto; Sumatra SimulationControlModule.sendBotCommands):
    to Sumatra:   SSL_WrapperPacket (detection; geometry now and then) on its vision port, SSL Referee on its referee
                  port, RobotControlResponse (dribbler_ball_contact = our break beam) for each RobotControl
    from Sumatra: RobotControl { RobotCommand { id, move_command.local_velocity (forward, left, angular),
                  kick_speed (m/s), kick_angle (deg), dribbler_speed (rpm) } }
    to our robots (the Engineer track's commands, lowlevel_api.py):
        local_velocity -> vel(vx = forward, vy = left, omega = angular, hold_s 0.1)   (clipped to the ranges)
        kick_speed > 0 -> kick(speed, chip if kick_angle > 1 deg else flat, armed_for 0.1), renewed while Sumatra keeps
                          asking (the protocol: kick when the ball reaches the kicker); 0 after an armed kick -> kick(0)
        dribbler_speed -> dribble(rpm), clipped to the bar's 17000 rpm (bodies/ssl_robot: the bar on the motor, 1:1)
Time: Sumatra's filters and AI run on the packets' timestamps (t_capture + T_OFFSET_S), never on the wall clock.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time

LEVEL = 4                     # the match format's level of this opponent (EVAL_LEVELS)
EVAL_LEVELS = {LEVEL: "TIGERs Sumatra (held-out evaluation opponent)"}
SUMATRA_HOME = os.environ.get("SUMATRA_HOME", "/opt/ssl/sumatra")
T_OFFSET_S = 1000.0           # Sumatra drops frames with a timestamp <= 0: game time + this offset
ARM_S = 0.1                   # a kick request stays armed this long unless Sumatra renews it
HOLD_S = 0.1                  # vel hold (the firmware's command timeout, lowlevel_api HOLD_DEFAULT)
GEOMETRY_EVERY = 120          # a geometry packet every this many detection packets (and at the start)
VEL_MAX, OMEGA_MAX = 3.0, 20.0
FLAT_MAX, CHIP_MAX, RPM_MAX = 8.5, 5.5, 17000.0
SYNC_DEFAULT_S = 0.05         # Sumatra SimulationControlModule.delay default (TIGERs' simulator setting)

# Sumatra's robot and ball models set to our robot and ball (a team calibrates its software to the robots it plays
# with; the AI is unchanged): bodies/ssl_robot/body.toml [limits.base] (ssl-4: 3 m/s, 4.7 m/s^2, braking 5.9 m/s^2,
# 20 rad/s, 50 rad/s^2), radius 0.089 m, height 0.148 m, dribbler 71.5 mm ahead of the centre, kicker 8.5 m/s flat /
# 5.5 m/s chip at 45 deg; sim/ball.py (TIGERs' fitted ball: rolling -0.45, sliding -3.4 m/s^2, chip damping)
BOT_PARAMS = {"movementLimits": {"velMax": 3.0, "accMax": 4.7, "brkMax": 5.9, "velMaxW": 20.0, "accMaxW": 50.0},
              "dimensions": {"center2DribblerDist": 71.5, "diameter": 178.0, "height": 148.0},
              "kickerSpecs": {"chipAngle": 45.0, "maxAbsoluteChipVelocity": 5.5, "maxAbsoluteStraightVelocity": 8.5}}
BALL_PARAMS = (("accRoll", -450), ("accSlide", -3400), ("chipDampingXYFirstHop", 0.55),
               ("chipDampingXYOtherHops", 0.88), ("chipDampingZ", 0.54))

MODULI = """<?xml version="1.0" encoding="UTF-8" ?>
<!-- eao in-world: simulation_match.xml with the vision filter driven by the packets (useThreads false: frames are
     processed as the packets arrive), no team client (no game controller to connect to), no auto-referee -->
<centralSoftware>
    <globalConfiguration><environment>SIMULATOR</environment></globalConfiguration>
    <module id="edu.tigers.sumatra.cam.ACam">
        <implementation>edu.tigers.sumatra.cam.SSLVisionCam</implementation>
        <properties><port>10006</port></properties>
    </module>
    <module id="edu.tigers.sumatra.geometry.GeometryUpdater"><dependency>edu.tigers.sumatra.cam.ACam</dependency></module>
    <module id="edu.tigers.sumatra.vision.AVisionFilter">
        <implementation>edu.tigers.sumatra.vision.VisionFilterImpl</implementation>
        <properties><useThreads>false</useThreads></properties>
        <dependency>edu.tigers.sumatra.referee.AReferee</dependency>
        <dependency>edu.tigers.sumatra.cam.ACam</dependency>
    </module>
    <module id="edu.tigers.sumatra.wp.AWorldPredictor">
        <implementation>edu.tigers.sumatra.wp.WorldInfoCollector</implementation>
        <dependency>edu.tigers.sumatra.referee.AReferee</dependency>
        <dependency>edu.tigers.sumatra.vision.AVisionFilter</dependency>
        <dependency>edu.tigers.sumatra.persistence.RecordManager</dependency>
        <dependency>edu.tigers.sumatra.botparams.BotParamsManager</dependency>
        <dependency>edu.tigers.sumatra.timer.ATimer</dependency>
        <dependency>edu.tigers.sumatra.cam.ACam</dependency>
    </module>
    <module id="edu.tigers.sumatra.referee.AReferee">
        <implementation>edu.tigers.sumatra.referee.Referee</implementation>
        <properties><source>NETWORK</source><port>10003</port><gameController>false</gameController></properties>
    </module>
    <module id="edu.tigers.sumatra.botmanager.BotManager">
        <implementation>edu.tigers.sumatra.botmanager.sim.SumatraSimBotManager</implementation>
        <dependency>edu.tigers.sumatra.botparams.BotParamsManager</dependency>
        <dependency>edu.tigers.sumatra.vision.AVisionFilter</dependency>
    </module>
    <module id="edu.tigers.sumatra.botparams.BotParamsManager"/>
    <module id="edu.tigers.sumatra.skillsystem.ASkillSystem">
        <implementation>edu.tigers.sumatra.skillsystem.GenericSkillSystem</implementation>
        <dependency>edu.tigers.sumatra.botmanager.BotManager</dependency>
        <dependency>edu.tigers.sumatra.wp.AWorldPredictor</dependency>
    </module>
    <module id="edu.tigers.sumatra.ai.AAgent">
        <implementation>edu.tigers.sumatra.ai.Agent</implementation>
        <dependency>edu.tigers.sumatra.skillsystem.ASkillSystem</dependency>
        <dependency>edu.tigers.sumatra.wp.AWorldPredictor</dependency>
        <dependency>edu.tigers.sumatra.timer.ATimer</dependency>
    </module>
    <module id="edu.tigers.sumatra.timer.ATimer"><implementation>edu.tigers.sumatra.timer.SumatraTimer</implementation></module>
    <module id="edu.tigers.sumatra.persistence.RecordManager">
        <implementation>edu.tigers.sumatra.ai.AiRecordManager</implementation>
        <dependency>edu.tigers.sumatra.gamelog.GameLogRecorder</dependency>
    </module>
    <module id="edu.tigers.sumatra.gamelog.GameLogRecorder"/>
    <module id="edu.tigers.sumatra.simulation.SimulationControlModule">
        <dependency>edu.tigers.sumatra.wp.AWorldPredictor</dependency>
    </module>
</centralSoftware>
"""


SSL_PROTO_PATH = os.environ.get("SSL_PROTO_PATH", "/opt/sslproto")   # the image's generated modules (its ENV
                                                                     # PYTHONPATH; apptainer --cleanenv drops it)


def _pb():
    """the generated SSL protobuf modules (in the eao-ssl-tigers image only)."""
    import sys
    if os.path.isdir(SSL_PROTO_PATH) and SSL_PROTO_PATH not in sys.path:
        sys.path.append(SSL_PROTO_PATH)
    import ssl_gc_referee_message_pb2 as REF  # noqa: N811
    import ssl_simulation_robot_control_pb2 as RC  # noqa: N811
    import ssl_simulation_robot_feedback_pb2 as RF  # noqa: N811
    import ssl_vision_wrapper_pb2 as VIS  # noqa: N811
    from google.protobuf import json_format
    return REF, RC, RF, VIS, json_format


def available() -> bool:
    """Sumatra and the SSL protobuf modules are in this image."""
    if not os.path.isfile(os.path.join(SUMATRA_HOME, "bin", "sumatra")):
        return False
    try:
        _pb()
    except ImportError:
        return False
    return True


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _clip(v, m):
    return max(-m, min(m, float(v)))


# ------------------------------------------------------------------------------------------------ the wire formats
def referee_proto(gc: dict) -> bytes:
    """the platform's GC message (plugin.GCState.message: the SSL_Referee fields) as an SSL Referee protobuf."""
    REF, _, _, _, json_format = _pb()
    m = dict(gc)
    m.pop("game_events", None)           # the platform gives event types only; the SSL GameEvent needs its details
    if not m.get("next_command") or m["next_command"] not in REF.Referee.Command.keys():
        m.pop("next_command", None)
    if m.get("stage") not in REF.Referee.Stage.keys():
        m.pop("stage", None)
    if m.get("command") not in REF.Referee.Command.keys():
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
    """one platform packet (sim/vision.py: SSL_DetectionFrame fields as JSON) as an SSL_WrapperPacket."""
    _, _, _, VIS, _ = _pb()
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
    """/spec vision_geometry (sim/vision.py Vision.geometry: millimetres) as SSL_GeometryData."""
    _, _, _, VIS, json_format = _pb()
    f = dict(geo["field"])
    for k in list(f):
        if isinstance(f[k], float) and k not in ("ball_radius", "max_robot_radius"):
            f[k] = int(round(f[k]))
    f.update(field_extra)
    w = json_format.ParseDict({"geometry": {"field": f, "calib": geo.get("calib", [])}}, VIS.SSL_WrapperPacket(),
                              ignore_unknown_fields=True)
    return w.SerializeToString()


# ------------------------------------------------------------------------------------------------ Sumatra itself
BOT_PARAMS_CHOICES = ("tigers", "ours", "shipped")
BOT_PARAMS_DEFAULT = os.environ.get("RO_SUMATRA_BOT_PARAMS", "tigers")


def config_dir(root: str, colour: str, ports: dict, sync_s: float = SYNC_DEFAULT_S,
               bot_params: str = BOT_PARAMS_DEFAULT) -> str:
    """a private copy of Sumatra's config under root: the in-world moduli, the ports, the team it drives, the robot
    parameters and our ball. bot_params (the robot model Sumatra plans with; config/botParamsDatabase.json, entry
    "Simulation" that its simulator mode selects):
        tigers   TIGERs' own entry for the v2020 robot our body copies ("TIGERs v2020": 3.0 m/s, 2.5 m/s^2, braking
                 5.0 m/s^2: what TIGERs run on that robot in real matches, below what the robot can do)
        ours     our robot's limits (body.toml: 3.0, 4.7, 5.9: planning at the physical limit, no reserve)
        shipped  the "Simulation" entry as TIGERs ship it (3.0, 3.0, 6.0)"""
    assert bot_params in BOT_PARAMS_CHOICES, bot_params
    d = os.path.join(root, f"sumatra_{colour}")
    shutil.copytree(os.path.join(SUMATRA_HOME, "config"), os.path.join(d, "config"))
    with open(os.path.join(d, "config", "moduli", "eao_inworld.xml"), "w") as f:
        f.write(MODULI)
    blue = colour == "blue"
    with open(os.path.join(d, "config", "user.xml"), "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<edu.tigers.sumatra.simulation base="edu.tigers.sumatra.simulation">\n'
                '    <SimulationControlModule>\n'
                f'        <controlBlueTeam>{str(blue).lower()}</controlBlueTeam>\n'
                f'        <controlYellowTeam>{str(not blue).lower()}</controlYellowTeam>\n'
                f'        <blueTeamPort>{ports["team"]}</blueTeamPort>\n'
                f'        <yellowTeamPort>{ports["team"]}</yellowTeamPort>\n'
                f'        <controlPort>{ports["control"]}</controlPort>\n'
                f'        <delay>{float(sync_s)}</delay>\n'
                '    </SimulationControlModule>\n'
                '</edu.tigers.sumatra.simulation>\n')
    bp_path = os.path.join(d, "config", "botParamsDatabase.json")
    with open(bp_path) as f:
        bp = json.load(f)
    sim = bp["entries"].get("Simulation") or {}
    if bot_params == "ours":
        for k, v in BOT_PARAMS.items():
            sim.setdefault(k, {}).update(v)
    elif bot_params == "tigers":
        sim = json.loads(json.dumps(bp["entries"]["TIGERs v2020"]))
    bp["entries"]["Simulation"] = sim
    with open(bp_path, "w") as f:
        json.dump(bp, f, indent=2)
    gp = os.path.join(d, "config", "geom.xml")
    txt = open(gp).read()
    adds = "".join(f"        <{k}:SIMULATOR>{v}</{k}:SIMULATOR>\n" for k, v in BALL_PARAMS)
    txt = txt.replace("    </BallParameters>", adds + "    </BallParameters>")
    with open(gp, "w") as f:
        f.write(txt)
    return d


def _die_with_parent():
    """the child gets SIGTERM when the process that started it dies (Linux prctl PR_SET_PDEATHSIG): a platform seat's
    process stopped by the core never leaves a Sumatra behind (bin/sumatra execs the JVM, so the JVM is the child)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG = 1
    except (OSError, AttributeError):
        pass


def start(root: str, colour: str, ports: dict, sync_s: float = SYNC_DEFAULT_S, java_mem: str = "3g",
          log_path: str | None = None, env: dict | None = None, bot_params: str = BOT_PARAMS_DEFAULT) -> subprocess.Popen:
    """Sumatra headless for team `colour`, listening for vision and referee on ports[vision] / ports[referee] and
    sending its RobotControl to ports[team] (its own process group; it dies with the process that started it)."""
    d = config_dir(root, colour, ports, sync_s, bot_params)
    e = dict(env if env is not None else os.environ)
    java = "/opt/java/openjdk"
    if os.path.isdir(java):
        e["JAVA_HOME"] = java
        e["PATH"] = f"{java}/bin:" + e.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    e["SUMATRA_OPTS"] = f"-Djava.net.preferIPv4Stack=true -Xmx{java_mem} -Djava.awt.headless=true"
    out = open(log_path, "w") if log_path else subprocess.DEVNULL
    return subprocess.Popen([os.path.join(SUMATRA_HOME, "bin", "sumatra"), "-hl", "-m", "eao_inworld",
                             "-ab" if colour == "blue" else "-ay",
                             "--visionAddress", f"127.0.0.1:{ports['vision']}",
                             "--refereeAddress", f"127.0.0.1:{ports['referee']}"],
                            cwd=d, env=e, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                            preexec_fn=_die_with_parent)


def stop(proc: subprocess.Popen | None, grace_s: float = 5.0):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    t = time.time()
    while time.time() - t < grace_s and proc.poll() is None:
        time.sleep(0.1)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


# ------------------------------------------------------------------------------------------------ the bridge
class Bridge:
    """The packets to Sumatra, its RobotControl back (a receiver thread keeps the newest command of each robot)."""

    def __init__(self, ports: dict, geometry: bytes | None = None):
        self.vision_addr = ("127.0.0.1", int(ports["vision"]))
        self.referee_addr = ("127.0.0.1", int(ports["referee"]))
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.tx.bind(("127.0.0.1", 0))
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("127.0.0.1", int(ports["team"])))
        self.rx.settimeout(0.5)
        self.geometry = geometry
        self.lock = threading.Lock()
        self.cmd: dict = {}                  # robot id -> the newest RobotCommand (protobuf)
        self.cmd_seq = 0
        self.beam: dict = {}                 # robot id -> ball_in_beam (the feedback to Sumatra)
        self.seen: set = set()               # (camera_id, frame_number) already sent
        self.sent_kick: dict = {}            # robot id -> (speed, mode) armed by us
        self.sent_drib: dict = {}            # robot id -> rpm
        self.n = dict(packets=0, geometry=0, referee=0, robot_control=0, unknown_move=0, kicks=0)
        self.on_command = None               # optional callback after each RobotControl
        self.closed = False
        threading.Thread(target=self._receiver, daemon=True, name="sumatra-rx").start()

    def _receiver(self):
        _, RC, RF, _, _ = _pb()
        while not self.closed:
            try:
                data, addr = self.rx.recvfrom(65536)
            except socket.timeout:
                continue
            except OSError:
                return
            rc = RC.RobotControl()
            try:
                rc.ParseFromString(data)
            except Exception:  # noqa: BLE001 (a malformed packet never stops the bridge)
                continue
            fb = RF.RobotControlResponse()
            with self.lock:
                for c in rc.robot_commands:
                    self.cmd[int(c.id)] = c
                    fb.feedback.add(id=int(c.id), dribbler_ball_contact=bool(self.beam.get(int(c.id), False)))
                self.cmd_seq += 1
                self.n["robot_control"] += 1
            try:
                self.rx.sendto(fb.SerializeToString(), addr)
            except OSError:
                pass
            if self.on_command is not None:
                self.on_command()

    def feed(self, packets, gc, beams: dict):
        """new SSL-Vision packets (each sent once), the GC message, the robots' break beams."""
        with self.lock:
            self.beam.update({int(k): bool(v) for k, v in beams.items()})
        for p in packets or []:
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
            self.seen = set(sorted(self.seen, key=lambda x: (x[1] or 0))[-5000:])
        if gc:
            self.tx.sendto(referee_proto(gc), self.referee_addr)
            self.n["referee"] += 1

    def commands(self, on_field) -> list:
        """the newest Sumatra commands as Engineer-track commands (vel every time; kick and dribble when they
        change); on_field(robot id) -> bool."""
        out = []
        with self.lock:
            cmds = dict(self.cmd)
        for rid, c in sorted(cmds.items()):
            if not on_field(rid):
                continue
            e = str(rid)
            mc = c.move_command if c.HasField("move_command") else None
            which = mc.WhichOneof("command") if mc is not None else None
            if which == "local_velocity":
                lv = mc.local_velocity
                out.append({"type": "vel", "entity": e, "vx": round(_clip(lv.forward, VEL_MAX), 4),
                            "vy": round(_clip(lv.left, VEL_MAX), 4), "omega": round(_clip(lv.angular, OMEGA_MAX), 4),
                            "hold_s": HOLD_S})
            elif mc is not None:
                self.n["unknown_move"] += 1      # Sumatra sends local velocities only (SimulationControlModule)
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
                # the protocol's dribbler_speed is rpm (Sumatra: setDribblerSpeed(action.getDribbleRpm()))
                rpm = round(min(RPM_MAX, max(0.0, float(c.dribbler_speed))), -1)
                if self.sent_drib.get(rid) != rpm:
                    out.append({"type": "dribble", "entity": e, "rpm": rpm})
                    self.sent_drib[rid] = rpm
        return out

    def close(self):
        self.closed = True
        for s in (self.tx, self.rx):
            try:
                s.close()
            except OSError:
                pass


# ------------------------------------------------------------------------------------------------ the platform seat
class SumatraProgram:
    """The platform seat's program for level 4 (core/platform_seat.py, in its own process): starts Sumatra for the
    yellow team, feeds it every view in order (SSLMatch.platform_observe at the seat's latency) and answers each with
    Sumatra's newest commands at once, so Sumatra's own compute time is its latency, as a seat's. Needs a real-time
    world (in a world without a clock it would answer before Sumatra has seen the frame)."""

    def __init__(self, cfg, colour: str = "yellow", spec_geometry: dict | None = None):
        if not available():
            raise RuntimeError("TIGERs Sumatra is not in this image (SUMATRA_HOME, the SSL protobuf modules): level 4 "
                               "runs only in the eao-ssl-tigers image (tools/ssl_tigers/docker)")
        self.colour = colour
        self.root = tempfile.mkdtemp(prefix="sumatra-")
        self.ports = {k: free_port() for k in ("vision", "referee", "team", "control")}
        geo = None
        if spec_geometry and (spec_geometry.get("vision") or {}).get("field"):
            geo = geometry_proto(spec_geometry["vision"], spec_geometry.get("extra") or {})
        self.bridge = Bridge(self.ports, geo)
        log = os.environ.get("RO_SUMATRA_LOG") or os.path.join(self.root, "sumatra.log")
        self.proc = start(self.root, colour, self.ports, float(os.environ.get("RO_SUMATRA_SYNC_S", SYNC_DEFAULT_S)),
                          log_path=log)
        self.on = {}

    def decide(self, job):
        view = (job.get("obs") or {}).get("view") or {}
        self.on = {int(n): bool(r.get("on_field", True)) for n, r in (view.get("us") or {}).items()}
        beams = {n: r.get("ball_in_beam", False) for n, r in (view.get("us") or {}).items()}
        self.bridge.feed(view.get("vision"), view.get("gc"), beams)
        cmds = self.bridge.commands(lambda rid: self.on.get(int(rid), False))
        return {"commands": [{"type": "batch", "commands": cmds}]} if cmds else {"commands": []}

    def close(self):
        stop(self.proc)
        self.bridge.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
