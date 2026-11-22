"""soccer_ssl's practice player (11-02; since 11-03 the default and only one, practice opponent "practice_player";
sport.toml [devworld.practice_player]): TIGERs Mannheim's Sumatra, the AI of the RoboCup SSL Division A champions.
A black box: it runs in the practice player's own container next to a seat's
practice service (core/practice_player.py), on a network the seat cannot reach; its code, Sumatra's configuration and
Sumatra itself are never in the seat image, a seat mount or the practice tree. It coaches the other team of a practice
world through the player's interface only: what a seat of that team observes (SSL-Vision's packets, the game
controller's Referee message, its robots' break beams) and /spec (the field and the vision geometry); it acts on the
Engineer track's level (one RobotControl of the SSL simulation protocol per decision, as Sumatra sends it).

Sumatra itself is TIGERs' software under their licence (educational, research and non-commercial use only; the
LICENSE file of github.com/TIGERs-Mannheim/Sumatra). It is not in this repository: the eai-olympiad-ssl-sumatra image
(tools/images/olympiad-ssl-sumatra) builds it from its public source at image build time. Without it (SUMATRA_HOME, default
/opt/ssl/sumatra, and the SSL protobuf modules) the champion refuses to begin and the practice service says so.

Time. A practice world is synchronous: it waits for this player at every decision (every `every` control steps). Sumatra
runs on its own threads and on the packets' timestamps, so the bridge gives it the wall time a real match would: each
decision first feeds the new frame, then waits until the world's game time has passed on the wall clock too
(PRACTICE_CHAMPION_PACE wall seconds per game second, default 1: a practice game against Sumatra runs no faster
than real time, as Sumatra's decisions keep up with the match), then answers with Sumatra's newest RobotControl (at most
CMD_WAIT_S more for a command sent after the frame). A world slower than real time is never slowed further.

One Sumatra (a JVM) per practice world against it; PRACTICE_CHAMPION_MAX (default 1) at a time in one
container (a second /new against it is refused until the first world is closed). Its CPUs are the practice
player container's (sport.toml [devworld.practice_player] resources).

The bridge below is this player's own copy of the wire formats of the SSL protocols and Sumatra's headless
configuration (the held-out level 4's opponents/sumatra.py has the same; a practice player imports no official file).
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

SUMATRA_HOME = os.environ.get("SUMATRA_HOME", "/opt/ssl/sumatra")
PACE = float(os.environ.get("PRACTICE_CHAMPION_PACE", "1.0"))      # wall seconds per game second, at least
MAX_LIVE = int(os.environ.get("PRACTICE_CHAMPION_MAX", "1"))        # Sumatras alive at once in this container
JAVA_MEM = os.environ.get("PRACTICE_CHAMPION_JAVA_MEM", "3g")
START_TIMEOUT_S = float(os.environ.get("PRACTICE_CHAMPION_START_S", "90"))
CMD_WAIT_S = 0.05             # after the pace: the longest wait for a RobotControl sent after the newest frame

T_OFFSET_S = 1000.0           # Sumatra drops frames with a timestamp <= 0: game time + this offset
GEOMETRY_EVERY = 120          # a geometry packet every this many detection packets (and at the start)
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
<!-- eao in-world: the league's simulated-tournament configuration (config/moduli/simulation_protocol.xml: the
     ssl-simulation-protocol, SumatraSimBotManager, SimulationControlModule) with the vision filter as TIGERs run it
     (VisionFilterImpl default useThreads=true: its own processor thread and a world frame every publishDt = 12.5 ms);
     no team client (no game controller to connect to), no auto-referee. soccer_ssl-19 (KEEPER, 11-22): up to here
     useThreads was false: a world frame and a RobotControl per camera packet (265 a second instead of 80), and
     Sumatra's keeper waited in KeeperRole.SpinUpState with the ball for 2-4 s (SumatraSimBot's simulated dribble
     traction must stay STRONG for 0.15 s; one-frame dribbler-off commands restart it), so it chipped too late:
     KEEPER_HELD_BALL 1.5 a game against Fable's walls (real TIGERs 0.17); threaded 0.42 (keeper/notes 11-22) -->
<centralSoftware>
    <globalConfiguration><environment>SIMULATOR</environment></globalConfiguration>
    <module id="edu.tigers.sumatra.cam.ACam">
        <implementation>edu.tigers.sumatra.cam.SSLVisionCam</implementation>
        <properties><port>10006</port></properties>
    </module>
    <module id="edu.tigers.sumatra.geometry.GeometryUpdater"><dependency>edu.tigers.sumatra.cam.ACam</dependency></module>
    <module id="edu.tigers.sumatra.vision.AVisionFilter">
        <implementation>edu.tigers.sumatra.vision.VisionFilterImpl</implementation>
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
    """the generated SSL protobuf modules (in the eai-olympiad-ssl-sumatra image only)."""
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


RPM_MAX = 17000.0             # bodies/ssl_robot: the dribbler motor's rated speed (the bar on the motor, 1:1)
BAR_DIAMETER_M = 0.014        # bodies/ssl_robot: TIGERs' flat 14 mm dribbling bar (TDP 2024 §1)


def dribbler_rpm(v_sumatra: float) -> float:
    """Sumatra's dribbler_speed in our bar's rpm. The protocol's field is rpm, but Sumatra fills it with TIGERs'
    firmware unit, the bar's SURFACE speed in m/s (KickerDribblerCommands.setDribblerSpeed: "Dribbling bar surface
    speed in m/s", at most 7.875; SimulationControlModule.sendBotCommands: setDribblerSpeed(action.getDribbleRpm()),
    whose value is BotSkill.getDribbleSpeed(), e.g. dribblerSpecs defaultSpeed 3.0). The league's ER-Force simulator
    (RC2021: a perfect dribbler, simrobot.cpp dribble) only asks for a value above 0, so the mismatch never shows
    there; on our physical bar 3 "rpm" is a stopped bar. Converted as the robot's firmware would: rpm = v / (pi d) x 60
    (3 m/s -> 4093 rpm), clipped to the bar's 17000 rpm. The one field the bridge changes."""
    v = max(0.0, float(v_sumatra))
    return min(RPM_MAX, v / (math.pi * BAR_DIAMETER_M) * 60.0)


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# ------------------------------------------------------------------------------------------------ the wire formats
def referee_proto(gc: dict) -> bytes:
    """the platform's GC message (plugin.GCState.message: the SSL_Referee fields) as an SSL Referee protobuf."""
    REF, _, _, _, json_format = _pb()
    m = dict(gc)
    events = m.pop("game_events", None) or []   # soccer_ssl-19: GameEvent dicts (plugin.gc_game_event), added below
    if not m.get("next_command") or m["next_command"] not in REF.Referee.Command.keys():
        m.pop("next_command", None)
    if m.get("designated_position") is None:
        m.pop("designated_position", None)           # soccer_ssl-19: none in open play, as the GC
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
    for ev in events:                    # as the game controller sends them (Sumatra reads its own non-stopping fouls:
        if not isinstance(ev, dict):     # BestGoalKickRaterCalc.waitTimeToNextValidGoal holds a goal shot 2 s, §7)
            continue
        ge = msg.game_events.add()
        if ev.get("type") not in ge.DESCRIPTOR.enum_types_by_name["Type"].values_by_name:
            del msg.game_events[-1]
            continue
        try:
            json_format.ParseDict(dict(ev, created_timestamp=int(ev.get("created_timestamp", 0)) + off), ge,
                                  ignore_unknown_fields=True)
            ok = ge.IsInitialized()
        except Exception:  # noqa: BLE001 (an event this proto does not know is left out)
            ok = False
        if not ok:
            del msg.game_events[-1]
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
OPP_PARAMS_CHOICES = ("ours", "shipped")
OPP_PARAMS_DEFAULT = "ours"            # soccer_ssl-19 (PENALTY): as opponents/sumatra.py
OPP_ENTRY = "Opponent (eao robot)"
BOT_PARAMS_DEFAULT = "tigers"           # the robot model the held-out level 4 was measured with


def config_dir(root: str, colour: str, ports: dict, sync_s: float = SYNC_DEFAULT_S,
               bot_params: str = BOT_PARAMS_DEFAULT, opp_params: str = OPP_PARAMS_DEFAULT) -> str:
    """a private copy of Sumatra's config under root: the in-world moduli, the ports, the team it drives, the robot
    parameters and our ball. bot_params (the robot model Sumatra plans with; config/botParamsDatabase.json, entry
    "Simulation" that its simulator mode selects):
        tigers   TIGERs' own entry for the v2020 robot our body copies ("TIGERs v2020": 3.0 m/s, 2.5 m/s^2, braking
                 5.0 m/s^2: what TIGERs run on that robot in real matches, below what the robot can do)
        ours     our robot's limits (body.toml: 3.0, 4.7, 5.9: planning at the physical limit, no reserve)
        shipped  the "Simulation" entry as TIGERs ship it (3.0, 3.0, 6.0)
    opp_params (soccer_ssl-19, PENALTY 11-22: the robot model Sumatra predicts the OTHER team's robots with, label
    OPPONENT; its shot raters (AngleRangeRater / MovingObstacleGen: how far the keeper reaches before the ball arrives),
    interceptions and the keeper's rambo decision use it):
        ours     our robot's limits (BOT_PARAMS: 3.0 m/s, 4.7 m/s^2; the rater brakes at accMax): the robots the other
                 team drives are ours, and our players may drive them at the physical limit. In real matches TIGERs set
                 this label to the opponent team's own entry (BotParamsManager autoSetOpponent, from the referee's team
                 name); a simulation never does, so up to here it stayed at the shipped selection
        shipped  the shipped selection "ZJUNlict" (3.0 m/s, 3.5 m/s^2): Sumatra took our keepers for slower than they
                 are, shot early from 4-5 m at gaps a 4.7 m/s^2 keeper still reaches (0 of 19 against our keepers in
                 the 11-22 trial, 53 % against its own 2.5 m/s^2 keeper)"""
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
    assert opp_params in OPP_PARAMS_CHOICES, opp_params
    if opp_params == "ours":
        opp = json.loads(json.dumps(bp["entries"].get("Unknown") or {}))
        for k, v in BOT_PARAMS.items():
            opp.setdefault(k, {}).update(v)
        bp["entries"][OPP_ENTRY] = opp
        bp.setdefault("selectedParams", {})["OPPONENT"] = OPP_ENTRY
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
        self.n = dict(packets=0, geometry=0, referee=0, robot_control=0, kicks=0)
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

    def robot_control(self, on_field) -> dict:
        """Sumatra's newest RobotCommand of every robot on the field (on_field(robot id) -> bool) as one RobotControl
        in the protobuf JSON mapping (.proto field names): the Engineer track's act as it is (lowlevel_api.py, the
        SSL simulation protocol), no translation."""
        _, _, _, _, json_format = _pb()
        with self.lock:
            cmds = dict(self.cmd)
        out = []
        for rid, c in sorted(cmds.items()):
            if on_field(rid):
                d = json_format.MessageToDict(c, preserving_proto_field_name=True)
                if "dribbler_speed" in d:          # Sumatra's one unit quirk: m/s of bar surface speed in the rpm field
                    d["dribbler_speed"] = round(dribbler_rpm(d["dribbler_speed"]), 1)
                out.append(d)
                if c.HasField("kick_speed") and c.kick_speed > 0:
                    self.n["kicks"] += 1
        return {"robot_commands": out}

    def close(self):
        self.closed = True
        for s in (self.tx, self.rx):
            try:
                s.close()
            except OSError:
                pass


# ------------------------------------------------------------------------------------------------ the practice player
_LIVE: list = []
_LIVE_LOCK = threading.Lock()


class _Launcher:
    """Sumatra's JVM started from one long-lived thread: its parent-death signal (PR_SET_PDEATHSIG, start()) follows the
    THREAD that forked it, and the container server answers every request on a thread of its own, so a JVM forked
    there would be stopped when that request ends. This thread lives as long as the process (the JVM still dies with it)."""

    def __init__(self):
        import queue
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True, name="champion-launcher").start()

    def _run(self):
        while True:
            fn, args, kw, box, done = self.q.get()
            try:
                box["out"] = fn(*args, **kw)
            except BaseException as exc:  # noqa: BLE001
                box["exc"] = exc
            done.set()

    def call(self, fn, *args, **kw):
        box, done = {}, threading.Event()
        self.q.put((fn, args, kw, box, done))
        done.wait()
        if "exc" in box:
            raise box["exc"]
        return box["out"]


_LAUNCHER = None


def _udp_bound(port: int) -> bool:
    """whether a process has bound 127.0.0.1:port (UDP): Sumatra's vision receiver is up."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("127.0.0.1", int(port)))
    except OSError:
        return True
    finally:
        s.close()
    return False


class Champion:
    """The practice player's interface (core/local.py: Class(spec, seat, seed).act(view) -> an act body or None)."""

    def __init__(self, spec: dict, seat: str, seed: int = 0):
        if not available():
            raise RuntimeError("the practice player (TIGERs Sumatra) is not installed in this practice player "
                               "container (it needs the eai-olympiad-ssl-sumatra image)")
        with _LIVE_LOCK:
            _LIVE[:] = [c for c in _LIVE if not c.closed]
            if len(_LIVE) >= MAX_LIVE:
                raise RuntimeError(f"the practice player (Sumatra) plays {MAX_LIVE} practice world(s) at a time: close "
                                   "the other practice world against it first")
            _LIVE.append(self)
        self.closed = False
        self.spec, self.seat = spec or {}, seat
        self.colour = str(self.spec.get("team_color") or self.spec.get("team") or "yellow")
        self.root = tempfile.mkdtemp(prefix="champion-")
        self.ports = {k: free_port() for k in ("vision", "referee", "team", "control")}
        geo = self.spec.get("vision_geometry") or {}
        fg = self.spec.get("field_geometry") or {}
        extra = {}
        if isinstance(fg, dict) and fg.get("wall_x") is not None and fg.get("half_length") is not None:
            extra["boundary_width_goal_line"] = int(round((float(fg["wall_x"]) - float(fg["half_length"])) * 1000))
        self.bridge = Bridge(self.ports, geometry_proto(geo, extra) if geo.get("field") else None)
        self.fresh = threading.Event()
        self.bridge.on_command = self.fresh.set
        self.log = os.path.join(self.root, "sumatra.log")
        self.n = dict(acts=0, empty=0, restarts=0, waited_s=0.0, paced_s=0.0, t_start_s=0.0)
        self.on: dict = {}
        self.anchor = None            # (game time, wall time) of the pace
        self.last_t = None
        self._start()

    def _start(self):
        t0 = time.monotonic()
        global _LAUNCHER
        with _LIVE_LOCK:
            if _LAUNCHER is None:
                _LAUNCHER = _Launcher()
        self.proc = _LAUNCHER.call(start, self.root, self.colour, self.ports, SYNC_DEFAULT_S, java_mem=JAVA_MEM,
                                   log_path=self.log)
        while time.monotonic() - t0 < START_TIMEOUT_S:            # up when its vision receiver has bound its port
            if self.proc.poll() is not None:
                raise RuntimeError(f"Sumatra exited at start (code {self.proc.returncode})")
            if _udp_bound(self.ports["vision"]):
                break
            time.sleep(0.1)
        else:
            stop(self.proc)
            raise RuntimeError(f"Sumatra did not start within {START_TIMEOUT_S:.0f} s")
        self.n["t_start_s"] = round(time.monotonic() - t0, 2)
        self.anchor = None

    def _alive(self) -> bool:
        if self.proc.poll() is None:
            return True
        if self.n["restarts"] >= 3:                                # a broken install: act nothing, never hang
            return False
        self.n["restarts"] += 1
        shutil.rmtree(os.path.join(self.root, f"sumatra_{self.colour}"), ignore_errors=True)
        try:
            self._start()
        except RuntimeError:
            return False
        return True

    def _pace(self, t: float):
        """wait until game time t has passed on the wall clock too (PACE wall seconds per game second)."""
        now = time.monotonic()
        if self.anchor is None or self.last_t is None or t < self.last_t or t - self.last_t > 1.0:
            self.anchor = (t, now)                                 # a new world, a reset or a jump: start again here
        self.last_t = t
        due = self.anchor[1] + (t - self.anchor[0]) * PACE
        if due > now:
            time.sleep(due - now)
            self.n["paced_s"] += due - now
        elif now - due > 0.5:                                      # the world runs slower: never catch up in a burst
            self.anchor = (t, now)

    def act(self, view):
        if self.closed or not self._alive():
            return None
        st = (view or {}).get("state") or {}
        robots = st.get("robots") or {}
        self.on = {int(k): bool(r.get("on_field", True)) for k, r in robots.items()}
        seq = self.bridge.cmd_seq
        self.fresh.clear()
        self.bridge.feed((st.get("vision") or {}).get("packets"), st.get("gc"),
                         {k: r.get("ball_in_beam", False) for k, r in robots.items()})
        if st.get("t_sim") is not None:
            self._pace(float(st["t_sim"]))
        if self.bridge.cmd_seq == seq:
            t0 = time.monotonic()
            self.fresh.wait(CMD_WAIT_S)
            self.n["waited_s"] += time.monotonic() - t0
        if st.get("world") not in (None, "running") or st.get("result"):
            return None
        rc = self.bridge.robot_control(lambda rid: self.on.get(int(rid), False))
        if not rc["robot_commands"]:
            self.n["empty"] += 1
            return None
        self.n["acts"] += 1
        return rc

    def stats(self) -> dict:
        return {**self.n, **self.bridge.n, "pid": getattr(self.proc, "pid", None)}

    def close(self):
        if self.closed:
            return
        self.closed = True
        stop(self.proc)
        self.bridge.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
