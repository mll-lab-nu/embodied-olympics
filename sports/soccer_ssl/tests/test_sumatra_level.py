"""Level 4, TIGERs Sumatra (opponents/sumatra.py; 11-01: an evaluation opponent; since 11-02 the same Sumatra is also the
practice player, practice_player/champion.py, which shares no file with it):
the match refuses it without a platform seat or without Sumatra in the image; it is private (never in a seat, the
practice sandbox or a practice world); the bridge maps the SSL simulation protocol's RobotCommand onto the Engineer
track's commands (dribbler_speed in rpm). Sumatra itself is not needed (it is only in the eai-olympiad-ssl-sumatra image).
Run: python3 sports/soccer_ssl/tests/test_sumatra_level.py"""

from __future__ import annotations

import os
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT))
for d in (ROOT, os.path.dirname(SPORT), os.path.join(ROOT, "framework"), SPORT):
    if d not in sys.path:
        sys.path.insert(0, d)

from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = os.path.join(SPORT, "plugin.py")
DECL = tomllib.loads(open(os.path.join(SPORT, "sport.toml")).read())


def _cfg(level, platform_seat=None):
    return MatchConfig(sport="soccer_ssl", format="match", seats=("A",), seed=1, level=level,
                       platform_seat=platform_seat)


def test_level4_needs_a_platform_seat_and_sumatra():
    S = load_plugin(PLUGIN)
    from opponents import sumatra as SB
    for ps, why in ((None, "platform seat"), ({"cpus": 16, "mode": "process"}, "eai-olympiad-ssl-sumatra")):
        if ps is not None and SB.available():
            continue                                   # in the Sumatra image the second case builds a real match
        try:
            S.build(_cfg(4, ps))
        except ValueError as exc:
            assert why in str(exc), exc
        else:
            raise AssertionError(f"level 4 without {why} was accepted")


def test_level4_is_private_and_never_a_practice_opponent():
    assert "opponents" in DECL["package"]["private_official"]           # opponents/sumatra.py never leaves the world
    assert 4 not in DECL["formats"]["match"]["levels"]                    # not a level a task offers
    assert set(DECL["devworld"]["opponents"]) <= {"none", "self", "practice_player"}   # practice_player: Sumatra since
    # 11-03 (practice_player/champion.py), its own copy of the bridge in its own container
    S = load_plugin(PLUGIN)
    g = type(S).build.__globals__
    assert g["SUMATRA_LEVEL"] == 4 and g["SUMATRA_LEVEL"] not in g["LEVELS"]


def test_bridge_sends_robot_control_as_it_is():
    """the bridge forwards Sumatra's RobotControl unchanged (the Engineer track's act is the SSL simulation protocol):
    it parses as one RobotControl of the low level, robots off the field left out (needs protobuf; skipped without)."""
    try:
        from google.protobuf import json_format  # noqa: F401
        from opponents import sumatra as SB
        _, RC, _, _, _ = SB._pb()
    except ImportError:
        print("skip: no SSL protobuf modules in this image")
        return
    import threading
    b = SB.Bridge.__new__(SB.Bridge)
    b.lock, b.n = threading.Lock(), dict(kicks=0)
    c3 = RC.RobotCommand(id=3, kick_speed=5.0, kick_angle=0.0, dribbler_speed=3.0)
    c3.move_command.local_velocity.forward, c3.move_command.local_velocity.left = 1.5, -0.5
    c4 = RC.RobotCommand(id=4, kick_speed=0.0)
    b.cmd = {3: c3, 4: c4}
    rc = b.robot_control(lambda rid: rid == 3)
    assert [x["id"] for x in rc["robot_commands"]] == [3], rc
    assert rc["robot_commands"][0]["move_command"]["local_velocity"]["forward"] == 1.5
    assert rc["robot_commands"][0]["dribbler_speed"] == 4092.6                  # 3 m/s of bar surface (TIGERs) -> rpm
    import lowlevel_api as LL
    assert LL.is_robot_control(rc)


def test_bridge_sends_the_game_events():
    """soccer_ssl-19: the Referee message to Sumatra carries the game events as the game controller sends them
    (GameEvent with type, created_timestamp on the packets' clock, by_team / by_bot), so Sumatra's
    BestGoalKickRaterCalc.waitTimeToNextValidGoal holds a goal shot for 2 s after its own non-stopping foul (§7); an
    event the proto does not take is left out (up to soccer_ssl-18 the bridge dropped them all). Needs protobuf."""
    try:
        from google.protobuf import json_format  # noqa: F401
        from opponents import sumatra as SB
        REF, _, _, _, _ = SB._pb()
    except ImportError:
        print("skip: no SSL protobuf modules in this image")
        return
    m = _match(4, "A")
    R = m.w.referee
    R.force("RUNNING")
    m.step()
    R.nonstop("BOT_KICKED_BALL_TOO_FAST", "yellow", ("yellow", 3))
    m.step()
    gc = m.gc.message(m.w)
    gc["game_events"] = gc["game_events"] + [{"type": "NOT_A_GC_EVENT", "created_timestamp": 1}]
    msg = REF.Referee()
    msg.ParseFromString(SB.referee_proto(gc))
    names = REF.Referee.DESCRIPTOR.fields_by_name["game_events"].message_type.enum_types_by_name["Type"]
    ev = [e for e in msg.game_events if names.values_by_number[e.type].name == "BOT_KICKED_BALL_TOO_FAST"]
    assert len(ev) == 1 and len(msg.game_events) == 1, msg.game_events
    assert ev[0].bot_kicked_ball_too_fast.by_bot == 3
    assert ev[0].created_timestamp == gc["game_events"][0]["created_timestamp"] + int(SB.T_OFFSET_S * 1e6)
    assert msg.packet_timestamp - ev[0].created_timestamp < 50_000                # 10-20 ms ago on the same clock
    import importlib.util                                    # the practice player's own copy of the bridge does the same
    spec = importlib.util.spec_from_file_location("champion_copy", os.path.join(SPORT, "practice_player", "champion.py"))
    CH = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(CH)
    assert CH.referee_proto(gc) == SB.referee_proto(gc)


def _match(level, seat):
    """a match of one seat (A: the platform's team is yellow; B: blue) against the platform's team at `level`: 1-3
    the scripted levels, 4 the practice player TIGERs Sumatra as the official one builds it (platform seat), Sumatra
    itself not started: its program runs in the platform seat's own process, so here its team sends nothing (as
    Sumatra, it never asks for a substitution: it has no team client). Outside the Sumatra image `available()` is
    stubbed for the build only."""
    S = load_plugin(PLUGIN)
    from opponents import sumatra as SB
    avail = SB.available
    SB.available = lambda: True
    try:
        return S.build(MatchConfig(sport="soccer_ssl", format="match", seats=(seat,), seed=1, level=level,
                                   platform_seat={"cpus": 8, "mode": "process"} if level == 4 else None))
    finally:
        SB.available = avail


def test_platform_team_gets_its_card_robot_back_at_every_level_in_either_colour():
    """soccer_ssl-17 (S11): when a yellow card expires the platform brings the robot back for both teams alike, as the
    league's simulation controller does: the scripted levels 1-3 and the practice player (level 4, TIGERs Sumatra),
    which have no robot handler, as yellow (seat A) and as blue (seat B). Up to soccer_ssl-14 nothing brought their
    robot back: every card the referee served cost them a robot for the rest of the match (a first fix covered
    Sumatra as yellow only)."""
    for level, seat in ((1, "A"), (2, "B"), (3, "A"), (4, "A"), (4, "B")):
        m = _match(level, seat)
        w, R = m.w, m.w.referee
        team = m.opp_team
        assert team == ("yellow" if seat == "A" else "blue")
        R.card(team, "yellow", reason="TEST", offender=(team, 5))
        assert w.execute(team, 5, "substitute", {"to": "off"})["status"] == "ok"   # (the referee's 10 s, shortened)
        R.yellow[team] = []                                  # the card expired
        R.card_t[team] = []
        w.ball.place(3.5 * R.sign(team), 1.0, 0.0215)       # play on in the half the platform's team attacks
        w.mj.mj_forward(w.model, w.data)
        R.force("RUNNING", ball=w.ball.pos)
        back = False
        for _ in range(600):                                 # 6 s of play
            m.step()
            if w.on_field[(team, 5)]:
                back = True
                break
        assert back, (level, seat, R.state, [e["type"] for e in R.events[-5:]])
        e = [e for e in R.events if e["type"] == "ROBOT_SUBSTITUTED_IN"][-1]
        assert e["team"] == team and e.get("by") == "platform", e
        assert R.count_on_field(team) + sum(R.in_goal_sub_area(r) for r in w.ids if r[0] == team and w.on_field[r]) \
            == R.allowed(team) == 11


def test_dribbler_speed_is_tigers_surface_speed():
    """Sumatra fills the protocol's dribbler_speed (rpm) with TIGERs' firmware unit, the bar's surface speed in m/s
    (KickerDribblerCommands; dribblerSpecs defaultSpeed 3.0): the bridge converts it to our 14 mm bar's rpm."""
    from opponents import sumatra as SB
    assert round(SB.dribbler_rpm(3.0)) == 4093
    assert SB.dribbler_rpm(0.0) == 0.0 and SB.dribbler_rpm(-1.0) == 0.0
    assert round(SB.dribbler_rpm(7.875)) == 10743 and SB.dribbler_rpm(20.0) == SB.RPM_MAX   # TIGERs' max; clipped


def _moduli_modules(xml_text):
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_text.split("?>", 1)[1] if xml_text.lstrip().startswith("<?xml") else xml_text)
    out = {}
    for m in root.iter("module"):
        impl = m.findtext("implementation")
        props = {c.tag: (c.text or "").strip() for c in (m.find("properties") or [])}
        out[m.get("id")] = (impl.strip() if impl else None, props)
    return out


def test_sumatra_vision_filter_runs_threaded_as_in_the_league():
    """soccer_ssl-19 (KEEPER, 11-22): both bridges (the level-4 opponent and the champion practice player) start Sumatra
    with its vision filter as TIGERs run it in the league's simulated tournaments (config/moduli/
    simulation_protocol.xml: VisionFilterImpl without properties, i.e. useThreads=true: its own processor thread and
    one world frame every 12.5 ms). With useThreads=false (up to here) Sumatra made a world frame per camera packet,
    four in a burst every 15 ms, and its simulated bots read half-rebuilt match commands (one-frame dribbler-off
    commands) so often that its keeper stood 4 s with the ball (KEEPER_HELD_BALL 3-23 a game against walls).
    Control: the rest of the league's simulation path is kept (SSLVisionCam, SumatraSimBotManager,
    SimulationControlModule, SIMULATOR environment); in the Sumatra image also against its simulation_protocol.xml."""
    from opponents import sumatra as SB
    from practice_player import champion as CH
    for name, xml in (("opponents/sumatra.py", SB.MODULI), ("practice_player/champion.py", CH.MODULI)):
        mods = _moduli_modules(xml)
        impl, props = mods["edu.tigers.sumatra.vision.AVisionFilter"]
        assert impl == "edu.tigers.sumatra.vision.VisionFilterImpl", (name, impl)
        assert props.get("useThreads", "true").lower() != "false", (name, props)
        # control: the league's simulation path is unchanged
        assert mods["edu.tigers.sumatra.botmanager.BotManager"][0] == "edu.tigers.sumatra.botmanager.sim.SumatraSimBotManager"
        assert "edu.tigers.sumatra.simulation.SimulationControlModule" in mods
        assert mods["edu.tigers.sumatra.cam.ACam"][0] == "edu.tigers.sumatra.cam.SSLVisionCam"
        assert "<environment>SIMULATOR</environment>" in xml
    ref = os.path.join(SB.SUMATRA_HOME, "config", "moduli", "simulation_protocol.xml")
    if os.path.isfile(ref):                             # the image: TIGERs' own league configuration
        league = _moduli_modules(open(ref).read())["edu.tigers.sumatra.vision.AVisionFilter"]
        assert league[1].get("useThreads", "true").lower() != "false", league
        assert _moduli_modules(SB.MODULI)["edu.tigers.sumatra.vision.AVisionFilter"][1] == league[1]


def _fake_sumatra_home(root):
    """a minimal Sumatra config tree (the shipped botParamsDatabase.json selection and the entries config_dir reads, a
    geom.xml with its BallParameters block) for running config_dir outside the Sumatra image."""
    import json
    cfg = os.path.join(root, "config")
    os.makedirs(os.path.join(cfg, "moduli"))
    lim = lambda v, a, b: {"velMax": v, "accMax": a, "brkMax": b, "velMaxW": 20.0, "accMaxW": 50.0}  # noqa: E731
    db = {"selectedParams": {"TIGER_V2020": "TIGERs v2020", "OPPONENT": "ZJUNlict", "SIMULATION_YELLOW": "Simulation",
                             "SIMULATION_BLUE": "Simulation"},
          "entries": {"TIGERs v2020": {"movementLimits": lim(3.0, 2.5, 5.0)},
                      "Simulation": {"movementLimits": lim(3.0, 3.0, 6.0)},
                      "ZJUNlict": {"movementLimits": lim(3.0, 3.5, 6.0)},
                      "Unknown": {"movementLimits": lim(3.0, 3.0, 3.0),
                                  "dribblerSpecs": {"defaultSpeed": 3.0, "defaultForce": 3.0}}}}
    with open(os.path.join(cfg, "botParamsDatabase.json"), "w") as f:
        json.dump(db, f)
    with open(os.path.join(cfg, "geom.xml"), "w") as f:
        f.write("<geom>\n    <BallParameters>\n    </BallParameters>\n</geom>\n")
    return root


def test_sumatra_models_the_other_team_with_our_robot():
    """soccer_ssl-19 (PENALTY, 11-22): Sumatra predicts the other team's robots with the OPPONENT label of its robot
    database (AngleRangeRater / MovingObstacleGen: how far a keeper reaches before the shot arrives). In real matches
    TIGERs set it to the opponent team's entry (BotParamsManager autoSetOpponent); in a simulation it stayed at the
    shipped selection ZJUNlict (3.5 m/s^2; the rater brakes at accMax too) while our robots accelerate at 4.7 and brake
    at 5.9: Sumatra shot early from 4-5 m at gaps our keepers still closed (0 of 19 penalty kicks against our keepers).
    Both bridges now select an entry with our robot's limits for OPPONENT; their own robots keep the 'tigers' model.
    Control: the 'shipped' choice leaves the shipped selection; the Simulation entry (own robots) is the same in both."""
    import json
    import shutil
    import tempfile
    from opponents import sumatra as SB
    from practice_player import champion as CH
    homes = [None]
    if os.path.isfile(os.path.join(SB.SUMATRA_HOME, "config", "botParamsDatabase.json")):
        homes.append(SB.SUMATRA_HOME)                   # the image: Sumatra's own shipped database
    for mod in (SB, CH):
        assert mod.OPP_PARAMS_DEFAULT == "ours", mod.__name__
        for home in homes:
            tmp = tempfile.mkdtemp(prefix="sb-opp-")
            keep = mod.SUMATRA_HOME
            try:
                mod.SUMATRA_HOME = home or _fake_sumatra_home(os.path.join(tmp, "home"))
                ports = {"vision": 1, "referee": 2, "team": 3, "control": 4}
                got = {}
                for opp in ("ours", "shipped"):
                    d = mod.config_dir(os.path.join(tmp, opp), "yellow", ports, opp_params=opp)
                    got[opp] = json.load(open(os.path.join(d, "config", "botParamsDatabase.json")))
                ours, shipped = got["ours"], got["shipped"]
                sel = ours["selectedParams"]["OPPONENT"]
                ml = ours["entries"][sel]["movementLimits"]
                assert sel == mod.OPP_ENTRY, (mod.__name__, sel)
                assert (ml["velMax"], ml["accMax"], ml["brkMax"]) == (3.0, 4.7, 5.9), ml
                assert ml == mod.BOT_PARAMS["movementLimits"]
                assert ours["entries"][sel]["dimensions"] == mod.BOT_PARAMS["dimensions"]
                # control: the shipped choice keeps TIGERs' selection; own robots keep their model either way
                assert shipped["selectedParams"]["OPPONENT"] == "ZJUNlict"
                assert mod.OPP_ENTRY not in shipped["entries"]
                assert ours["entries"]["Simulation"] == shipped["entries"]["Simulation"]
                assert ours["entries"]["Simulation"]["movementLimits"]["accMax"] == 2.5   # 'tigers' (TIGERs v2020)
            finally:
                mod.SUMATRA_HOME = keep
                shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
