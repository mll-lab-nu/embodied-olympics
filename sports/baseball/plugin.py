"""baseball: robot baseball by Unitree G1 humanoids, real time. The four groups of contract ② (core/sport.py):
  world        world.py: nine G1s (robots.py: five defence robots, four offence slots; their control g1team.py), the
               bat, the gloves (hands.py), the ball (ball.py) in MuJoCo on a field scaled to the G1 (field.py, scene.py)
  actions      low: open robot control (sport.toml [modes.low] official = "open", the user's decision of 2026-10-18):
               the arbiter's commands and joints (lowcmd.py) for robots on the library's OpenArbiter (the player's
               gains and feed-forward torques; no walking policy: g1team.OwnLegs), no skill; the skill in the
               loop (inloop_layer: the pitches and swings by the player's own pitch.py) only as a diagnostic, not
               wired; high: the skills (skills.py), lowered to the arbiter's commands
  referee      referee.py turns each pitch and its play into the rules engine's events; rules.py (Little League
               Majors over OBR 2026) decides: the count, the outs, the runners, the runs, the game; match.py runs the
               stages (placing, the pitch, the play, the reviews between half-innings)
  observation  the referee's information and the seat's own robots (match.observe); each own robot's head camera
"""
from __future__ import annotations

import os


import lowcmd
from core.spec import load
from core.sport import LowLayer, Refused, check_command
import robots as R
from match import LINEUP, Baseball
from renderers.base import Scene
from scene import LOOK_KEYS, players_xml, scene_assets, scene_xml
from skill_api import CONTRACTS
from world import DT

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = load(HERE)
PLAYERS_LOOK = {k: v for k, v in ((DECL.get("observation") or {}).get("camera_lod") or {}).items()
                if k in LOOK_KEYS}                       # the players' scene's own choices (scene.players_xml)
LOD_MESHES = (os.path.join(HERE, DECL["observation"]["camera_lod"]["meshes"])  # camera_lod's meshes (merge reads them)
              if ((DECL.get("observation") or {}).get("camera_lod") or {}).get("meshes") else None)
REVISION = DECL["sport"]["revision"]
PITCH_ON = ("ready", "pitch")           # the stages of a pitch: the pitcher set with the ball, the ball on its way
SKILL_ROBOT = {"pitch": "pitcher", "swing": "batter"}   # "batter": the lineup member at the plate
PP_TRUTH = bool(((DECL.get("devworld") or {}).get("practice_player") or {}).get("truth_state"))
PP_MODES = ("strong", "l1")             # the practice player's modes (scene practice_player; practice_player/partner.py)


class HighLayer(LowLayer):
    """The high level: the skills' acts (skills.py), each lowered to the low level's commands at the step boundary
    (the glove's and scoop's IK runs in the world: fielding.Reacher)."""
    level = "high"

    def __init__(self):
        super().__init__(None)

    def schema(self, match, seat):
        import skills                                   # the platform's skills (private_official, [package])
        return skills.schema(match.entities(seat))

    def parse(self, seat, body, match, ctx):
        return check_command(self.schema(match, seat), body)

    def lower(self, seat, cmd, prepared, match):
        import skills
        return skills.lower(match, match.side_of_seat(seat), cmd, prepared)


class BaseballSport:
    name, protocol, revision, source_dirs = "baseball", "realtime", REVISION, [HERE]
    workers = ("render",)

    def build(self, cfg):
        m = Baseball(cfg)
        if (cfg.params or {}).get("practice"):          # a practice world (devworld.py): its pitching machine
            import devworld
            devworld.install(m)
            pp_truth(m)
        return m

    # the practice world's hooks (core/practice.py; devworld.py, sport.toml [devworld])
    def practice_config(self, cfg, seat, opponent, seed, scene, first=None):
        """devworld.config; scene {"practice_player": "strong" | "l1"} (opponent practice_player only) picks the
        practice player's mode (default strong), which its /spec names (spec: practice_player.mode)."""
        import devworld
        scene = dict(scene or {})
        mode = scene.pop("practice_player", None)
        if mode is not None and (opponent != devworld.PP or mode not in PP_MODES):
            raise Refused('scene practice_player: "strong" (the default) or "l1", with opponent practice_player only')
        if first is not None:
            scene["first"] = first
        cfg_p = devworld.config(cfg, seat, opponent, seed, scene)
        if opponent == devworld.PP:
            cfg_p.params["practice"]["mode"] = mode or "strong"
        return cfg_p

    def practice_seats(self, cfg_p, seat):
        import devworld
        return devworld.seats(cfg_p, seat)

    def practice_scene(self, m, seat, scene):
        """/new's scene ({first}) is applied by practice_config (who bats first is fixed at construction)."""

    def practice_set(self, m, seat, body):
        """/set: a situation and / or the pitching machine (devworld.py)."""
        import devworld
        m._mut = getattr(m, "_mut", 0) + 1                 # observe's cache (match.py observe)
        return devworld.set_(m, seat, body if isinstance(body, dict) else {})

    def practice_truth(self, m, seat):
        """Package 1 (practice only): the practice world's ground truth (devworld.truth)."""
        import devworld
        return devworld.truth(m, seat)

    def action_layer(self, level):
        return HighLayer() if level == "high" else lowcmd.PlanLayer()    # fw-v1: the skill in the loop not wired

    def platform_program(self, side, cfg):
        """Core 0.5.6 (core/platform_seat.py): the official opponent's program as a platform seat (scripted.Program:
        its team on its copy of the match), built in the platform seat's process."""
        import scripted
        return scripted.Program(side, cfg)

    def worker_init(self, kind, seat, cfg):
        return None

    def worker_call(self, obj, kind, job):
        return {}

    def scene(self, cfg):
        """The players' images' scene: the match's scene with sport.toml [observation.camera_lod]'s drawing-only
        choices (scene.players_xml; none: the match's scene as it is)."""
        xml = players_xml(PLAYERS_LOOK, LOD_MESHES)
        return Scene(xml=xml, assets=scene_assets(xml))   # the meshes by name: [observation.camera_lod] replaces them

    def full_scene(self, cfg):
        """The match's scene with all its looks: the spectators' video (Sport.spectator_scene, core 0.2.28) while the
        players' images are simplified (PLAYERS_LOOK)."""
        xml = scene_xml()
        return Scene(xml=xml, assets=scene_assets(xml))

    def spec(self, cfg, seat, match):
        import field as F                               # bases: their centres (m, to the mm as [spec] field states them)
        bases = {n: [round(v, 3) for v in F.base_xy(b)] for b, n in ((1, "first"), (2, "second"), (3, "third"))}
        pr = (cfg.params or {}).get("practice") or {}
        mine = {"practice_player": {"mode": pr.get("mode") or "strong"}} \
            if pr.get("opponent") == "practice_player" and seat == pr.get("other") else {}   # the practice player only
        if cfg.action_level == "high":
            return {"skill_contract": {k: CONTRACTS[k].describe() for k in DECL["modes"]["high"]["skills"]},
                    "bases": bases, **mine}
        out = {"skill_contract": skill_spec()["skill_contract"], "bases": bases, **mine}
        lo = DECL["modes"]["low"]
        out["toolkit"] = {"manifest": lo["toolkit_path"], "practice_requests": lo["cases"]["practice_path"],
                          "tools": lo["tools"], "forbidden": lo["forbidden"]}
        mine = list(match.on_field(match.side_of_seat(seat)).values()) if getattr(match, "open", False) else []
        arb = match.W.team.arbs[mine[0]] if mine else None
        if hasattr(arb, "spec"):                        # open robot control (OpenArbiter): the interface's numbers
            out["open_control"] = {
                **arb.spec(), "action": "joints: " + lowcmd.JOINTS_DOC,
                "observation": "observation robots[R] also has targets (the 29 in force), owners (legs / waist / arms: "
                               "walk = the walker, plan = yours, hold = the body holds them), walker (name, active: it "
                               "has the legs, targets: its latest 12 leg targets, computed in the shadow while you "
                               "have the legs) and saturated (the joints whose targets were saturated this step)",
                "placing": PLACING,
                "stances": {name: {"legs_q": R.STANDS[name]["legs"], "legs_kp": R.HOLD_KP[:12].tolist(),
                                   "legs_kd": R.HOLD_KD[:12].tolist(),
                                   "legs_tau": list(R.stance_torques(name, tuple(R.placed_pose(i))))}
                            for name, i in (("batter", R.BATTER), ("pitcher", R.PITCHER), ("catcher", R.CATCHER))},
                "walker_usage": "whether you used the walking policy for the legs is recorded per side and role (the "
                                "match record, final.json walker_usage); it is not scored",
                "skills": "none: no pitch, swing, throw or reach (the platform's IK); the walker is an optional "
                          "service; the hand's own actuators: open (the hand lets the ball go) and drop_bat"}
        return out

    def players(self):
        import builtin_players as BP
        return {"reference": BP.Reference, "random": BP.Random, "skill_reference": BP.SkillReference,
                "open_reference": BP.OpenReference}


def pp_truth(m) -> None:
    """sport.toml [devworld.practice_player] truth_state: in a practice world with opponent practice_player, the
    practice player's seat (never the practising seat; never in a match) also observes game.practice_truth: the
    ball's position (m), velocity (m/s) and holder (its side and entity, or None). Its mode strong reads it."""
    pr = (m.cfg.params or {}).get("practice") or {}
    if not PP_TRUTH or pr.get("opponent") != "practice_player" or not pr.get("other"):
        return
    seat, observe = pr["other"], m.observe

    def observed(s, query=None):
        out = observe(s, query)
        if s == seat:
            W, h = m.W, m.W.hands.holder
            held = None if h is None else {"side": m.fielding() if h[0] in R.DEFENCE else m.batting(),
                                           "entity": m.entity_of(h[0])}
            out["game"] = {**out["game"], "practice_truth": {      # (inside game: [observation] fields)
                "ball": {"pos": [round(float(x), 4) for x in W.ball_pos()],
                         "vel": [round(float(x), 4) for x in W.ball_vel()], "held_by": held}}}
        return out
    m.observe = observed


PLACING = ("at every pitch your batter (in the box with the bat), pitcher (behind the rubber at the set position, the "
           "ball in its hand) and catcher (crouched: crouch_low) are placed in their stance (stances: legs_q) with their "
           "legs yours (owners legs = plan): held at the stance's joint targets with the platform's stance gains and the stance's "
           "static leg torques fed forward (legs_kp, legs_kd, legs_tau: robot_model.static_leg_torques; observation "
           "robots[R] gains and tau_ff show the command in force), so they stand still until your own command "
           "replaces it; your other robots (the fielders, the runners) are placed in the body's stance with their "
           "legs yours, held where they stand the same way; every robot's waist and arms are held by the body at its role's "
           "ready pose (the pitcher's set position, the catcher's ready arms) until you command them")

if PLAYERS_LOOK:                                # the players' scene simplified: the spectators' video keeps the full looks
    BaseballSport.spectator_scene = BaseballSport.full_scene
SPORT = BaseballSport()


def skill_spec() -> dict:
    """The `spec` every call of the player's pitch and swing gets, in the API test (lowlevel/evaluator.py) and in the
    match (the skill in the loop, which adds `timing`): the rule constants (sport.toml [spec]), the skill contract
    and the toolkit's manifest."""
    lo = DECL["modes"]["low"]
    return {**DECL["spec"], "toolkit": lo["toolkit_path"],
            "skill_contract": {**{k: CONTRACTS[k].describe(lo["deliverable"]) for k in lo["implements"]},
                               "practice_requests": lo["cases"]["practice_path"]}}


def skill_state(seat, match, cmd=None) -> dict:
    """A call's `state`, as in the API test: its robot's observed state (the pitcher's for pitch, the batter's for
    swing; the seat's first robot when that one is not its) with t (s) and k (the control step a plan's k0 counts in)."""
    side = match.side_of_seat(seat)
    mine = match.on_field(side)
    role = SKILL_ROBOT.get((cmd or {}).get("type"))
    i = R.PITCHER if role == "pitcher" and side == match.fielding() else \
        match.batter_slot() if role == "batter" and side == match.batting() else None
    i = i if i is not None else next(iter(mine.values()))
    return match.W.robot_state(i) | {"t": round(match.k * DT, 3), "k": int(match.k)}


def raw_allowed(seat, match, cmd) -> bool:
    """While a pitch is on, the pitcher and the batter move only by the player's pitch and swing (their low-level
    commands are refused); the other robots, and every robot between pitches, take them."""
    if match.stage not in PITCH_ON:
        return True
    batter = match.game.batter
    held = {"pitcher"} | ({LINEUP[batter]} if batter is not None else set())
    return not any(c.get("entity") in held for c in (cmd["cmds"] if cmd["type"] == "batch" else [cmd]))


_INLOOP: dict = {}


def inloop_layer():
    """The skill in the loop, a diagnostic (not wired into action_layer since open robot control, fw-v1): the low level
    with pitch and swing lowered by the player's own /app/output/skill/pitch.py (framework/skilleval/inloop.py,
    sport.toml [modes.low.inloop]) when the environment names a seat's skill (RCB_SKILL_INLOOP_<seat>: a skill
    container's socket, or a directory; RCB_SKILL_INLOOP_LOG, RCB_SKILL_INLOOP_TIMING), else None. One layer per
    process."""
    if "layer" not in _INLOOP:
        from skilleval.inloop import layer_from_env
        _INLOOP["layer"] = layer_from_env(lowcmd.PlanLayer(), CONTRACTS, DECL, spec=skill_spec, control_dt=DT,
                                          raw_allowed=raw_allowed, state_of=skill_state)
    return _INLOOP["layer"]
