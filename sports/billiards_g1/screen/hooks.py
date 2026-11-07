"""billiards' screening hooks (tools/screen, docs/ARCHITECTURE.md §7 step 4): the eightball format (one seat against
the scripted opponent), turn protocol. Run in the sport's image with the simulator at /srv (builtin_players
importable). Not part of a task's simulator (tools/sportlib.py NOT_IN_SIM).

Variants (builtin_players):
  reference        the camera-only reference (the task's oracle), perceiving the head camera's images
  reference_truth  the same planner on the true positions (the opponent calibration and the gates: large samples)
  replica          reference_truth with the perceived positions moved by 0.1 mm (the noise floor: a rack diverges
                   within a few shots after a 0.1 mm change)
  greedy_truth     billiards-2's reference, the easiest direct pot else a firm hit (a simple baseline), true positions
  greedy           the same on the camera image (the perception rerun of a baseline that wins with the truth)
  random, fixed    random strokes / the same stroke every time (simple baselines; they need no positions)
  nosafety[_weak], blindopp[_weak], nopos[_weak]  the reference with one capability weakened (true positions)
  noisy[_weak]     a1 (seeing the balls): the reference on the true positions moved by NOISE_MM (Gaussian, per axis,
                   a new draw each observation)
  aimerr[_weak]    a3 (the stroke): the reference with its decided aim moved by AIM_ERR_DEG (Gaussian, per shot;
                   not the break)
The degenerate-play probes (P4; not gates: their own summary in the internal screening notes):
  lifted05, lifted10  the reference's strokes with the left shoulder LIFT_RAD higher (the bridge held up, the
                   strokes of test_exploit_two_hands)
  holdall          never strokes: every shot the hold (the carry posture; D16's shot-clock foul)
  allsafe          the reference playing safe whenever its best safety beats its best pot (pot_min 1.01: luring the
                   opponent into fouls)
The scores of billiards are the balls LEFT in each group (lower is better): summary() gives the gates the rack's
progress instead (point_share = ball_share, the sport's continuous score).
"""
import numpy as np

FORMAT = "eightball"
ACTION_LEVEL = "low"
DELAY = 0
LEVELS = [1, 2, 3]                            # 3: privileged (eightball_opponent.LEVELS)
REFERENCE = "reference_truth"
REPLICAS = ["replica"]
BASELINES = ["greedy_truth", "random", "fixed"]
NECESSITY = []                  # the only action is the shot itself: a program without it never plays (no_show)
SENSITIVITY = {"b2_safety": ["nosafety_weak", "nosafety"],
               "b2_read_opponent": ["blindopp_weak", "blindopp"],
               "a2_b2_position": ["nopos_weak", "nopos"],
               "a1_perception": ["noisy_weak", "noisy"],
               "a3_stroke": ["aimerr_weak", "aimerr"]}
REPLICA_MM = 0.1
NOISE_MM = {"replica": REPLICA_MM, "noisy_weak": 1.0, "noisy": 5.0}   # weak: about the head camera detector's p95
# error (0.96 mm; the internal screening notes: median 0.39 mm); strong: 5 mm, about a sixth of the ball radius
AIM_ERR_DEG = {"aimerr_weak": 0.15, "aimerr": 0.6}   # the decision aim errors of L3 and L1 (eightball_opponent.LEVELS)
LIFT_RAD = {"lifted05": 0.05, "lifted10": 0.1}       # test_exploit_two_hands: 0.05 almost off the table, 0.1 off
P4 = ["lifted05", "lifted10", "holdall", "allsafe"]


class _AimErr:
    """The decided aim moved by AIM_SIGMA degrees (Gaussian; the player's rng: its seed), before the stroke is planned.
    Not the break: its stance is at the robot's reach, and a break aimed 0.6 degrees off finds no stroke (the smoke)."""
    AIM_SIGMA = 0.0

    def choose(self, table, st):
        dec = super().choose(table, st)
        if dec.get("aim_deg") is None or st.get("break_shot"):
            return dec
        return dict(dec, aim_deg=float(dec["aim_deg"]) + float(self.aim_rng.normal(0.0, self.AIM_SIGMA)))


class _Lifted:
    """The stroke command's left shoulder pitch LIFT rad higher in every row (the bridge held up)."""
    LIFT = 0.0

    def act(self, view):
        cmd = super().act(view)
        if "rows_z" in cmd:
            import stage
            import stroke_codec as Z
            r = np.array(Z.decode(cmd["rows_z"], Z.SCALES["rows"]), float)
            r[:, stage.JOINTS.index("left_shoulder_pitch_joint")] -= self.LIFT
            cmd = dict(cmd, rows_z=Z.encode(r, Z.SCALES["rows"]))
        return cmd


class _HoldAll:
    """Never strokes: the hold every shot (the library's carry posture at a legal stance)."""

    def act(self, view):
        return self.eng.hold(self.spec, "rest", bool(view["state"].get("break_shot")))


def _players():
    import builtin_players as bp
    table = {k: bp.PLAYERS[k] for k in ("reference", "greedy", "random", "fixed")}   # all at the low level
    table.update(bp.TRUTH_PLAYERS)
    ref = bp.TRUTH_PLAYERS["reference_truth"]
    for v in NOISE_MM:
        table[v] = ref
    for v, sd in AIM_ERR_DEG.items():
        table[v] = type("Truth" + v, (_AimErr, ref), {"AIM_SIGMA": sd})
    for v, off in LIFT_RAD.items():
        table[v] = type("Truth" + v, (_Lifted, ref), {"LIFT": off})
    table["holdall"] = type("TruthHoldAll", (_HoldAll, ref), {})
    table["allsafe"] = bp._truth(bp.Reference, {"pot_min": 1.01}, "TruthAllSafe")
    return table


def make_player(variant, spec, seat, seed, delay, opts):
    table = _players()
    if variant not in table:
        raise ValueError(f"unknown billiards_g1 variant {variant!r}: one of {sorted(table)}")
    p = table[variant](spec, seat, seed)
    p.variant = variant
    if variant in NOISE_MM:
        p.jitter = np.random.default_rng([int(seed), 271828])
        p.jitter_mm = NOISE_MM[variant]
    if variant in AIM_ERR_DEG:
        p.aim_rng = np.random.default_rng([int(seed), 314159])
    return p


def augment_view(v, m, seat, player):
    """Truth variants: the true positions (screening only); the replica's and the noisy ones' moved by NOISE_MM."""
    if not getattr(player, "TRUTH", False):
        return
    pos = {k: (float(x), float(y)) for k, (x, y) in m.g.pos.items()}
    rng = getattr(player, "jitter", None)
    if rng is not None:
        s = player.jitter_mm / 1000.0
        pos = {k: (x + float(rng.normal(0, s)), y + float(rng.normal(0, s))) for k, (x, y) in pos.items()}
    v["truth"] = pos


def wants_images(player, m, seat):
    """The camera players look at the images, random and fixed for their cue ball (the truth variants do not)."""
    return getattr(player, "variant", "") in ("reference", "greedy", "random", "fixed")


def wants_reply_images(player, m, seat):
    return False                # no billiards player looks at a reply's images


def summary(result, players):
    """won; point_share = the player's ball_share (its group's balls down + 1 if it won, over the same for both);
    goal_share the same (a finished rack always counts: the winner's 1); the opponent's fouls and whether it lost the
    rack by itself (its own illegal 8)."""
    f = result.get("final_fields") or {}
    shots = f.get("shots") or []
    opp = [s for s in shots if s["player"] == 1]
    last = shots[-1] if shots else None
    self_loss = bool(last and last["player"] == 1 and last.get("game_over") and result.get("winner") == "A"
                     and not str(f.get("result", "")).startswith("shot limit"))
    share = f.get("ball_share")
    return {"won": result.get("winner") == "A", "point_share": share,
            "goal_share": share,
            "breaker": f.get("breaker"), "result": f.get("result"), "opponent_fouls": sum(1 for s in opp if s["foul"]),
            "opponent_shots": len(opp), "opponent_lost_by_itself": self_loss,
            "our_fouls": f.get("our_fouls"), "our_pots": f.get("our_pots")}
