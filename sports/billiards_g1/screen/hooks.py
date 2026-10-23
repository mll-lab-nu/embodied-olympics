"""billiards' screening hooks (tools/screen, docs/construction_zh.md step 4): the eightball format (one seat against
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
The scores of billiards are the balls LEFT in each group (lower is better): summary() gives the gates the rack's
progress instead (point_share = ball_share, the sport's continuous score).
"""
import numpy as np

FORMAT = "eightball"
ACTION_LEVEL = "low"
DELAY = 0
LEVELS = [1, 2, 3, 4]                         # 4: the BOSS (eightball.LEVELS)
REFERENCE = "reference_truth"
REPLICAS = ["replica"]
BASELINES = ["greedy_truth", "random", "fixed"]
NECESSITY = []                  # the only action is the shot itself: a program without it never plays (no_show)
SENSITIVITY = {"b2_safety": ["nosafety_weak", "nosafety"],
               "b2_read_opponent": ["blindopp_weak", "blindopp"],
               "a2_b2_position": ["nopos_weak", "nopos"]}
REPLICA_MM = 0.1


def _players():
    import builtin_players as bp
    table = {k: bp.PLAYERS[k] for k in ("reference", "greedy", "random", "fixed")}   # all at the low level
    table.update(bp.TRUTH_PLAYERS)
    table["replica"] = bp.TRUTH_PLAYERS["reference_truth"]
    return table


def make_player(variant, spec, seat, seed, delay, opts):
    table = _players()
    if variant not in table:
        raise ValueError(f"unknown billiards_g1 variant {variant!r}: one of {sorted(table)}")
    p = table[variant](spec, seat, seed)
    p.variant = variant
    if variant == "replica":
        p.jitter = np.random.default_rng([int(seed), 271828])
    return p


def augment_view(v, m, seat, player):
    """Truth variants: the true positions (screening only); the replica's moved by REPLICA_MM."""
    if not getattr(player, "TRUTH", False):
        return
    pos = {k: (float(x), float(y)) for k, (x, y) in m.g.pos.items()}
    rng = getattr(player, "jitter", None)
    if rng is not None:
        s = REPLICA_MM / 1000.0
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
