"""Screening hooks of flag football (tools/screen/README.md): the reference variants against the scripted levels.

Variants: reference (camera-only, Athlete), truth (the same decisions on the true state), joint_reference (camera-only,
Engineer: joint rows), joint_truth (the Engineer reference on the true state), stand (does nothing), the playbook's
levels as players on the true state (pb1, pb2, pb3: the scripted levels' decisions without the camera model).
"""
from __future__ import annotations

FORMAT = "match"
ACTION_LEVEL = "high"
DELAY = 0
LEVELS = [1, 2, 3]
REFERENCE = "truth"
REPLICAS = []
BASELINES = ["stand"]
NECESSITY = []
SENSITIVITY = {}
TRUTH = ("truth", "joint_truth", "joint_truth_extrap", "pb1", "pb2", "pb3")


def make_player(variant, spec, seat, seed, delay, opts):
    import builtin_players as bp
    if variant == "reference":
        return bp.Reference(spec, seat, seed)
    if variant == "truth":
        return bp.TruthReference(spec, seat, seed)
    if variant == "joint_reference":
        return bp.JointReference(spec, seat, seed)
    if variant == "joint_truth":
        return bp.JointTruthReference(spec, seat, seed)
    if "@" in variant:                    # screening experiments: joint_truth@JOINT_VMAX=1.6,PLAN_N=4 (class attributes)
        base, _, kv = variant.partition("@")
        cls = bp.JointTruthReference if base == "joint_truth" else bp.JointReference
        attrs = {}
        for item in kv.split(","):
            k_, _, v_ = item.partition("=")
            try:
                attrs[k_] = tuple(float(x) for x in v_.split("/")) if "/" in v_ else float(v_)
            except ValueError:            # a word (e.g. DEF_COVER=zone)
                attrs[k_] = v_
        return type(cls.__name__ + "X", (cls,), attrs)(spec, seat, seed)
    if variant in ("joint_truth_extrap", "joint_reference_extrap"):   # the skill plan's extrapolation, no simulator
        cls = bp.JointTruthReference if variant.startswith("joint_truth") else bp.JointReference
        cls = type(cls.__name__ + "Extrap", (cls,), {"MODEL_PREDICT": False})
        return cls(spec, seat, seed)
    if variant == "stand":
        return bp.Stand(spec, seat, seed)
    if variant in ("pb1", "pb2", "pb3"):
        p = bp.TruthReference(spec, seat, seed)
        import af_playbook as PB
        p.pb = PB.Playbook(seat[0], int(variant[2]))
        return p
    raise ValueError(f"unknown variant {variant!r}")


def augment_view(view, m, seat, player):
    """The truth variants: the true state in the seat's frame (screening only)."""
    import builtin_players as bp
    if isinstance(player, bp.TruthReference):
        view["state"]["truth"] = m.w.truth_full(seat[0])


def wants_images(player, m, seat):
    import builtin_players as bp
    return not isinstance(player, bp.TruthReference) and not isinstance(player, bp.Stand)


def summary(result, players):
    """won, scores (seat A's team against the other), point share, and the playability counters of seat A's team:
    completions of passes, falls per robot-minute of play (report: [count, of])."""
    ff = result.get("final_fields") or {}
    sc = ff.get("score") or {}
    us, them = sc.get("A", 0), sc.get("B", 0)
    summ = ff.get("summary") or {}
    ts = (summ.get("team_stats") or {}).get("A") or {}
    stats = summ.get("stats") or {}
    falls = sum(int((v or {}).get("falls", 0)) for r, v in stats.items() if r.startswith("A"))
    pulls = sum(int((v or {}).get("flag_pulls", 0)) for r, v in stats.items() if r.startswith("A"))
    robot_min = round(5 * int(result.get("k") or 0) * 0.02 / 60.0, 1)
    report = {"completions": [int(ts.get("completions", 0)), int(ts.get("passes", 0))],
              "touchdowns": [int(ts.get("touchdowns", 0)), int(ts.get("plays", 0))],
              "falls (per robot-minute)": [falls, robot_min], "flag pulls": [pulls, int(ts.get("plays", 0))]}
    return {"won": us > them, "scores": [us, them], "point_share": (us / (us + them)) if us + them else 0.5,
            "team_stats": summ.get("team_stats"), "report": report}
