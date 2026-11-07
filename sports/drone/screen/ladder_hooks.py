"""LEVELS (11-06): the ladder check of format match's opponent levels L1 < L2 < L3 (sport.toml [formats.match],
opponent_pilot.PEER) with tools/screen/play.py, at the LOW level (acro, the Engineer track), `--every 1`. Every
variant of pptrain_hooks.py (racer, pp_strong, reference, reference_truth, hover, l3rl) plus the official levels flown
as seat A, so that two levels meet head to head in format match: one of them is the platform's own opponent
(opponent_pilot.PeerPilot, --level), the other a seat copy of a level:

  peer1, peer2     opponent_pilot's peer pilot of level 1 / 2 (the camera + IMU reference at the level's pace, top
                   speed and start delay, its courteous traffic rule, L2 with the true course of the circuit flown:
                   --opt circuit=C) as seat A: a decision every 3 control steps (opponent_pilot.PEER_EVERY)
  l3rl             (pptrain_hooks) the official L3's policy as a seat, in its trained protocol (effect 3 steps later;
                   the platform's L3 acts about 1 step after its state: the seat copy is a little slower)

Options (world settings for the head-to-head games; never used by a task):
  --opt course=C   the platform opponent of --level flies circuit C (plugin.MATCH_COURSE; its true course too)
  --opt flip=1     heat 1 starts with the opponent in the left slot (race.heat_slots: heat 2 swapped, later heats
                   by the seeded lot, as in every match)

    python3 play.py --hooks ladder_hooks.py --every 1 --format match --level 2 --variant peer1 --opt circuit=3 ...
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

import builtin_players as bp  # noqa: E402
import opponent_pilot as OP  # noqa: E402
import race as R  # noqa: E402


def _pp():
    if "drone_pptrain_hooks" not in sys.modules:
        sp = importlib.util.spec_from_file_location("drone_pptrain_hooks", os.path.join(HERE, "pptrain_hooks.py"))
        mod = importlib.util.module_from_spec(sp)
        sys.modules["drone_pptrain_hooks"] = mod
        sp.loader.exec_module(mod)
    return sys.modules["drone_pptrain_hooks"]


PP = _pp()
FORMAT = "match"
ACTION_LEVEL = "low"
LEVELS = [1, 2, 3]
VARIANTS = PP.VARIANTS + ["peer1", "peer2"]


def peer_seat(spec, seat, seed, level, circuit):
    """opponent_pilot._peer_player's pilot of `level` for `seat` (the same class body; the platform's is built for
    seat race.OPP)."""
    lv = dict(OP.PEER[int(level)])
    truth = OP.course_truth(int(seed), int(circuit)) if lv.get("true_course") else None

    class PeerReference(bp.OpenReference):
        def act(self, view):
            st = view["state"]
            if st.get("heat") != self.heat and "robot" in st:
                super().act({"state": {**st, "time_s": -1.0}})
                self.pilot.plan.A_LAT = bp.Planner.A_LAT * lv["pace"] ** 2
                self.pilot.plan.V_GATE = bp.Planner.V_GATE * lv["pace"]
                self.pilot.plan.vmax = self.pilot.vmax = lv["vmax"]
                self.go_t = max(self.go_t, lv["give_s"])
                self.next_t = 0.0
                if self.traffic is not None:
                    self.traffic = OP.Courteous(getattr(self.traffic, "t", self.traffic))
                    self.traffic.t.MEMORY_S = 0.0
                if self.shared:
                    lane, _ = bp.start_lane(int(st.get("start_slot") or 0),
                                            int((self.spec.get("other_drones") or {}).get("count", 1)) + 1, exact=True)
                    self.pilot.plan.cross_off[1] = lane
            return super().act(view)

    return PeerReference(spec, seat, seed, truth=truth)


def _match_course():
    """plugin.MATCH_COURSE of the loaded plugin (core.episode.load_plugin keeps the module out of sys.modules)."""
    import gc
    for o in gc.get_objects():
        if callable(o) and getattr(o, "__name__", "") == "level_of" and "MATCH_COURSE" in getattr(o, "__globals__", {}):
            return o.__globals__["MATCH_COURSE"]
    raise RuntimeError("the plugin's MATCH_COURSE not found")


def prepare(variant, opts):
    opts = opts or {}
    PP.prepare(variant, opts)
    if opts.get("course"):
        c = int(opts["course"])
        mc = _match_course()
        for lv in (1, 2, 3):                       # the opponent's level is --level; set every level's circuit
            mc[lv] = c
            if "course_level" in OP.PEER[lv]:
                OP.PEER[lv]["course_level"] = c
    if str(opts.get("flip") or "0") == "1":
        base = R.heat_slots

        def flipped(kind, seats, n, seed):
            out = base(kind, seats, n, seed)
            if kind == "race" or n > 2:
                return out
            return {s: len(seats) - 1 - i for s, i in out.items()}

        R.heat_slots = flipped


def patch_match(m, variant, opts):
    PP.patch_match(m, variant, opts)


def make_player(variant, spec, seat, seed, delay, opts):
    opts = opts or {}
    if variant in ("peer1", "peer2"):
        level = int(variant[-1])
        circuit = int(opts.get("circuit") or OP.PEER[level].get("course_level", level))
        return PP.Every(peer_seat(spec, seat, seed, level, circuit), OP.PEER_EVERY)
    return PP.make_player(variant, spec, seat, seed, delay, opts)


def augment_view(view, m, seat, player):
    PP.augment_view(view, m, seat, player)


def wants_images(player, m, seat):
    return PP.wants_images(player, m, seat)


def summary(result, players):
    ev = (result.get("final_fields") or {}).get("event") or {}
    heats = [h for h in ev.get("heats") or [] if h.get("end") != "restart"]
    wins = {}
    for h in heats:
        w = h.get("winner") or h.get("won_by")
        if w:
            wins[w] = wins.get(w, 0) + 1
    out = {"won": result.get("winner") == "A", "point_share": 0.0}
    out["report"] = {"heats": len(heats), "winner": result.get("winner"), "heat_wins": wins}
    return out
