#!/usr/bin/env python3
"""The gait score's measure (framework/competition/gait.py, gaitnat12-match@1): a synthetic human-like walk in range
on all twelve items, each item failing on its own, the walking-segment rule (speed, sideways, turning, usable samples,
3 s, the settle second), the 5 s measurability rule, the side's weighted mean over robots and segments; and a known
answer on an excerpt of a replayed HSL match (tests/data/gait_hsl_excerpt.npz, framework/competition/gait_replay.py
on ADHOC-20261028T125323-a286e9, soccer-rc-9, robot A2).

    python3 framework/competition/tests/test_gait.py      (numpy)
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.competition import gait  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
DT = 0.02


def walk(seconds=10.0, v=0.8, period=1.0, duty=0.62, arms=True, pitch_deg=2.0, roll_deg=2.0, knee_deg=30.0,
         arm_deg=15.0, cot=0.05, slip=0.0, yaw_rate=0.0, side=0.0, mass=30.0, ok=None, asym=0.0):
    """A synthetic gait sampled every 20 ms: forward speed v along x, feet alternating with the given duty factor,
    the trunk oscillating, knees and arms swinging (arms in anti-phase with the same-side hip)."""
    n = int(round(seconds / DT))
    t = np.arange(1, n + 1) * DT
    yaw = yaw_rate * t
    vel = np.stack([v * np.cos(yaw) - side * np.sin(yaw), v * np.sin(yaw) + side * np.cos(yaw), np.zeros(n)], 1)
    pos = np.cumsum(vel * DT, 0)
    ph = (t / period) % 1.0
    lph = ph
    rph = (ph + 0.5 + asym) % 1.0
    contact = np.stack([lph < duty, rph < duty], 1)
    foot = np.zeros((n, 2, 3))
    for k in (0, 1):
        anchor = pos[0, :2].copy()
        for i in range(n):
            if contact[i, k] and (i == 0 or not contact[i - 1, k]):
                anchor = pos[i, :2].copy()
            if contact[i, k]:
                anchor = anchor + (slip * DT if slip else 0.0)
                foot[i, k, :2] = anchor
            else:
                foot[i, k, :2] = pos[i, :2]
            foot[i, k, 2] = 0.0 if contact[i, k] else 0.05
    pitch = np.radians(pitch_deg * math.sqrt(2) * np.sin(2 * np.pi * t / period * 2))
    roll = np.radians(roll_deg * math.sqrt(2) * np.sin(2 * np.pi * t / period))
    cy, sy, cp, sp, cr, sr = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2), \
        np.cos(roll / 2), np.sin(roll / 2)
    quat = np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy], 1)
    hip = np.stack([0.4 * np.sin(2 * np.pi * lph), 0.4 * np.sin(2 * np.pi * rph)], 1)
    knee = np.radians(knee_deg) * (1 + np.stack([np.sin(2 * np.pi * lph), np.sin(2 * np.pi * rph)], 1))
    tr = {"ok": np.ones(n, bool) if ok is None else ok, "pos": pos, "quat": quat, "vel": vel,
          "wz": np.full(n, yaw_rate), "hip_pitch": hip, "knee": knee, "contact": contact, "foot_pos": foot,
          "work_pos": np.full(n, cot * mass * gait.G * v * DT), "dt": DT, "mass": mass, "leg_length": 0.60,
          "leg_length_source": "table"}
    if arms:
        tr["shoulder_pitch"] = -np.radians(arm_deg) * np.stack([np.sin(2 * np.pi * lph), np.sin(2 * np.pi * rph)], 1)
    return tr


class Items(unittest.TestCase):
    def test_human_like_walk_is_in_range_on_all_twelve(self):
        res = gait.side_match([walk()])
        self.assertTrue(res["measured"])
        bad = {k: res["items"][k] for k, ok in res["in_range"].items() if not ok}
        self.assertEqual(bad, {})
        self.assertEqual(res["count"], 12)
        self.assertEqual(res["segments"], 1)
        self.assertAlmostEqual(res["walking_s"], 9.0, places=6)     # 10 s, the first second left out
        self.assertAlmostEqual(res["items"]["duty"], 0.62, delta=0.02)
        self.assertAlmostEqual(res["items"]["trunk_roll_rms"], 2.0, delta=0.1)
        self.assertAlmostEqual(res["items"]["cot_mech"], 0.05, delta=0.002)

    def test_each_item_fails_alone(self):
        cases = {"knee_range": dict(knee_deg=45.0), "arm_range": dict(arm_deg=3.0),
                 "trunk_roll_rms": dict(roll_deg=6.0), "trunk_pitch_rms": dict(pitch_deg=0.2),
                 "cot_mech": dict(cot=0.4), "slip_mm_per_step": dict(slip=0.05),
                 "step_time_asym": dict(asym=0.08)}
        for item, kw in cases.items():
            res = gait.side_match([walk(**kw)])
            self.assertFalse(res["in_range"][item], (item, res["items"][item]))
            self.assertLessEqual(res["count"], 11, item)

    def test_a_body_without_arms_misses_the_two_arm_items(self):
        res = gait.side_match([walk(arms=False)])
        self.assertIsNone(res["items"]["arm_range"])
        self.assertIsNone(res["items"]["arm_leg_corr"])
        self.assertEqual(res["count"], 10)

    def test_arms_in_phase_with_the_leg_fail_the_correlation(self):
        tr = walk()
        tr["shoulder_pitch"] = -tr["shoulder_pitch"]
        res = gait.side_match([tr])
        self.assertGreater(res["items"]["arm_leg_corr"], 0.9)
        self.assertFalse(res["in_range"]["arm_leg_corr"])

    def test_human_step(self):
        hs, hc = gait.human_step(0.8, 0.6)
        self.assertAlmostEqual(hs, 0.3544, places=3)
        self.assertAlmostEqual(hs * hc, 0.8, places=9)
        self.assertEqual(len(gait.HUMAN), 12)


class Segments(unittest.TestCase):
    def test_speed_sideways_and_turning_thresholds(self):
        self.assertEqual(gait.walking_segments(walk(v=0.15)), [])
        self.assertEqual(len(gait.walking_segments(walk(v=0.25))), 1)
        self.assertEqual(gait.walking_segments(walk(side=0.3)), [])
        self.assertEqual(gait.walking_segments(walk(yaw_rate=0.7)), [])
        self.assertEqual(len(gait.walking_segments(walk(yaw_rate=0.3))), 1)

    def test_three_seconds_and_the_settle_second(self):
        segs = gait.walking_segments(walk(seconds=3.0))
        self.assertEqual(segs, [(50, 150)])                     # 3 s = 150 samples; the first 50 left out
        self.assertEqual(gait.walking_segments(walk(seconds=2.9)), [])

    def test_unusable_samples_split_segments(self):
        n = 500
        ok = np.ones(n, bool)
        ok[240:260] = False                                     # a fall / a placement in the middle
        segs = gait.walking_segments(walk(seconds=10.0, ok=ok))
        self.assertEqual(segs, [(50, 240), (310, 500)])

    def test_measurable_needs_five_seconds(self):
        res = gait.side_match([walk(seconds=5.5)])              # 4.5 s analysed
        self.assertFalse(res["measured"])
        self.assertEqual(res["count"], 0)
        res = gait.side_match([walk(seconds=3.5), walk(seconds=3.5)])   # two robots, 2.5 s each
        self.assertTrue(res["measured"])
        self.assertEqual(res["count"], 12)
        self.assertEqual(gait.side_match([])["count"], 0)

    def test_side_value_is_weighted_by_seconds(self):
        a, b = walk(seconds=4.0, knee_deg=25.0), walk(seconds=7.0, knee_deg=31.0)   # 3 s and 6 s analysed
        ka = gait.side_match([a])["items"]["knee_range"]
        kb = gait.side_match([b])["items"]["knee_range"]
        both = gait.side_match([a, b])["items"]["knee_range"]
        self.assertAlmostEqual(both, (3 * ka + 6 * kb) / 9, places=5)

    def test_gait_score_is_the_mean_of_match_counts(self):
        self.assertEqual(gait.gait_score([7, 5, 0]), 4.0)
        self.assertIsNone(gait.gait_score([]))


class ReplayExcerpt(unittest.TestCase):
    """A known answer on recorded match data: 60 s of robot A2 of a replayed Engineer-track HSL match."""

    def test_known_answer(self):
        z = np.load(DATA / "gait_hsl_excerpt.npz", allow_pickle=False)
        tr = {k: z[k] for k in z.files if k not in ("dt", "mass", "leg_length", "expect_count", "expect_segments",
                                                    "expect_walking_s")}
        tr.update(dt=float(z["dt"]), mass=float(z["mass"]), leg_length=float(z["leg_length"]),
                  leg_length_source="table")
        res = gait.side_match([tr])
        self.assertEqual(res["segments"], int(z["expect_segments"]))
        self.assertAlmostEqual(res["walking_s"], float(z["expect_walking_s"]), places=3)
        self.assertEqual(res["count"], int(z["expect_count"]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
