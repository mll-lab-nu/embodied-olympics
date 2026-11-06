"""The ball-only copy of the venue (scene/tt_venue.xml: the same ball, table, net, floor and ball-table pair, 1 ms
steps): the ball's own forward model, for the referee's toss speed (serve.vz_for_height) and the planners. Rolled out
by MuJoCo's native loop (deterministic)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import mujoco as mj

VENUE = Path(__file__).resolve().parent / "scene" / "tt_venue.xml"


class BallModel:
    def __init__(self):
        from mujoco import rollout
        root = ET.parse(VENUE).getroot()
        sensors = ET.SubElement(root, "sensor")
        for geom in ("geom_table", "geom_net", "floor"):
            ET.SubElement(sensors, "distance", geom1="geom_ball", geom2=geom, cutoff="10")
        self.m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mj.MjData(self.m)
        self.native = rollout.Rollout()

    def rollout(self, p, v, w_world, n, stop_at_contact=False):
        """(P, V, W, first contact (i, kind, p) or None) of n physics steps from the ball state (p, v, world spin)."""
        state0 = np.r_[0.0, p, 1.0, 0.0, 0.0, 0.0, v, w_world]
        states, distances = self.native.rollout(self.m, self.d, state0, nstep=n)
        st = states[0]
        P, V = st[:, 1:4].copy(), st[:, 8:11].copy()
        q, w = st[:, 4:8], st[:, 11:14]
        qw, qv = q[:, :1], q[:, 1:]
        W = w + 2 * np.cross(qv, np.cross(qv, w) + qw * w)
        hits = np.flatnonzero(np.any(distances[0] <= 0, axis=1))
        first = None
        if len(hits):
            i = int(hits[0])
            geom = int(np.argmin(distances[0, i]))
            kind = "net" if geom == 1 else ("floor" if geom == 2 else ("table_opp" if P[i, 1] > 0 else "table_own"))
            first = (i, kind, P[i].copy())
            if stop_at_contact:
                return P[:i + 1], V[:i + 1], W[:i + 1], first
        return P, V, W, first
