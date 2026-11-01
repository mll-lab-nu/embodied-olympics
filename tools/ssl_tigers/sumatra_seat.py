"""TIGERs Sumatra as a player SEAT of soccer_ssl (experiments: any seat of a match or a duel), over the seat protocol
(eo-seat/1 HTTP; the Engineer track's act is the SSL simulation protocol's RobotControl, sent as Sumatra made it). The bridge, the wire formats and Sumatra's configuration are the
sport's (sports/soccer_ssl/opponents/sumatra.py, the one source; the platform seat of level 4 uses the same); this
file is only the HTTP loop.

    world (core.serve, x1)  <- HTTP observe / act ->  this program  <- UDP, SSL protobuf ->  Sumatra (Java, headless)

Real time, one request at a time: an act whenever Sumatra has sent a new RobotControl (its reply's `now` is the next
observation), else an observe; every new frame (its new SSL-Vision packets, the GC message, the robots' break beams)
goes to Sumatra as it arrives.

Environment (run_game.py sets it): SIM_URL, SEAT (core/client.py); SUMATRA_VISION_PORT, SUMATRA_REFEREE_PORT,
SUMATRA_TEAM_PORT; SUMATRA_LOG (a JSON-lines log of the counters); SUMATRA_SPORT (the sport directory with
opponents/, default: the repository's sports/soccer_ssl).
"""
from __future__ import annotations

import http.client
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SUMATRA_SPORT") or os.path.join(os.path.dirname(os.path.dirname(HERE)), "sports",
                                                                    "soccer_ssl"))
from opponents import sumatra as SB  # noqa: E402

OBS_WINDOW_S = 0.03            # an observe's vision window (s): packets of the last 3 control steps


class Http:
    """a keep-alive JSON client of one seat (one per thread)."""

    def __init__(self, base, seat, timeout=120.0):
        u = base.split("://", 1)[-1].rstrip("/")
        self.host, _, port = u.partition(":")
        self.port, self.seat, self.timeout, self.conn = int(port or 80), seat, timeout, None

    def call(self, ep, body=None):
        data = json.dumps(body or {}).encode()
        for i in range(5):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
                self.conn.request("POST", f"/{self.seat}/{ep}", body=data, headers={"Content-Type": "application/json"})
                r = self.conn.getresponse()
                raw = r.read()
                if r.status == 429 and not raw:
                    time.sleep(0.002 * (i + 1))
                    continue
                out = json.loads(raw) if raw else {}
                if r.status >= 400:
                    out["http_status"] = r.status
                return out
            except (OSError, http.client.HTTPException):
                self.conn = None
                time.sleep(0.2 * (i + 1))
        raise RuntimeError(f"{ep}: the match service did not answer")


class SumatraSeat:
    def __init__(self, spec, seat, seed=0):
        self.spec, self.seat = spec, seat
        ports = {"vision": os.environ["SUMATRA_VISION_PORT"], "referee": os.environ["SUMATRA_REFEREE_PORT"],
                 "team": os.environ["SUMATRA_TEAM_PORT"]}
        geo = spec.get("vision_geometry") or {}
        fg = spec.get("field_geometry") or {}
        extra = {}
        if isinstance(fg, dict) and fg.get("wall_x") is not None and fg.get("half_length") is not None:
            extra["boundary_width_goal_line"] = int(round((float(fg["wall_x"]) - float(fg["half_length"])) * 1000))
        self.bridge = SB.Bridge(ports, SB.geometry_proto(geo, extra) if geo.get("field") else None)
        self.new_cmd = threading.Event()
        self.bridge.on_command = self.new_cmd.set
        self.on: dict = {}
        self.running = False
        self.stop = False
        self.n = dict(acts=0, observes=0, act_refused=0, act_errors=0, reviews=0)
        self.log_path = os.environ.get("SUMATRA_LOG")

    def _log(self, row):
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(row) + "\n")

    def _take(self, now):
        """one world state (an observe reply's or an act reply's `now`): its new frame to Sumatra."""
        robots = now.get("robots") or {}
        self.on = {int(k): bool(r.get("on_field", True)) for k, r in robots.items()}
        self.bridge.feed((now.get("vision") or {}).get("packets"), now.get("gc"),
                         {k: r.get("ball_in_beam", False) for k, r in robots.items()})

    def play(self, seat):
        """one loop, one request at a time (core/client.py: the act's reply carries the state at its effect step, so
        an act is also the next observation): when Sumatra has sent a command since the last act, act (its reply's
        `now` feeds Sumatra the new frame); else observe (only the last OBS_WINDOW_S of packets: every frame is still
        seen once, the reply is smaller) and wait a little for Sumatra."""
        self.base, self.seat_id = seat.base, seat.seat
        h = Http(self.base, self.seat_id)
        period = float(((self.spec.get("timing") or {}).get("period_s")) or 0.01)
        last_seq, last_step, t_log, end = -1, -1, time.monotonic(), {}
        obs_q = {"vision_window_s": OBS_WINDOW_S}
        while True:
            seq = self.bridge.cmd_seq
            now = None
            if seq != last_seq and self.running:
                rc = self.bridge.robot_control(lambda rid: self.on.get(int(rid), False))
                last_seq = seq
                if rc["robot_commands"]:
                    out = h.call("act", rc)          # the RobotControl as it is: the Engineer track's act
                    if out.get("http_status"):
                        self.n["act_refused"] += 1
                        if self.n["act_refused"] <= 20:
                            self._log({"act_refused": out.get("http_status"), "reply": str(out)[:400]})
                    else:
                        self.n["acts"] += 1
                    now = out.get("now")
            if now is None:
                now = h.call("observe", obs_q).get("now") or {}
                self.n["observes"] += 1
            if now.get("done"):
                end = now
                break
            step = int(now.get("step", -1))
            if now.get("world") == "frozen" and now.get("phase") == "review" and not (now.get("ready") or {}).get(
                    seat.seat):
                self.running = False
                h.call("ready", {"why": "TIGERs Sumatra: a fixed program, no review", "plan": "same program"})
                self.n["reviews"] += 1
                time.sleep(0.2)
                continue
            self.running = now.get("world") == "running"
            if self.running and step != last_step:
                last_step = step
                self._take(now)
            if self.bridge.cmd_seq == last_seq:          # nothing new from Sumatra yet: let it work a moment
                self.new_cmd.wait(period * 0.5)
                self.new_cmd.clear()
            if time.monotonic() - t_log > 30:
                t_log = time.monotonic()
                self._log({"step": step, "t_sim": now.get("t_sim"), **self.n, **self.bridge.n})
        self._log({"end": True, "step": last_step, **self.n, **self.bridge.n})
        self.bridge.close()
        return end


def factory(spec, seat, seed=0):
    return SumatraSeat(spec, seat, seed)
