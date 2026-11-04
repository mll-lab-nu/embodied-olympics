"""The team channel (docs/framework_zh.md §6.1, one player per robot): short text messages between the seats of one
side, a core service so that no sport writes it. Declared in sport.toml:

    [team_channel]
    max_bytes = 120          # per message (UTF-8)
    min_interval_s = 1.0     # game time between two messages of one seat
    max_messages = 200       # per seat and match
    recent_s = 2.0           # optional: the default window of observe / status without a read mark (game seconds)
    recent_max = 20          # optional: at most this many messages in that window
    side_max_messages = 600  # optional (core 0.5.27): per side and match, shared by its seats (HSL Law 3: per team)
    freeze_min_interval_s = 1.0   # optional (core 0.5.27): WALL seconds between two messages of one seat while the
                                  # world stands still (preparation, a review); without it the game-time rule above
    freeze_max_messages = 600     # optional (core 0.5.27): per seat and freeze (the preparation, each review)

A message is stamped with the sender's game time (step k) and a sequence number `seq` (1, 2, ... per side, core
0.2.20) and shown to the other seats of the SAME side only, from that step on; the other side never sees it. Every
message is a row of the episode (`team`, information only: it does not change the world, so the replay does not need
it).

Reading never consumes (core 0.2.20; before 0.2.20 every message was handed out once per seat, so an agent's own
`status` call or monitor script took messages away from its program): `observe` and `status` show the teammates'
messages with seq > `team_since` when the request gives that read mark, else the RECENT ones (the last `recent_s` game
seconds, at most `recent_max` messages: a bounded default that repeats across calls), always with `team_seq`, the
newest seq of the side. `POST /<seat>/team {"since": n}` reads the log after n (at most `page_max` per reply, `more`
when there are more). Every client of a seat (the agent, its program, a monitor) reads the same log with its own
read mark.

Cost (core 0.5.20): a read is O(log n + the messages it returns) and a send O(1) (per-side and per-reader
indexes; a read at an earlier step than the newest message's, which only a test does, falls back to the scan). The
interval between two messages of a seat is game time: while the world stands still (preparation before the kick-off,
a stoppage's review) a seat can send one message unless the sport declares the frozen rule (core 0.5.27, below).

Frozen world (core 0.5.27, TEAMHSL, Chi 11-04): with `freeze_min_interval_s` declared, a message sent while the
world stands still (the preparation before the kick-off, a stoppage's review) follows the frozen rule instead: at most
one per seat every freeze_min_interval_s seconds of WALL time and freeze_max_messages per seat and freeze, outside
the match's budget (max_messages, side_max_messages) and the game-time interval; it is stamped with the frozen step k
and the side's next seq like any other message (the RoboCup GameController counts no message outside the playing
states either). Without the key a frozen world allows one message per seat (the interval in game time).

The task parameter RO_TEAM_CHANNEL=off switches a declared channel off (the no-communication setting of the
multi-agent taxonomy: same teams, same rules, the teammates cannot talk); the default is on."""
from __future__ import annotations

from bisect import bisect_left, bisect_right

from .sport import Refused


class TeamChannel:
    def __init__(self, cfg, conf: dict | None, switched_off: bool | None = None):
        """`switched_off`: the task's team channel is off (TaskSpec team_channel, an allowed override recorded by
        core/taskspec.py); None: read it there."""
        self.cfg, self.conf = cfg, dict(conf or {})
        self.declared = bool(conf) and any(len(cfg.seats_of(s)) > 1 for s in cfg.side_list())
        if switched_off is None:
            from . import taskspec
            switched_off = (taskspec.setting(taskspec.TEAM_CHANNEL_ENV) or "on").strip().lower() == "off"
        self.switched_off = bool(switched_off)
        self.enabled = self.declared and not self.switched_off
        self.max_bytes = int(self.conf.get("max_bytes", 120))
        self.min_interval_s = float(self.conf.get("min_interval_s", 1.0))
        self.max_messages = int(self.conf.get("max_messages", 200))
        self.recent_s = float(self.conf.get("recent_s", 2.0))
        self.recent_max = int(self.conf.get("recent_max", 20))
        sm = self.conf.get("side_max_messages")
        self.side_max_messages = int(sm) if sm is not None else None
        fi = self.conf.get("freeze_min_interval_s")
        self.freeze_min_interval_s = float(fi) if fi is not None else None
        self.freeze_max_messages = int(self.conf.get("freeze_max_messages", 600))
        self._side_sent: dict[str, int] = {}     # side -> its messages in play (core 0.5.27: side_max_messages)
        self._frozen: dict[str, tuple] = {}      # seat -> (freeze id, messages in it, wall time of the last)
        self.page_max = 500
        self.log: list[dict] = []
        self.last_k: dict[str, int] = {}
        self.seq: dict[str, int] = {}             # side -> the newest seq
        self.delivered: dict[str, set] = {}       # seat -> seqs already returned to it (core 0.2.25, diagnostics)
        # core 0.5.20 (TEAMFIX): indexes so that a read costs O(log n + the messages returned), never a scan of the
        # whole log (a 3v3 at x1 whose seats each sent 4000 messages fell 230 s behind the clock): per side its
        # messages and their steps; per reader its teammates' messages (every seat of the side but itself), their
        # seqs and steps; per seat the count of its messages. A seq is the message's place in its side's list.
        self._side: dict[str, list[dict]] = {}
        self._side_k: dict[str, list[int]] = {}
        self._view: dict[str, list[dict]] = {}
        self._view_k: dict[str, list[int]] = {}
        self._view_seq: dict[str, list[int]] = {}
        self._sent: dict[str, int] = {}
        self._ordered = True                      # every side's messages in step order (a live match: always)

    def deliver(self, seat: str, rows: list[dict], k: int) -> list[dict]:
        """The messages of `rows` (as messages() / page() return them) returned to `seat` for the first time, as
        team_delivered rows (core 0.2.25, diagnostics only: when each recipient first got each message)."""
        got = self.delivered.setdefault(seat, set())
        out = []
        for r in rows:
            if r["seq"] not in got:
                got.add(r["seq"])
                out.append({"seat": seat, "from": r["from"], "seq": r["seq"], "sent_k": r["k"], "k": int(k)})
        return out

    def say(self, seat: str, text, k: int, dt: float, frozen=None, now: float | None = None) -> tuple[int, dict]:
        """A message of `seat` at step k. `frozen`: None while the world runs, else an id of the current freeze (the
        preparation, a review: core 0.5.27) with `now` the wall clock (seconds); the frozen rule applies when the
        sport declares freeze_min_interval_s."""
        if not self.enabled:
            if self.declared:
                return 403, {"error": "the team channel is off in this task (no-communication setting)"}
            return 404, {"error": "this task has no team channel"}
        if not isinstance(text, str) or not text.strip():
            return 400, {"error": "text must be a non-empty string"}
        if len(text.encode()) > self.max_bytes:
            return 400, {"error": f"at most {self.max_bytes} bytes per message"}
        side = self.cfg.side_of(seat)
        if frozen is not None and self.freeze_min_interval_s is not None:
            fid, n, last = self._frozen.get(seat) or (None, 0, None)
            if fid != frozen:
                n, last = 0, None
            if n >= self.freeze_max_messages:
                return 429, {"error": f"at most {self.freeze_max_messages} messages per seat while the world stands "
                                      "still (preparation, each review)"}
            t = float(now or 0.0)
            if last is not None and t - last < self.freeze_min_interval_s:
                return 429, {"error": f"while the world stands still: at most one message every "
                                      f"{self.freeze_min_interval_s:g} s of wall time"}
            self._frozen[seat] = (frozen, n + 1, t)
            out = self._append(seat, side, k, text, frozen=True)
            return 200, {"sent": {"k": k, "t_sim": k * dt, "seq": out["seq"], "frozen": True}}
        if self._sent.get(seat, 0) >= self.max_messages:
            return 429, {"error": f"at most {self.max_messages} messages per match"}
        if self.side_max_messages is not None and self._side_sent.get(side, 0) >= self.side_max_messages:
            return 429, {"error": f"at most {self.side_max_messages} messages per side and match (shared by its seats)"}
        gap = self.min_interval_s / dt if dt else 0
        if seat in self.last_k and k - self.last_k[seat] < gap:
            return 429, {"error": f"at most one message every {self.min_interval_s} game seconds"}
        self.last_k[seat] = k
        self._side_sent[side] = self._side_sent.get(side, 0) + 1
        msg = self._append(seat, side, k, text)
        return 200, {"sent": {"k": k, "t_sim": k * dt, "seq": msg["seq"]}}

    def _append(self, seat: str, side: str, k: int, text: str, frozen: bool = False) -> dict:
        self.seq[side] = self.seq.get(side, 0) + 1
        msg = {"seat": seat, "side": side, "k": k, "seq": self.seq[side], "text": text}
        if frozen:
            msg["frozen"] = True
        self.log.append(msg)
        self._index(msg, count=not frozen)
        return msg

    def budget(self, seat: str) -> dict:
        """What `seat` has left of the match's budget (in play) and of the current freeze's (core 0.5.27)."""
        side = self.cfg.side_of(seat)
        out = {"seat_left": max(0, self.max_messages - self._sent.get(seat, 0))}
        if self.side_max_messages is not None:
            out["side_left"] = max(0, self.side_max_messages - self._side_sent.get(side, 0))
        return out

    def _index(self, msg: dict, count: bool = True) -> None:
        seat, side, k = msg["seat"], msg["side"], msg["k"]
        ks = self._side_k.setdefault(side, [])
        if ks and k < ks[-1]:
            self._ordered = False                 # only a caller that steps back in time; reads then scan the log
        self._side.setdefault(side, []).append(msg)
        ks.append(k)
        if count:                                 # core 0.5.27: a frozen world's messages are outside the budget
            self._sent[seat] = self._sent.get(seat, 0) + 1
        for r in self.cfg.seats_of(side):
            if r != seat:
                self._view.setdefault(r, []).append(msg)
                self._view_k.setdefault(r, []).append(k)
                self._view_seq.setdefault(r, []).append(msg["seq"])

    @staticmethod
    def since_arg(value, name: str = "team_since"):
        """A client's read mark: None (absent) or a non-negative integer seq; anything else is the caller's error."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise Refused(f"{name} must be a non-negative integer (a seq)")
        try:
            n = int(value)
        except (TypeError, ValueError, OverflowError):
            raise Refused(f"{name} must be a non-negative integer (a seq)") from None
        if n < 0 or n != float(value):
            raise Refused(f"{name} must be a non-negative integer (a seq)")
        return n

    def _side_log(self, seat: str, k: int) -> list[dict]:
        side = self.cfg.side_of(seat)
        return [m for m in self.log if m["side"] == side and m["k"] <= k]

    def _top(self, seat: str, k: int) -> int:
        """The side's newest seq among its messages up to step k (0: none)."""
        side = self.cfg.side_of(seat)
        j = bisect_right(self._side_k.get(side, ()), k)
        return self._side[side][j - 1]["seq"] if j else 0

    def _mates(self, seat: str, k: int, dt: float, since: int | None) -> tuple[list[dict], int]:
        """From the indexes: (the teammates' messages up to step k that a read returns: with a read mark the first
        page_max after seq `since`, without the recent window's last recent_max; how many matched before the cut)."""
        view, vk = self._view.get(seat, []), self._view_k.get(seat, [])
        j = bisect_right(vk, k)
        if since is None:
            i = bisect_left(vk, k - (self.recent_s / dt if dt else 0), 0, j)
            return view[i:j][-self.recent_max:], j - i
        i = min(bisect_right(self._view_seq.get(seat, []), since), j)
        if self.page_max >= 0:
            return view[i:min(j, i + self.page_max)], j - i
        return view[i:j][:self.page_max], j - i

    @staticmethod
    def _row(m) -> dict:
        return {"from": m["seat"], "seq": m["seq"], "k": m["k"], "text": m["text"]}

    def messages(self, seat: str, k: int, dt: float, since: int | None = None) -> tuple[list[dict], int]:
        """(the teammates' messages for `seat` at step k, the side's newest seq). With a read mark: every message with
        seq > since (at most page_max, the oldest first); without: the recent ones (the last recent_s game seconds,
        at most recent_max). Never consumes."""
        if not self.enabled:
            return [], 0
        if not self._ordered:
            log = self._side_log(seat, k)
            top = log[-1]["seq"] if log else 0
            mates = [m for m in log if m["seat"] != seat]
            if since is None:
                lo = k - (self.recent_s / dt if dt else 0)
                out = [m for m in mates if m["k"] >= lo][-self.recent_max:]
            else:
                out = [m for m in mates if m["seq"] > since][:self.page_max]
            return [self._row(m) for m in out], top
        out, _ = self._mates(seat, k, dt, since)
        return [self._row(m) for m in out], self._top(seat, k)

    def page(self, seat: str, k: int, since) -> tuple[int, dict]:
        """POST /<seat>/team {"since": n}: the teammates' messages after seq n (default 0), at most page_max."""
        if not self.enabled:
            if self.declared:
                return 403, {"error": "the team channel is off in this task (no-communication setting)"}
            return 404, {"error": "this task has no team channel"}
        n = self.since_arg(since if since is not None else 0, "since")
        if not self._ordered:
            log = self._side_log(seat, k)
            mates = [m for m in log if m["seat"] != seat and m["seq"] > n]
            return 200, {"messages": [self._row(m) for m in mates[:self.page_max]],
                         "team_seq": log[-1]["seq"] if log else 0, "more": len(mates) > self.page_max}
        out, total = self._mates(seat, k, 0.0, n)
        return 200, {"messages": [self._row(m) for m in out], "team_seq": self._top(seat, k),
                     "more": total > self.page_max}
