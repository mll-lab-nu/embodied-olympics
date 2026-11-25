"""Audit: recompute every scheduled decision of a history from the prefix it was taken on, and compare.

A scheduled record carries `decided_at` (the prefix length) and `for` (the entrant the decision was for; seeding
and status records name it as `entrant`). The audit reruns the protocol on records[:decided_at] and
checks that the recorded match is the one the protocol asks for: same kind, same opponent, same seat (and for a series
the same series id and match number). Records without `decided_at` (founding matches, replays) are data, not
decisions, and are not checked. Any difference is reported; an empty list means the history is consistent.

A scheduled record may carry "protocol": the protocol version it was decided under (default: the history's). A record
decided under an earlier version is not recomputed by this version's rules: it is counted apart (`earlier`), never as a
difference. `summary` gives the counts and the one-line text of `audit --summary`; `check(..., verbose=True)` also
lists every recomputed decision.
"""
from __future__ import annotations

from . import continual, episodic, protocol
from .history import History


def _decide(h: History, n: int, e: str, params):
    pre = h.prefix(n)
    mod = continual if h.board == "continual" else episodic
    return mod.next_for(pre, e, params)


def decided_under(h: History, r: dict) -> str:
    """The protocol version a scheduled record was decided under."""
    return str(r.get("protocol") or h.raw.get("protocol") or protocol.PROTOCOL)


def check(h: History, params=protocol.DEFAULT, verbose: bool = False, stats: dict | None = None) -> list:
    """The differences between the recorded decisions and this protocol's (records decided under this version only).
    With `stats`, fills in the counts (decisions, checked, earlier by version); with verbose, `stats["checked_list"]`
    lists every recomputed decision."""
    out = []
    st = stats if stats is not None else {}
    st.update({"decisions": 0, "checked": 0, "earlier": {}})
    if verbose:
        st["checked_list"] = []
    for i, r in enumerate(h.records):
        if "decided_at" not in r:
            continue
        st["decisions"] += 1
        v = decided_under(h, r)
        if v != protocol.PROTOCOL:
            st["earlier"][v] = st["earlier"].get(v, 0) + 1
            continue
        st["checked"] += 1
        n = int(r["decided_at"])
        t = r["type"]
        e = r.get("for") or r.get("entrant") or r.get("a")
        d = _decide(h, n, e, params)
        want = None
        if t == "seeding":
            ok = d["kind"] == "seeding" and d["opponent"] == r["rung"] and d["seat"] == r.get("seat", d["seat"])
            want = (d["kind"], d.get("opponent"), d.get("seat"))
        elif t == "official":
            other = r["b"] if r["a"] == e else r["a"]
            seat = r.get("seat_a", "A") if r["a"] == e else ("B" if r.get("seat_a", "A") == "A" else "A")
            ok = d["kind"] == "official" and d["opponent"] == other and d["seat"] == seat
            want = (d["kind"], d.get("opponent"), d.get("seat"))
        elif t == "series":
            ok = (d["kind"] == "series" and d["series"] == r["series"] and d["k"] == int(r["k"])
                  and {d["a"], d["b"]} == {r["a"], r["b"]} and d["seat_a"] == r.get("seat_a", "A"))
            want = (d["kind"], d.get("series"), d.get("a"), d.get("b"), d.get("k"), d.get("seat_a"))
        elif t == "status":
            ok = d["kind"] == "confirm"
            want = (d["kind"], d.get("why"))
        else:
            continue
        if verbose:
            st["checked_list"].append({"record": i, "type": t, "for": e, "equal": bool(ok), "protocol_asks": want})
        if not ok:
            out.append({"record": i, "type": t, "for": e, "recorded": {k: r[k] for k in r if k not in ("decided_at",)},
                        "protocol_asks": want, "reason": d.get("reason")})
    return out


def summary(h: History, params=protocol.DEFAULT, verbose: bool = False) -> dict:
    """The audit as published: counts, the differences, and one line of text."""
    st: dict = {}
    diffs = check(h, params, verbose, st)
    earlier = "; ".join(f"{n} decided under {v}, not recomputed" for v, n in sorted(st["earlier"].items()))
    line = (f"{h.sport} {h.board} board: {len(h.records)} records, {st['decisions']} scheduled decisions, "
            f"{st['checked']} recomputed under {protocol.PROTOCOL}: "
            + (f"{len(diffs)} differ" if diffs else "all equal") + (f"; {earlier}" if earlier else ""))
    out = {"board": h.board, "sport": h.sport, "records": len(h.records), "decisions": st["decisions"],
           "recomputed": st["checked"], "equal": st["checked"] - len(diffs), "earlier_protocol": st["earlier"],
           "differences": diffs, "summary": line}
    if verbose:
        out["decisions_recomputed"] = st["checked_list"]
    return out
