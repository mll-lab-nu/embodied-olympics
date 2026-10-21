"""Identifiers the Runner owns (fwspec common.schema.yaml): Fixture IDs, Run IDs, opponent codes, UTC timestamps.

A Run ID is `<fixture id>/run-<n>` and is made here, never derived from a backend's own names (a Harbor job or trial
only appears inside HarborBackend). An ad-hoc fixture's ID starts with ADHOC-.
"""
from __future__ import annotations

import re
import secrets
import time
from datetime import datetime, timezone

FIXTURE_ID = re.compile(r"^[A-Z0-9][A-Za-z0-9-]{1,47}$")
RUN_ID = re.compile(r"^(?P<fixture>[A-Z0-9][A-Za-z0-9-]{1,47})/run-(?P<n>[0-9]{1,3})$")
OPPONENT_CODE = re.compile(r"^Opponent-[0-9]{1,3}$")
ADHOC_PREFIX = "ADHOC-"


def utc_now() -> str:
    """ISO 8601 UTC with milliseconds, e.g. 2026-10-20T13:05:07.123Z (common.schema.yaml Timestamp)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def utc_of(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def epoch_of(ts: str | None) -> float | None:
    if not ts:
        return None
    s = ts.rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s[:26], fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def adhoc_fixture_id(now: float | None = None) -> str:
    """ADHOC-<UTC yyyymmddThhmmss>-<6 hex>: unique, sortable, no secret material."""
    t = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now if now is not None else time.time()))
    return f"{ADHOC_PREFIX}{t}-{secrets.token_hex(3)}"


def run_id(fixture_id: str, n: int) -> str:
    if not FIXTURE_ID.match(fixture_id):
        raise ValueError(f"not a fixture id: {fixture_id!r}")
    if not 1 <= n <= 999:
        raise ValueError(f"run number out of range: {n}")
    return f"{fixture_id}/run-{n}"


def parse_run_id(rid: str) -> tuple[str, int]:
    m = RUN_ID.match(rid or "")
    if not m:
        raise ValueError(f"not a run id: {rid!r}")
    return m.group("fixture"), int(m.group("n"))


def slug(rid: str) -> str:
    """A Run ID as a name for files, containers and backend jobs: ADHOC-...-ab12cd_run-1 (lowercase-safe)."""
    return rid.replace("/", "_")


def draw_codes(seats, taken=(), rng=None) -> dict:
    """A fresh anonymous code per seat (Opponent-1 .. Opponent-999), distinct, not derived from any name. An ad-hoc
    fixture draws them at creation; a Competition keeps one code per entrant for its whole run."""
    rng = rng or secrets.SystemRandom()
    used = set(taken)
    out = {}
    for s in seats:
        while True:
            c = f"Opponent-{rng.randint(1, 999)}"
            if c not in used:
                break
        used.add(c)
        out[s] = c
    return out
