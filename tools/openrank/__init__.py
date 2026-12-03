"""Open Ranking Protocol (openrank-protocol/1.5): open leaderboards per sport that new models join at any time.

    protocol.py   every number the protocol fixes, the published tie-break key, the committed seed order
    pool.py       the ladder: references + 3 rungs per board model, round-robin founding, entrant games, rungs added
    seeding.py    seeding rungs and seats by rule, the seed level, the ladder -> board line, the acceptance test
    history.py    the published history of a board (the only input of every decision)
    episodic.py   the Episodic board: next match, status, table
    continual.py  the Continual board: eligibility after Episodic, head-to-head series, series rating, founding
    audit.py      recompute every scheduled decision from the prefix it was taken on
    sim.py        drive the protocol with simulated or recorded worlds (back-tests)
    cli.py        python -m tools.openrank next | table | audit | pool | founding | seed-ref | params

Building blocks (also usable alone):
    records.py    match tables (hidden seeds stripped while parsing), solo results
    rating.py     Bradley-Terry per board (draw = half a win, half-win prior), weighted comparisons, intervals
    status.py     provisional / established from an explicit StabilityRule (match-table interface)
    schedule.py   next match for a new entrant on a match table: "design", "nearest", "sprt"
    sprt.py       the sequential test behind "sprt"
    series.py     a series against one fixed opponent (first, adapted, gain, area, settled_at)
    simulate.py   replay a match table as if an entrant were new
    tablecli.py   command line for match tables: fit / next / replay

Every function is deterministic: no global random state; random numbers only in simulations and bootstraps, from
numpy PCG64 with a seed the caller passes. Tests: python3 tools/openrank/tests/test_protocol.py and
tools/openrank/tests/test_openrank.py (or pytest on those files).
"""
from .rating import Fit, bootstrap, fit, solo_table
from .records import Match, Solo, load_matches, matches_from, strip_seeds
from .schedule import Config, Decision, next_match
from .simulate import BTOracle, TableOracle, replay_as_new
from .status import StabilityRule

__all__ = ["Fit", "bootstrap", "fit", "solo_table", "Match", "Solo", "load_matches", "matches_from", "strip_seeds",
           "Config", "Decision", "next_match", "BTOracle", "TableOracle", "replay_as_new", "StabilityRule"]
__version__ = "1.5.0"
