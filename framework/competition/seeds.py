"""Seeds by reference (fw_pattern_1020.md §3.3; fwspec common.schema.yaml Seed).

An official competition binds hidden seeds by protected reference only, `hidden-pool/<cell>/<index>`; the value and
its salt stay with the trusted Runner. A competition with official: false makes ad-hoc fixtures and uses the Task's
public dev seeds only (an ad-hoc fixture never touches the hidden pool, else repeated unofficial runs could probe it).

A seed list in a strategy's params is one of
    [hidden-pool/duel/3, hidden-pool/duel/11, ...]           hidden references, in this order
    [1, 2, 3]                                               public dev seeds (unofficial competitions)
    {pool: hidden, cell: duel, refs: [...]}                 the same, with the cell named
    {pool: hidden, cell: duel, indices: [3, 11, 17]}        references built from the cell and indices
    {pool: hidden, cell: duel, distinct: 18, pool_size: 20, draw: {method: sha256-rank, reveal: <hex>}}
                                                            a committed draw: the pool's indices ordered by
                                                            sha256(reveal|cell|index), the first `distinct` taken
    {pool: dev, values: [1, 2, 3]}

Indices are 0-based, as core.seeds.resolve and tools/seeds.py resolve read them: a cell of pool_size seeds has
hidden-pool/<cell>/0 .. hidden-pool/<cell>/<pool_size - 1>.
"""
from __future__ import annotations

import hashlib
import re

HIDDEN = re.compile(r"^hidden-pool/(?P<cell>[a-z0-9/_-]+)/(?P<index>[0-9]{1,4})$")


class SeedError(ValueError):
    pass


def hidden(ref: str) -> dict:
    if not HIDDEN.match(str(ref)):
        raise SeedError(f"{ref!r} is not a hidden seed reference hidden-pool/<cell>/<index>")
    return {"kind": "hidden", "ref": str(ref)}


def dev(value: int) -> dict:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SeedError(f"{value!r} is not a dev seed (an integer)")
    return {"kind": "dev", "value": int(value)}


def label(seed: dict) -> str:
    """A short, public name of a seed binding: duel/3 or dev/2 (never a hidden value)."""
    if seed["kind"] == "hidden":
        m = HIDDEN.match(seed["ref"])
        return f"{m.group('cell')}/{m.group('index')}"
    return f"dev/{seed['value']}"


def key(seed: dict) -> str:
    return seed["ref"] if seed["kind"] == "hidden" else f"dev:{seed['value']}"


def ranked_indices(cell: str, pool_size: int, reveal: str) -> list[int]:
    """The committed draw: indices 0..pool_size-1 (0-based, as core.seeds.resolve) ordered by
    sha256(reveal|cell|index)."""
    return sorted(range(pool_size),
                  key=lambda i: hashlib.sha256(f"{reveal}|{cell}|{i}".encode()).hexdigest())


def parse(spec, *, pool_size: int | None = None, cell: str | None = None) -> list[dict]:
    """The seed bindings a params seed list names (see the module text), in order."""
    if spec is None:
        raise SeedError("no seeds given")
    if isinstance(spec, list):
        out = []
        for s in spec:
            if isinstance(s, dict) and s.get("kind") in ("hidden", "dev"):
                out.append(hidden(s["ref"]) if s["kind"] == "hidden" else dev(s["value"]))
            elif isinstance(s, str):
                out.append(hidden(s))
            else:
                out.append(dev(s))
        return out
    if not isinstance(spec, dict):
        raise SeedError(f"seeds: a list or a mapping, not {type(spec).__name__}")
    pool = spec.get("pool", "hidden")
    if pool == "dev":
        return [dev(v) for v in spec.get("values") or []]
    if pool != "hidden":
        raise SeedError(f"seeds.pool {pool!r} (hidden or dev)")
    c = spec.get("cell") or cell
    if spec.get("refs") is not None:
        out = [hidden(r) for r in spec["refs"]]
        if c:
            for s in out:
                if HIDDEN.match(s["ref"]).group("cell") != c:
                    raise SeedError(f"seed {s['ref']} is not from cell {c}")
        return out
    if not c:
        raise SeedError("seeds: name the hidden cell (seeds.cell) or give refs")
    if spec.get("indices") is not None:
        return [hidden(f"hidden-pool/{c}/{int(i)}") for i in spec["indices"]]
    draw = spec.get("draw")
    if isinstance(draw, dict) and draw.get("method") == "sha256-rank":
        size = int(spec.get("pool_size") or pool_size or 0)
        n = int(spec.get("distinct") or size)
        if not size:
            raise SeedError("seeds.draw: the pool size is unknown (give seeds.pool_size)")
        if not draw.get("reveal"):
            raise SeedError("seeds.draw: the revealed value is needed (draw.reveal)")
        if n > size:
            raise SeedError(f"seeds: {n} distinct seeds from a cell of {size}")
        return [hidden(f"hidden-pool/{c}/{i}") for i in ranked_indices(c, size, str(draw["reveal"]))[:n]]
    raise SeedError("seeds: give refs, indices, or a draw {method: sha256-rank, reveal} (a commit-reveal draw "
                    "must be revealed before the plan)")


def in_cell(cell: str, task_cell: str) -> bool:
    """A seed reference's cell belongs to the task's cell: the same, or one of its sub-cells (`racing/l1` of `racing`:
    a sport that registers its hidden seeds per level, sport.toml [official.hidden_seeds] counts "racing/L1", while the
    task's lock commits to the whole cell). Case does not matter (the registry names levels L1, references l1)."""
    c, t = str(cell).lower(), str(task_cell).lower()
    return c == t or c.startswith(t + "/")


def problems(seeds: list[dict], *, official: bool, task=None) -> list[str]:
    """Why these seed bindings do not fit the competition (official: hidden only, from the task's cell and within
    its pool; unofficial: the task's public dev seeds only)."""
    bad = []
    for s in seeds:
        if official and s["kind"] != "hidden":
            bad.append(f"seed {label(s)}: an official competition binds hidden seeds by reference only")
        if not official and s["kind"] != "dev":
            bad.append(f"seed {label(s)}: a competition with official: false makes ad-hoc fixtures, which use the "
                       "task's public dev seeds only (never the hidden pool)")
        if task is None:
            continue
        if s["kind"] == "hidden":
            m = HIDDEN.match(s["ref"])
            if task.seed_cell and not in_cell(m.group("cell"), task.seed_cell):
                bad.append(f"seed {s['ref']} is not from the task's cell {task.seed_cell} ({task.key})")
            if task.pool_size and int(m.group("index")) >= task.pool_size:
                bad.append(f"seed {s['ref']}: the cell has {task.pool_size} seeds, indices 0..{task.pool_size - 1} "
                           f"({task.key})")
        elif task.dev_seeds and s["value"] not in task.dev_seeds:
            bad.append(f"dev seed {s['value']} is not one of {task.key}'s public dev seeds {task.dev_seeds}")
    return bad
