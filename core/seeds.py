"""Hidden official seeds (core 0.2.14, docs/framework_zh.md §6.4): a sport frozen for a season plays its official
matches on a seed set that only the organisers hold. The repository has its commitment, never the seeds.

  private set   {"schema": PRIVATE, "sport", "created", "seeds": [{"seed": int, "salt": 32 hex}, ...]}: outside git
                (tools/seeds.py keeps it in $RO_SEEDS_DIR/<sport>.hidden_seeds.json, mode 0600)
  commitments   one per seed, in set order: sha256("ro-hidden-seeds/1|<sport>|<seed>|<salt>"); the salt (128 random
                bits) makes a commitment say nothing about its seed
  registration  sha256 of the commitment list (set_sha256) and the count: sport.toml [official.hidden_seeds]; the list
                itself is public (sports/<sport>/seed_commitments.json, PUBLIC), so a verifier can check membership
                without the set

At run time the runner hands one seed and its salt to the sim service only (RO_SEED, RO_SEED_SALT); the players'
containers never see either. The service records the salt (final.json seed_proof); the verifier recomputes the
commitment and finds it in the registered list (index()), so a match counts as official only on a registered seed. A
match reveals its own seed and salt to whoever reads its record, and nothing about the other seeds. After the season
the private set may be published: anyone can then recompute set_sha256 from it.

Standard library only: the generator copies this file next to the verifier (tests/seeds.py)."""
from __future__ import annotations

import hashlib
import re
import secrets

SCHEMA = "ro-hidden-seeds/1"
PRIVATE = "ro-hidden-seeds-private/1"
PUBLIC = "ro-hidden-seeds-public/1"
SEED_RANGE = (100000, 999999)          # six digits: readable in logs, an int32 for any simulator
HEX = re.compile(r"^[0-9a-f]{64}$")
COMMITMENTS = "seed_commitments.json"  # sports/<sport>/<this>: the public part (public())


def commitment(sport: str, seed: int, salt: str) -> str:
    return hashlib.sha256(f"{SCHEMA}|{sport}|{int(seed)}|{salt}".encode()).hexdigest()


def set_sha256(sport: str, commitments: list[str]) -> str:
    """The registered digest of a seed set: its sport and its commitments in set order."""
    return hashlib.sha256((SCHEMA + "\n" + sport + "\n" + "".join(c + "\n" for c in commitments)).encode()).hexdigest()


def new(sport: str, count: int, avoid=(), created: str = "") -> dict:
    """A fresh private set of `count` distinct seeds (none of `avoid`, e.g. the public development seeds)."""
    if count < 1:
        raise ValueError("a seed set needs at least one seed")
    lo, hi = SEED_RANGE
    used, seeds = {int(x) for x in avoid}, []
    while len(seeds) < count:
        s = lo + secrets.randbelow(hi - lo + 1)
        if s not in used:
            used.add(s)
            seeds.append({"seed": s, "salt": secrets.token_hex(16)})
    return {"schema": PRIVATE, "sport": sport, "created": created, "seeds": seeds}


def check_private(p: dict) -> None:
    if p.get("schema") != PRIVATE or not p.get("sport") or not p.get("seeds"):
        raise ValueError(f"not a private seed set (schema {PRIVATE}, sport, seeds)")
    seen = set()
    for e in p["seeds"]:
        if not isinstance(e.get("seed"), int) or not re.fullmatch(r"[0-9a-f]{32}", str(e.get("salt", ""))):
            raise ValueError(f"bad entry {e!r}: seed int, salt 32 hex")
        if e["seed"] in seen:
            raise ValueError(f"seed {e['seed']} twice")
        seen.add(e["seed"])


def public(p: dict) -> dict:
    """The public part of a private set: what goes into the repository."""
    check_private(p)
    cs = [commitment(p["sport"], e["seed"], e["salt"]) for e in p["seeds"]]
    return {"schema": PUBLIC, "sport": p["sport"], "count": len(cs), "sha256": set_sha256(p["sport"], cs),
            "commitments": cs}


def registered(sport: str, reg: dict) -> list[str]:
    """The commitment list of a registration {sha256, count, commitments}, after checking that it is the registered
    one (its digest and count); ValueError otherwise."""
    cs = list(reg.get("commitments") or [])
    if not all(isinstance(c, str) and HEX.match(c) for c in cs):
        raise ValueError("hidden seeds: commitments must be sha256 hex digests")
    if len(cs) != int(reg.get("count", -1)) or len(set(cs)) != len(cs):
        raise ValueError(f"hidden seeds: {len(cs)} commitments, count {reg.get('count')}")
    if set_sha256(sport, cs) != reg.get("sha256"):
        raise ValueError("hidden seeds: the commitments do not hash to the registered sha256")
    return cs


def index(sport: str, seed, salt, reg: dict) -> int | None:
    """The position of (seed, salt) in the registered set, None if it is not a member (or the registration is
    inconsistent: then nothing is a member)."""
    if not salt or seed is None:
        return None
    try:
        cs = registered(sport, reg)
        return cs.index(commitment(sport, int(seed), str(salt)))
    except (ValueError, TypeError):
        return None


def resolve(p: dict, i: int, reg: dict | None = None) -> tuple[int, str]:
    """(seed, salt) of entry i of a private set; with a registration, also checks that the set is the registered one."""
    check_private(p)
    if not 0 <= i < len(p["seeds"]):
        raise IndexError(f"the set has {len(p['seeds'])} seeds (0..{len(p['seeds']) - 1}); asked for {i}")
    if reg is not None and public(p)["sha256"] != reg.get("sha256"):
        raise ValueError("this private seed set is not the registered one (sha256 differs)")
    e = p["seeds"][i]
    return int(e["seed"]), str(e["salt"])
