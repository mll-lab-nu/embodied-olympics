"""Entries as the Runner resolves them (fw_pattern_1020.md §3.1 Entry; fwspec entry.schema.yaml).

The one source of entrants is players/players.toml (and players/adapters.toml for what each harness adapter declares):
no runner keeps its own list. A players.toml row becomes a frozen eo-entry/1 record:
    entry_id   = "<id>@v<config_version>"       (oracle -> oracle@v1, opus -> opus@v2)
    entry_digest = sha256(JCS(record without entry_digest)); the harness adapter enters it by its module's digest
The persistent declarations (persistent_start, resume_args, snapshot_include / snapshot_exclude) come from the
adapter's table in adapters.toml (builtin entries: the [builtin] table). An Entry may also be given as a JSON file of
an eo-entry/1 record (a test entry, or a frozen entry from elsewhere).

Nothing here names a harness or a model: the names live in the two TOML files.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import canon

REPO = Path(__file__).resolve().parents[2]
PLAYERS = REPO / "players"
ENTRY_ID = re.compile(r"^([a-z0-9][a-z0-9-]{1,47})@v([0-9]{1,4})$")


def _players_module():
    """players/players.py (loaded under its own name: the repository's `players` package is something else)."""
    spec = importlib.util.spec_from_file_location("eo_players_list", PLAYERS / "players.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PL = None


def pl():
    global _PL
    if _PL is None:
        _PL = _players_module()
    return _PL


@dataclass
class EntryView:
    entry_id: str
    entrant: str
    kind: str                                  # agent | builtin
    record: dict                               # the eo-entry/1 record
    digest: str
    player: dict = field(default_factory=dict)  # the players.toml row (empty for an entry given as a file)

    @property
    def builtin(self) -> bool:
        return self.kind == "builtin"

    @property
    def launch(self) -> dict:
        return self.record.get("launch") or {}

    @property
    def persistence(self) -> dict:
        return self.record.get("persistence") or {}

    @property
    def ref(self) -> dict:
        """The Fixture's EntryRef."""
        return {"entry": self.entry_id, "entry_digest": self.digest}


def roster() -> list[dict]:
    return pl().load()


def legal_ids() -> list[str]:
    """Every entrant name the runners accept (players.toml ids, in file order)."""
    return [p["id"] for p in roster()]


def _provider(model: str) -> str:
    parts = [x for x in str(model or "").split("/") if x]
    return parts[-2] if len(parts) >= 2 else ""


def _adapter_table(p: dict) -> dict:
    tables = pl().adapters()
    name = "builtin" if p.get("harness") == "builtin" else str(p.get("harness"))
    return tables.get(name) or {}


def _adapter_digest(p: dict) -> str:
    ip = str(p.get("agent_import_path") or "")
    f = pl().module_file(ip) if ":" in ip else None
    if f is not None and f.is_file():
        return canon.file_digest(f)
    return canon.digest({"builtin": ip})


def record_of(p: dict) -> dict:
    """The eo-entry/1 record of a players.toml row (fields the row does not have get their schema defaults)."""
    builtin = p.get("harness") == "builtin"
    ad = _adapter_table(p)
    kw = dict(p.get("agent_kwargs") or {})
    rec = {
        "schema": "eo-entry/1",
        "entry_id": f"{p['id']}@v{int(str(p.get('config_version', '1')))}",
        "entrant": p["id"],
        "version": int(str(p.get("config_version", "1"))),
        "kind": "builtin" if builtin else "agent",
        "display_name": p["id"],
        "model": None if builtin else {
            "id": pl().bare_model(p.get("model")),
            "provider": _provider(p.get("model")),
            "route": {"gateway_route": p.get("route") or "default", "deployment": p.get("deployment"),
                      "failover": "same_deployment_pool" if p.get("route") == "azure" else "none"},
            "params": {k: v for k, v in kw.items() if k in ("reasoning_effort",)},
            "provider_memory": "off"},
        "harness": {"name": "builtin" if builtin else p.get("harness"),
                    "version": p.get("harness_version") or "builtin",
                    "adapter": {"ref": p.get("agent_import_path"), "digest": _adapter_digest(p)},
                    "args": kw,
                    "disabled_tools": list(p.get("disabled_tools") or []),
                    "shell_markers": list(ad.get("shell_markers") or [])},
        # scope: players.toml's (a row without account_scope passes its variables to every seat's proxy today: "task",
        # which the draft spec does not allow; reported in the IMPL-RUN handoff). No credentials: "seat".
        "credentials": {"refs": list(p.get("account_env") or []),
                        "scope": p.get("account_scope") or ("task" if p.get("account_env") else "seat")},
        "budget": {"enforcement": "record_only", "max_usd": None, "max_output_tokens": None},
        "launch": {"long_running": True, "session_open": "before_harness",
                   # the resume policy: the row's own (players.toml persistent_start), else its adapter's
                   "persistent_start": p.get("persistent_start") or ad.get("persistent_start") or
                   "new_session_with_memory",
                   **({"resume_args": list(ad["resume_args"])} if ad.get("resume_args") else {})},
        "persistence": {"snapshot_include": list(ad.get("snapshot_include") or ["/app/output", "$HOME"]),
                        "snapshot_exclude": list(ad.get("snapshot_exclude") or []),
                        "snapshot_skip": list(ad.get("snapshot_skip") or [])},
        "needs": {"egress_during_install": not builtin, "gpu": False},
    }
    return rec


def row_of(rec: dict) -> dict:
    """A players.toml-shaped row of an eo-entry/1 record (an entry given as a file): what the launch code reads."""
    h, m = rec.get("harness") or {}, rec.get("model") or {}
    builtin = rec.get("kind") == "builtin"
    return {"id": rec.get("entrant"), "harness": "builtin" if builtin else h.get("name"),
            "harness_version": h.get("version"), "agent_import_path": (h.get("adapter") or {}).get("ref"),
            "model": "" if builtin else m.get("id"), "deployment": (m.get("route") or {}).get("deployment"),
            "route": None if builtin else (m.get("route") or {}).get("gateway_route"),
            "agent_kwargs": dict(h.get("args") or {}), "disabled_tools": list(h.get("disabled_tools") or []),
            "account_env": list((rec.get("credentials") or {}).get("refs") or []),
            "config_version": str(rec.get("version", 1)), "play": ["program"]}


def from_record(rec: dict, player: dict | None = None) -> EntryView:
    body = canon.without(rec, "entry_digest")
    d = canon.digest(body)
    if rec.get("entry_digest") and rec["entry_digest"] != d:
        raise ValueError(f"entry {rec.get('entry_id')}: entry_digest {rec['entry_digest']} != {d}")
    m = ENTRY_ID.match(str(rec.get("entry_id", "")))
    if not m:
        raise ValueError(f"not an entry id: {rec.get('entry_id')!r}")
    p = player if player is not None else row_of(body)
    return EntryView(entry_id=rec["entry_id"], entrant=rec.get("entrant") or m.group(1), kind=rec.get("kind", "agent"),
                     record={**body, "entry_digest": d}, digest=d, player=p)


def entry_store() -> Path:
    """Frozen entries kept by digest (an entry given as a file is stored here when a fixture names it):
    $EO_ENTRY_STORE, default <runs>/_entries."""
    return Path(os.environ.get("EO_ENTRY_STORE") or Path(os.environ.get("EO_RUNS_DIR") or REPO / "runs") / "_entries")


def keep(ev: EntryView, store: Path | None = None) -> Path:
    """Store a frozen entry by its digest, so a fixture's EntryRef resolves to exactly it later."""
    d = Path(store or entry_store())
    p = d / (ev.digest.split(":", 1)[1] + ".json")
    if not p.is_file():
        canon.write_json(p, ev.record)
    return p


def source_row(rec: dict) -> dict | None:
    """The players.toml row a frozen record was made from, when players.toml still defines that entrant identically
    (record_of(row) has the record's digest); else None. A record keeps the bare model id, while the launch needs the
    row's own fields (the adapter's provider-qualified model name, e.g. openrouter/<provider>/<model>): an entry read
    back from the store (`eo run` keeps its entries there) launches exactly as the players.toml entry it is."""
    try:
        want = canon.digest(canon.without(rec, "entry_digest"))
        for p in roster():
            if p.get("id") == rec.get("entrant"):
                return p if canon.digest(record_of(p)) == want else None
    except Exception:  # noqa: BLE001  (a foreign record: launched from its own fields)
        return None
    return None


def resolve(ref: str | dict, store: Path | None = None) -> EntryView:
    """An Entry from a players.toml id ("oracle"), an Entry ID ("oracle@v1": the version must match), an EntryRef
    ({"entry", "entry_digest"}: the digest must match; a stored frozen entry with that digest wins), or a JSON file of
    an eo-entry/1 record."""
    if isinstance(ref, dict):
        if ref.get("entry_digest"):
            p = Path(store or entry_store()) / (str(ref["entry_digest"]).split(":", 1)[-1] + ".json")
            if p.is_file():
                rec = json.loads(p.read_text())
                ev = from_record(rec, source_row(rec))
                if ev.entry_id != ref["entry"]:
                    raise ValueError(f"stored entry {p.name} is {ev.entry_id}, the fixture names {ref['entry']}")
                return ev
        ev = resolve(ref["entry"], store)
        if ref.get("entry_digest") and ref["entry_digest"] != ev.digest:
            raise ValueError(f"entry {ref['entry']}: the fixture pins {ref['entry_digest']}, players.toml gives "
                             f"{ev.digest} (the entry changed since the fixture was made)")
        return ev
    s = str(ref)
    if s.endswith(".json") and Path(s).is_file():
        rec = json.loads(Path(s).read_text())
        return from_record(rec, source_row(rec))
    name, _, ver = s.partition("@v")
    found = [p for p in roster() if p.get("id") == name]
    if not found:
        raise KeyError(f"no entrant {name!r} in players/players.toml (legal: {', '.join(legal_ids())})")
    ev = from_record(record_of(found[0]), found[0])
    if ver and ev.record["version"] != int(ver):
        raise ValueError(f"entry {s}: players.toml has {ev.entry_id}")
    return ev


# ------------------------------------------------------------------ what a backend needs to launch an entry
RESUME = {"resume_session": "last", "new_session_with_memory": "none"}


def resume_policy(ev: EntryView) -> str:
    """The Entry's resume policy as the adapters take it (seat kwarg resume): last | none."""
    return RESUME.get(str(ev.launch.get("persistent_start") or ""), "none")


def seat_env(ev: EntryView, seat: str) -> dict:
    """The per-seat variables the generated compose files read (seat container and its metering proxy):
    PLAYER_MODE_<seat>, THINK_MODEL_<seat> (the model lock), RO_AGENT_SHELLS_<seat> (the adapter's shell markers),
    THINK_CHATGPT_MODEL_<seat>, and THINK_OPENAI_ROUTE_<seat> when the entry names a route."""
    p = ev.player
    out = {f"PLAYER_MODE_{seat}": "oracle" if ev.builtin else "model",
           f"THINK_MODEL_{seat}": "" if ev.builtin else pl().think_model(p),
           f"RO_AGENT_SHELLS_{seat}": ",".join(ev.record["harness"].get("shell_markers") or []),
           f"THINK_CHATGPT_MODEL_{seat}": "" if ev.builtin else pl().chatgpt_model(p)}
    if not ev.builtin and p.get("vendor"):      # a native harness: the user's route (players/credentials.py)
        out[f"THINK_OPENAI_ROUTE_{seat}"] = pl().vendor_route(p)
    elif not ev.builtin and p.get("route"):     # a fixed route; its effort cap (players.toml `effort`) as for a vendor
        out[f"THINK_OPENAI_ROUTE_{seat}"] = p["route"] + (f";effort={p['effort']}" if p.get("effort") else "")
    return out


def harbor_seat_args(ev: EntryView, seat: str) -> list[str]:
    """Harbor's --seat / --seat-kwarg arguments (players.py seat-args: one source with the legacy runners)."""
    return pl().seat_args(ev.player, seat)


def expand_home(paths, home: str) -> list[str]:
    """$HOME in an adapter's snapshot paths -> the seat user's home directory."""
    return [str(x).replace("$HOME", home.rstrip("/") or "/") for x in paths or []]


def env_flag(name: str, default: str = "") -> str:
    return os.environ.get(name, default)
