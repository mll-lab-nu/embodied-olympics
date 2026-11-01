"""The robot library's preset policy catalog (bodies/policies.toml; Chi 10-31): which platform policies exist, the bodies
each fits, the sentence the seat instruction states for it, the commands it provides, its source and the files that go
into a seat, each by sha256. A sport's Engineer seat gets the ones its sport.toml lists ([seat.low] policies, default
[]); tools/generate.py and framework/task/practice.py enforce the list. Standard library only.

    load(path=None) -> Catalog                      the catalog (cached per path)
    Catalog.get(pid) -> dict                        one entry (KeyError on an unknown id)
    Catalog.fitting(bodies) -> [dict]               the entries that fit any of these bodies
    Catalog.files(pid, bodies=None) -> [dict]       an entry's files ({body, path, role, sha256}), for these bodies
    Catalog.policy_hashes(bodies=None, roles=...)   {sha256: {pid, ...}} of the entries' files (licences left out)
    Catalog.problems(ids, bodies) -> [str]          a sport's list against the catalog: unknown ids, repeats, an id
                                                    that fits none of the sport's bodies, a missing requirement
    Catalog.commands(ids) -> {command: [pid, ...]}  the commands these entries provide
    check(path=None) -> [str]                       the catalog itself: ids, bodies, files exist, sha256 matches
    table_md(path=None) -> str                      the "allowed policies" table (bodies/README.md, docs/)
    record(entry, bodies) -> dict                   an entry as a Task records it (manifest.json sources.policies)

    python3 -m bodies.policies check                exit 1 on a catalog problem
    python3 -m bodies.policies table                print the table
"""
from __future__ import annotations

import hashlib
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PATH = HERE / "policies.toml"
SCHEMA = "ro-policies/1"
ROLES = ("code", "params", "weights", "config", "licence")
NOT_COUNTED = ("licence",)                 # the same licence text ships with several policies
SOURCE_KINDS = ("release", "platform-trained", "platform")
KEYS = ("id", "title", "bodies", "prompt", "commands", "service", "requires", "source", "files")
TABLE_BEGIN = "<!-- policies table: python3 -m bodies.policies table -->"
TABLE_END = "<!-- /policies table -->"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Catalog:
    def __init__(self, data: dict, path: Path):
        self.path = Path(path)
        self.data = data
        self.entries = [dict(e) for e in data.get("policy") or []]
        self.by_id = {}
        for e in self.entries:
            self.by_id.setdefault(str(e.get("id")), e)

    @property
    def ids(self) -> list[str]:
        return [str(e.get("id")) for e in self.entries]

    def get(self, pid: str) -> dict:
        if pid not in self.by_id:
            raise KeyError(f"unknown policy {pid!r} (bodies/policies.toml has: {', '.join(self.ids)})")
        return self.by_id[pid]

    def fitting(self, bodies) -> list[dict]:
        bs = set(bodies or [])
        return [e for e in self.entries if bs & set(e.get("bodies") or [])]

    def files(self, pid: str, bodies=None) -> list[dict]:
        bs = None if bodies is None else set(bodies)
        return [dict(f) for f in self.get(pid).get("files") or [] if bs is None or f.get("body") in bs]

    def policy_hashes(self, bodies=None, counted_only: bool = True) -> dict:
        """{sha256: {pid, ...}} of the entries' files (for these bodies; licences left out unless counted_only is
        False)."""
        out: dict = {}
        for e in self.entries:
            for f in self.files(e["id"], bodies):
                if counted_only and f.get("role") in NOT_COUNTED:
                    continue
                out.setdefault(str(f["sha256"]), set()).add(e["id"])
        return out

    def commands(self, ids) -> dict:
        out: dict = {}
        for pid in ids or []:
            for c in (self.get(pid).get("commands") or {}):
                out.setdefault(str(c), []).append(pid)
        return out

    def problems(self, ids, bodies) -> list[str]:
        """A sport's [seat.low] policies against the catalog and the sport's bodies."""
        bad = []
        if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
            return [f"[seat.low] policies must be a list of policy ids, not {ids!r}"]
        if len(set(ids)) != len(ids):
            bad.append(f"[seat.low] policies repeats an id: {ids}")
        bs = sorted(set(bodies or []))
        for pid in ids:
            if pid not in self.by_id:
                bad.append(f"[seat.low] policies: unknown policy {pid!r} (bodies/policies.toml has: "
                           f"{', '.join(self.ids)})")
                continue
            e = self.by_id[pid]
            if not set(e.get("bodies") or []) & set(bs):
                bad.append(f"[seat.low] policies: {pid!r} fits {', '.join(e.get('bodies') or [])}, not this sport's "
                           f"bodies ({', '.join(bs) or 'none'})")
            for r in e.get("requires") or []:
                if r not in ids:
                    bad.append(f"[seat.low] policies: {pid!r} needs {r!r}, which the list does not have")
        return bad


_cache: dict = {}


def load(path=None) -> Catalog:
    p = Path(path) if path else PATH
    key = str(p.resolve())
    if key not in _cache:
        _cache[key] = Catalog(tomllib.loads(p.read_text()), p)
    return _cache[key]


def known_bodies() -> set:
    return {d.name for d in HERE.iterdir() if d.is_dir() and (d / "body.toml").is_file()}


def check(path=None) -> list[str]:
    """The catalog's own problems ([] = clean)."""
    cat = load(path)
    bad = []
    if cat.data.get("schema") != SCHEMA:
        bad.append(f"schema must be {SCHEMA!r}")
    seen = set()
    bodies = known_bodies()
    for e in cat.entries:
        pid = str(e.get("id") or "")
        where = f"policy {pid or '?'}"
        if not pid or not pid.replace("_", "").isalnum() or pid != pid.lower():
            bad.append(f"{where}: id must be lower-case letters, digits and _")
        if pid in seen:
            bad.append(f"{where}: id repeats")
        seen.add(pid)
        for k in e:
            if k not in KEYS:
                bad.append(f"{where}: unknown key {k!r} (known: {', '.join(KEYS)})")
        for k in ("title", "prompt", "source", "files", "bodies"):
            if not e.get(k):
                bad.append(f"{where}: {k} missing")
        for b in e.get("bodies") or []:
            if b not in bodies:
                bad.append(f"{where}: body {b!r} is not a robot library entry (bodies/<name>/body.toml)")
        prompt = str(e.get("prompt") or "")
        if prompt and (not prompt[0].isupper() or not prompt.endswith(".") or "\n" in prompt):
            bad.append(f"{where}: prompt must be one sentence (capital first letter, a full stop at the end)")
        if not isinstance(e.get("commands", {}), dict):
            bad.append(f"{where}: commands must be a table {{command = \"its fields\"}}")
        src = e.get("source") or {}
        kind = src.get("kind")
        if kind not in SOURCE_KINDS:
            bad.append(f"{where}: source.kind must be one of {SOURCE_KINDS}")
        elif kind == "release" and not all(src.get(k) for k in ("repo", "commit", "licence")):
            bad.append(f"{where}: a released policy names its repo, commit and licence")
        elif kind == "platform-trained" and not src.get("record"):
            bad.append(f"{where}: a platform-trained policy names its training record")
        elif kind == "platform" and not src.get("note"):
            bad.append(f"{where}: the platform's own code says what it is (note)")
        for r in e.get("requires") or []:
            if r not in cat.by_id:
                bad.append(f"{where}: requires unknown {r!r}")
        fb = set()
        for f in e.get("files") or []:
            fw = f"{where}: file {f.get('path')}"
            if f.get("role") not in ROLES:
                bad.append(f"{fw}: role must be one of {ROLES}")
            if f.get("body") not in (e.get("bodies") or []):
                bad.append(f"{fw}: body {f.get('body')!r} is not one of the entry's bodies")
            fb.add(f.get("body"))
            p = REPO / str(f.get("path") or "")
            if not p.is_file():
                bad.append(f"{fw}: no such file")
            elif sha256_file(p) != f.get("sha256"):
                bad.append(f"{fw}: sha256 {f.get('sha256')} but the file has {sha256_file(p)} (update the catalog "
                           "with the file)")
        for b in e.get("bodies") or []:
            if b not in fb:
                bad.append(f"{where}: no files for body {b!r}")
            elif not [f for f in e.get("files") or [] if f.get("body") == b and f.get("role") not in NOT_COUNTED]:
                bad.append(f"{where}: body {b!r} has only licence files")
    return bad


def _source_text(src: dict) -> str:
    kind = src.get("kind")
    if kind == "release":
        repo = str(src.get("repo", "")).replace("https://github.com/", "").replace("https://huggingface.co/", "")
        return f"{repo} @ `{str(src.get('commit', ''))[:9]}`, {src.get('licence')}"
    if kind == "platform-trained":
        return "platform-trained: " + str(src.get("record", "")).split(":")[0]
    return "platform code: " + str(src.get("note", "")).split(";")[0].split("(")[0].strip()


def table_md(path=None) -> str:
    """The allowed-policies table, generated from the catalog."""
    cat = load(path)
    rows = ["| id | policy | bodies | commands | source | files in the seat |", "|---|---|---|---|---|---|"]
    for e in cat.entries:
        cmds = ", ".join(f"`{c}`" for c in (e.get("commands") or {})) or "none"
        files = sorted({Path(f["path"]).name for f in e.get("files") or []})
        rows.append(f"| `{e['id']}` | {e['title']} | {', '.join(e['bodies'])} | {cmds} | {_source_text(e['source'])} "
                    f"| {', '.join(files)} |")
    return "\n".join(rows) + "\n"


def table_in(text: str) -> str | None:
    """The generated table between the markers of a document, None without them."""
    if TABLE_BEGIN not in text or TABLE_END not in text:
        return None
    return text.split(TABLE_BEGIN, 1)[1].split(TABLE_END, 1)[0].strip("\n") + "\n"


def record(entry: dict, bodies) -> dict:
    """An entry as a Task records it: id, source and the files for the task's bodies (manifest.json)."""
    bs = set(bodies or [])
    return {"id": entry["id"], "decl": "bodies/policies.toml", "source": dict(entry.get("source") or {}),
            "commands": sorted(entry.get("commands") or {}),
            "files": [{"path": f["path"], "role": f["role"], "sha256": f["sha256"]}
                      for f in entry.get("files") or [] if f.get("body") in bs]}


def main(argv) -> int:
    cmd = argv[0] if argv else "check"
    if cmd == "check":
        bad = check()
        for b in bad:
            print(f"FAIL [policies] {b}")
        print(f"policies: {len(load().entries)} entries, {len(bad)} problem(s)")
        return 1 if bad else 0
    if cmd == "table":
        sys.stdout.write(table_md())
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
