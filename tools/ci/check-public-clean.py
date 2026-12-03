#!/usr/bin/env python3
"""Public-release hygiene: scan the tracked files for what a community checkout must not carry.

  check-public-clean.py [--root DIR] [--json OUT] [--report-only] [--summary] [--paths PREFIX ...]
                        [--denylist FILE ...] [--category CAT ...] [--max-per-file N]

Categories (one finding per hit, with file:line, a kind and an area):
  cjk          CJK characters: unified ideographs (incl. extension A), CJK punctuation, kana, fullwidth forms.
               kind = comment / string / doc / data / text / filename; gz members are scanned as text too.
  denylist     generic rules (tools/ci/public_denylist.txt: personal directories, e-mail addresses) and the site-
               or person-specific names of lists kept outside the repository (--denylist FILE or
               RO_PUBLIC_DENYLIST=F1:F2). The rule's own category (host, user, cluster, ...) is the subtype.
  ipv4         IPv4 addresses outside loopback 127/8, RFC 1918, 0.0.0.0, link-local, multicast, broadcast and the
               documentation ranges (192.0.2/24, 198.51.100/24, 203.0.113/24); version-like strings are skipped.
  secret       secret-shaped tokens (sk-, sk-ant-, xox?-, AKIA/ASIA, ghp_/gho_/ghs_/github_pat_, hf_, AIza, JWT,
               PEM private keys, long opaque values assigned to *key/token/secret/password*). The value is NEVER
               printed or stored: only file:line and the token type. Subtype "likely-fake" marks a value that looks
               like a test dummy (repeated or sequential characters, XXXX, ABC...).
  secret_file  tracked files that are credential stores by name (.env, *.pem, id_rsa, .netrc, credentials.json, ...);
               templates (.env.example, *.example.*) are allowed but their contents are scanned like any file.

A line that carries the marker "public-clean: allow" is skipped (deliberate fake values in tests). Files whose text
must stay verbatim (licence and NOTICE attributions) cannot carry a marker: tools/ci/public_allowlist.txt names them,
one rule per line `<path glob> <category> <line regex>`; a finding whose file, category and line text match a rule is
counted as allowed, not as a finding (--show-allowed lists them). The checker itself and the denylist / allowlist
files are not scanned. Exit status: 1 when anything is found, unless --report-only (CI: strict, tools/ci/run_all.sh)."""
import argparse, gzip, io, ipaddress, json, os, re, subprocess, sys, tokenize
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
DEFAULT_DENYLIST = HERE.parent / "public_denylist.txt"
DEFAULT_ALLOWLIST = HERE.parent / "public_allowlist.txt"
ALLOW_MARK = "public-clean: allow"

# --- CJK -----------------------------------------------------------------------------------------------------------
CJK_RANGES = "　-〿぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯"
CJK = re.compile(f"[{CJK_RANGES}]+")
DOC_EXT = {".md", ".rst", ".txt", ".html", ".htm", ".tex", ".adoc"}
DATA_EXT = {".json", ".jsonl", ".csv", ".tsv", ".ndjson"}
COMMENT_LEAD = ("#", "//", "/*", "*", "<!--", "--", ";", "%")

# --- secrets --------------------------------------------------------------------------------------------------------
SECRET_RX = [
    ("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("openai-key", re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}")),
    ("slack-token", re.compile(r"\bxox[abprsoe]-[A-Za-z0-9-]{10,}")),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}")),
    ("huggingface-token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{15,}\.eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}")),
    ("private-key", re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
]
ASSIGN_RX = re.compile(
    r"(?i)(?:api[_-]?key|secret|token|passw(?:or)?d|auth|credential|access[_-]?key)[\w.-]*[\"']?\s*[:=]\s*"
    r"[\"']?([A-Za-z0-9+/_=.-]{32,})")
# lower-case substrings one of which every match of the regex contains (cheap prefilter on the whole file)
SECRET_HINTS = [(("sk-ant-",), SECRET_RX[0][1]), (("sk-",), SECRET_RX[1][1]), (("xox",), SECRET_RX[2][1]),
                (("akia", "asia"), SECRET_RX[3][1]), (("gh", "github_pat_"), SECRET_RX[4][1]),
                (("hf_",), SECRET_RX[5][1]), (("aiza",), SECRET_RX[6][1]), (("eyj",), SECRET_RX[7][1]),
                (("private key",), SECRET_RX[8][1]),
                (("key", "secret", "token", "passw", "auth", "credential"), ASSIGN_RX)]
TOKEN_PREFIX = re.compile(r"^(?:sk-ant-|sk-(?:proj-|svcacct-|admin-)?|xox[a-z]-|AKIA|ASIA|gh[a-z]_|github_pat_|hf_|AIza|eyJ)")
NOT_SECRET_VALUE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64}|sha256:.*|[a-z_.]+|[A-Z_]+|[\w.-]*/[\w./-]*)$")
FAKE_HINT = re.compile(r"(?i)(x{4,}|abc|0123|1234|fake|dummy|test|example|placeholder|redact|(.)\2{5,})")
SECRET_FILE_RX = re.compile(
    r"(?:^|/)(?:\.env(?:\.[\w-]+)?|[\w.-]+\.env|id_(?:rsa|dsa|ecdsa|ed25519)|\.netrc|\.pgpass|\.htpasswd|\.npmrc|"
    r"\.pypirc|credentials(?:\.json|\.toml|\.ya?ml)?|auth\.json|service[-_]account[\w.-]*\.json|"
    r"[\w.-]+\.(?:pem|key|p12|pfx|jks|keystore|kdbx))$")
SECRET_FILE_OK = re.compile(r"(?i)(?:\.example|\.sample|\.template|\.dist)(?:\.[\w]+)?$|(?:^|/)example[\w.-]*$")

# --- IPv4 -----------------------------------------------------------------------------------------------------------
IPV4 = re.compile(r"(?<![\w.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\w]|\.\d)")
DOC_NETS = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]
VERSION_CTX = re.compile(r"(?i)(version|==|>=|<=|~=|\bv\d|release|@\d|sha|digest|\bpip\b|\bapt\b|\.deb\b|licen[cs]e)")
# well-known public resolvers: generic (not site-specific) but still reported for review
WELL_KNOWN_IP = {"1.1.1.1", "1.0.0.1", "8.8.8.8", "8.8.4.4", "9.9.9.9"}

BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".webm", ".mov", ".npz", ".npy", ".pt", ".pth",
              ".onnx", ".stl", ".obj", ".dae", ".glb", ".gltf", ".ttf", ".otf", ".woff", ".woff2", ".pdf", ".zip",
              ".tar", ".tgz", ".xz", ".bz2", ".so", ".bin", ".pkl", ".ico", ".blend", ".hdr", ".exr", ".ogg",
              ".wav", ".mp3", ".msh", ".skn", ".ply", ".pyc"}
GZ_MAX = 64 << 20            # decompress at most 64 MiB of a .gz member


def load_denylists(paths):
    rules = []
    for p in paths:
        for n, line in enumerate(Path(p).read_text().splitlines(), 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) not in (3, 4) or parts[1] not in ("high", "review"):
                sys.exit(f"{p}:{n}: bad denylist rule (want: <category> high|review <regex> [hints])")
            hints = tuple(h for h in parts[3].lower().split(",") if h) if len(parts) == 4 else ()
            try:
                rules.append((parts[0], parts[1], re.compile(parts[2]), hints))
            except re.error as e:
                sys.exit(f"{p}:{n}: bad regex: {e}")
    return rules


def load_allowlist(path):
    """[(path glob, category, line regex)] from an allowlist file (missing file: no rules)."""
    rules = []
    if not Path(path).is_file():
        return rules
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 2)
        if len(parts) != 3 or parts[1] not in ("cjk", "denylist", "ipv4", "secret", "secret_file"):
            sys.exit(f"{path}:{n}: bad allowlist rule (want: <path glob> <category> <line regex>)")
        try:
            rules.append((parts[0], parts[1], re.compile(parts[2])))
        except re.error as e:
            sys.exit(f"{path}:{n}: bad regex: {e}")
    return rules


def split_allowed(root, findings, rules):
    """(findings, allowed): a finding is allowed when a rule's glob matches its file, the category matches and the
    rule's regex matches (re.search) the finding's line of the file."""
    if not rules:
        return findings, []
    from fnmatch import fnmatchcase
    cache, keep, allowed = {}, [], []
    for f in findings:
        ok = False
        for glob, cat, rx in rules:
            if cat != f["category"] or not fnmatchcase(f["file"], glob) or not f.get("line"):
                continue
            if f["file"] not in cache:
                try:
                    cache[f["file"]] = (root / f["file"]).read_text(errors="replace").splitlines()
                except OSError:
                    cache[f["file"]] = []
            lines = cache[f["file"]]
            if f["line"] <= len(lines) and rx.search(lines[f["line"] - 1]):
                ok = True
                break
        (allowed if ok else keep).append(f)
    return keep, allowed


def tracked_files(root):
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [f for f in out.decode("utf-8", "surrogateescape").split("\0") if f]


def area_of(rel):
    parts = rel.split("/")
    if len(parts) == 1:
        return "(top)"
    if parts[0] in ("sports", "docs", "framework", "tools", "bodies", "players", "renderers") and len(parts) > 2:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def flags_of(rel):
    low = rel.lower()
    f = []
    if re.search(r"(?:^|/)(?:golden|goldens|fixtures?|recorded|episodes?)(?:/|$)|episode\.jsonl", low):
        f.append("golden")
    if re.search(r"(?:^|/)tasks/[^/]+/(?:instruction\.md|task\.toml|environment/)|instruction|prompt|"
                 r"(?:^|/)rules?[\w-]*\.(?:md|txt|ya?ml|toml)$|(?:^|/)brief|seat", low):
        f.append("seat-facing?")
    if "/tests/" in "/" + low or re.search(r"(?:^|/)test_[\w-]+\.py$", low):
        f.append("test")
    return f


def py_cjk_kinds(text):
    """line -> set of kinds for the CJK spans in a Python file (comment / string), via tokenize."""
    kinds = defaultdict(set)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type in (tokenize.COMMENT, tokenize.STRING) or tok.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
                if CJK.search(tok.string):
                    k = "comment" if tok.type == tokenize.COMMENT else "string"
                    for ln in range(tok.start[0], tok.end[0] + 1):
                        kinds[ln].add(k)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    return kinds


def guess_kind(rel, line, ext):
    if ext in DOC_EXT:
        return "doc"
    if ext in DATA_EXT:
        return "data"
    s = line.lstrip()
    if s.startswith(COMMENT_LEAD):
        return "comment"
    m = CJK.search(line)
    if m:
        before = line[:m.start()]
        if before.count('"') % 2 or before.count("'") % 2:
            return "string"
        if re.search(r"\s(?:#|//)\s", before) or before.rstrip().endswith(("#", "//")):
            return "comment"
    return "text"


def ip_class(octets):
    """'public-ip', 'well-known-public' or None (not an address worth reporting). Dotted rule / section numbers
    (ITTF 2.10.1.6, SSL rules 8.4.3.4) look like addresses whose octets are all small: those are not reported."""
    if not ip_public(octets):
        return None
    ip = ".".join(str(int(o)) for o in octets)
    if ip in WELL_KNOWN_IP:
        return "well-known-public"
    if all(int(o) < 20 for o in octets):
        return None
    return "public-ip"


def ip_public(octets):
    try:
        ip = ipaddress.ip_address(".".join(str(int(o)) for o in octets))
    except ValueError:
        return False
    if any(int(o) > 255 for o in octets):
        return False
    if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_unspecified \
            or ip.is_reserved or str(ip) == "255.255.255.255" or any(ip in n for n in DOC_NETS):
        return False
    if octets[0] in ("255",) or str(ip).startswith("255."):
        return False
    return True


def read_text(path):
    """(text, note) of a tracked file, or (None, why) for a binary / unreadable one. .gz members are decompressed."""
    ext = path.suffix.lower()
    if ext in BINARY_EXT:
        return None, "binary"
    try:
        data = path.read_bytes()
    except OSError as e:
        return None, f"unreadable: {e.__class__.__name__}"
    note = ""
    if ext == ".gz":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as g:
                data = g.read(GZ_MAX)
            note = "gz"
        except (OSError, EOFError):
            return None, "binary"
    if b"\0" in data[:8192]:
        return None, "binary"
    return data.decode("utf-8", "replace"), note


class Scan:
    def __init__(self, rules, cats, max_per_file, max_mb=0):
        self.rules, self.cats, self.max_per_file, self.max_mb = rules, cats, max_per_file, max_mb
        self.skipped_large = []
        self.findings = []
        self.skipped = Counter()
        self.per_file = Counter()

    def add(self, rel, line, cat, sub, kind="", match=None, severity="high", extra=None):
        if cat not in self.cats:
            return
        self.per_file[rel] += 1
        f = {"file": rel, "line": line, "category": cat, "subtype": sub, "severity": severity, "area": area_of(rel)}
        if kind:
            f["kind"] = kind
        if match is not None:
            f["match"] = match[:80]
        fl = flags_of(rel)
        if fl:
            f["flags"] = fl
        if extra:
            f.update(extra)
        self.findings.append(f)

    def scan_file(self, root, rel):
        if CJK.search(rel):
            self.add(rel, 0, "cjk", "filename", kind="filename", match=rel)
        if SECRET_FILE_RX.search(rel) and not SECRET_FILE_OK.search(rel):
            self.add(rel, 0, "secret_file", "credential-file-name")
        p = root / rel
        if p.is_symlink() or not p.is_file():
            self.skipped["symlink-or-missing"] += 1
            return
        if self.max_mb and p.stat().st_size > self.max_mb * (1 << 20):
            self.skipped["over --max-mb"] += 1
            self.skipped_large.append(rel)
            return
        text, note = read_text(p)
        if text is None:
            self.skipped[note.split(":")[0]] += 1
            return
        ext = Path(rel[:-3] if note == "gz" else rel).suffix.lower()
        # whole-text passes (the regex engine walks the text once per detector; recorded episodes run to 100s of MB),
        # then each hit is mapped to its line; the per-line detectors run only on the lines a hit or a prefilter names
        hits = []                                          # (offset, kind, payload)
        if "cjk" in self.cats:
            hits += [(m.start(), "cjk", m) for m in CJK.finditer(text)]
        low = text.lower()
        if "denylist" in self.cats:
            for i, (cat, sev, rx, hints) in enumerate(self.rules):
                if hints and not any(h in low for h in hints):
                    continue
                hits += [(m.start(), "deny", (i, m)) for m in rx.finditer(text)]
        if "ipv4" in self.cats:
            hits += [(m.start(), "ip", m) for m in IPV4.finditer(text) if ip_class(m.groups())]
        if "secret" in self.cats:
            for hints, rx in SECRET_HINTS:
                if any(h in low for h in hints):
                    hits += [(m.start(), "sec", None) for m in rx.finditer(text)]
        if not hits:
            return
        hits.sort(key=lambda h: h[0])
        pykinds = py_cjk_kinds(text) if ext == ".py" and any(h[1] == "cjk" for h in hits) else None
        lineno, pos = 1, 0                                 # line number of offset `pos`
        lines = {}                                         # line number -> (start, end, [hits])
        for off, kind, payload in hits:
            lineno += text.count("\n", pos, off); pos = off
            if lineno not in lines:
                s = text.rfind("\n", 0, off) + 1
                e = text.find("\n", off)
                lines[lineno] = (s, len(text) if e < 0 else e, [])
            lines[lineno][2].append((off, kind, payload))
        for n, (s, e, lhits) in lines.items():
            line = text[s:e]
            if ALLOW_MARK in line:
                continue
            spans = [p for _, k, p in lhits if k == "cjk"]
            if spans:
                kind = ("/".join(sorted(pykinds[n])) if pykinds and pykinds.get(n) else
                        ("code" if pykinds is not None else guess_kind(rel, line, ext)))
                if note == "gz":
                    kind = f"{kind} (gz)"
                self.add(rel, n, "cjk", "chars", kind=kind, match=line.strip(),
                         extra={"chars": sum(len(m.group(0)) for m in spans)})
            taken = []
            for _, k, p in sorted((h for h in lhits if h[1] == "deny"), key=lambda h: h[2][0]):
                i, m = p
                if any(m.start() < te and ts < m.end() for ts, te in taken):
                    continue
                taken.append((m.start(), m.end()))
                cat, sev, _, _ = self.rules[i]
                self.add(rel, n, "denylist", cat, match=m.group(0), severity=sev)
            if not VERSION_CTX.search(line):
                for _, k, m in lhits:
                    if k == "ip":
                        sub = ip_class(m.groups())
                        self.add(rel, n, "ipv4", sub, match=m.group(0),
                                 severity="review" if sub == "well-known-public" else "high")
            if any(k == "sec" for _, k, _ in lhits):
                self.scan_secret(rel, n, line)

    def scan_secret(self, rel, n, line):
        seen = []
        for name, rx in SECRET_RX:
            for m in rx.finditer(line):
                if any(m.start() < e and s < m.end() for s, e in seen):
                    continue
                seen.append((m.start(), m.end()))
                body = TOKEN_PREFIX.sub("", m.group(0))
                fake = bool(FAKE_HINT.search(body)) or len(set(body)) < 8
                self.add(rel, n, "secret", "likely-fake" if fake else name, extra={"token_type": name})
        for m in ASSIGN_RX.finditer(line):
            v = m.group(1)
            if any(m.start(1) < e and s < m.end(1) for s, e in seen) or NOT_SECRET_VALUE.match(v):
                continue
            if not (re.search(r"[A-Z]", v) and re.search(r"[a-z]", v) and re.search(r"\d", v)):
                continue                                   # opaque tokens mix cases and digits; names do not
            fake = bool(FAKE_HINT.search(v)) or len(set(v)) < 10
            self.add(rel, n, "secret", "likely-fake" if fake else "assigned-opaque-value",
                     extra={"token_type": "assigned-opaque-value"})


def summarize(findings):
    by_cat = Counter(f["category"] for f in findings)
    by_sub = Counter(f"{f['category']}:{f['subtype']}" for f in findings)
    by_area = defaultdict(Counter)
    files_by_area = defaultdict(lambda: defaultdict(set))
    for f in findings:
        by_area[f["area"]][f["category"]] += 1
        files_by_area[f["area"]][f["category"]].add(f["file"])
    by_file = defaultdict(Counter)
    for f in findings:
        by_file[f["file"]][f["category"]] += 1
    kinds = Counter(f.get("kind", "") for f in findings if f["category"] == "cjk")
    flags = Counter(fl for f in findings for fl in f.get("flags", ()) if f["category"] == "cjk")
    return {
        "by_category": dict(by_cat.most_common()),
        "by_subtype": dict(by_sub.most_common()),
        "by_area": {a: dict(c) for a, c in sorted(by_area.items(), key=lambda kv: -sum(kv[1].values()))},
        "files_by_area": {a: {c: len(s) for c, s in d.items()} for a, d in files_by_area.items()},
        "files_with_findings": len(by_file),
        "top_files": [{"file": k, "total": sum(v.values()), **v}
                      for k, v in sorted(by_file.items(), key=lambda kv: -sum(kv[1].values()))[:60]],
        "cjk_kinds": dict(kinds.most_common()),
        "cjk_flags": dict(flags.most_common()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(HERE.parents[2]))
    ap.add_argument("--json", help="write every finding + the summary to this file")
    ap.add_argument("--report-only", action="store_true", help="always exit 0")
    ap.add_argument("--summary", action="store_true", help="print the counts only, no per-file lines")
    ap.add_argument("--paths", nargs="*", default=[], help="only tracked files under these prefixes")
    ap.add_argument("--denylist", action="append", default=[], help="extra denylist file (repeatable)")
    ap.add_argument("--category", action="append", choices=["cjk", "denylist", "ipv4", "secret", "secret_file"])
    ap.add_argument("--max-per-file", type=int, default=20, help="per-file lines printed in the text report")
    ap.add_argument("--allowlist", default=str(DEFAULT_ALLOWLIST),
                    help="verbatim attributions that stay (default tools/ci/public_allowlist.txt)")
    ap.add_argument("--show-allowed", action="store_true", help="list the allowed findings too")
    ap.add_argument("--max-mb", type=float, default=0,
                    help="skip the contents of files (gz: compressed size) larger than this many MiB; their names are "
                         "still checked (0 = no limit; CI uses a limit, the full inventory none)")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    lists = [DEFAULT_DENYLIST] + [Path(x) for x in a.denylist] + \
            [Path(x) for x in os.environ.get("RO_PUBLIC_DENYLIST", "").split(":") if x]
    rules = load_denylists([p for p in lists if p.is_file()])
    allow_rules = load_allowlist(a.allowlist)
    skip_self = {str(p.resolve()) for p in lists} | {str(HERE), str(Path(a.allowlist).resolve())}
    cats = set(a.category or ["cjk", "denylist", "ipv4", "secret", "secret_file"])
    scan = Scan(rules, cats, a.max_per_file, a.max_mb)
    files = tracked_files(root)
    if a.paths:
        files = [f for f in files if any(f == p.rstrip("/") or f.startswith(p.rstrip("/") + "/") for p in a.paths)]
    for rel in files:
        if str((root / rel).resolve()) in skip_self:
            continue
        scan.scan_file(root, rel)
    scan.findings, allowed = split_allowed(root, scan.findings, allow_rules)
    summ = summarize(scan.findings)
    rev = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"rev": rev, "files_scanned": len(files), "skipped": dict(scan.skipped),
                                            "skipped_large": scan.skipped_large,
                                            "summary": summ, "findings": scan.findings,
                                            "allowed": allowed}, ensure_ascii=False,
                                           indent=1))
    if not a.summary:
        by_file = defaultdict(list)
        for f in scan.findings:
            by_file[f["file"]].append(f)
        for rel in sorted(by_file):
            fs = by_file[rel]
            print(f"{rel}: {len(fs)} finding(s)")
            for f in fs[:a.max_per_file]:
                what = f"{f['category']}/{f['subtype']}" + (f" [{f['kind']}]" if f.get("kind") else "")
                shown = "" if f["category"] in ("secret", "secret_file") or f["category"] == "cjk" else \
                    f" {f.get('match', '')!r}"
                print(f"  {rel}:{f['line']}: {what}{shown}")
            if len(fs) > a.max_per_file:
                print(f"  ... {len(fs) - a.max_per_file} more")
    print(f"public-clean @ {rev[:12]}: {len(files)} tracked file(s) scanned, {summ['files_with_findings']} with findings"
          + (f"; contents skipped: {dict(scan.skipped)}" if scan.skipped else ""))
    for c, n in summ["by_category"].items():
        print(f"  {c:12s} {n}")
    if allowed:
        print(f"  allowed      {len(allowed)} ({Path(a.allowlist).name}: verbatim attributions)")
        if a.show_allowed:
            for f in allowed:
                print(f"    {f['file']}:{f['line']}: {f['category']}/{f['subtype']}")
    print("  by area (top 25):")
    for area, c in list(summ["by_area"].items())[:25]:
        print(f"    {area:40s} " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
    n = len(scan.findings)
    if n and not a.report_only:
        print(f"FAIL [public clean] {n} finding(s)")
        return 1
    print(f"public clean: {n} finding(s)" + (" (report only)" if a.report_only and n else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
