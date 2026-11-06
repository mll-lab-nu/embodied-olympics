"""framework/growth: scores, the plan, the capability tree, the retest.toml files (no match is run).

    python3 -m pytest framework/growth/tests -q      (or python3 framework/growth/tests/test_growth.py)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.growth import captree, collect, config as C, plan as P, queue as Q, score as S  # noqa: E402


def test_share_and_ratio():
    assert S.share(0, 0) == 0.5
    assert S.share(3, 1) == 0.75
    assert S.share(0, 4) == 0.0
    assert S.share(-1, 2) is None
    assert S.ratio(30, 60) == 0.5
    assert S.ratio(50, 100, "lower") == 2.0
    assert S.ratio(None, 100, "lower", dnf=0.0) == 0.0
    assert S.ratio(5, 0) is None


def test_boot_paired():
    b = S.boot({1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8})
    assert abs(b["mean"] - 0.5) < 1e-9 and b["lo"] < 0.5 < b["hi"] and b["n"] == 4
    assert S.boot({1: 0.3})["lo"] is None
    p = S.paired({1: 0.1, 2: 0.2, 3: 0.1, 4: 0.2}, {1: 0.6, 2: 0.7, 3: 0.6, 4: 0.8, 5: 0.0})
    assert p["n"] == 4 and p["sig"] and p["mean"] > 0.4
    j = S.boot_joint({"L2": {1: 1.0, 2: 1.0}, "L3": {1: 0.0, 2: 0.0}})
    assert j["mean"] == 0.5 and j["n"] == 2
    # reproducible
    assert S.boot({1: 0.2, 2: 0.9, 3: 0.4}) == S.boot({1: 0.2, 2: 0.9, 3: 0.4})


def _cfg(kind="duel"):
    nodes = [{"id": f"n{i}", "layer": (i + 1) // 2 + (i + 1) % 2 * 0, "card": ["C1"], "source": "record",
              "metric": "x", "op": ">=", "value": 1} for i in range(8)]
    for i, n in enumerate(nodes):
        n["layer"] = i // 2 + 1
    nodes[6] = {"id": "n6", "layer": 4, "card": ["C1"], "source": "score", "tier": "middle", "op": ">=", "value": 0.5}
    nodes[7] = {"id": "n7", "layer": 4, "card": ["C1"], "source": "score", "tier": "strongest", "op": ">=",
                "value": 0.5}
    for n in nodes:
        n.update(en=n["id"], crit_en="-")                 # English only: other languages are optional
    return {"schema": C.SCHEMA, "sport": "toy", "kind": kind, "status": "filled",
            "retest": {"task": "toy-match", "seeds": [9101, 9102, 9103, 9104], "plays_as": "A",
                       "checkpoints": ["kickoff:1", "final:1", "final:3", "final:5", "final:last"],
                       "opponent": [{"tier": "middle", "id": "L2", "level": 2},
                                    {"tier": "strong", "id": "L3", "level": 3},
                                    {"tier": "strongest", "id": "PP", "level": 23, "retest_only": True}]},
            "capabilities": {"primary": ["C1"], "secondary": [], "excluded": ["C9"]}, "node": nodes}


def test_config_check():
    cfg = _cfg()
    assert C.check(cfg) == []
    bad = json.loads(json.dumps(cfg))
    bad["capabilities"]["primary"].append("C2")
    bad["node"].pop()
    errs = C.check(bad)
    assert any("8" in e for e in errs) and any("C2" in e for e in errs)
    bad["capabilities"]["uncovered"] = {"C2": "no record field yet"}
    assert not any("primary capability C2" in e for e in C.check(bad))


def test_other_language_texts_optional():
    cfg = _cfg()
    cfg["node"][0].update(fr="noeud", crit_fr="critere")          # a translated text where a sport adds one
    assert C.check(cfg) == []
    assert C.text(cfg["node"][0], "fr") == "noeud" and C.text(cfg["node"][1], "fr") == "n1"   # falls back to English
    assert C.text(cfg["node"][0], "fr", "crit_") == "critere" and C.text(cfg["node"][1], "fr", "crit_") == "-"
    card = C.card_view(cfg)
    assert card["nodes"][0]["fr"] == "noeud" and "fr" not in card["nodes"][1]
    assert "id" in card["nodes"][0] and C.lang_fields({"id": "x", "op": ">=", "en": "e", "fr": "f"}) == {"fr": "f"}


def test_repo_configs():
    cfgs = C.all_configs()
    assert cfgs, "no retest.toml found"
    for s, c in cfgs.items():
        errs = C.check(c)
        if c.get("status", "filled") == "filled":
            assert errs == [], (s, errs)
        v = C.card_view(c)
        assert v["sport"] == s and len(v["nodes"]) == 8


def test_checkpoints_and_plan():
    with tempfile.TemporaryDirectory() as td:
        runs = []
        for m in range(1, 8):
            d = Path(td) / f"F-M{m}" / "run-1"
            (d / "world").mkdir(parents=True)
            (d / "world" / "final.json").write_text("{}")
            (d / "analysis.json").write_text(json.dumps(
                {"seats": {"A": {"programs": {"deploys": [{"n": 3, "phase": "prep"}, {"n": 4, "phase": "match"}]}}}}))
            runs.append(str(d))
        cps = P.checkpoints(["kickoff:1", "final:1", "final:3", "final:5", "final:last"], runs, "A")
        assert [c["cp"] for c in cps] == ["kickoff:1", "final:1", "final:3", "final:5", "final:7"]
        assert cps[0]["which"] == "deploy:4" and cps[1]["which"] == "final"
        short = P.checkpoints(["kickoff:1", "final:1", "final:3", "final:5", "final:last"], runs[:2], "A")
        assert [c["cp"] for c in short] == ["kickoff:1", "final:1", "final:2"]
        lines = {"tree": td, "lines": [{"id": "L", "seat": "A", "matches": runs}]}
        jobs = P.plan(lines, _cfg())
        assert len(jobs) == 5 * 3 * 4 and len({j["id"] for j in jobs}) == len(jobs)
        mini = P.plan(lines, _cfg(), tiers=["middle"], seeds=[9101, 9102])
        assert len(mini) == 5 * 2 and all(j["level"] == 2 for j in mini)


def test_tree_and_summary():
    cfg = _cfg()
    rows = []
    for cp, val in (("kickoff:1", 0.0), ("final:1", 0.6)):
        for opp, tier in (("L2", "middle"), ("PP", "strongest")):
            for s in (9101, 9102, 9103):
                rows.append({"id": f"{cp}{opp}{s}", "kind": "replay", "line": "L", "cp": cp, "opponent": opp,
                             "tier": tier, "seed": s, "unit": None, "valid": True, "value": val if opp == "L2" else 0.1,
                             "features": {"x": 2 if cp == "final:1" else 0}})
    sm = collect.summarise(rows, cfg)
    assert sm["order"]["L"] == ["kickoff:1", "final:1"]
    assert abs(sm["scores"]["L"]["final:1"]["per_opponent"]["L2"]["mean"] - 0.6) < 1e-9
    assert sm["paired"]["L"]["final:1"]["per_opponent"]["L2"]["sig"]
    tr = captree.evaluate(rows, sm, cfg)
    assert tr["L"]["kickoff:1"]["depth"] == 0
    st = tr["L"]["final:1"]["nodes"]
    assert st["n0"]["status"] == "pass" and st["n6"]["status"] == "pass" and st["n7"]["status"] == "fail"
    assert tr["L"]["final:1"]["depth"] == 7
    assert captree.depth(["pass", "untested", "pass", "fail", "pass"]) == 3


def test_solo_ratio():
    cfg = _cfg("solo")
    cfg["retest"].update(reference="oracle", direction="lower", units=[{"id": "t0"}, {"id": "t1"}])
    rows = [{"kind": "reference", "line": "reference", "cp": None, "unit": u, "seed": s, "valid": True, "value": 100.0}
            for u in ("t0", "t1") for s in (1, 2)]
    rows += [{"kind": "replay", "line": "L", "cp": "final:1", "unit": u, "seed": s, "valid": True, "value": 125.0,
              "opponent": None, "tier": None} for u in ("t0", "t1") for s in (1, 2)]
    sm = collect.summarise(rows, cfg)
    assert abs(sm["scores"]["L"]["final:1"]["overall"]["mean"] - 0.8) < 1e-9


def test_res_write_is_atomic():
    """A reader of res/<id>.json (eo growth status / collect while the queue runs) never sees a partial file."""
    import threading  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "j1.json"
        Q.write_res(f, {"tries": 0, "pad": "x" * 200_000})
        stop, bad = threading.Event(), []

        def writer():
            n = 0
            while not stop.is_set():
                n += 1
                Q.write_res(f, {"tries": n, "pad": "x" * 200_000})

        t = threading.Thread(target=writer)
        t.start()
        try:
            for _ in range(300):
                try:
                    json.loads(f.read_text())
                except ValueError as e:
                    bad.append(str(e))
        finally:
            stop.set()
            t.join()
        assert not bad, bad[:3]
        assert [p.name for p in Path(d).iterdir()] == ["j1.json"]          # no tmp file left behind

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
