"""Unit tests of the Judge (framework/judge): every fault class, the void scopes, the rules of 10-20, the input checks,
the re-judging contract (normalized verdict bytes), review diagnostics, projections and the verifier entry.
Standard library only (jsonschema, when installed, also validates every verdict against eo-verdict/1).

    python3 framework/judge/tests/test_judge.py          (from the repository root)
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from framework.judge import canon, evidence, gateway, legacy_verdict, leaderboard_rows, reward, review  # noqa: E402
from framework.judge import verdict as V  # noqa: E402
from framework.judge.tests import fixtures as fx  # noqa: E402

try:
    import jsonschema  # type: ignore
    SCHEMA = json.loads((ROOT / "framework/judge/schema/eo-verdict-1.schema.json").read_text())
except ImportError:                                   # pragma: no cover
    jsonschema = SCHEMA = None


def judge_trial(final, **kw):
    t = fx.write_trial(fx.tmpdir(), final, **kw)
    v = V.judge(evidence.load(t))
    check_schema(v)
    return v


def check_schema(v):
    if jsonschema is not None:
        errs = sorted(jsonschema.Draft7Validator(SCHEMA).iter_errors(v), key=lambda e: list(e.path))
        assert not errs, [f"{list(e.path)}: {e.message[:200]}" for e in errs[:5]]


def codes(v):
    return [(f["class"], f["code"], f["effect"]) for f in v["faults"]]


def reseal(run, drop=(), add=()):
    """Take sealed files out of a Run (deleted, recorded as missing) or add files to its evidence index."""
    man = json.loads((run / "evidence.json").read_text())
    for rel in drop:
        (run / rel).unlink()
        row = next(i for i in man["items"] if i["path"] == rel)
        man["items"].remove(row)
        man["missing"].append({"name": row["name"], "reason": "not collected"})
    for name, rel in add:
        man["items"].append({"name": name, "path": rel, "producer": "runner", "trust": "observed"})
    for i in man["items"]:                                  # files rewritten since write_run sealed them
        i["digest"] = canon.file_digest(run / i["path"])
    man["evidence_digest"] = canon.digest({"items": man["items"], "missing": man["missing"]})
    (run / "evidence.json").write_text(json.dumps(man))
    rec = json.loads((run / "run.json").read_text())
    rec["evidence"]["digest"] = man["evidence_digest"]
    (run / "run.json").write_text(json.dumps(rec))


class Completed(unittest.TestCase):
    def test_completed_duel_is_valid(self):
        v = judge_trial(fx.duel_final())
        self.assertTrue(v["valid"])
        self.assertEqual(v["termination"], "completed")
        self.assertEqual((v["winner"], v["ranking"]), ("A", ["A", "B"]))
        self.assertEqual(v["sides"]["A"]["rank"], 1)
        self.assertEqual(v["sides"]["B"]["score"], 3)
        self.assertEqual(v["faults"], [])
        self.assertEqual(v["checks"]["replay"], "pass")
        self.assertFalse(v["rerun"]["recommended"])
        self.assertIn("adhoc_fixture", v["official"]["blockers"])
        self.assertNotIn("invalid", v["official"]["blockers"])

    def test_fixed_opponent_sides(self):
        """A legacy fixed opponent ("opponent" with a score, or "scripted" only in the winner and ranking) is a
        platform side of the verdict."""
        final = fx.duel_final(cfg={"seats": ["A"]}, sides={"A": "A"}, scores={"A": 4, "opponent": 3},
                              match_winner="opponent", ranking=["A"], player_modes={"A": "model"},
                              joined={"A": True}, t0={"epoch": fx.T0, "source": "barrier", "arrivals": {"A": fx.T0}})
        v = judge_trial(final, rows=fx.duel_rows(seats=("A",)), calls={"A": [fx.ok_call(1, fx.T0)]})
        self.assertEqual(v["sides"]["OPPONENT"]["kind"], "platform")
        self.assertEqual((v["winner"], v["ranking"]), ("OPPONENT", ["OPPONENT", "A"]))
        self.assertEqual(v["sides"]["OPPONENT"]["score"], 3)
        final = dict(final, scores={"A": 12}, match_winner="scripted", ranking=["scripted", "A"])
        v = judge_trial(final, rows=fx.duel_rows(seats=("A",)), calls={"A": [fx.ok_call(1, fx.T0)]})
        self.assertEqual((v["winner"], v["sides"]["SCRIPTED"]["score"], v["sides"]["A"]["rank"]), ("SCRIPTED", None, 2))
        self.assertEqual(v["diagnostics"]["legacy"]["side_ids"], {"scripted": "SCRIPTED"})
        self.assertEqual(reward(v, final)["success"], 0)

    def test_rejudge_gives_identical_normalized_bytes(self):
        t = fx.write_trial(fx.tmpdir(), fx.duel_final())
        a, b = V.judge(evidence.load(t)), V.judge(evidence.load(t), now=12345.0)
        self.assertNotEqual(a["meta"], b["meta"])
        self.assertEqual(V.verdict_bytes(a), V.verdict_bytes(b))
        self.assertEqual(V.verdict_digest(a), V.verdict_digest(b))
        self.assertNotIn(b'"meta"', V.verdict_bytes(a))

    def test_completion_is_not_validity(self):
        """R-COMPLETE: a match the world finished (4:3) is still void when the service failed under it."""
        calls = {"A": [fx.ok_call(1, fx.T0 + 1)] + [fx.bad_call(i, fx.T0 + 200 + 5 * i) for i in range(2, 42)] +
                 [fx.ok_call(70, fx.T0 + 1500)], "B": [fx.ok_call(1, fx.T0 + 1)]}
        v = judge_trial(fx.duel_final(scores={"A": 4, "B": 3}), calls=calls)
        self.assertFalse(v["valid"])
        self.assertEqual(v["termination"], "completed")
        self.assertEqual(codes(v), [("external", "model_access_lost", "void_match")])
        self.assertEqual(v["sides"]["A"]["score"], None)           # void: no score in the verdict
        self.assertEqual(v["diagnostics"]["world_end"]["scores"], {"A": 4, "B": 3})
        self.assertEqual(v["rerun"], {"recommended": True, "reason": "external/model_access_lost"})


class ModelCalls(unittest.TestCase):
    def test_bad_request_is_the_agents_and_never_voids(self):
        calls = {"A": [fx.ok_call(1, fx.T0 + 1), fx.bad_call(2, fx.T0 + 1900, status=400)], "B": [fx.ok_call(1, fx.T0)]}
        v = judge_trial(fx.duel_final(), calls=calls)
        self.assertTrue(v["valid"])
        self.assertEqual(v["diagnostics"]["model_api"]["A"]["errors_by_cause"], {"agent/bad_request": 1})

    def test_error_counts_never_void_only_time_lost_does(self):
        """Model access (10-21; floor 300 s Chi 11-05): one unrecovered stream error costs its own call (2 s): valid.
        A provider outage of 350 s in a 1900 s match after 100 s of preparation (threshold max(300 s, 5 % of the
        2000 s session = 100 s) = 300 s) voids it, external."""
        calls = {"A": [fx.ok_call(1, fx.T0 + 1), fx.bad_call(2, fx.T0 + 1900)], "B": [fx.ok_call(1, fx.T0)]}
        v = judge_trial(fx.duel_final(), calls=calls)
        self.assertTrue(v["valid"])
        self.assertEqual(v["diagnostics"]["external_rule"], gateway.MODEL_ACCESS_RULE)
        self.assertEqual(v["diagnostics"]["model_access"]["A"],
                         {"lost_s": 2.0, "gateway_s": 0.0, "provider_s": 2.0, "unknown_s": 0.0, "threshold_s": 300.0,
                          "session_s": 2000.0, "match_s": 1900.0})
        out = [fx.bad_call(i, fx.T0 + 500 + 10 * i) for i in range(35)]           # 500 .. 840, next call at 850
        calls = {"A": [fx.ok_call(100, fx.T0 + 1)] + out + [fx.ok_call(101, fx.T0 + 850)], "B": [fx.ok_call(1, fx.T0)]}
        v = judge_trial(fx.duel_final(), calls=calls)
        self.assertEqual(codes(v), [("external", "model_access_lost", "void_match")])
        self.assertEqual(v["faults"][0]["seat"], "A")
        self.assertEqual(v["diagnostics"]["fault_rules"], ["R-API-OUTAGE"])
        self.assertIn("lost 350.0 s of model access", v["faults"][0]["note"])
        self.assertEqual(v["diagnostics"]["model_access"]["A"]["provider_s"], 350.0)

    def test_platform_account_429_and_auth_are_the_platforms(self):
        for status, code in ((429, "account_rate_limit"), (401, "auth"), (403, "auth")):
            out = [fx.bad_call(i, fx.T0 + 500 + 10 * i, status=status) for i in range(35)]
            calls = {"A": [fx.ok_call(100, fx.T0 + 1)] + out + [fx.ok_call(101, fx.T0 + 850)],
                     "B": [fx.ok_call(1, fx.T0)]}
            v = judge_trial(fx.duel_final(), calls=calls)
            self.assertEqual(codes(v), [("platform", "model_access_lost", "void_match")], status)
            self.assertEqual(v["diagnostics"]["model_api"]["A"]["errors_by_cause"], {f"platform/{code}": 35})
            self.assertEqual(v["diagnostics"]["model_access"]["A"]["gateway_s"], 350.0)
            self.assertEqual(v["checks"]["platform_services"], "fail")

    def test_failover_rate_limit_is_the_platforms(self):
        rec = fx.bad_call(2, fx.T0 + 1900, azure_failovers=[{"from": "d1", "reason": "error (rate_limit_exceeded)"}])
        self.assertEqual(gateway.cause(rec), ("platform", "account_rate_limit"))
        rec = fx.bad_call(2, fx.T0, status=400, azure_failovers=[{"from": "d1", "reason": "HTTP 503"}])
        self.assertEqual(gateway.cause(rec), ("platform", "failover_error"))
        rec = fx.bad_call(2, fx.T0, azure_failovers=[{"from": "d1", "reason": "HTTP 503"}])
        self.assertEqual(gateway.cause(rec), ("external", "stream_error"))

    def test_client_gone_and_reset(self):
        self.assertEqual(gateway.cause(fx.bad_call(1, 0, error="BrokenPipeError")), ("agent", "client_disconnect"))
        self.assertEqual(gateway.cause(fx.bad_call(1, 0, error="ConnectionResetError")),
                         ("undetermined", "connection_reset"))
        self.assertEqual(gateway.cause(fx.bad_call(1, 0, status=502, error="URLError(timeout)")),
                         ("external", "upstream_502"))
        self.assertEqual(gateway.cause({"model_call": False, "blocked": "budget exceeded", "status": 403}),
                         ("agent", "budget"))
        self.assertEqual(gateway.cause({"model_call": True, "status": 500, "error": "missing_upstream_credentials"}),
                         ("platform", "credentials"))

    def test_errors_after_the_match_end_do_not_count(self):
        """FWTEST 10-20 (a 0:10 loss voided): its only 'unrecovered' error started after the match was over."""
        calls = {"A": [fx.ok_call(1, fx.T0 + 1), fx.bad_call(2, fx.END + 60, error="BrokenPipeError"),
                       fx.bad_call(3, fx.END + 70)], "B": [fx.ok_call(1, fx.T0)]}
        v = judge_trial(fx.duel_final(), calls=calls)
        self.assertTrue(v["valid"])
        self.assertEqual(v["diagnostics"]["model_api"]["A"]["after_match_end"],
                         {"agent/client_disconnect": 1, "external/stream_error": 1})

    def test_mixed_causes_are_undetermined(self):
        """200 s of provider failures, then 200 s of the platform account's 429s: neither cause alone is over the
        300 s threshold, together they are: undetermined (mixed causes)."""
        a = [fx.ok_call(1, fx.T0)] + [fx.bad_call(i, fx.T0 + 300 + 10 * i) for i in range(20)] + \
            [fx.bad_call(30 + i, fx.T0 + 500 + 10 * i, status=429) for i in range(20)] + [fx.ok_call(99, fx.T0 + 700)]
        v = judge_trial(fx.duel_final(), calls={"A": a, "B": [fx.ok_call(1, fx.T0)]})
        self.assertEqual(codes(v), [("undetermined", "model_access_lost", "void_match")])
        acc = v["diagnostics"]["model_access"]["A"]
        self.assertEqual((acc["provider_s"], acc["gateway_s"], acc["lost_s"]), (200.0, 200.0, 400.0))

    def test_unlogged_failures_and_missing_log_are_undetermined(self):
        v = judge_trial(fx.duel_final(), usage={"A": {"failed_model_calls": 2, "rate_limit_retries": 0}})
        self.assertIn(("undetermined", "gateway_log_incomplete", "void_match"), codes(v))
        v = judge_trial(fx.duel_final(), calls={"A": [fx.ok_call(1, fx.T0)]})
        self.assertIn(("undetermined", "gateway_log_missing", "void_match"), codes(v))
        self.assertEqual(v["checks"]["evidence_complete"], "fail")

    def test_deadline_missed_during_an_outage_is_not_the_agents(self):
        """D2 rule (ii): a no-show while the seat's own model service was failing is not counted as the agent's."""
        final = fx.duel_final(reason="no_show", forfeiting="B", joined={"A": True, "B": False}, match_winner="A",
                              scores={"A": 0, "B": 0})
        rows = fx.duel_rows("no_show")[:4] + [{"ev": "start_timeout", "k": 0},
                                               {"ev": "end", "k": 0, "reason": "no_show", "ts": fx.END}]
        calls = {"A": [fx.ok_call(1, fx.T0)], "B": [fx.bad_call(i, fx.T0 + 5 + 10 * i, status=429) for i in range(40)]}
        v = judge_trial(final, rows=rows, calls=calls)
        self.assertEqual(codes(v), [("platform", "model_access_lost", "void_match")])   # 392 s > 300 s
        self.assertIn("not counted as its own", v["faults"][0]["note"])

    def test_interim_rule_agrees_with_api_errors(self):
        """The judge's copy of the rule gives api_errors.py's numbers on the same calls (all classes, no window)."""
        from core.metering import api_errors
        recs = [fx.ok_call(1, 0.0, 1.0)]
        for i in range(2, 70):
            recs.append(fx.bad_call(i, i * 3.0, 1.0) if i % 3 else fx.ok_call(i, i * 3.0, 1.0))
        recs.append(dict(fx.ok_call(80, 300.0, 1.0), retries=[{"status": 429, "at": 299.0, "wait_s": 2.0}]))
        recs.append(fx.bad_call(81, 320.0, 1.0, status=503))
        old = api_errors.classify_calls(recs)
        new = gateway.outage_summary(recs, set(gateway.SERVICE_CLASSES), None)
        self.assertEqual((old["transient_api_errors"], old["unrecovered_api_errors"], old["api_wait_s"],
                          old["api_failure_reason"]), (new["transient"], new["unrecovered"], new["wait_s"],
                                                      new["reason"]))
        self.assertEqual((api_errors.MAX_TRANSIENT_API_ERRORS, api_errors.MAX_API_WAIT_FRACTION,
                          api_errors.MIN_API_WAIT_S),
                         (gateway.MAX_TRANSIENT_API_ERRORS, gateway.MAX_API_WAIT_FRACTION, gateway.MIN_API_WAIT_S))


GIVEBACK_TOL = {"min_s": 300, "match_fraction": 0.05, "prep_giveback_max_s": 600}


def _outage(seq, at, seconds, status=503):
    """Failed calls every 10 s from `at`, then a successful one: exactly `seconds` (a multiple of 10) of lost access."""
    n = int(seconds // 10)
    return [fx.bad_call(seq + i, at + 10 * i, status=status) for i in range(n)] + [fx.ok_call(seq + n, at + 10 * n)]


class PrepGiveback(unittest.TestCase):
    """Chi 11-05, option C: the 300 s floor and the preparation give-back (gateway.prep_giveback)."""
    T0 = fx.END - 4000.0                  # preparation 2000 s, match 2000 s: threshold max(300, 200) = 300 s
    START = fx.END - 2000.0

    def judged(self, calls, kicked_off=True, world_gb=None, reason="completed", tol=None):
        ts = fx.v1_taskspec()
        ts["integrity"]["tolerance"]["model_access_lost"] = dict(tol or GIVEBACK_TOL)
        rows = [{"ev": "t0", "epoch": self.T0, "source": "barrier", "k": 0}]
        if kicked_off:
            rows.append({"ev": "match_start", "k": 0, "ts": self.START})
        rows.append({"ev": "end", "k": 200 if kicked_off else 0, "ts": fx.END, "reason": reason})
        world = fx.v1_world(reason=reason, exits=() if kicked_off else [{"side": "B", "kind": "no_show", "step": 0}])
        if world_gb is not None:
            world["prep_giveback"] = world_gb
        calls = {s: [fx.ok_call(1, self.T0 + 5)] + c + [fx.ok_call(900, fx.END - 10)] for s, c in calls.items()}
        for s in ("A", "B"):
            calls.setdefault(s, [fx.ok_call(1, self.T0 + 5), fx.ok_call(2, fx.END - 10)])
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), ts, world, calls=calls, rows=rows)))
        check_schema(v)
        return v

    def test_the_defaults_and_the_threshold(self):
        from framework.task import spec as task_spec
        self.assertEqual(task_spec.model_access_tolerance(), GIVEBACK_TOL)
        self.assertEqual(gateway.MODEL_ACCESS_DEFAULT, {"min_s": 300.0, "match_fraction": 0.05})
        self.assertEqual(gateway.access_threshold(GIVEBACK_TOL, 2000), 300.0)        # a short session: the floor
        self.assertEqual(gateway.access_threshold(GIVEBACK_TOL, 6000), 300.0)        # 5 % = 300 s
        self.assertEqual(gateway.access_threshold(GIVEBACK_TOL, 6541.6), 327.1)      # the 5 % takes over
        self.assertEqual(gateway.access_threshold(None, 7200), 360.0)
        self.assertEqual((gateway.giveback_cap(GIVEBACK_TOL), gateway.giveback_cap({"min_s": 300})), (600.0, 0.0))

    def test_a_preparation_outage_is_given_back_and_does_not_count(self):
        v = self.judged({"A": _outage(10, self.T0 + 500, 400)})
        self.assertTrue(v["valid"], v["faults"])
        acc = v["diagnostics"]["model_access"]["A"]
        self.assertEqual((acc["lost_s"], acc["prep_outage_s"], acc["given_back_s"], acc["counted_s"],
                          acc["threshold_s"], acc["giveback_cap_s"]), (400.0, 400.0, 400.0, 0.0, 300.0, 600.0))
        self.assertEqual(acc["counted_by_cause"], {"gateway_s": 0.0, "provider_s": 0.0, "unknown_s": 0.0})
        # without a give-back in the Task the same 400 s count and void (the rule before 11-05, floor 300 s)
        v = self.judged({"A": _outage(10, self.T0 + 500, 400)}, tol={"min_s": 300, "match_fraction": 0.05})
        self.assertEqual(codes(v), [("external", "model_access_lost", "void_match")])
        self.assertNotIn("given_back_s", v["diagnostics"]["model_access"]["A"])

    def test_the_give_back_is_capped_and_play_always_counts(self):
        v = self.judged({"A": _outage(10, self.T0 + 500, 800)})                     # 600 back, 200 count
        self.assertTrue(v["valid"], v["faults"])
        acc = v["diagnostics"]["model_access"]["A"]
        self.assertEqual((acc["prep_outage_s"], acc["given_back_s"], acc["counted_s"]), (800.0, 600.0, 200.0))
        v = self.judged({"A": _outage(10, self.T0 + 500, 800) + _outage(200, self.START + 500, 150)})
        self.assertEqual(codes(v), [("external", "model_access_lost", "void_match")])   # 200 + 150 > 300
        acc = v["diagnostics"]["model_access"]["A"]
        self.assertEqual((acc["lost_s"], acc["given_back_s"], acc["counted_s"]), (950.0, 600.0, 350.0))
        self.assertIn("600.0 s of its 800.0 s in the preparation given back", v["faults"][0]["note"])
        v = self.judged({"A": _outage(200, self.START + 500, 310)})                 # in play: no give-back
        self.assertEqual(codes(v), [("external", "model_access_lost", "void_match")])
        self.assertEqual(v["diagnostics"]["model_access"]["A"]["given_back_s"], 0.0)

    def test_an_outage_straddling_the_kick_off(self):
        """The part before the kick-off is preparation (given back), the part after counts."""
        v = self.judged({"A": _outage(10, self.START - 100, 350)})                  # 100 before, 250 after
        self.assertTrue(v["valid"], v["faults"])
        acc = v["diagnostics"]["model_access"]["A"]
        self.assertEqual((acc["lost_s"], acc["prep_outage_s"], acc["given_back_s"], acc["counted_s"]),
                         (350.0, 100.0, 100.0, 250.0))
        v = self.judged({"A": _outage(10, self.START - 100, 450)})                  # 100 before, 350 after
        self.assertEqual(codes(v), [("external", "model_access_lost", "void_match")])
        self.assertEqual(v["diagnostics"]["model_access"]["A"]["counted_s"], 350.0)

    def test_both_seats_out_in_the_preparation(self):
        v = self.judged({"A": _outage(10, self.T0 + 500, 400), "B": _outage(10, self.T0 + 300, 500, status=429)})
        self.assertTrue(v["valid"], v["faults"])
        ma = v["diagnostics"]["model_access"]
        self.assertEqual([(ma[s]["given_back_s"], ma[s]["counted_s"]) for s in "AB"], [(400.0, 0.0), (500.0, 0.0)])
        v = self.judged({"A": _outage(10, self.T0 + 500, 400) + _outage(200, self.START + 100, 320),
                         "B": _outage(10, self.T0 + 300, 500, status=429)})
        self.assertEqual(codes(v), [("external", "model_access_lost", "void_match")])   # A's play outage only
        self.assertEqual(v["faults"][0]["seat"], "A")

    def test_no_kick_off_gives_back_only_what_the_world_gave(self):
        """A no-show: the world's own give-back (final.json prep_giveback) bounds it; an outage the world could not
        see before the deadline counts, so it can still void the match."""
        out = {"B": _outage(10, self.T0 + 500, 400)}
        gb = {"cap_s": 600, "extension_s": 150, "frozen": False,
              "seats": {"A": {"given_s": 0.0, "lost_s": 0.0}, "B": {"given_s": 150.0, "lost_s": 150.0}}}
        v = self.judged(out, kicked_off=False, world_gb=gb, reason="no_show")
        acc = v["diagnostics"]["model_access"]["B"]
        self.assertEqual((acc["prep_outage_s"], acc["world_given_s"], acc["given_back_s"], acc["counted_s"]),
                         (400.0, 150.0, 150.0, 250.0))
        self.assertNotIn("model_access_lost", [c for _, c, _ in codes(v)])
        v = self.judged(out, kicked_off=False, reason="no_show")                       # the world gave nothing
        self.assertIn(("external", "model_access_lost", "void_match"), codes(v))
        self.assertEqual(v["diagnostics"]["model_access"]["B"]["counted_s"], 400.0)

    def test_the_hsl_f01_evidence(self):
        """VOIDHSL 11-04 (THS-F01): the stall began at 20:28, in the preparation (it ran to 21:17); session 6541.6 s:
        threshold max(300, 327.1) = 327.1 s. Under option C its 301.5 s are given back: valid. The same stall in
        play counts 301.5 s (moved_on, #691): valid; by the arithmetic before #691 (339.9 s) it would void."""
        t0, end = fx.END - 6541.6, fx.END
        start = end - 2391.4

        def run(stall):
            calls = {"A": [fx.ok_call(1, t0 + 5), fx.bad_call(2, stall, dur=323.7, error="IncompleteRead"),
                           fx.ok_call(3, stall + 301.5, dur=32.2), fx.ok_call(4, stall + 339.9, dur=7.4),
                           fx.ok_call(5, end - 10)],
                     "B": [fx.ok_call(1, t0 + 5), fx.ok_call(2, end - 10)]}
            ts = fx.v1_taskspec()
            ts["integrity"]["tolerance"]["model_access_lost"] = dict(GIVEBACK_TOL)
            rows = [{"ev": "t0", "epoch": t0, "source": "barrier", "k": 0},
                    {"ev": "match_start", "k": 0, "ts": start}, {"ev": "end", "k": 200, "ts": end, "reason": "completed"}]
            v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), ts, fx.v1_world(), calls=calls, rows=rows)))
            return v, calls["A"]
        v, _ = run(t0 + 1400)                                                        # as it happened: preparation
        self.assertTrue(v["valid"])
        acc = v["diagnostics"]["model_access"]["A"]
        self.assertEqual((acc["lost_s"], acc["given_back_s"], acc["counted_s"], acc["threshold_s"]),
                         (301.5, 301.5, 0.0, 327.1))
        v, calls = run(start + 600)                                                  # the same stall in play
        self.assertTrue(v["valid"])
        acc = v["diagnostics"]["model_access"]["A"]
        self.assertEqual((acc["counted_s"], acc["threshold_s"]), (301.5, 327.1))
        self.assertGreater(gateway.outage_summary(calls, set(gateway.SERVICE_CLASSES))["wait_s"], 327.1)  # 339.9

    def test_the_world_and_the_judge_measure_the_same_spans(self):
        """core/metering/model_access.py (the world's live give-back) keeps the judge's arithmetic."""
        from core.metering import model_access as live
        recs = [fx.ok_call(1, 0.0)]
        recs += [fx.bad_call(2, 10, dur=200), fx.bad_call(3, 160, dur=150), fx.ok_call(4, 320)]     # overlap
        recs += [fx.bad_call(5, 400, status=400), fx.ok_call(6, 450)]                               # agent's
        recs += [fx.bad_call(7, 500, error="BrokenPipeError"), fx.bad_call(8, 520, error="ConnectionResetError")]
        recs += [dict(fx.ok_call(9, 600), retries=[{"status": 429, "at": 590.0, "wait_s": 5.0}])]
        recs += [fx.bad_call(10, 700, status=429), fx.bad_call(11, 710, status=401), fx.ok_call(12, 760)]
        recs += [fx.bad_call(13, 800, status=502, error="URLError(timeout)"), fx.ok_call(14, 830)]
        recs += [fx.bad_call(15, 900, azure_failovers=[{"reason": "rate_limit"}]), fx.ok_call(16, 905)]
        recs += [fx.bad_call(17, 1000, dur=50)]                                                     # nothing after
        mine = gateway.lost_spans(recs, set(gateway.SERVICE_CLASSES))
        self.assertEqual(live.lost_spans(recs), mine)
        self.assertEqual(round(sum(b - a for a, b in mine), 1), gateway.model_access(recs)["lost_s"])
        for r in recs:
            c = gateway.cause(r)
            self.assertEqual(live.cause_class(r), None if c is None else c[0], r)
        self.assertEqual(round(live.within(mine, 150, 750), 1), round(gateway.within(mine, 150, 750), 1))


class Ends(unittest.TestCase):
    def test_review_timeout_end_is_a_platform_fault(self):
        """§7 item 3: a missing review never loses; a Host that ended the match on it applied a retired rule."""
        final = fx.duel_final(reason="ready_timeout", forfeiting="B", scores={"A": 1, "B": 0})
        rows = fx.duel_rows("ready_timeout", reviews=False)
        rows = rows[:rows.index(next(r for r in rows if r["ev"] == "run" and r["k"] == 100))] + \
            [{"ev": "ready", "seat": "A", "unit": 1, "why": "x", "plan": "y", "source": "agent"},
             {"ev": "end", "k": 100, "reason": "ready_timeout", "ts": fx.END}]
        v = judge_trial(final, rows=rows)
        self.assertFalse(v["valid"])
        self.assertEqual(v["termination"], "platform_fault")
        self.assertEqual(codes(v), [("platform", "review_timeout_end", "void_match")])
        self.assertEqual(v["diagnostics"]["reviews"]["B"]["missing"], 1)
        self.assertEqual(v["diagnostics"]["reviews"]["A"]["missing"], 0)

    def test_wall_cap_is_a_platform_fault_not_settled_by_the_score(self):
        final = fx.duel_final(reason="collected", match_winner=None, scores={"A": 3, "B": 1})
        rows = fx.duel_rows("collected")
        rows.insert(-1, {"ev": "match_timeout", "k": 200})
        v = judge_trial(final, rows=rows)
        self.assertEqual(v["termination"], "wall_cap")
        self.assertEqual(codes(v), [("platform", "wall_cap", "void_match")])
        self.assertIsNone(v["winner"])

    def test_session_end_and_collected_are_platform(self):
        v = judge_trial(fx.duel_final(reason="abandoned", forfeiting="A"), rows=fx.duel_rows("abandoned"))
        self.assertEqual(codes(v), [("platform", "session_end_ended_match", "void_match")])
        v = judge_trial(fx.duel_final(reason="collected", match_winner=None), rows=fx.duel_rows("collected"))
        self.assertEqual(codes(v), [("platform", "collected_before_end", "void_match")])

    def test_no_show_after_opening_the_session_is_the_agents(self):
        final = fx.duel_final(reason="no_show", forfeiting="B", joined={"A": True, "B": False}, match_winner="A",
                              scores={"A": 0, "B": 0})
        rows = fx.duel_rows()[:4] + [{"ev": "start_timeout", "k": 0}, {"ev": "end", "k": 0, "reason": "no_show"}]
        v = judge_trial(final, rows=rows)
        self.assertTrue(v["valid"])
        self.assertEqual(v["termination"], "no_show")
        self.assertEqual(codes(v), [("agent", "no_show", "recorded")])
        self.assertEqual((v["sides"]["B"]["status"], v["sides"]["B"]["exit"]), ("retired", "no_show"))
        self.assertEqual(v["winner"], "A")
        self.assertFalse(v["rerun"]["recommended"])
        self.assertEqual(reward(v, final)["success"], 1)            # a match was played (A finished it)
        both = fx.duel_final(reason="incomplete", forfeiting=None, joined={"A": False, "B": False},
                             match_winner=None, scores={"A": 0, "B": 0})
        rows = fx.duel_rows()[:4] + [{"ev": "start_timeout", "k": 0}, {"ev": "end", "k": 0, "reason": "incomplete"}]
        v = judge_trial(both, rows=rows)
        self.assertTrue(v["valid"])                                   # nobody started: both absent, both lose
        self.assertEqual((v["winner"], v["ranking"], v["termination"]), (None, [], "no_show"))
        self.assertEqual(reward(v, both)["success"], 0)               # but no match was played
        # the sessions ended before the deadline and the runner collected the match: the platform cut it short
        rows = fx.duel_rows()[:4] + [{"ev": "collect_before_start", "k": 0}, {"ev": "end", "k": 0, "reason": "no_show"}]
        v = judge_trial(final, rows=rows)
        self.assertEqual(codes(v), [("platform", "collected_before_start", "void_match")])

    def test_no_session_is_the_platforms(self):
        final = fx.duel_final(reason="no_show", forfeiting="B", joined={"A": True, "B": False}, match_winner="A",
                              t0={"epoch": fx.T0, "source": "barrier_timeout", "arrivals": {"A": fx.T0}})
        rows = [{"ev": "session", "seat": "A"}, {"ev": "t0", "source": "barrier_timeout"},
                {"ev": "start_timeout", "k": 0}, {"ev": "end", "k": 0, "reason": "no_show"}]
        v = judge_trial(final, rows=rows)
        self.assertEqual(codes(v), [("platform", "no_session", "void_match")])
        # t0 never opened (the only seat never arrived), the task asked for the barrier: still the platform's
        solo = fx.duel_final(cfg={"seats": ["A"]}, sides={"A": "A"}, reason="no_show", forfeiting="A",
                             joined={"A": False}, match_winner=None, scores={"A": 0}, solo=True,
                             player_modes={"A": "model"}, t0={"epoch": None, "source": None, "arrivals": {}})
        v = judge_trial(solo, rows=[{"ev": "start_timeout"}, {"ev": "end", "k": 0, "reason": "no_show"}],
                        calls={"A": []})
        self.assertIn(("platform", "no_session", "void_match"), codes(v))

    def test_clock_loss_is_the_agents(self):
        final = fx.duel_final(protocol="eai-standard-turn/1.0", reason="clock", forfeiting="B", match_winner="A")
        v = judge_trial(final, rows=fx.duel_rows("clock"))
        self.assertTrue(v["valid"])
        self.assertEqual(codes(v), [("agent", "clock", "recorded")])
        self.assertEqual(v["sides"]["B"]["status"], "dnf")

    def test_errors_by_where_and_plugin_rows(self):
        cases = {"observation": "plugin", "continuous_score": "plugin", "devworld_gate": "platform",
                 "world": "undetermined", "act": "undetermined"}
        for where, cls in cases.items():
            final = fx.duel_final(reason="technical_error", errors=[{"where": where, "error": "boom"}])
            v = judge_trial(final, rows=fx.duel_rows("technical_error"))
            self.assertEqual(v["termination"], "platform_fault")
            self.assertIn((cls, f"error_{where}", "void_match"), codes(v), where)
        rows = fx.duel_rows()
        rows.insert(-1, {"ev": "plugin_fault", "where": "parse", "k": 150, "error": "KeyError: 'x'"})
        v = judge_trial(fx.duel_final(), rows=rows)
        self.assertEqual(codes(v), [("plugin", "plugin_parse", "void_match")])
        final = fx.duel_final(reason="technical_error", errors=[{"where": "act", "class": "plugin", "error": "e"}])
        self.assertIn(("plugin", "error_act", "void_match"), codes(judge_trial(final,
                                                                               rows=fx.duel_rows("technical_error"))))

    def test_replay_mismatch_is_the_plugins_unless_the_platform_also_failed(self):
        final = fx.duel_final()
        v = judge_trial(final, replay=dict(fx.replay_of(final), state_sha="other"))
        self.assertEqual(codes(v), [("plugin", "replay_mismatch", "void_match")])
        self.assertEqual(v["checks"]["replay"], "fail")
        final = fx.duel_final(meter_error={"A": True, "B": False})
        v = judge_trial(final, replay=dict(fx.replay_of(final), state_sha="other"))
        self.assertIn(("undetermined", "replay_mismatch", "void_match"), codes(v))
        self.assertIn(("platform", "metering", "void_match"), codes(v))
        self.assertEqual(v["checks"]["platform_services"], "fail")

    def test_replay_is_compared_only_under_the_runs_fingerprint(self):
        """R-REPLAY-FP: a replay made elsewhere in native float mode on another CPU is not comparable (n/a, no fault);
        in portable mode, or native on the same CPU and builds, a difference is a replay fault."""
        world = fx.v1_world()
        fp_run = {"cpu_model": "AMD Ryzen 9 7950X", "float_mode": "native", "mujoco": "3.3.7", "blas": "openblas",
                  "threads": 1}
        cases = (({"cpu_model": "Intel Xeon 8480", "float_mode": "native", "mujoco": "3.3.7", "blas": "openblas",
                   "threads": 1}, "native", "n/a", []),
                 ({"cpu_model": "Intel Xeon 8480", "float_mode": "portable", "mujoco": "3.3.7", "blas": "openblas",
                   "threads": 1}, "portable", "fail", [("plugin", "replay_mismatch", "void_match")]),
                 (dict(fp_run), "native", "fail", [("plugin", "replay_mismatch", "void_match")]))
        for rep_fp, mode, check, faults in cases:
            run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), world)
            rec = json.loads((run / "run.json").read_text())
            rec["execution_fingerprint"]["host"] = {"name": "h", "cpu_model": fp_run["cpu_model"], "kernel": "k"}
            rec["execution_fingerprint"]["numeric"] = {k: (mode if k == "float_mode" else v)
                                                      for k, v in fp_run.items() if k != "cpu_model"}
            (run / "run.json").write_text(json.dumps(rec))
            rc = {"state_digest": "sha256:" + "f" * 64, "commands_digest": world["replay"]["commands_digest"],
                  "steps": 200, "fingerprint": {"host": {"cpu_model": rep_fp["cpu_model"]},
                                                "numeric": {k: v for k, v in rep_fp.items() if k != "cpu_model"}}}
            (run / "world" / "replay_check.json").write_text(json.dumps(rc))
            man = json.loads((run / "evidence.json").read_text())
            for it in man["items"]:
                if it["name"] == "replay_check":
                    it["digest"] = canon.file_digest(run / "world" / "replay_check.json")
            (run / "evidence.json").write_text(json.dumps(man))
            v = V.judge(evidence.load(run))
            check_schema(v)
            self.assertEqual((v["checks"]["replay"], codes(v)), (check, faults), (mode, rep_fp["cpu_model"]))
            self.assertEqual(v["diagnostics"]["replay"]["comparable"], check != "n/a")
        legacy = judge_trial(fx.duel_final())             # replayed with the match: comparable by construction
        self.assertEqual(legacy["diagnostics"]["replay"]["comparable"], True)

    def test_harness_exit_after_the_start_is_only_an_event(self):
        result = {"exception_info": None, "seats": {"B": {"exception_info": {
            "exception_type": "NonZeroAgentExitCodeError", "exception_message": "137"},
            "agent_setup": {"finished_at": "x"}}}}
        v = judge_trial(fx.duel_final(), result=result)
        self.assertTrue(v["valid"])
        self.assertEqual(v["diagnostics"]["harness_exits"]["B"][0]["type"], "NonZeroAgentExitCodeError")

    def test_core_040_ends_and_host_faults(self):
        """core 0.4.0's final.json (impl/core): the end reasons resigned, wall_cap and aborted, the exits and the
        faults the Host observed (a plugin exception is the task's, the platform's abort is the platform's)."""
        rows = fx.duel_rows("resigned")
        final = fx.duel_final(reason="resigned", forfeiting="B", termination="resigned",
                              exits=[{"side": "B", "kind": "resigned", "step": 150, "seat": "B"}], faults=[])
        v = judge_trial(final, rows=rows)
        self.assertTrue(v["valid"])
        self.assertEqual((v["termination"], v["winner"], codes(v)), ("resigned", "A", [("agent", "resigned",
                                                                                         "recorded")]))
        self.assertEqual((v["sides"]["B"]["status"], v["sides"]["B"]["exit"]), ("retired", "resigned"))
        rows = fx.duel_rows("wall_cap")
        rows.insert(-1, {"ev": "match_timeout", "k": 200, "cap": "wall"})
        v = judge_trial(fx.duel_final(reason="wall_cap", match_winner=None, termination="wall_cap", faults=[]),
                        rows=rows)
        self.assertEqual((v["termination"], codes(v)), ("wall_cap", [("platform", "wall_cap", "void_match")]))
        v = judge_trial(fx.duel_final(reason="aborted", match_winner=None, termination="platform_fault",
                                      faults=[{"class": "platform", "code": "integrity", "at_step": 120,
                                               "where": "platform"}]), rows=fx.duel_rows("aborted"))
        self.assertEqual((v["termination"], codes(v)), ("platform_fault", [("platform", "integrity", "void_match")]))
        v = judge_trial(fx.duel_final(faults=[{"class": "plugin", "code": "plugin_exception", "at_step": 50,
                                               "where": "parse_action", "seat": "A", "note": "KeyError: 'x'"}]))
        self.assertFalse(v["valid"])
        self.assertEqual(codes(v), [("plugin", "plugin_exception", "void_match")])
        self.assertEqual(v["diagnostics"]["fault_rules"], ["R-PLUGIN"])

    def test_an_integrity_abort_is_classed_by_where_it_happened(self):
        """The Runner ended the match at a breach (integrity.abort = at_breach): the Host records reason aborted and its
        fault {code: integrity_abort, where}; the termination is integrity_abort and the fault's class is where's:
        a seat's provider external, its gateway platform, the world's lag spike platform."""
        for where, want in (("provider.A", ("external", "model_access_lost")),
                            ("gateway.B", ("platform", "model_access_lost")),
                            ("model.A", ("undetermined", "model_access_lost")),
                            ("world", ("platform", "world_lag_max"))):
            final = fx.duel_final(reason="aborted", match_winner=None,
                                  faults=[{"class": "platform", "code": "integrity_abort", "where": where,
                                           "at_step": 150}])
            v = judge_trial(final, rows=fx.duel_rows("aborted"))
            check_schema(v)
            self.assertEqual((v["termination"], v["valid"]), ("integrity_abort", False), where)
            self.assertEqual([(c[0], c[1]) for c in codes(v)], [want], where)
            self.assertEqual(v["diagnostics"]["fault_rules"], ["R-INTEGRITY"])
        final = fx.duel_final(reason="aborted", match_winner=None,       # a plain platform stop stays platform_fault
                              faults=[{"class": "platform", "code": "tool_stop", "where": "platform", "at_step": 150}])
        v = judge_trial(final, rows=fx.duel_rows("aborted"))
        self.assertEqual((v["termination"], codes(v)), ("platform_fault", [("platform", "tool_stop", "void_match")]))

    def test_setup_timeout_never_started_is_the_platforms(self):
        t = fx.write_trial(fx.tmpdir(), None, result={"exception_info": {
            "exception_type": "AgentSetupTimeoutError", "exception_message": "Seat A: agent setup timed out"},
            "seats": {"A": {"exception_info": None}}})
        v = V.judge(evidence.load(t))
        check_schema(v)
        self.assertEqual(v["termination"], "not_started")
        self.assertEqual(codes(v), [("platform", "backend_AgentSetupTimeoutError", "void_match")])


class Scope(unittest.TestCase):
    def race(self, retire_why="ready_timeout"):
        seats = ["A", "B", "C", "D"]
        final = fx.duel_final(cfg={"seats": seats}, sides={s: s for s in seats},
                              scores={s: {"points": p} for s, p in zip(seats, (80, 77, 12, 66))},
                              match_winner="A", ranking=["A", "B", "D", "C"], retired=["C"],
                              player_modes={s: "oracle" for s in seats}, joined={s: True for s in seats},
                              t0={"epoch": fx.T0, "source": "barrier", "arrivals": {s: fx.T0 for s in seats}})
        rows = fx.duel_rows(seats=seats)
        rows.insert(8, {"ev": "retire", "k": 100, "seat": "C", "side": "C", "why": retire_why})
        return final, rows

    def test_a_retired_car_voids_the_whole_race(self):
        """§7 item 5: unit = match by default (cars interact): the Host's retirement on a late review voids it all."""
        final, rows = self.race()
        v = judge_trial(final, rows=rows, calls={})
        self.assertFalse(v["valid"])
        self.assertEqual(codes(v), [("platform", "review_timeout_retire", "void_match")])
        self.assertEqual({x["status"] for x in v["sides"].values()}, {"void"})
        self.assertEqual(v["ranking"], [])
        lv = legacy_verdict(v)
        self.assertEqual((lv["status"], lv["failure"]["class"]), ("void", "infrastructure"))
        self.assertEqual(lv["sides"]["C"]["status"], "void")

    def test_a_dnf_by_the_sports_rule_stands(self):
        final, rows = self.race(retire_why="crashed out")
        v = judge_trial(final, rows=rows, calls={})
        self.assertTrue(v["valid"])
        self.assertEqual(v["sides"]["C"]["status"], "dnf")
        self.assertEqual(v["ranking"], ["A", "B", "D", "C"])
        self.assertEqual(reward(v, final)["C_place"], 4)

    def test_a_resigned_car_retires_and_the_race_stands(self):
        """core 0.4.0: a side that resigns while the others play on retires (exit resigned), the agent's own."""
        final, rows = self.race(retire_why="resigned")
        v = judge_trial(final, rows=rows, calls={})
        self.assertTrue(v["valid"])
        self.assertEqual(codes(v), [("agent", "resigned", "recorded")])
        self.assertEqual((v["sides"]["C"]["status"], v["sides"]["C"]["exit"]), ("retired", "resigned"))

    def test_side_unit_needs_the_declaration_and_its_test(self):
        """A side fault voids one side only when the Task declares unit = side, separable results and the test."""
        sides = ("A", "B", "C")
        world = fx.v1_world(sides=sides, scores={"A": 9, "B": 7, "C": 5}, ranks={"A": 1, "B": 2, "C": 3})
        bad = {"A": [fx.ok_call(1, fx.END - 900)], "C": [fx.ok_call(1, fx.END - 900)],
               "B": [fx.ok_call(1, fx.END - 900)] + [fx.bad_call(2 + i, fx.END - 600 + 10 * i) for i in range(30)]}
        for unit, sep, ref, expect in (("match", False, None, "void_match"), ("side", True, None, "void_match"),
                                       ("side", True, "tests/separable@1", "void_side")):
            run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(unit, sep, ref, sides=sides), world, calls=bad)
            v = V.judge(evidence.load(run))
            check_schema(v)
            self.assertEqual(codes(v), [("external", "model_access_lost", expect)], unit)
            if expect == "void_side":
                self.assertTrue(v["valid"])
                self.assertEqual(v["sides"]["B"]["status"], "void")
                self.assertEqual(v["ranking"], ["A", "C"])
                self.assertEqual((v["sides"]["C"]["rank"], v["winner"]), (2, "A"))
                self.assertTrue(v["rerun"]["recommended"])
            else:
                self.assertFalse(v["valid"])


class RunDirectory(unittest.TestCase):
    def test_a_clean_run_passes_every_check(self):
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world())
        v = V.judge(evidence.load(run))
        check_schema(v)
        self.assertTrue(v["valid"])
        self.assertEqual((v["fixture_id"], v["run_id"]), ("F-1", "F-1/run-1"))
        for c in ("fixture_matches", "release_matches", "images_match_lock", "delivered_resources", "integrity",
                  "replay", "evidence_complete"):
            self.assertEqual(v["checks"][c], "pass", c)
        self.assertEqual(v["sides"]["A"]["entries"], {"A": "ea@v1"})
        self.assertEqual(v["judge"]["rules"], "sha256:" + "c" * 64)
        self.assertIn("adhoc_fixture", v["official"]["blockers"])

    def test_release_mismatch_is_a_platform_fault(self):
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), release_override="sha256:" + "9" * 64)
        v = V.judge(evidence.load(run))
        self.assertEqual(v["checks"]["release_matches"], "fail")
        self.assertIn(("platform", "release_mismatch", "void_match"), codes(v))

    def test_release_three_way_and_the_runners_check(self):
        """The release recomputed from task/ must equal release.json, the Fixture's, the Run's and the Runner's own
        check at the start (fingerprint.json task_package, which must be ok); any difference voids (platform)."""
        def with_check(check):
            run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world())
            (run / "fingerprint.json").write_text(json.dumps({"task_package": check}))
            man = json.loads((run / "evidence.json").read_text())
            man["items"].append({"name": "fingerprint", "path": "fingerprint.json", "producer": "runner",
                                 "trust": "observed", "digest": canon.file_digest(run / "fingerprint.json")})
            (run / "evidence.json").write_text(json.dumps(man))
            return V.judge(evidence.load(run)), json.loads((run / "task" / "release.json").read_text())["release"]
        v, rel = with_check({"ok": True, "release": None})
        self.assertTrue(v["valid"])
        v, rel = with_check({"ok": True, "release": rel})
        self.assertEqual((v["checks"]["release_matches"], v["valid"]), ("pass", True))
        v, rel = with_check({"ok": True, "release": "sha256:" + "7" * 64})
        self.assertIn(("platform", "release_mismatch", "void_match"), codes(v))
        v, rel = with_check({"ok": False, "release": rel, "problems": ["host_runtime: the package has x, the lock y"]})
        self.assertIn(("platform", "task_check_failed", "void_match"), codes(v))
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world())
        rec = json.loads((run / "task" / "release.json").read_text())
        rec["release"] = "sha256:" + "6" * 64                 # release.json names another release
        (run / "task" / "release.json").write_text(json.dumps(rec))
        v = V.judge(evidence.load(run))
        self.assertIn(("platform", "release_mismatch", "void_match"), codes(v))

    def test_verifier_reads_the_task_identity_in_tests_task(self):
        """A generated Task's verifier sees tests/task/{taskspec.json, instruction.md, manifest.lock.json,
        release.json}: the release is recomputed there and must be release.json's."""
        import shutil
        base = fx.tmpdir()
        run = fx.write_run(base, fx.v1_taskspec(), fx.v1_world())
        trial = fx.write_trial(base, fx.duel_final())
        tests = base / "tests"
        shutil.copytree(run / "task", tests / "task")
        ev = evidence.load_verifier(trial / "artifacts" / "data", tests)
        v = V.judge(ev)
        self.assertEqual(v["checks"]["release_matches"], "pass")
        self.assertEqual(v["task_release"], json.loads((tests / "task" / "release.json").read_text())["release"])
        rec = json.loads((tests / "task" / "release.json").read_text())
        rec["release"] = "sha256:" + "5" * 64
        (tests / "task" / "release.json").write_text(json.dumps(rec))
        v = V.judge(evidence.load_verifier(trial / "artifacts" / "data", tests))
        self.assertIn(("platform", "release_mismatch", "void_match"), codes(v))

    def test_tampered_evidence_is_undetermined(self):
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), tamper=True)
        v = V.judge(evidence.load(run))
        self.assertEqual(v["checks"]["evidence_complete"], "fail")
        self.assertIn(("undetermined", "evidence_missing", "void_match"), codes(v))

    def test_under_resourced_seat_and_integrity_breach_are_platform(self):
        short = {"seats": {"A": {"cpuset": "0-3", "whole_cores": 4, "memory": "16GiB", "gpu": None, "network": "i"},
                           "B": {"cpuset": "6-11", "whole_cores": 6, "memory": "8GiB", "gpu": None, "network": "i"}}}
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), delivered=short)
        v = V.judge(evidence.load(run))
        self.assertEqual((v["checks"]["delivered_resources"], v["checks"]["fingerprint_meets_requirements"]),
                         ("fail", "fail"))
        self.assertIn(("platform", "under_resourced", "void_match"), codes(v))
        world = fx.v1_world()
        world["integrity"]["world_lag_max_s"] = 3.7
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), world)
        v = V.judge(evidence.load(run))
        self.assertIn(("platform", "world_lag_max", "void_match"), codes(v))
        self.assertEqual(v["diagnostics"]["fault_rules"][codes(v).index(("platform", "world_lag_max", "void_match"))],
                         "R-INTEGRITY")

    def test_ro_final_integrity_block_is_checked(self):
        """core 0.4.0 writes an ro-final/1 world report with the eo integrity block (FWTEST2 10-20): every reading in
        it is held to the TaskSpec tolerance, not only sim_lag's late-step p99 (render miss 4 % passed unseen)."""
        world = fx.duel_final(sim_lag={"late_max_s": 0.02, "late_p99_s": 0.01, "run_wall_s": 20.0, "run_sim_s": 2.0,
                                       "period_s": 0.1},
                              integrity={"world_lag_max_s": 0.2, "late_step_p99_s": 0.01, "render_miss_fraction": 0.04,
                                         "plan_miss_fraction": 0.0})
        world["end"] = {"reason": "match_over"}
        world["replay"] = {"state_digest": "s1", "commands_digest": "c1", "steps": 200}
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), world)
        v = V.judge(evidence.load(run))
        self.assertEqual(v["checks"]["integrity"], "fail")
        self.assertIn(("platform", "render_deadline_miss", "void_match"), codes(v))   # no counts: the fraction alone
        world["integrity"]["render_miss_fraction"] = 0.0
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), world)))
        self.assertEqual(v["checks"]["integrity"], "pass")

    def test_world_lag_is_judged_by_its_p99_with_a_spike_bound(self):
        """world_lag_p99_s is the criterion and world_lag_max_s a spike bound for shared hosts (FWINT2 10-20)."""
        def judged(**integ):
            world = fx.v1_world()
            world["integrity"].update(integ)
            return V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), world)))
        v = judged(world_lag_p99_s=0.3, world_lag_max_s=1.6)        # a spike under the bound, a low p99
        self.assertEqual((v["checks"]["integrity"], v["valid"]), ("pass", True))
        v = judged(world_lag_p99_s=0.7, world_lag_max_s=1.0)
        self.assertEqual((v["checks"]["integrity"], v["valid"]), ("fail", False))
        self.assertEqual(codes(v), [("platform", "world_lag_p99", "void_match")])
        self.assertIn("world_lag_p99_s 0.7 > 0.5", v["faults"][0]["note"])
        v = judged(world_lag_p99_s=0.1, world_lag_max_s=2.4)        # one spike over the bound
        self.assertEqual(codes(v), [("platform", "world_lag_max", "void_match")])
        self.assertIn("world_lag_max_s 2.4 > 2.0", v["faults"][0]["note"])
        v = judged(render_miss_fraction=0.03, plan_miss_fraction=0.02)
        self.assertEqual(sorted(codes(v)), [("platform", "plan_deadline_miss", "void_match"),
                                            ("platform", "render_deadline_miss", "void_match")])
        self.assertFalse(v["valid"])

    def test_turn_based_task_has_no_timing_threshold_only_model_access(self):
        """Chi 11-05: a turn-based Task records world lag, late steps, render and plan misses as n/a and keeps only
        model access lost: readings far over any realtime bound void nothing (recorded in
        diagnostics.integrity_not_applicable, the check n/a), also where an older lock still carries the numbers; a
        model-service outage over max(120 s, 5 %) still voids the match."""
        na = {k: "n/a" for k in ("world_lag_p99_s", "world_lag_max_s", "late_step_p99_s", "render_miss_fraction",
                                 "render_miss_floor", "plan_miss_fraction", "plan_miss_floor")}
        turn = dict(na, model_access_lost={"min_s": 120, "match_fraction": 0.05})
        bad = {"world_lag_p99_s": 30.0, "world_lag_max_s": 90.0, "late_step_p99_s": 12.0,
               "render_miss_fraction": 0.5, "plan_miss_fraction": 0.5, "acts": 40, "late_acts": 20}
        for ts in (dict(fx.v1_taskspec(tolerance=turn), protocol="turn"), dict(fx.v1_taskspec(), protocol="turn")):
            world = fx.v1_world()
            world["integrity"].update(bad)
            v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), ts, world)))
            check_schema(v)
            self.assertEqual((v["checks"]["integrity"], v["valid"], codes(v)), ("n/a", True, []))
            self.assertIn("world_lag_max_s", v["diagnostics"]["integrity_not_applicable"])
        start = fx.END - 1200
        out = [fx.bad_call(10 + i, start + 100 + 10 * i, status=503) for i in range(18)]
        calls = {"A": [fx.ok_call(1, start + 10)] + out + [fx.ok_call(99, start + 100 + 10 * 18)],
                 "B": [fx.ok_call(1, start + 10), fx.ok_call(2, fx.END - 10)]}
        rows = [{"ev": "match_start", "k": 0, "ts": start}, {"ev": "end", "k": 200, "ts": fx.END,
                                                              "reason": "completed"}]
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), dict(fx.v1_taskspec(tolerance=turn), protocol="turn"),
                                               fx.v1_world(), calls=calls, rows=rows)))
        self.assertEqual(codes(v), [("external", "model_access_lost", "void_match")])

    def test_a_miss_fraction_needs_more_late_items_than_its_floor(self):
        """MAINPORT 10-21 (decided by the lead 10-21): a duel with 1 late act of 65 (1.5 % > 1 %) was
        void. A miss fraction breaches only when late > max(fraction x total, floor), floor 2 by default: 1 or 2 of 65
        stand, 3 of 65 void; a TaskSpec may declare its own floor."""
        def judged(late, total=65, floor=None):
            world = fx.v1_world()
            world["integrity"].update(plan_miss_fraction=round(late / total, 6), acts=total, late_acts=late)
            ts = fx.v1_taskspec()
            if floor is not None:
                ts["integrity"]["tolerance"]["plan_miss_floor"] = floor
            return V.judge(evidence.load(fx.write_run(fx.tmpdir(), ts, world)))
        for late, valid in ((1, True), (2, True), (3, False)):
            v = judged(late)
            self.assertEqual(v["valid"], valid, late)
            self.assertEqual(v["checks"]["integrity"], "pass" if valid else "fail")
        self.assertIn("3 late of 65, more than the floor 2", judged(3)["faults"][0]["note"])
        self.assertEqual(codes(judged(3)), [("platform", "plan_deadline_miss", "void_match")])
        self.assertFalse(judged(1, floor=0)["valid"])               # a Task may declare no floor

    def test_core_040_integrity_block_is_judged_against_every_tolerance(self):
        """A generated Task's verifier (ro-final from core 0.4.0, the eo-taskspec in tests/task): the final.json
        `integrity` block is judged against every declared tolerance; a tolerance the world gave no reading for is
        listed in diagnostics.integrity_unmeasured."""
        import shutil
        lag = {"late_max_s": 0.03, "late_p99_s": 0.01, "run_steps": 200, "run_sim_s": 2.0, "run_wall_s": 20.0,
               "period_s": 0.1}
        clean = {"world_lag_max_s": 1.2, "world_lag_p99_s": 0.2, "late_step_p99_s": 0.01, "late_step_max_s": 0.03,
                 "plan_miss_fraction": 0.0, "render_miss_fraction": 0.0, "observation_latency_steps": 5,
                 "observation_age_steps": {"p50": 5.0, "p99": 5.0, "max": 5.0, "n": 40}, "acts": 40,
                 "late_acts": 0, "observations": 40, "late_observations": 0, "costs": {}, "slow_steps": []}

        def judged(integrity):
            base = fx.tmpdir()
            run = fx.write_run(base, fx.v1_taskspec(), fx.v1_world())
            final = fx.duel_final(sim_lag=lag, **({"integrity": integrity} if integrity is not None else {}))
            trial = fx.write_trial(base, final)
            shutil.copytree(run / "task", base / "tests" / "task")
            v = V.judge(evidence.load_verifier(trial / "artifacts" / "data", base / "tests"))
            check_schema(v)
            return v
        v = judged(clean)
        self.assertEqual((v["checks"]["integrity"], v["valid"]), ("pass", True))
        self.assertEqual(v["diagnostics"]["integrity"]["world_lag_p99_s"], 0.2)
        self.assertNotIn("integrity_unmeasured", v["diagnostics"])
        from framework.judge.checks import INTEGRITY_CODES
        for key, value, counts in (("world_lag_p99_s", 0.8, {}), ("world_lag_max_s", 2.5, {}),
                                   ("render_miss_fraction", 0.1, {"late_observations": 4}),
                                   ("plan_miss_fraction", 0.075, {"late_acts": 3}), ("late_step_p99_s", 0.2, {})):
            v = judged({**clean, key: value, **counts})
            self.assertEqual(v["checks"]["integrity"], "fail", key)
            self.assertEqual(codes(v), [("platform", INTEGRITY_CODES[key], "void_match")])
            self.assertIn(f"{key} {value} >", v["faults"][0]["note"])
        v = judged({**clean, "render_miss_fraction": 0.05, "late_observations": 2})    # 2 of 40: not over the floor
        self.assertEqual((v["checks"]["integrity"], v["valid"]), ("pass", True))
        v = judged({**clean, "render_miss_fraction": None})        # the task declares no camera latency
        self.assertEqual((v["checks"]["integrity"], v["valid"]), ("pass", True))
        self.assertEqual(v["diagnostics"]["integrity_unmeasured"], ["render_miss_fraction"])
        v = judged(None)                                            # a core before 0.4.0: only the late steps
        self.assertEqual(v["checks"]["integrity"], "pass")
        self.assertEqual(v["diagnostics"]["integrity_unmeasured"],
                         ["plan_miss_fraction", "render_miss_fraction", "world_lag_max_s", "world_lag_p99_s"])

    def test_cpus_are_logical_cpus_of_whole_cores(self):
        """The TaskSpec's `cpus` is compared with the logical CPUs of the seat's whole cores (the size of its cpuset):
        the generator writes logical CPUs and the Runner hands out whole cores by logical CPU (integration 10-20)."""
        def seats(a, b):
            return {"seats": {"A": a, "B": b}}
        ok = seats({"cpuset": "3-5,19-21", "whole_cores": 3, "memory": "16GiB", "gpu": None, "network": "i"},
                   {"cpuset": "8-10,24-26", "whole_cores": 3, "memory": "16GiB", "gpu": None, "network": "i"})
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), delivered=ok)))
        self.assertEqual(v["checks"]["delivered_resources"], "pass")
        self.assertTrue(v["valid"])
        short = seats({"cpuset": "3,19", "whole_cores": 1, "memory": "16GiB", "gpu": None, "network": "i"},
                      {"cpuset": "8-10,24-26", "whole_cores": 3, "memory": "16GiB", "gpu": None, "network": "i"})
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), delivered=short)))
        self.assertEqual(v["checks"]["delivered_resources"], "fail")
        self.assertIn("A: 2 logical CPUs", v["faults"][0]["note"])
        from framework.judge.checks import logical_cpus
        self.assertEqual([logical_cpus(x) for x in ({"cpuset": "0-5"}, {"cpuset": "3,19"}, {"cpuset": "1-2, 17-18"},
                                                    {"cpus": 4}, {"whole_cores": 2}, {"cpuset": "x"})],
                         [6, 2, 4, 4, None, None])

    def test_resign_and_wall_cap_and_plugin_end(self):
        world = fx.v1_world(reason="resigned", exits=[{"side": "B", "kind": "resigned", "step": 120, "seat": "B"}],
                            ranks={"A": 1, "B": 2})
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), world)))
        self.assertTrue(v["valid"])
        self.assertEqual((v["termination"], v["sides"]["B"]["status"], v["sides"]["B"]["exit"]),
                         ("resigned", "retired", "resigned"))
        self.assertEqual(codes(v), [("agent", "resigned", "recorded")])
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(reason="wall_cap"))))
        self.assertEqual((v["termination"], codes(v)), ("wall_cap", [("platform", "wall_cap", "void_match")]))
        world = fx.v1_world(reason="platform_fault", where="plugin:step")
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), world)))
        self.assertEqual(codes(v), [("plugin", "plugin_fault", "void_match")])

    def test_model_access_lost_by_time_in_a_20_minute_match(self):
        """The decided rule (10-21): void when a seat lost more than max(120 s, 5 % of the match's actual duration)
        to model-service failures. A 20-minute match (threshold max(120, 60) = 120 s): a 3-minute provider outage
        voids it (external), a 30 s one does not; a 3-minute gateway outage (the platform account's 429s) is the
        platform's. The old separate gateway / provider thresholds (delivered.gateway) are gone."""
        start = fx.END - 1200

        def judged(seconds, status=503):
            n = int(seconds // 10)
            out = [fx.bad_call(10 + i, start + 100 + 10 * i, status=status) for i in range(n)]
            calls = {"A": [fx.ok_call(1, start + 10)] + out + [fx.ok_call(99, start + 100 + 10 * n)],
                     "B": [fx.ok_call(1, start + 10), fx.ok_call(2, fx.END - 10)]}
            rows = [{"ev": "match_start", "k": 0, "ts": start}, {"ev": "end", "k": 200, "ts": fx.END,
                                                                  "reason": "completed"}]
            v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), calls=calls,
                                                   rows=rows)))
            check_schema(v)
            return v
        v = judged(180)
        self.assertEqual(codes(v), [("external", "model_access_lost", "void_match")])
        self.assertEqual(v["diagnostics"]["model_access"]["A"],
                         {"lost_s": 180.0, "gateway_s": 0.0, "provider_s": 180.0, "unknown_s": 0.0,
                          "threshold_s": 120.0, "session_s": 1200.0, "match_s": 1200.0})
        v = judged(30)
        self.assertTrue(v["valid"])
        self.assertEqual(v["diagnostics"]["model_access"]["A"]["lost_s"], 30.0)
        self.assertEqual(codes(judged(180, status=429)), [("platform", "model_access_lost", "void_match")])
        ts = fx.v1_taskspec()                                     # a declared tolerance wins over the default
        ts["integrity"]["tolerance"]["model_access_lost"] = {"min_s": 240, "match_fraction": 0.05}
        self.assertEqual(gateway.access_threshold(ts["integrity"]["tolerance"]["model_access_lost"], 1200), 240.0)
        self.assertEqual(gateway.access_threshold(None, 7200), 360.0)

    def test_model_access_counts_the_whole_session(self):
        """Chi 10-21: the lost time and the threshold both count the whole session, preparation and match: void when
        lost > max(120 s, 5 % x (preparation + match)). FWTEST2 row 6: preparation 6808 s, match ~2400 s, 279 s lost
        (mostly while preparing): threshold ~461 s, valid (by the match alone, max(120, 120) = 120 s, it was void)."""
        t0 = fx.END - 6808 - 2400
        start = t0 + 6808

        def judged(seconds, at):
            n = int(seconds // 9)
            out = [fx.bad_call(10 + i, at + 9 * i, status=503) for i in range(n)]
            calls = {"A": [fx.ok_call(1, t0 + 5)] + out + [fx.ok_call(99, at + 9 * n)],
                     "B": [fx.ok_call(1, t0 + 5), fx.ok_call(2, fx.END - 10)]}
            rows = [{"ev": "t0", "epoch": t0, "source": "barrier", "k": 0}, {"ev": "match_start", "k": 0, "ts": start},
                    {"ev": "end", "k": 200, "ts": fx.END, "reason": "completed"}]
            v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), calls=calls,
                                                   rows=rows)))
            check_schema(v)
            return v
        v = judged(279, t0 + 1000)                               # lost while preparing: it counts
        self.assertTrue(v["valid"])
        acc = v["diagnostics"]["model_access"]["A"]
        self.assertEqual((acc["lost_s"], acc["session_s"], acc["match_s"], acc["threshold_s"]),
                         (279.0, 9208.0, 2400.0, 460.4))
        v = judged(279, start + 100)                             # the same loss during the match: the same verdict
        self.assertTrue(v["valid"])
        self.assertEqual(v["diagnostics"]["model_access"]["A"]["lost_s"], 279.0)
        v = judged(468, t0 + 1000)                               # over the session's threshold: void
        self.assertEqual(codes(v), [("external", "model_access_lost", "void_match")])
        self.assertEqual(v["diagnostics"]["model_access"]["A"]["lost_s"], 468.0)

    def test_model_access_ends_when_the_seat_sends_its_next_call(self):
        """VOIDHSL 11-04 (THS-F01): a stream answered at once and then stalled; the client cut it after its idle
        timeout and sent the request again, while the gateway's upstream leg of the abandoned call stayed open 22 s
        more (IncompleteRead) and the client's next call after that came 16 s later. The seat lost the time to its
        retry (301.5 s), not to the first call after the abandoned leg closed (339.9 s: over the 327.1 s threshold of
        that 6541.6 s session, a void). Calls that do not overlap keep their spans (to the next start after the end)."""
        t0 = fx.END - 6541.6
        stall = t0 + 1400
        calls = {"A": [fx.ok_call(1, t0 + 5),
                       fx.bad_call(2, stall, dur=323.7, error="IncompleteRead"),     # the abandoned leg
                       fx.ok_call(3, stall + 301.5, dur=32.2),                       # the client's retry
                       fx.ok_call(4, stall + 339.9, dur=7.4),
                       fx.ok_call(5, fx.END - 10)],
                 "B": [fx.ok_call(1, t0 + 5), fx.ok_call(2, fx.END - 10)]}
        rows = [{"ev": "t0", "epoch": t0, "source": "barrier", "k": 0},
                {"ev": "match_start", "k": 0, "ts": fx.END - 2391.4},
                {"ev": "end", "k": 200, "ts": fx.END, "reason": "completed"}]
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), calls=calls, rows=rows)))
        check_schema(v)
        self.assertTrue(v["valid"])
        acc = v["diagnostics"]["model_access"]["A"]
        self.assertEqual((acc["lost_s"], acc["provider_s"], acc["threshold_s"]), (301.5, 301.5, 327.1))
        self.assertEqual(gateway.outage_summary(calls["A"], set(gateway.SERVICE_CLASSES))["wait_s"], 339.9)  # interim
        # with the Codex adapters' 150 s stream idle timeout the same stall costs the time to the retry at 150 s
        early = [dict(c, t0=c["t0"] - 150, t1=c["t1"] - 150) if c["seq"] >= 3 else c for c in calls["A"][:-1]]
        self.assertEqual(gateway.model_access(early)["lost_s"], 151.5)
        # no overlap: unchanged, to the next call's start after the failed call ended (the client's backoff counts)
        plain = [fx.ok_call(1, 0), fx.bad_call(2, 10, dur=5, status=503), fx.ok_call(3, 40)]
        self.assertEqual(gateway.model_access(plain)["lost_s"], 30.0)
        # a retry that fails as well continues the loss until the seat's next call
        both = [fx.ok_call(1, 0), fx.bad_call(2, 10, dur=200), fx.bad_call(3, 160, dur=150), fx.ok_call(4, 320)]
        self.assertEqual(gateway.model_access(both)["lost_s"], 310.0)

    def test_platform_events(self):
        events = [{"kind": "harness_exit", "seat": "A", "at": "2026-11-01T10:30:00Z", "code": 0},
                  {"kind": "oom_kill", "seat": "B", "note": "seat container"}]
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), events=events)))
        self.assertTrue(v["valid"])                         # its own programs outgrew the declared memory
        self.assertEqual(codes(v), [("agent", "seat_oom", "recorded")])
        self.assertEqual(v["diagnostics"]["harness_exits"]["A"][0]["code"], 0)
        events = [{"ev": "host_restart", "t": fx.END - 10}]
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), events=events)))
        self.assertEqual(codes(v), [("platform", "host_restart", "void_match")])
        self.assertEqual(v["checks"]["platform_services"], "fail")

    def test_container_events_after_the_world_end_are_teardown(self):
        """IMPL-RUN's real Runs (10-20): the backend stops every container after the world's end (docker kill, exit
        137). Before the end, the world's container dying or a seat's container stopped is the platform's; another
        service's container (Harbor's main, a practice sidecar) is an event whose effect shows in the world's end."""
        after = [{"ev": ev, "service": s, "t": fx.END + 30, "code": "137" if ev == "container_exit" else None,
                  "signal": "9" if ev == "container_kill" else None}
                 for s in ("main", "seat_a", "seat_b", "practice_a", "sim") for ev in ("container_kill", "container_exit")]
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), events=after)))
        check_schema(v)
        self.assertTrue(v["valid"])
        self.assertEqual(codes(v), [])
        self.assertEqual(v["checks"]["platform_services"], "pass")
        before = [{"ev": "container_kill", "service": "seat_b", "signal": "15", "t": fx.END - 100}]
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), events=before + after)))
        self.assertEqual(codes(v), [("platform", "seat_killed", "void_match")])
        self.assertEqual(v["faults"][0]["seat"], "B")
        other = [{"ev": "container_kill", "service": "main", "signal": "15", "t": fx.END - 100}]
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), events=other)))
        self.assertTrue(v["valid"])
        self.assertEqual(v["diagnostics"]["platform_events"]["containers"], ["container_kill:main"])

    def test_a_lost_link_and_a_stall_seen_after_the_end_keep_the_match_valid(self):
        """A remote backend's link outage (platform_link_lost / _long / _restored) is no fault; a match that ended
        normally while the link was down, where the node's controller saw a stall over max_stall_s, stays valid: the
        monitor only records heartbeat_stall_seen (Chi 10-24), and the Judge does not turn it into R-INTEGRITY."""
        events = [{"ev": "platform_link_lost", "t": fx.END - 200, "error": "ssh: Connection reset by peer"},
                  {"ev": "platform_link_long", "t": fx.END - 100, "down_s": 300},
                  {"ev": "platform_link_restored", "t": fx.END + 20, "down_s": 420},
                  {"ev": "heartbeat_stall_seen", "t": fx.END - 1, "metric": "max_stall_s", "value": 50.0,
                   "limit": 30.0, "where": "world_stall", "stalled": "world", "judged": "node"}]
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), events=events)))
        check_schema(v)
        self.assertTrue(v["valid"])
        self.assertEqual(codes(v), [])
        self.assertEqual(v["checks"]["platform_services"], "pass")

    def test_the_runners_wall_cap_event(self):
        """The Compose backend's wall cap (framework/backends/compose.py): a `wall_cap` platform event, then SIGUSR1
        ends the core 0.3.0 world as collected; void as a wall-cap platform fault, never settled by the score."""
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), rows=fx.duel_rows("collected"),
                           events=[{"ev": "wall_cap", "wall_cap_s": 9000, "t": fx.END - 5}])
        final = fx.duel_final(reason="collected", match_winner=None)
        (run / "world" / "world_report.json").write_text(json.dumps(final))
        (run / "world" / "replay_check.json").write_text(json.dumps(fx.replay_of(final)))
        reseal(run)
        v = V.judge(evidence.load(run))
        check_schema(v)
        self.assertEqual((v["termination"], codes(v)), ("wall_cap", [("platform", "wall_cap", "void_match")]))
        self.assertIsNone(v["winner"])

    def test_an_injected_fault_and_a_failed_backend(self):
        """The Runner's fault injection kills the world (no end row; the backend's match_end says world_exited, and
        what it stops after that is teardown); a backend that exits non-zero before the match is the platform's."""
        events = [{"ev": "container_kill", "service": "sim", "signal": "9", "t": fx.END - 50},
                  {"ev": "fault_injected", "fault": "kill_world", "service": "sim", "t": fx.END - 49},
                  {"ev": "container_exit", "service": "sim", "code": "137", "t": fx.END - 49},
                  {"ev": "match_end", "reason": "world_exited", "t": fx.END - 45},
                  {"ev": "container_kill", "service": "seat_a", "signal": "15", "t": fx.END - 40}]
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), events=events,
                           rows=[{"ev": "match_start", "k": 0}])
        reseal(run, drop=("world/world_report.json", "world/replay_check.json"))
        v = V.judge(evidence.load(run))
        check_schema(v)
        self.assertFalse(v["valid"])
        self.assertEqual([c for c in codes(v) if c[0] == "platform"],
                         [("platform", "fault_injected", "void_match"), ("platform", "world_exit", "void_match")])
        self.assertEqual(v["termination"], "platform_fault")         # it started, then the world died
        self.assertEqual(v["rerun"], {"recommended": True, "reason": "platform/fault_injected"})
        self.assertEqual(v["checks"]["platform_services"], "fail")
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), events=[
            {"ev": "backend_exit", "code": 1, "t": fx.END - 500}, {"ev": "cleanup", "t": fx.END - 499}])
        (run / "platform" / "end.json").write_text(json.dumps({"ended": "harbor_exit", "code": 1}))
        reseal(run, drop=[f"world/{n}" for n in ("world_report.json", "episode.jsonl", "replay_check.json",
                                                  "think_calls_A.jsonl", "think_calls_B.jsonl")],
               add=[("backend:end.json", "platform/end.json")])
        v = V.judge(evidence.load(run))
        check_schema(v)
        self.assertEqual(v["termination"], "not_started")
        self.assertEqual(codes(v)[0], ("platform", "backend_failed", "void_match"))
        self.assertNotIn("no_cause_recorded", [c[1] for c in codes(v)])

    def test_runner_records_world_exit_seat_exit_and_abort(self):
        """The Runner's own records (framework/run): events.jsonl rows {at, t, ev, ...}; platform/abort.json."""
        events = [{"ev": "container_exit", "service": "sim", "code": 137, "t": 1.0}]
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), events=events)))
        self.assertEqual(codes(v), [("platform", "world_exit", "void_match")])
        events = [{"ev": "container_exit", "service": "seat_A", "seat": "A", "code": 0, "t": 1.0}]
        v = V.judge(evidence.load(fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), events=events)))
        self.assertTrue(v["valid"])                         # a seat's own container ending is only an event
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world())
        (run / "platform" / "abort.json").write_text(json.dumps({"reason": "provision_failed", "detail": "x"}))
        man = json.loads((run / "evidence.json").read_text())
        man["items"].append({"name": "backend:abort.json", "path": "platform/abort.json", "producer": "runner",
                             "trust": "observed", "digest": canon.file_digest(run / "platform" / "abort.json")})
        (run / "evidence.json").write_text(json.dumps(man))
        v = V.judge(evidence.load(run))
        self.assertEqual(codes(v)[0], ("platform", "aborted_provision_failed", "void_match"))

    def test_a_run_that_never_started_reports_its_platform_failure_only(self):
        """B6 (FWTEST2 10-21): Harbor could not create the networks (address pool), the Runner aborted the Run before
        anything ran. The Run records no official image (null) and seats with nothing delivered, and none of the
        match's files. Its verdict names the one failure: no image_mismatch, no under_resourced, no evidence or
        gateway log missing; images and resources are n/a. Once play began the same gaps are faults again."""
        empty = {"seats": {x: {"cpuset": "", "whole_cores": 0, "memory": "0.0MiB", "gpu": None, "pids": 0,
                               "network": "networks: "} for x in ("A", "B")}}

        def never_started(started: bool):
            rows = [{"ev": "match_start", "k": 0}] if started else []
            run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), delivered=empty, rows=rows)
            (run / "platform" / "abort.json").write_text(json.dumps(
                {"reason": "network_address_pool", "detail": "BackendError: Harbor could not start the environment: "
                 "all predefined address pools have been fully subnetted", "state": "provisioning"}))
            reseal(run, drop=[f"world/{n}" for n in ("world_report.json", "replay_check.json", "think_calls_A.jsonl",
                                                      "think_calls_B.jsonl")] + ([] if started else
                                                                                 ["world/episode.jsonl"]),
                   add=[("backend:abort.json", "platform/abort.json")])
            rec = json.loads((run / "run.json").read_text())
            rec["state"] = "judged"
            rec["execution_fingerprint"]["images"]["official_runtime"] = None
            (run / "run.json").write_text(json.dumps(rec))
            return V.judge(evidence.load(run))

        v = never_started(False)
        check_schema(v)
        self.assertEqual((v["valid"], v["termination"]), (False, "not_started"))
        self.assertEqual(codes(v), [("platform", "aborted_network_address_pool", "void_match")])
        self.assertEqual(v["rerun"], {"recommended": True, "reason": "platform/aborted_network_address_pool"})
        self.assertEqual((v["checks"]["images_match_lock"], v["checks"]["delivered_resources"],
                          v["checks"]["evidence_complete"]), ("pass", "n/a", "pass"))   # the seat image it built
        v = never_started(True)                     # play began: the same gaps are faults again
        got = {c[1] for c in codes(v)}
        self.assertTrue({"image_unrecorded", "under_resourced", "evidence_missing"} <= got, got)

    def test_eo_judge_reproduces_the_stored_verdict(self):
        """`eo judge RUN_DIR` re-judges and compares with the Run's own verdict.json byte for byte (meta aside)."""
        import contextlib
        import io
        from framework.judge import cli
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world())
        (run / "verdict.json").write_bytes(canon.jcs(V.judge(evidence.load(run))) + b"\n")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main([str(run)]), 0)
        self.assertIn("identical", out.getvalue())
        stored = json.loads((run / "verdict.json").read_text())
        stored["winner"] = "B"                                # a verdict that is not this evidence's
        (run / "verdict.json").write_bytes(canon.jcs(stored))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main([str(run)]), 1)
        self.assertIn("DIFFERS", out.getvalue())

    def test_judge_run_entry_of_the_runner(self):
        from framework.judge import judge_run
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world())
        v = judge_run(run, run=json.loads((run / "run.json").read_text()),
                      evidence=json.loads((run / "evidence.json").read_text()),
                      fixture=json.loads((run / "fixture.json").read_text()))
        self.assertTrue(v["valid"])
        self.assertEqual(V.verdict_bytes(v), V.verdict_bytes(V.judge(evidence.load(run))))

    def test_rejudging_a_runner_output_reproduces_its_verdict(self):
        """What the Runner does (framework/run: judge_run with its in-memory records, verdict.json, then run.json
        updated to judged), and `eo judge RUN_DIR` afterwards: the same bytes. Judging leaves the sealed directory
        as it was: the sealed scoring hook (and what it loads) runs without writing __pycache__ into task/."""
        import contextlib
        import io
        from framework.judge import cli, judge_run
        run = fx.write_run(fx.tmpdir(), fx.v1_taskspec(), fx.v1_world(), rows=fx.duel_rows())
        final = fx.duel_final()
        (run / "world" / "world_report.json").write_text(json.dumps(final))     # a core 0.3.0 world (ro-final/1)
        (run / "world" / "replay_check.json").write_text(json.dumps(fx.replay_of(final)))
        (run / "task" / "helper.py").write_text("def points(d):\n    return sum(d['scores'].values())\n")
        (run / "task" / "sport_grade.py").write_text(
            "import importlib.util\nfrom pathlib import Path\n\n\ndef evaluate(d):\n"
            "    spec = importlib.util.spec_from_file_location('helper', Path(__file__).parent / 'helper.py')\n"
            "    mod = importlib.util.module_from_spec(spec)\n    spec.loader.exec_module(mod)\n"
            "    return {'total_points': mod.points(d)}\n")
        reseal(run, add=[("task.scoring_hook", "task/sport_grade.py"), ("task.helper", "task/helper.py")])
        before = sorted(p.relative_to(run).as_posix() for p in run.rglob("*"))
        record, manifest = json.loads((run / "run.json").read_text()), json.loads((run / "evidence.json").read_text())
        v = judge_run(run, fixture=json.loads((run / "fixture.json").read_text()), run=record, evidence=manifest)
        self.assertEqual(v["diagnostics"]["sport_fields"], {"total_points": 8})
        self.assertEqual(sorted(p.relative_to(run).as_posix() for p in run.rglob("*")), before)   # no __pycache__
        (run / "verdict.json").write_bytes(canon.jcs(v) + b"\n")
        record.update({"state": "judged", "verdict": {"ref": "verdict.json", "digest": V.verdict_digest(v),
                                                      "valid": v["valid"]},
                       "timeline": {"judged": "2026-11-01T11:00:05Z", "released": "2026-11-01T11:00:06Z"}})
        (run / "run.json").write_text(json.dumps(record))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main([str(run)]), 0)
        self.assertIn("identical", out.getvalue())
        self.assertEqual(evidence.load(run).tampered, [])
        self.assertEqual(v["fixture_id"], "F-1")                 # the sealed fixture.json, not the one beside the Run
        (run.parent / "fixture.json").write_text(json.dumps({"fixture_id": "OTHER"}))
        self.assertEqual(cli.judge_dir(run)["fixture_id"], "F-1")


class Reviews(unittest.TestCase):
    def test_missing_empty_template_undetermined(self):
        rows = []
        for u in (1, 2, 3, 4):
            rows.append({"ev": "unit_over", "k": u * 10, "unit": u})
            rows.append({"ev": "ready", "seat": "A", "unit": u, "why": f"Lost point {u} to a smash",
                         "plan": "Stay back", "source": "program"})
            if u == 1:
                rows.append({"ev": "ready", "seat": "B", "unit": u, "why": "  ", "plan": "--", "source": "agent"})
            if u == 2:
                rows.append({"ev": "ready", "seat": "B", "unit": u, "why": "ball too high", "plan": "lower",
                             "source": "agent"})
        rows.append({"ev": "unit_over", "k": 50, "unit": 5})
        rows.append({"ev": "end", "k": 50, "reason": "match_over"})
        d = review.diagnose(rows, ["A", "B"], "realtime")
        a, b = d["by_seat"]["A"], d["by_seat"]["B"]
        self.assertEqual((a["due"], a["submitted"], a["missing"], a["template"], a["template_seat"]), (4, 4, 0, 4, "yes"))
        self.assertEqual((b["due"], b["missing"], b["empty"], b["undetermined"], b["template_seat"]),
                         (4, 2, 1, 1, "undetermined"))
        self.assertEqual(a["sources"], {"program": 4})
        self.assertEqual(review.normalize("Lost  point 12\tTO a smash"), "lost point # to a smash")

    def test_turn_based_reviews(self):
        rows = [{"ev": "cmd", "seat": "A", "k": 1}, {"ev": "review", "seat": "A", "after_action": 1, "why": "w",
                                                     "plan": "p"},
                {"ev": "cmd", "seat": "B", "k": 2}, {"ev": "cmd", "seat": "A", "k": 3},
                {"ev": "review", "seat": "A", "after_action": 3, "why": "w2", "plan": "p2"},
                {"ev": "cmd", "seat": "B", "k": 4}, {"ev": "end", "k": 5, "reason": "match_over"}]
        d = review.diagnose(rows, ["A", "B"], "turn")
        self.assertEqual((d["by_seat"]["A"]["due"], d["by_seat"]["A"]["missing"]), (2, 0))
        self.assertEqual((d["by_seat"]["B"]["due"], d["by_seat"]["B"]["missing"]), (1, 1))    # the last move ended it


class Projections(unittest.TestCase):
    def test_reward_and_legacy_verdict_and_rows(self):
        final = fx.duel_final()
        v = judge_trial(final)
        r = reward(v, final, None, final["sides"])
        self.assertTrue(all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in r.values()))
        self.assertEqual((r["success"], r["valid_trial"], r["A_won"], r["B_won"], r["void"]), (1, 1, 1, 0, 0))
        lv = legacy_verdict(v, "ab" * 32, {})
        self.assertEqual((lv["status"], lv["failure"]["class"]), ("decided", "none"))
        rows = leaderboard_rows(v)
        self.assertEqual([(x["side"], x["won"], x["counts"]) for x in rows], [("A", True, True), ("B", False, True)])
        out = [fx.bad_call(i, fx.T0 + 500 + 10 * i) for i in range(20)]
        calls = {"A": [fx.ok_call(1, fx.T0 + 1)] + out + [fx.bad_call(50, fx.T0 + 1900)], "B": [fx.ok_call(1, fx.T0)]}
        v = judge_trial(final, calls=calls)
        r = reward(v, final, None, final["sides"])
        self.assertEqual((r["valid_trial"], r["failure_external"], r["void"], r["A_unrecovered_api_errors"],
                          r["proxy_error"], r["A_api_wait_s"]), (0, 1, 1, 21, 1, 1402.0))
        self.assertEqual(legacy_verdict(v)["failure"]["class"], "external_provider")

    def test_canonical_json(self):
        self.assertEqual(canon.jcs({"b": 1, "a": [1.0, 0.5, 1e-7, 1e21, 123456789.25, -0.0, True, None, "é"]}),
                         '{"a":[1,0.5,1e-7,1e+21,123456789.25,0,true,null,"é"],"b":1}'.encode())
        self.assertEqual(canon.jcs({"€": 1, "\r": 2, "a": 3}), '{"\\r":2,"a":3,"€":1}'.encode())
        self.assertEqual(canon.jcs(0.000001), b"0.000001")
        self.assertEqual(canon.jcs(1.5e-5), b"0.000015")
        with self.assertRaises(ValueError):
            canon.jcs(float("nan"))


class Verifier(unittest.TestCase):
    def test_the_verifier_entry_writes_verdict_reward_and_v0(self):
        import shutil
        from framework.judge import verifier
        base = fx.tmpdir()
        trial = fx.write_trial(base, fx.duel_final())
        data = trial / "artifacts" / "data"
        tests = base / "tests"
        (tests / "eo_judge").mkdir(parents=True)
        for p in (ROOT / "framework" / "judge").glob("*.py"):
            shutil.copy(p, tests / "eo_judge" / p.name)
        (tests / "contract.json").write_text(json.dumps({"sport": "fixture", "format": "duel", "formats": {
            "duel": {"seats": ["A", "B"]}}, "official": {"seeds": [7]}}))
        (tests / "sport_grade.py").write_text("def evaluate(d):\n    return {'points_for': d['scores']['A']}\n")
        ts = b'{"id": "fixture-duel"}'
        (tests / "taskspec.json").write_bytes(ts)
        log = base / "log"
        env = dict(os.environ, RCB_DATA=str(data), RCB_LOG=str(log))
        import subprocess
        (tests / "grade.py").write_text("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__)"
                                        ".resolve().parent))\nfrom eo_judge.verifier import main\nsys.exit(main())\n")
        r = subprocess.run([sys.executable, "-I", str(tests / "grade.py")], env=env, capture_output=True, text=True,
                           cwd=str(base))
        self.assertEqual(r.returncode, 0, r.stderr)
        v = json.loads((log / "verdict.json").read_text())
        check_schema(v)
        rew = json.loads((log / "reward.json").read_text())
        self.assertEqual((rew["points_for"], rew["official_config"]), (5, 1))
        self.assertEqual(v["checks"]["release_matches"], "fail")      # the sealed TaskSpec is not what the sim ran
        self.assertIn(("platform", "taskspec_mismatch", "void_match"), codes(v))
        self.assertEqual(json.loads((log / "verdict_v0.json").read_text())["status"], "void")
        (tests / "taskspec.json").write_bytes(bytes.fromhex("00"))  # unreadable TaskSpec: still judged, never a crash
        final = json.loads((data / "final.json").read_text())
        final["taskspec"]["sha256"] = canon.sha256_hex(bytes.fromhex("00"))
        (data / "final.json").write_text(json.dumps(final))
        r = subprocess.run([sys.executable, "-I", str(tests / "grade.py")], env=env, capture_output=True, text=True,
                           cwd=str(base))
        v = json.loads((log / "verdict.json").read_text())
        self.assertTrue(v["valid"], v["faults"])
        self.assertEqual(json.loads((log / "reward.txt").read_text()), 1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
