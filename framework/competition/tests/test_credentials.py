#!/usr/bin/env python3
"""`eo comp run --credentials FILE` (runner_port.load_credentials, FrameworkRunner.seat_credentials): each seat of a
fixture gets only its entrant's credentials, several sets of one entrant are used in turn, and the competition's
Entry records are kept in the Runner's Entry store. No container. python3 framework/competition/tests/test_credentials.py"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.competition import runner_port  # noqa: E402


def fixture(a="opus@v1", b="astra-sub@v1"):
    return {"fixture_id": "F1", "seats": {"A": {"entry": a}, "B": {"entry": b}}}


class Credentials(unittest.TestCase):
    def test_load_and_rotate(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.json"
            f.write_text(json.dumps({"opus": [["CLAUDE_CODE_OAUTH_TOKEN=/s/claude.env:TOKEN_7"],
                                              ["CLAUDE_CODE_OAUTH_TOKEN=/s/claude.env:TOKEN_15"]],
                                     "astra-sub": ["CODEX_ACCESS_TOKEN=/s/codex_d.env", "CODEX_ACCOUNT_ID=/s/codex_d.env"]}))
            creds = runner_port.load_credentials(f)
            self.assertEqual(len(creds["opus"]), 2)
            self.assertEqual(creds["astra-sub"][0][1], {"var": "CODEX_ACCOUNT_ID", "file": "/s/codex_d.env",
                                                         "from": "CODEX_ACCOUNT_ID"})
            fr = runner_port.FrameworkRunner("compose", runs_dir=d, credentials=creds)
            one = fr.seat_credentials(fixture())
            self.assertEqual([(c["seat"], c["var"], c.get("from")) for c in one],
                             [("A", "CLAUDE_CODE_OAUTH_TOKEN", "TOKEN_7"), ("B", "CODEX_ACCESS_TOKEN", "CODEX_ACCESS_TOKEN"),
                              ("B", "CODEX_ACCOUNT_ID", "CODEX_ACCOUNT_ID")])
            two = fr.seat_credentials(fixture(a="astra-sub@v1", b="opus@v1"))
            self.assertEqual([c["from"] for c in two if c["seat"] == "B"], ["TOKEN_15"])   # the next opus set
            self.assertEqual(fr.seat_credentials(fixture(a="nop@v1", b="oracle@v1")), [])     # no credentials
            f.write_text(json.dumps({"opus": ["not a spec"]}))
            with self.assertRaises(ValueError):
                runner_port.load_credentials(f)

    def test_run_passes_them_to_the_backend_and_keeps_entries(self):
        made = {}

        class FakeRunner:
            def __init__(self, backend, runs_dir=None, options=None):
                pass

            def run(self, fx):
                return []

        def make(kind, **opts):
            made.update(kind=kind, **opts)
            return object()
        with tempfile.TemporaryDirectory() as d:
            fr = runner_port.FrameworkRunner("apptainer", runs_dir=d, backend_options={"site": "s.toml"},
                                             credentials={"opus": [[{"var": "V", "file": "/f", "from": "V"}]]})
            with mock.patch("framework.backends.make", make), mock.patch("framework.run.runner.Runner", FakeRunner):
                fr.run(fixture())
            self.assertEqual(made["credentials"], [{"seat": "A", "var": "V", "file": "/f", "from": "V"}])
            self.assertEqual(made["site"], "s.toml")
            harbor = runner_port.FrameworkRunner("harbor", runs_dir=d, credentials={"opus": [[{"var": "V",
                                                                                                "file": "/f",
                                                                                                "from": "V"}]]})
            with self.assertRaises(RuntimeError):
                harbor.run(fixture())


if __name__ == "__main__":
    unittest.main()
