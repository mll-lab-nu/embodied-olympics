#!/usr/bin/env python3
"""tools/rename_single_to_solo.py on a small git tree: the format id and its derived names change, other meanings
stay, golden episodes change only in the header, the seed set is re-sealed, and a second run changes nothing."""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rename_single_to_solo as R  # noqa: E402

FILES = {
    "sports/x/sport.toml": '[formats.single]\nseats = ["A"]\n[official.hidden_seeds]\nsha256 = "@SHA@"\n'
                           'counts = { "single/L1" = 1 }\n[[tasks]]\nformat = "single"\n',
    "sports/x/plugin.py": 'cfg = MatchConfig(sport="x", format="single")\nON_BASE = ("walk", "single", "double")\n'
                          'job = {"single": self.single}\nline = DECL["formats"]["single"]\n# a single spike\n',
    "sports/javelin/README.md": "The single format: one seat. `single-s1` is a golden case. **Single**: alone.\n",
    "tools/olympiad/run_single.sh": "eo_legacy --script single\n",
    "tasks/x-single-program-standard/taskspec.json": '{"format": "single", "task_key": "x-single-athlete"}\n',
    "docs/TAXONOMY.md": "structure `single`\n",
    "sports/baseball/sport.toml": '[formats.single]\nopponent = true\n[[tasks]]\nformat = "single"\n',
    "sports/baseball/bb.py": 'cfg = MatchConfig(format="single")\nhit = dict(kind="single", bases=1)\n',
    "sports/beachvolleyball/sport.toml": '[formats.single]\n[formats.match]\n',
    "tasks/dataset.toml": 'name = "rcb/baseball-single-program-standard"\nname = "rcb/x-single-program-standard"\n',
}
HEADER = {"ev": "header", "cfg": {"sport": "x", "format": "single"}}
ROW = {"ev": "observe", "hit": "single"}


class RenameTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cells = {"single/L1": ["a" * 64]}
        files = dict(FILES)
        files["sports/x/sport.toml"] = files["sports/x/sport.toml"].replace("@SHA@", R.set_sha256("x", self.cells))
        for f, text in files.items():
            (self.root / f).parent.mkdir(parents=True, exist_ok=True)
            (self.root / f).write_text(text)
        pub = {"sport": "x", "counts": {"single/L1": 1}, "sha256": R.set_sha256("x", self.cells), "cells": self.cells}
        (self.root / "sports/x/seed_commitments.json").write_text(json.dumps(pub, indent=1) + "\n")
        ep = (json.dumps(HEADER) + "\n" + json.dumps(ROW) + "\n").encode()
        (self.root / "sports/x/golden/single-s1").mkdir(parents=True)
        (self.root / "sports/x/golden/single-s1/episode.jsonl").write_bytes(ep)
        (self.root / "sports/x/golden/single-high-s2").mkdir(parents=True)
        (self.root / "sports/x/golden/single-high-s2/episode.jsonl.gz").write_bytes(gzip.compress(ep))
        git = lambda *a: subprocess.run(["git", "-C", str(self.root), *a], check=True, capture_output=True)  # noqa: E731
        git("init", "-q")
        git("add", "-A")

    def tearDown(self):
        self.tmp.cleanup()

    def read(self, f):
        return (self.root / f).read_text()

    def test_rename(self):
        self.assertEqual(R.main(["--root", str(self.root)]), 1)                 # beachvolleyball: a collision
        toml = self.read("sports/x/sport.toml")
        self.assertIn("[formats.solo]", toml)
        self.assertIn('"solo/L1"', toml)
        self.assertIn('format = "solo"', toml)
        new = R.set_sha256("x", {"solo/L1": self.cells["single/L1"]})
        self.assertIn(new, toml)
        pub = json.loads(self.read("sports/x/seed_commitments.json"))
        self.assertEqual((pub["sha256"], list(pub["cells"])), (new, ["solo/L1"]))
        plug = self.read("sports/x/plugin.py")
        self.assertIn('format="solo"', plug)
        self.assertIn('("walk", "single", "double")', plug)          # a baseball hit
        self.assertIn('{"single": self.single}', plug)               # the one-seat flag
        self.assertIn('DECL["formats"]["solo"]', plug)
        self.assertIn("a single spike", plug)
        self.assertEqual(self.read("sports/javelin/README.md"),
                         "The solo format: one seat. `solo-s1` is a golden case. **Solo**: alone.\n")
        self.assertEqual(self.read("tools/olympiad/run_solo.sh"), "eo_legacy --script solo\n")
        self.assertFalse((self.root / "tools/olympiad/run_single.sh").exists())
        ts = json.loads(self.read("tasks/x-solo-program-standard/taskspec.json"))
        self.assertEqual(ts, {"format": "solo", "task_key": "x-solo-athlete"})
        self.assertEqual(self.read("docs/TAXONOMY.md"), "structure `single`\n")
        for case, gz in (("solo-s1/episode.jsonl", False), ("solo-high-s2/episode.jsonl.gz", True)):
            raw = (self.root / "sports/x/golden" / case).read_bytes()
            rows = [json.loads(x) for x in (gzip.decompress(raw) if gz else raw).decode().splitlines()]
            self.assertEqual(rows, [{"ev": "header", "cfg": {"sport": "x", "format": "solo"}}, ROW])
        self.assertEqual(self.read("sports/baseball/sport.toml"), '[formats.match]\nopponent = true\n[[tasks]]\nformat = "match"\n')
        self.assertEqual(self.read("sports/baseball/bb.py"), 'cfg = MatchConfig(format="match")\nhit = dict(kind="single", bases=1)\n')
        self.assertEqual(self.read("tasks/dataset.toml"),
                         'name = "rcb/baseball-match-program-standard"\nname = "rcb/x-solo-program-standard"\n')
        self.assertEqual(self.read("sports/beachvolleyball/sport.toml"), '[formats.single]\n[formats.match]\n')  # collision
        self.assertEqual(R.main(["--root", str(self.root), "--check"]), 1)      # the collision stays reported
        (self.root / "sports/beachvolleyball/sport.toml").unlink()
        self.assertEqual(R.main(["--root", str(self.root), "--check"]), 0)      # idempotent

    def test_check_reports_work(self):
        self.assertEqual(R.main(["--root", str(self.root), "--check"]), 1)
        self.assertTrue((self.root / "tools/olympiad/run_single.sh").exists())  # --check changes nothing

    def test_private_seeds(self):
        p = self.root / "x.hidden_seeds.json"
        q = self.root / "baseball.hidden_seeds.json"
        q.write_text(json.dumps({"schema": "s", "sport": "baseball", "cells": {"single/L4": [{"seed": 3, "salt": "2" * 32}]}}))
        R.main(["--private-seeds", str(q)])
        self.assertEqual(list(json.loads(q.read_text())["cells"]), ["match/L4"])
        p.write_text(json.dumps({"schema": "s", "sport": "x", "cells": {"single/L1": [{"seed": 1, "salt": "0" * 32}],
                                                                         "duel": [{"seed": 2, "salt": "1" * 32}]}}))
        p.chmod(0o600)
        R.main(["--private-seeds", str(p)])
        d = json.loads(p.read_text())
        self.assertEqual(sorted(d["cells"]), ["duel", "solo/L1"])
        self.assertEqual(d["cells"]["solo/L1"][0]["seed"], 1)
        self.assertEqual(p.stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
