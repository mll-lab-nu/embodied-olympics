"""bodies/policies.py (the preset policy catalog, 10-31): the catalog is clean (every file exists with its sha256),
a sport's list is checked against it and the sport's bodies, licences are not counted when a seat's files are matched
to policies, and the documents carry the table the catalog generates.

    python3 bodies/tests/test_policies.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bodies import policies as P  # noqa: E402


class Catalog(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(P.check(), [])

    def test_known_entries(self):
        cat = P.load()
        for pid in ("falcon", "agile", "unitree_walk", "g1_kick", "hsl_loco", "hsl_getup", "hsl_kick"):
            self.assertIn(pid, cat.ids)
        self.assertEqual(cat.get("falcon")["bodies"], ["unitree_g1"])
        self.assertEqual(sorted(cat.get("unitree_walk")["bodies"]), ["unitree_g1", "unitree_h1"])
        self.assertIn("walk", cat.commands(["falcon"]))
        with self.assertRaises(KeyError):
            cat.get("no_such_policy")

    def test_list_problems(self):
        cat = P.load()
        self.assertEqual(cat.problems([], ["unitree_g1"]), [])
        self.assertEqual(cat.problems(["falcon", "agile"], ["unitree_g1"]), [])
        self.assertTrue(any("unknown policy 'nope'" in x for x in cat.problems(["nope"], ["unitree_g1"])))
        self.assertTrue(any("not this sport's bodies" in x for x in cat.problems(["falcon"], ["booster_t2"])))
        self.assertTrue(any("needs 'hsl_loco'" in x for x in cat.problems(["hsl_kick"], ["booster_t2"])))
        self.assertEqual(cat.problems(["hsl_loco", "hsl_kick"], ["booster_t2"]), [])
        self.assertTrue(any("repeats" in x for x in cat.problems(["falcon", "falcon"], ["unitree_g1"])))
        self.assertTrue(cat.problems("falcon", ["unitree_g1"]))          # a string, not a list

    def test_files_by_body_and_licences_not_counted(self):
        cat = P.load()
        g1 = {f["path"] for f in cat.files("unitree_walk", ["unitree_g1"])}
        self.assertIn("bodies/unitree_g1/unitree_walk.py", g1)
        self.assertNotIn("bodies/unitree_h1/unitree_walk.py", g1)
        counted = cat.policy_hashes()
        lic = [f["sha256"] for f in cat.files("falcon") if f["role"] == "licence"]
        self.assertTrue(lic and lic[0] not in counted)      # FALCON's licence also ships with basketball3x3's port
        code = [f["sha256"] for f in cat.files("falcon") if f["role"] == "code"][0]
        self.assertEqual(counted[code], {"falcon"})

    def test_bad_catalog(self):
        text = (REPO / "bodies" / "policies.toml").read_text()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "policies.toml"
            p.write_text(text.replace('sha256 = "afdb71635a32a116ab8156e7a7cab5ab3c4a47b48716a2b1edad18a8339b4efc"',
                                      'sha256 = "' + "0" * 64 + '"', 1).replace('bodies = ["unitree_g1"]',
                                                                              'bodies = ["no_robot"]', 1))
            bad = P.check(p)
            self.assertTrue(any("sha256" in x and "falcon.py" in x for x in bad), bad)
            self.assertTrue(any("'no_robot' is not a robot library entry" in x for x in bad), bad)

    def test_record(self):
        e = P.load().get("unitree_walk")
        r = P.record(e, ["unitree_h1"])
        self.assertEqual(r["id"], "unitree_walk")
        self.assertTrue(all(f["path"].startswith("bodies/unitree_h1/") for f in r["files"]))
        self.assertEqual(r["source"]["licence"], "BSD-3-Clause")

    def test_documents_carry_the_generated_table(self):
        want = P.table_md()
        for doc in ("bodies/README.md",):         # the library's README (the design docs that also carried it moved out)
            got = P.table_in((REPO / doc).read_text())
            self.assertEqual(got, want, f"{doc}: regenerate the table with python3 -m bodies.policies table")


if __name__ == "__main__":
    unittest.main()
