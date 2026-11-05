#!/usr/bin/env python3
"""tools/site_config.py: settings of one installation from a TOML file outside the repository ($EO_SITE_CONFIG)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_config  # noqa: E402


class SiteConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get("EO_SITE_CONFIG")

    def tearDown(self):
        if self.old is None:
            os.environ.pop("EO_SITE_CONFIG", None)
        else:
            os.environ["EO_SITE_CONFIG"] = self.old
        self.tmp.cleanup()

    def use(self, text):
        p = Path(self.tmp.name) / "site.toml"
        if text is not None:
            p.write_text(text)
        os.environ["EO_SITE_CONFIG"] = str(p)
        return p

    def test_missing_file_gives_defaults(self):
        self.use(None)
        self.assertEqual(site_config.load(), {})
        self.assertEqual(site_config.setting("remote", "hosts", []), [])
        self.assertEqual(site_config.ssh_target("gpu-host-2.example.org"), "gpu-host-2.example.org")

    def test_values(self):
        self.use('[remote]\nssh_user = "ops"\nhosts = ["h2.example.org"]\n[conformance]\nremote_root = "r"\n')
        self.assertEqual(site_config.setting("remote", "hosts"), ["h2.example.org"])
        self.assertEqual(site_config.setting("conformance", "remote_root"), "r")
        self.assertEqual(site_config.setting("nosuch", "key", 3), 3)
        self.assertEqual(site_config.ssh_target("h2.example.org"), "ops@h2.example.org")
        self.assertEqual(site_config.ssh_target("x@h2.example.org"), "x@h2.example.org")
        self.assertEqual(site_config.short_host("h2.example.org"), "h2")
        self.assertEqual(site_config.short_host("local"), "local")

    def test_example_parses(self):
        self.use((Path(__file__).resolve().parent / "site.example.toml").read_text())
        self.assertIn("olympiad", site_config.load())


if __name__ == "__main__":
    unittest.main()
