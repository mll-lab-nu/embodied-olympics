"""docker.ensure_bases / ensure_pinned: a seat build whose Dockerfile starts FROM a pinned build name works when the
image was pulled under its Embodied Olympics name only, and refuses another image under that name."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # run as a script from anywhere

from framework.backends import docker as dk

NAME = "reg/old-base:0.2.0"
ID = "sha256:" + "a" * 64
PINS = {"images": {NAME: {"ref": "reg/old-base", "digest": ID, "repo_digests": ["reg/old-base@sha256:" + "b" * 64]}}}


class Host:
    """A fake docker host: {name or ID: image ID}."""

    def __init__(self, images: dict):
        self.images, self.tags = dict(images), []

    def identity(self, ref):
        i = self.images.get(ref)
        return {"ref": ref, "id": i} if i else {}

    def tag(self, src, dst):
        self.tags.append((src, dst))
        self.images[dst] = self.images[src]


class EnsureBasesTest(unittest.TestCase):
    def ctx(self, text: str) -> Path:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        (d / "Dockerfile").write_text(text)
        return d

    def run_on(self, host: Host, text: str, fetch=None):
        fetched = []

        def fetch_(name):
            fetched.append(name)
            return fetch(name) if fetch else False
        out = dk.ensure_bases(self.ctx(text), log=lambda *a: None, pins=PINS, identity=host.identity,
                              tag_run=host.tag, fetch=fetch_)
        return out, fetched

    def test_bases_parsed(self):
        self.assertEqual(dk.dockerfile_bases(f"FROM py:3@sha256:{'c' * 64} AS natives\nRUN x\nFROM {NAME}\n"
                                             "COPY --from=natives /a /b\nFROM natives\nFROM scratch\n"
                                             "from --platform=linux/amd64 foo:1 as b\n"),
                         [f"py:3@sha256:{'c' * 64}", NAME, "foo:1"])

    def test_pinned_name_present(self):
        h = Host({NAME: ID, ID: ID})
        self.assertEqual(self.run_on(h, f"FROM {NAME}\n"), ([], []))
        self.assertEqual(h.tags, [])

    def test_pulled_under_new_name_only_gets_build_name(self):
        h = Host({ID: ID, "reg/eo:train-base-1.0.1": ID})
        out, fetched = self.run_on(h, f"FROM {NAME}\nRUN true\n")
        self.assertEqual(out, [NAME])
        self.assertEqual(h.tags, [(ID, NAME)])
        self.assertEqual(fetched, [])

    def test_absent_is_fetched_under_new_name(self):
        h = Host({})

        def fetch(name):
            h.images.update({name: ID, ID: ID})
            return True
        out, fetched = self.run_on(h, f"FROM {NAME}\n", fetch=fetch)
        self.assertEqual((out, fetched), ([NAME], [NAME]))

    def test_absent_and_no_copy_leaves_it_to_docker_build(self):
        h = Host({})
        self.assertEqual(self.run_on(h, f"FROM {NAME}\n"), ([], [NAME]))

    def test_other_image_under_the_name_refused(self):
        h = Host({NAME: "sha256:" + "d" * 64, ID: ID})
        with self.assertRaises(dk.BaseImageError) as e:
            self.run_on(h, f"FROM {NAME}\n")
        self.assertIn("not the pinned", str(e.exception))
        self.assertEqual(h.tags, [])
        self.assertTrue(issubclass(dk.BaseImageError, dk.ImageBuildError))   # not rerun by the Runner

    def test_fetched_image_checked(self):
        h = Host({})

        def fetch(name):
            h.images[name] = "sha256:" + "e" * 64
            return True
        with self.assertRaises(dk.BaseImageError):
            self.run_on(h, f"FROM {NAME}\n", fetch=fetch)

    def test_unpinned_bases_untouched(self):
        h = Host({})
        self.assertEqual(self.run_on(h, "FROM python:3.12-slim\nFROM other/img:1\n"), ([], []))

    def test_no_dockerfile(self):
        self.assertEqual(dk.ensure_bases(Path(tempfile.mkdtemp()), pins=PINS, identity=lambda r: {}), [])

    def test_real_pins_name_the_kit_base(self):
        from framework.task import images as P
        pins = P.load()
        kit = [t for t in pins["images"] if "/eai-train-base:" in t]
        self.assertEqual(len(kit), 1)
        self.assertEqual(dk.pinned_name_of_id(pins["images"][kit[0]]["digest"], pins), kit[0])
        self.assertIsNone(dk.pinned_name_of_id("sha256:" + "0" * 64, pins))
        self.assertIsNone(dk.pinned_name_of_id(kit[0], pins))


class HarborComposeTest(unittest.TestCase):
    def test_service_images_and_builds(self):
        from framework.backends import harbor as hb
        d = Path(tempfile.mkdtemp())
        (d / "environment" / "seat").mkdir(parents=True)
        (d / "environment" / "docker-compose.yaml").write_text(
            f"services:\n  sim:\n    image: {ID}\n  seat_a:\n    build:\n      context: seat\n"
            "  side:\n    image: busybox\n")
        self.assertEqual(hb.service_images(d), [ID])
        self.assertEqual(hb.seat_builds(d), [((d / "environment" / "seat").resolve(), "Dockerfile")])
        self.assertEqual(hb.service_images(d / "none"), [])


class EnsurePinnedTest(unittest.TestCase):
    def test_pinned_id_fetched_by_its_name(self):
        from framework.task import images as P
        pins = P.load()
        name, pin = sorted(pins["images"].items())[0]
        present = {"v": False}
        fetched = []

        def fetch(n):
            fetched.append(n)
            present["v"] = True
            return True
        with mock.patch.object(dk, "image_present", lambda ref: present["v"]):
            self.assertTrue(dk.ensure_pinned(pin["digest"], log=lambda *a: None, fetch=fetch))
        self.assertEqual(fetched, [name])

    def test_unpinned_not_fetched(self):
        with mock.patch.object(dk, "image_present", lambda ref: False):
            self.assertFalse(dk.ensure_pinned("busybox", fetch=lambda n: self.fail("fetched")))

    def test_build_image_checks_bases_first(self):
        calls = []
        with mock.patch.object(dk, "image_present", lambda ref: False), \
                mock.patch.object(dk, "ensure_bases", lambda ctx, df, log=None: calls.append(("bases", df))), \
                mock.patch.object(dk, "sh", lambda cmd, **k: calls.append(("sh", cmd[1])) or
                                  __import__("subprocess").CompletedProcess(cmd, 0, "", "")):
            dk.build_image(Path("/nonexistent"), "eo-seat/x:1", log=lambda *a: None)
        self.assertEqual(calls, [("bases", "Dockerfile"), ("sh", "build")])


if __name__ == "__main__":
    unittest.main()
