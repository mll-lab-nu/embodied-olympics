"""framework/task/images.py on both Docker image stores. The inspect outputs are the ones captured on 2026-12-04:
the classic store (Docker 29 on an upgraded install, storage driver overlay2) and the containerd image store (a fresh
docker:29.1.4-dind daemon, `overlayfs | [[driver-type io.containerd.snapshotter.v1]]`), for the pinned
ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 pulled as ghcr.io/mll-lab-nu/embodied-olympics:hello-1.0.1."""
from __future__ import annotations

import unittest
from unittest import mock

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # run as a script from anywhere

from framework.task import image_names as N
from framework.task import images as P

TAG = "ghcr.io/mll-lab-nu/eai-olympiad:0.1.0"
CONFIG = "sha256:e863659cf719626589ff579f249ff75c833ad618646bc560a052c6a5c8fcac43"      # the pin (image ID)
MANIFEST = "sha256:99255569bf68bcf27f4e4867b58bad55c1d54fe73281920882e97c310836b6c7"    # its registry manifest
NEW = "ghcr.io/mll-lab-nu/embodied-olympics"
INDEX = "sha256:" + "1" * 64
OTHER = "sha256:" + "2" * 64

CLASSIC = {"Id": CONFIG, "RepoTags": [TAG, f"{NEW}:hello-1.0.1"],
           "RepoDigests": [f"ghcr.io/mll-lab-nu/eai-olympiad@{MANIFEST}", f"{NEW}@{MANIFEST}"],
           "Created": "2026-10-02T07:52:27.40192378Z", "Config": {}, "Architecture": "amd64", "Os": "linux",
           "RootFS": {"Type": "layers", "Layers": []}, "Metadata": {}}
CONTAINERD = {"Id": MANIFEST, "RepoTags": [], "RepoDigests": [f"{NEW}@{MANIFEST}"], "Config": {},
              "Architecture": "amd64", "Os": "linux", "RootFS": {"Type": "layers", "Layers": []}, "Metadata": {},
              "Descriptor": {"mediaType": "application/vnd.docker.distribution.manifest.v2+json", "digest": MANIFEST,
                             "size": 1991}}
API_MANIFESTS = {"Id": MANIFEST, "Manifests": [{"ID": MANIFEST, "Descriptor": CONTAINERD["Descriptor"],
                                                "Available": True, "Kind": "image",
                                                "ImageData": {"Platform": {"architecture": "amd64", "os": "linux"}}}]}


def daemon(table: dict):
    """A fake `docker image inspect`: {reference: output}."""
    return lambda ref: table.get(ref)


def no_api(ref):
    raise AssertionError("the platform manifests are not needed here")


class StoresTest(unittest.TestCase):
    def setUp(self):
        self.pins = P.load()
        self.assertEqual(self.pins["images"][TAG]["digest"], CONFIG)
        self.assertIn(MANIFEST, P.manifest_digests(self.pins["images"][TAG]))

    def test_classic_store(self):
        raw = daemon({CONFIG: CLASSIC, TAG: CLASSIC, f"{NEW}@{MANIFEST}": CLASSIC})
        for ref in (CONFIG, TAG, f"{NEW}@{MANIFEST}"):
            info = P.docker_inspect(ref, self.pins, raw=raw, manifests=no_api)
            self.assertEqual((info["Id"], info["StoreId"]), (CONFIG, CONFIG), ref)
        self.assertFalse(P.containerd_store(CLASSIC))

    def test_containerd_store_by_pinned_id(self):
        raw = daemon({MANIFEST: CONTAINERD, f"{NEW}@{MANIFEST}": CONTAINERD})   # CONFIG: "No such image"
        info = P.docker_inspect(CONFIG, self.pins, raw=raw, manifests=no_api)
        self.assertEqual((info["Id"], info["StoreId"]), (CONFIG, MANIFEST))
        self.assertTrue(P.containerd_store(CONTAINERD))
        info = P.docker_inspect(f"{NEW}@{MANIFEST}", self.pins, raw=raw, manifests=no_api)
        self.assertEqual(info["Id"], CONFIG)

    def test_containerd_store_index(self):
        idx = dict(CONTAINERD, Id=INDEX, Descriptor={"mediaType": "application/vnd.oci.image.index.v1+json",
                                                      "digest": INDEX})
        info = P.normalize(idx, self.pins, manifests=lambda ref: [OTHER, MANIFEST] if ref == INDEX else [])
        self.assertEqual((info["Id"], info["StoreId"]), (CONFIG, INDEX))
        info = P.normalize(idx, self.pins, manifests=lambda ref: [OTHER])      # not ours: unchanged
        self.assertEqual(info["Id"], INDEX)

    def test_name_alone_never_satisfies_a_pin(self):
        other = dict(CONTAINERD, Id=OTHER, RepoTags=[TAG], Descriptor={"digest": OTHER})
        info = P.docker_inspect(TAG, self.pins, raw=daemon({TAG: other}), manifests=lambda ref: [OTHER])
        self.assertEqual(info["Id"], OTHER)
        lock = {"artifacts": {"official_runtime": {"ref": "ghcr.io/mll-lab-nu/eai-olympiad", "digest": CONFIG}}}
        bad = P.verify_local(lock, inspect=lambda ref: P.docker_inspect(ref, self.pins, raw=daemon({CONFIG: other}),
                                                                        manifests=lambda r: [OTHER]))
        self.assertEqual(len(bad), 1)
        self.assertIn("resolves to " + OTHER, bad[0])

    def test_verify_local_on_both_stores(self):
        lock = {"artifacts": {"official_runtime": {"ref": "ghcr.io/mll-lab-nu/eai-olympiad", "digest": CONFIG}}}
        for table in ({CONFIG: CLASSIC}, {MANIFEST: CONTAINERD}):
            ins = (lambda t: lambda ref: P.docker_inspect(ref, self.pins, raw=daemon(t), manifests=no_api))(table)
            self.assertEqual(P.verify_local(lock, inspect=ins), [])
        self.assertEqual(len(P.verify_local(lock, inspect=lambda ref: P.docker_inspect(
            ref, self.pins, raw=daemon({}), manifests=no_api))), 1)

    def test_canonical_id(self):
        self.assertEqual(P.canonical_id(MANIFEST, self.pins), CONFIG)
        self.assertEqual(P.canonical_id(CONFIG, self.pins), CONFIG)
        self.assertEqual(P.canonical_id(OTHER, self.pins), OTHER)
        self.assertIsNone(P.canonical_id(None, self.pins))

    def test_platform_manifests_from_api(self):
        seen = []

        def api(path):
            seen.append(path)
            return API_MANIFESTS
        self.assertEqual(P.platform_manifests(f"{NEW}@{MANIFEST}", api=api), [MANIFEST])
        self.assertTrue(seen[0].endswith("/json?manifests=1"))
        self.assertEqual(P.platform_manifests("x", api=lambda p: None), [])

    def test_pin_refuses_containerd_store(self):
        with mock.patch.object(P, "raw_inspect", lambda ref: CONTAINERD), \
                self.assertRaises(P.PinError) as e:
            P.pin(["example/x:1"], path=P.PINS.parent / "no-such-pins.json")
        self.assertIn("containerd", str(e.exception))

    def test_images_pull_check_on_containerd_store(self):
        al = N.load()
        row, = N.plan(["hello-" + al["release"]], al, self.pins)
        tags = []

        def run(cmd, timeout=0):
            import subprocess  # noqa: PLC0415
            tags.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        ins = lambda ref: P.docker_inspect(ref, self.pins, raw=daemon({row["pull"]: CONTAINERD}),  # noqa: E731
                                           manifests=no_api)
        self.assertEqual(N.pull([row], run=run, inspect=ins, log=lambda *a: None), [])
        self.assertEqual([c[1] for c in tags], ["pull", "tag", "tag"])


class IdentityTest(unittest.TestCase):
    def test_image_identity_gives_store_id(self):
        from framework.backends import docker as dk
        with mock.patch.object(P, "docker_inspect", lambda ref: dict(CONTAINERD, Id=CONFIG, StoreId=MANIFEST)):
            ident = dk.image_identity(CONFIG)
            self.assertEqual((ident["id"], ident["store_id"]), (CONFIG, MANIFEST))
            self.assertEqual(dk.store_ref(CONFIG), MANIFEST)
        with mock.patch.object(P, "docker_inspect", lambda ref: None):
            self.assertEqual(dk.image_identity(CONFIG), {})
            self.assertEqual(dk.store_ref(CONFIG), CONFIG)
        self.assertEqual(dk.store_ref("busybox"), "busybox")


if __name__ == "__main__":
    unittest.main()
