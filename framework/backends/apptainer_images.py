"""The SIF images of the apptainer backend: every image a match runs is a docker image of this host (the Task's locked
official image, the seat image built from the Task's context, a seat image with a model harness installed, the seat
driver's image) converted once into a SIF in the site's image store and named by the docker image's ID:

    <images>/<hex of the docker image ID>.sif        the image (apptainer build from `docker save`)
    <images>/<hex>.sif.json                          its provenance: docker_id, repo_digests, ref, sif_sha256,
                                                     size, apptainer version, built_at, built_by

A match runs a SIF only when its provenance names the docker image the Task locks (or the one built from the locked
context) and the file's sha256 is the one recorded when it was built: the Run records the docker image ID as the
image identity (what the Judge compares with the lock) and the SIF digest next to it (platform/images.json).
Standard library only; needs docker on this host for a conversion.
"""
from __future__ import annotations

import json
import shlex
import time

from . import docker as dk
from .apptainer_site import SiteError, Transport


def hex_of(image_id: str) -> str:
    return str(image_id).split(":", 1)[-1]


class SifStore:
    def __init__(self, tr: Transport, log=None):
        self.tr, self.site = tr, tr.site
        self.log = log or (lambda *a: None)
        self._verified: dict = {}

    def path(self, image_id: str) -> str:
        return f"{self.site.images_dir().rstrip('/')}/{hex_of(image_id)}.sif"

    def record(self, image_id: str) -> dict | None:
        return self.tr.read_json(self.path(image_id) + ".json")

    def present(self, image_id: str) -> bool:
        rec = self.record(image_id)
        return bool(rec) and rec.get("docker_id") == image_id and self.tr.exists(self.path(image_id))

    def verify(self, image_id: str) -> dict:
        """The SIF's sha256 against its provenance (once per process and image)."""
        if image_id in self._verified:
            return self._verified[image_id]
        rec = self.record(image_id) or {}
        p = self.path(image_id)
        got = self.tr.text(f"sha256sum {shlex.quote(p)} 2>/dev/null", timeout=1800).split()
        ok = bool(rec) and rec.get("docker_id") == image_id and bool(got) and \
            f"sha256:{got[0]}" == rec.get("sif_sha256")
        out = {"ok": ok, "sif": p, "sif_sha256": f"sha256:{got[0]}" if got else None, "record": rec}
        if ok:
            self._verified[image_id] = out
        return out

    def ensure(self, ref: str) -> dict:
        """The SIF of a docker image of this host (by reference or ID), converted when the store lacks it."""
        ident = dk.image_identity(ref)
        if not ident.get("id"):
            raise SiteError(f"image {ref} is not on this host (docker pull / load it first)")
        iid = ident["id"]
        if not self.present(iid):
            self.convert(iid, ident)
        v = self.verify(iid)
        if not v["ok"]:
            raise SiteError(f"the SIF of {ref} ({v['sif']}) does not match its provenance (sha256 {v['sif_sha256']}, "
                            f"recorded {(v['record'] or {}).get('sif_sha256')}): remove it and convert again")
        return {"docker_id": iid, "ref": ref, "repo_digests": ident.get("repo_digests") or [], "sif": v["sif"],
                "sif_sha256": v["sif_sha256"]}

    def convert(self, image_id: str, ident: dict) -> None:
        """docker save, then apptainer build from the docker archive: on the submit side (build = remote: the archive
        is streamed there), or on this machine and the SIF copied over (build = local: a site whose apptainer cannot
        read this docker's archives); the provenance last."""
        d = self.site.images_dir().rstrip("/")
        h = hex_of(image_id)
        tar, sif = f"{d}/.{h}.tar", self.path(image_id)
        self.log(f"converting {ident.get('ref')} ({image_id[:19]}) into {sif} ({self.site.build} build)")
        self.tr.mkdir(d)
        t0 = time.time()
        if self.site.build == "local":
            ver = self._build_local(image_id, sif)
        else:
            self.tr.pipe_in(["docker", "save", image_id], f"umask 022; cat > {shlex.quote(tar)}", timeout=7200)
            build = (f"{self.site.prelude()}\n{self.site.apptainer} build --force {shlex.quote(sif)}.part "
                     f"docker-archive://{shlex.quote(tar)} >/dev/null && mv -f {shlex.quote(sif)}.part "
                     f"{shlex.quote(sif)}; rc=$?; rm -f {shlex.quote(tar)}; exit $rc")
            r = self.tr.run(build, timeout=7200, login=bool(self.site.setup))
            if r.returncode != 0:
                raise SiteError(f"apptainer build of {image_id[:19]}: "
                                f"{(r.stderr or r.stdout or b'').decode(errors='replace')[-600:]}")
            ver = self.tr.text(f"{self.site.prelude()}\n{self.site.apptainer} --version",
                               login=bool(self.site.setup)).strip()
        sha = self.tr.text(f"sha256sum {shlex.quote(sif)}", timeout=1800).split()[0]
        size = int(self.tr.text(f"stat -c %s {shlex.quote(sif)}").strip() or 0)
        rec = {"docker_id": image_id, "ref": ident.get("ref"), "repo_digests": ident.get("repo_digests") or [],
               "sif_sha256": f"sha256:{sha}", "size": size, "apptainer": ver.splitlines()[-1] if ver else None,
               "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1)}
        self.tr.write(sif + ".json", json.dumps(rec, indent=1, sort_keys=True) + "\n", mode="644")

    def _build_local(self, image_id: str, sif: str) -> str:
        """The SIF built on this machine, kept in a local cache by docker image ID ([site] local_cache, default
        ~/.cache/eo-apptainer/sif: a multi-GB GPU image is built once for every site), then copied to the store;
        this apptainer's version."""
        import os  # noqa: PLC0415
        import subprocess  # noqa: PLC0415
        import tempfile  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415
        app = self.site.local_apptainer or "apptainer"
        cache = Path(os.path.expanduser(self.site.local_cache or "~/.cache/eo-apptainer/sif"))
        cache.mkdir(parents=True, exist_ok=True)
        cached = cache / f"{hex_of(image_id)}.sif"
        if not cached.is_file():
            with tempfile.TemporaryDirectory(prefix="eo-sif-", dir=str(cache)) as tmp:
                tar, out = f"{tmp}/image.tar", f"{tmp}/image.sif"
                env = {**dk.minimal_env(), "APPTAINER_TMPDIR": tmp, "APPTAINER_CACHEDIR": f"{tmp}/cache"}
                r = subprocess.run(["docker", "save", "-o", tar, image_id], capture_output=True, timeout=7200)
                if r.returncode != 0:
                    raise SiteError(f"docker save {image_id[:19]}: {r.stderr.decode(errors='replace')[-300:]}")
                r = subprocess.run([app, "build", "--force", out, f"docker-archive://{tar}"], capture_output=True,
                                   timeout=7200, env=env)
                if r.returncode != 0:
                    raise SiteError(f"local apptainer build of {image_id[:19]}: "
                                    f"{(r.stderr or r.stdout).decode(errors='replace')[-600:]}")
                os.replace(out, cached)
        self.tr.put(cached, sif + ".part", extra=("--chmod=F755",), timeout=14400)
        self.tr.run(f"mv -f {shlex.quote(sif)}.part {shlex.quote(sif)}", check=True)
        v = subprocess.run([app, "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
        return f"{v} (built on the submit host)"
