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
from .apptainer_site import SiteError, Transport, container_tmp_env


def hex_of(image_id: str) -> str:
    return str(image_id).split(":", 1)[-1]


BUILD_JOB_POLL_S = 60.0                     # build = job: how often the SIF's provenance file is looked for
BUILD_JOB_LIMIT_S = 3600                   # build = job: the build job's time limit by default ([slurm] build_time);
#                                            a short limit lets the scheduler fit the job into gaps sooner


class SifStore:
    """The site's SIF store. [site] build: where a missing image is converted (remote: on the submit side; local:
    on this machine, then copied; job: in a short scheduler job on a node, the docker archive copied there first).
    [site] verify: where a SIF's sha256 is checked against its provenance (submit: on the submit side once per
    process; job: by the match's job controller on its node before any container starts, ctl/sif_check.py: the
    submit side then checks only that the SIF and a provenance naming the image exist). `expected` maps every SIF
    this process used to the sha256 its provenance records (the job's list to check)."""

    def __init__(self, tr: Transport, log=None, sched=None):
        self.tr, self.site = tr, tr.site
        self.log = log or (lambda *a: None)
        self.sched = sched
        self._verified: dict = {}
        self.expected: dict = {}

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
        if self.site.verify == "job":                 # checked on the node by the match's job (sif_check.py)
            ok = bool(rec) and rec.get("docker_id") == image_id and bool(rec.get("sif_sha256")) and self.tr.exists(p)
            out = {"ok": ok, "sif": p, "sif_sha256": rec.get("sif_sha256"), "record": rec, "deferred": True}
            if ok:
                self._verified[image_id] = out
                self.expected[p] = rec["sif_sha256"]
            return out
        got = self.tr.text(f"sha256sum {shlex.quote(p)} 2>/dev/null", timeout=1800).split()
        ok = bool(rec) and rec.get("docker_id") == image_id and bool(got) and \
            f"sha256:{got[0]}" == rec.get("sif_sha256")
        out = {"ok": ok, "sif": p, "sif_sha256": f"sha256:{got[0]}" if got else None, "record": rec}
        if ok:
            self._verified[image_id] = out
            self.expected[p] = out["sif_sha256"]
        return out

    def ensure(self, ref: str) -> dict:
        """The SIF of a docker image of this host (by reference or ID), converted when the store lacks it."""
        ident = dk.image_identity(ref)
        if not ident.get("id") and dk.ensure_pinned(ref, log=self.log):   # a pinned image: by its Embodied Olympics
            ident = dk.image_identity(ref)                                 # name (docker.fetch_pinned)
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
        if self.site.build == "job":
            self._build_job(image_id, ident, tar, sif, t0)
            return
        if self.site.build == "local":
            ver = self._build_local(image_id, sif, ident.get("store_id") or image_id)
        else:
            self.tr.pipe_in(["docker", "save", ident.get("store_id") or image_id],     # the store's own ID
                            f"umask 022; cat > {shlex.quote(tar)}", timeout=7200)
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

    def build_script(self, image_id: str, ident: dict, tar: str, sif: str) -> str:
        """The build job's shell script: apptainer build from the docker archive, then the SIF's sha256, size and
        the apptainer version into its provenance (written last, by the node's Python), the archive removed."""
        rec = {"docker_id": image_id, "ref": ident.get("ref"), "repo_digests": ident.get("repo_digests") or []}
        q = shlex.quote
        writer = (
            "import hashlib, json, os, sys, time\n"
            "sif, rec, t0, ver = sys.argv[1], json.loads(sys.argv[2]), float(sys.argv[3]), sys.argv[4]\n"
            "h = hashlib.sha256()\n"
            "with open(sif, 'rb') as f:\n"
            "    for b in iter(lambda: f.read(1 << 20), b''):\n"
            "        h.update(b)\n"
            "rec.update(sif_sha256='sha256:' + h.hexdigest(), size=os.path.getsize(sif), apptainer=ver,\n"
            "           built_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), seconds=round(time.time() - t0, 1),\n"
            "           built_by='build job')\n"
            "tmp = sif + '.json.part'\n"
            "with open(tmp, 'w') as f:\n"
            "    f.write(json.dumps(rec, indent=1, sort_keys=True) + '\\n')\n"
            "os.chmod(tmp, 0o644)\n"
            "os.rename(tmp, sif + '.json')\n")
        return "\n".join([
            "#!/bin/bash", "set -u", self.site.prelude(), "umask 022",
            f"{self.site.apptainer} build --force {q(sif)}.part docker-archive://{q(tar)} >/dev/null || "
            f"{{ rm -f {q(tar)} {q(sif)}.part; echo 'eo-build: apptainer build failed'; exit 3; }}",
            f"mv -f {q(sif)}.part {q(sif)} && rm -f {q(tar)}",
            f"ver=$({self.site.apptainer} --version 2>/dev/null | tail -n 1)",
            f"{self.site.python} -c {q(writer)} {q(sif)} {q(json.dumps(rec, sort_keys=True))} {time.time():.1f} "
            f"\"$ver (built in a job on $(hostname -s))\" || {{ echo 'eo-build: provenance not written'; exit 4; }}",
            "echo eo-build: done", ""])

    def _build_job(self, image_id: str, ident: dict, tar: str, sif: str, t0: float) -> None:
        """build = job: the docker archive copied to the store (streamed over the site's ssh), then converted, hashed
        and given its provenance by a short scheduler job on a node; this process waits for the provenance file
        (looked for every BUILD_JOB_POLL_S; the scheduler's state comes from its consolidated poll)."""
        from .apptainer_site import Scheduler  # noqa: PLC0415
        sched = self.sched or Scheduler(self.site, self.tr)
        self.tr.pipe_in(["docker", "save", ident.get("store_id") or image_id],         # the store's own ID
                        f"umask 022; cat > {shlex.quote(tar)}", timeout=7200)
        h = hex_of(image_id)
        script, out = f"{tar}.build.sh", f"{tar}.build.out"
        self.tr.write(script, self.build_script(image_id, ident, tar, sif), mode="700")
        from .apptainer_site import parse_time  # noqa: PLC0415
        limit = parse_time(str(self.site.slurm.get("build_time"))) if self.site.slurm.get("build_time") else BUILD_JOB_LIMIT_S
        jid = sched.submit_script(script, out, f"eo-sif-{h[:12]}", cpus=4, mem_mb=16384, time_s=limit)
        self.log(f"build job {jid} converts {image_id[:19]} on a node (output {out})")
        deadline = time.time() + limit + float(self.site.slurm.get("queue_wait_s") or 21600)
        while True:
            rec = self.record(image_id)
            if rec and rec.get("docker_id") == image_id and rec.get("sif_sha256"):
                self.log(f"build job {jid}: {sif} ({rec.get('size')} B) in {time.time() - t0:.0f} s")
                self.tr.run(f"rm -f {shlex.quote(script)} {shlex.quote(script)}.sbatch {shlex.quote(out)}")
                return
            if sched.state(jid) == "DONE" and not self.tr.exists(sif + ".json"):
                tail = (self.tr.read(out) or b"").decode(errors="replace")[-600:]
                raise SiteError(f"build job {jid} of {image_id[:19]} ended without a SIF: {tail}")
            if time.time() > deadline:
                raise SiteError(f"build job {jid} of {image_id[:19]}: no SIF after {deadline - t0:.0f} s")
            time.sleep(BUILD_JOB_POLL_S)

    def _build_local(self, image_id: str, sif: str, save_ref: str | None = None) -> str:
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
                env = {**dk.minimal_env(), **container_tmp_env(tmp)}    # both families (apptainer, Singularity)
                r = subprocess.run(["docker", "save", "-o", tar, save_ref or image_id], capture_output=True, timeout=7200)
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
