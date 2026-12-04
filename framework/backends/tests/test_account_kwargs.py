#!/usr/bin/env python3
"""A native-harness seat on the user's own account (players/credentials.py) gets that account on every backend, not
only on HarborBackend (GEMSMOKE 11-04): the compose and apptainer backends hand the adapter auth_mode / login_dir /
login_files; under apptainer the login directory is bound read-only into the seat driver's step only (never into a
seat, the world or the Run's files), and the image install never gets it; the apptainer egress allowlists cover every
vendor route of the metering proxy, a subscription route's auth hosts included. No docker, no Slurm, no model, no
real login: a temporary login directory with an empty placeholder file.

    python3.11+ framework/backends/tests/test_account_kwargs.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import apptainer_harness as ah, apptainer_plan as ap, apptainer_site as site_mod  # noqa: E402
from framework.backends import compose, model_seats as ms  # noqa: E402
from framework.backends.base import EventLog  # noqa: E402
from framework.run import entries, tasks  # noqa: E402
from framework.run.tests import shapes  # noqa: E402

TT = shapes.duel()


def view():
    d = tasks.locate(TT)
    if (d / "manifest.lock.json").is_file() and not (d / "task.toml").is_file():
        tasks.ensure_package(d)
    return tasks.view(TT)


class Account(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.login = Path(self.tmp.name) / "login"
        tok = self.login / ".gemini/antigravity-cli/antigravity-oauth-token"
        tok.parent.mkdir(parents=True)
        tok.write_text("")                                 # a placeholder: no login is read or needed here
        tok.chmod(0o600)                                   # owner-only, as tools/eo_login.py leaves a login
        cfg = Path(self.tmp.name) / "credentials.toml"
        cfg.write_text(f'[google]\nmode = "subscription"\nlogin_dir = "{self.login}"\n')
        self.env = mock.patch.dict(os.environ, {"EO_CREDENTIALS": str(cfg)})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_account_kwargs(self):
        g = entries.resolve("gemini")
        kw = ms.account_kwargs(g)
        self.assertEqual((kw["auth_mode"], kw["login_dir"]), ("subscription", str(self.login)))
        self.assertIn(".gemini/antigravity-cli/antigravity-oauth-token", kw["login_files"].split(","))
        self.assertEqual(ms.account_kwargs(entries.resolve("opus")), {})
        # the image install (apptainer_harness.installed_image) builds its kwargs without them: no login in an image
        self.assertNotIn("login_dir", ms.adapter_kwargs(g, {}, view().path, {}))

    def test_seat_login_needs_no_credential_file(self):
        """GEMVM 11-05: the pre-start check passes a subscription-in-the-seat seat with no credential file (its gateway
        reads no secret); the api_key mode and a login dir without the token still need what they need."""
        g = entries.resolve("gemini")
        for row in (ms.credential_row("A", g, "", []), ms.seat_login_row("A", g)):
            self.assertTrue(row["ok"], row)
            self.assertIn(str(self.login), row["offer"])
        (self.login / ".gemini/antigravity-cli/antigravity-oauth-token").unlink()
        self.assertFalse(ms.credential_row("A", g, "", [])["ok"])          # no login: refused before the start
        self.assertIsNone(ms.seat_login_row("A", entries.resolve("opus")))  # not a native vendor seat
        with mock.patch.dict(os.environ, {"EO_CREDENTIALS": str(Path(self.tmp.name) / "none.toml")}):
            self.assertIsNone(ms.seat_login_row("A", g))                   # api_key mode: the file rules apply
            self.assertFalse(ms.credential_row("A", g, "", [])["ok"])

    def test_an_open_or_in_repo_login_is_refused(self):
        """A login file is a credential file (framework/run/credperm.py): refused before the start when its group or
        other users can read it, or when the login directory lies inside the repository."""
        from players import credentials  # noqa: PLC0415
        g = entries.resolve("gemini")
        tok = self.login / ".gemini/antigravity-cli/antigravity-oauth-token"
        with mock.patch.dict(os.environ):
            os.environ.pop("EO_ALLOW_OPEN_SECRETS", None)
            tok.chmod(0o644)
            row = ms.credential_row("A", g, "", [])
            self.assertFalse(row["ok"], row)
            self.assertIn("mode 644", row["offer"])
            self.assertIn(f"chmod -R go-rwx {self.login}", row["offer"])      # the login's own sentence, the whole
            self.assertNotIn("~/.config/eo", row["offer"])                      # directory at once
            with self.assertRaisesRegex(ValueError, "subscription login refused: .*mode 644"):
                credentials.plan("google")
            tok.chmod(0o600)
            self.assertTrue(ms.credential_row("A", g, "", [])["ok"])
            (REPO / "build").mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=REPO / "build") as inside:
                t2 = Path(inside) / ".gemini/antigravity-cli/antigravity-oauth-token"
                t2.parent.mkdir(parents=True)
                t2.write_text("")
                t2.chmod(0o600)
                with self.assertRaisesRegex(ValueError, "inside the repository"):
                    credentials.plan("google", {"google": {"mode": "subscription", "login_dir": inside}})

    def test_compose_install_passes_account(self):
        tv = view()
        g = entries.resolve("gemini")
        with tempfile.TemporaryDirectory() as tmp:
            plan = SimpleNamespace(task=tv, options={}, brief=None, entries={s: g for s in tv.seats},
                                   run_dir=Path(tmp) / "run", carry_out=False)
            proj = SimpleNamespace(project="p", cid=lambda svc: "c-" + svc, exec=lambda *a, **k: None)
            h = SimpleNamespace(plan=plan, p=proj, seat_svc=dict(tv.services), adapters=dict(plan.entries),
                                drivers={}, events=EventLog(Path(tmp) / "events.jsonl"))
            specs = {}

            def spawn(py, spec, d):
                specs[spec["seat"]] = spec
                return SimpleNamespace()
            be = SimpleNamespace(log=lambda *a: None)
            with mock.patch.object(ms, "adapter_python", lambda: "py"), mock.patch.object(ms, "spawn", spawn), \
                    mock.patch.object(ms, "await_setup", lambda *a, **k: {}):
                compose.ComposeBackend._install(be, h)
            for s in tv.seats:
                kw = specs[s]["kwargs"]
                self.assertEqual((kw["auth_mode"], kw["login_dir"]), ("subscription", str(self.login)))

    def test_apptainer_binds_login_into_driver_only(self):
        tv = view()
        g = entries.resolve("gemini")
        ents = {s: g for s in tv.seats}
        plan = SimpleNamespace(world_env={"DUEL_SEED": "1", "RCB_SEED": "1", "RO_SEAT_CODES": "A=x,B=y",
                                          "FIRST_PLAYER": "A"},
                               seat_env={s: entries.seat_env(ents[s], s) for s in tv.seats}, entries=ents,
                               reservation={}, run_dir=Path("/tmp/x/run-1"), run_id="X/run-1", options={},
                               brief=None, carry_out=False)
        adapters = {s: ah.driver_spec(tv, ents[s], s, plan) for s in tv.seats}
        for s in tv.seats:
            spec = adapters[s][0]
            self.assertEqual(spec["kwargs"]["login_dir"], ah.LOGIN_MOUNT)
            self.assertEqual(spec["login_host_dir"], str(self.login))
            self.assertEqual(plan.seat_env[s][f"THINK_OPENAI_ROUTE_{s}"].split(";")[0], "cloudcode")
        sifs = {"world": "/i/w.sif", "seat": "/i/s.sif", "driver": "/i/d.sif",
                **{f"seat:{x}": "/i/s.sif" for x in tv.seats}}
        bundle = ap.build(tv, plan, sifs=sifs, entry_kinds={s: "model" for s in tv.seats}, egress={},
                          site=site_mod.Site(name="t", scheduler="slurm", workdir="/shared"), adapters=adapters)
        bind = f"{self.login}:{ah.LOGIN_MOUNT}:ro"
        steps = {n: t for n, t in bundle.files.items() if n.startswith("steps/")}
        self.assertTrue(any(n.startswith("steps/driver_") for n in steps))
        for name, text in steps.items():                   # the driver steps only: no seat, world or sidecar
            self.assertEqual(bind in text, name.startswith("steps/driver_"), name)

    def test_egress_allowlists_cover_vendor_routes(self):
        spec = importlib.util.spec_from_file_location("tp_allow", REPO / "players/metering/think_proxy.py")
        tp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tp)
        site = site_mod.Site(name="t", scheduler="slurm", workdir="/shared")
        for route, v in tp.VENDOR_ROUTES.items():
            if v.get("selfhost"):          # the operator's endpoint ($EO_SELFHOST_ROUTES): checked below
                continue
            host = v["upstream"].split("://", 1)[1].split("/", 1)[0]
            allow = site.allow(route)
            self.assertIn(f"{host}:443", allow, route)
            for t in v.get("tunnel_hosts", ()):
                self.assertIn(t, allow, route)
        selfhost = [r for r, v in tp.VENDOR_ROUTES.items() if v.get("selfhost")]
        self.assertTrue(selfhost)
        env = ",".join(f"{r}=http://192.0.2.{i + 1}:{8080 + i}" for i, r in enumerate(selfhost))
        with mock.patch.dict(os.environ, {site_mod.SELFHOST_ENV: env}):
            for i, r in enumerate(selfhost):
                self.assertIn(f"192.0.2.{i + 1}:{8080 + i}", site.allow(r), r)


if __name__ == "__main__":
    unittest.main()
