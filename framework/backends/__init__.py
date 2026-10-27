"""Execution backends (fw_pattern_1020.md §2 "Harbor 放在哪里", §3.1 Backend): HarborBackend wraps the pinned
multi-seat Harbor fork, ComposeBackend runs the task's compose stack itself, ApptainerBackend runs the same stack in
apptainer containers under Slurm or on one machine (no docker on the nodes). All pass the same backend contract tests
(framework/backends/tests/test_contract.py)."""
from __future__ import annotations


def make(kind: str, **opts):
    """A backend by kind: compose | harbor | apptainer | fake (tests)."""
    if kind == "compose":
        from .compose import ComposeBackend  # noqa: PLC0415
        return ComposeBackend(**opts)
    if kind == "harbor":
        from .harbor import HarborBackend  # noqa: PLC0415
        return HarborBackend(**opts)
    if kind == "apptainer":
        from .apptainer import ApptainerBackend  # noqa: PLC0415
        return ApptainerBackend(**opts)
    if kind == "fake":
        from .fake import FakeBackend  # noqa: PLC0415
        return FakeBackend(**opts)
    raise ValueError(f"no backend {kind!r} (compose, harbor, apptainer)")
