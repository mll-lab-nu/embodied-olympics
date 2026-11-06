"""Embodied Olympics match core: hosts every match under one set of rules.

Flow (clock, slowdown, freeze and review, seats and turns), rules (formats, modes), records (episode log, replay,
metering) and judgement (outcome, validity). It names no sport and no harness (tools/ci/check-core-purity.sh), computes
no physics, and changes only in its own commits with a version bump (VERSION) and every sport's golden replay passing.
Release notes for users: CHANGELOG.md at the repository root.
"""
VERSION = "0.5.39"  # the core's version: bump it in the core's own PR, with a CHANGELOG.md entry
PROTOCOLS = {"realtime": "eai-standard-realtime/1.0", "turn": "eai-standard-turn/1.0"}
