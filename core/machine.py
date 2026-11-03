"""The official match machine (Chi 10-31, "one cap for every sport"): the one place for the world container's vCPUs and
their fixed inner split. One vCPU is one hardware thread. Standard library only (tools/generate.py imports it).

    machine        one match per machine of MACHINE_VCPU (a g4-standard-48: L3_DOMAINS L3 cache domains of
                   VCPU_PER_L3_DOMAIN vCPUs, 8 cores / 16 threads each): every player seat is one whole domain (its
                   size is framework/task/defaults.toml [seat.cpus], 16 for both tracks, SEATCPU option B), the
                   platform seat (a scripted opponent's program, core/platform_seat.py) a player seat's size, and the
                   world container (WORLD_VCPU) + the system's SYSTEM_VCPU share the remaining domain (the one with
                   core 0): a duel = 16 + 16 + 12 + 2 = 46 <= 48 (fits)
    world          WORLD_VCPU for every sport and format, split into fixed parts (the knobs below): physics and
                   referee, rendering, and the Athlete track's plan workers (PLAN_VCPU_PER_SEAT exclusive vCPUs per
                   seat, core/workers.plan_cpus); a task without plan workers (the Engineer track, or a sport without
                   a planner) gives the plan part to rendering
    minimum        each sport declares, for outside users, the fewest world vCPU at which it runs stably and its
                   render config there (sport.toml [machine] min_world_vcpu / min_render, from the VCPUMIN
                   measurement): informational, never the official setting

A sport declares no world size of its own: the generator refuses sim_cpus and plan_cpus in sport.toml.
"""
from __future__ import annotations

MACHINE_VCPU = 48                  # one match per machine (g4-standard-48: 24 cores, SMT on)
L3_DOMAINS = 3                     # its L3 cache domains (8 cores each)
VCPU_PER_L3_DOMAIN = 16            # one domain's hardware threads: one player seat
WORLD_VCPU = 24                    # the world container, every sport (local, task 31: our split until Chi answers question 90; main: 12)
WORLD_SPLIT = {"physics_referee": 2, "render": 20, "plan": 2}   # the fixed inner split (sums to WORLD_VCPU)
PLAN_VCPU_PER_SEAT = 1             # the Athlete track: each seat's plan workers' exclusive vCPUs
SYSTEM_VCPU = 2                    # the host's own (OS, runtime, the Host's threads)

assert sum(WORLD_SPLIT.values()) == WORLD_VCPU
assert L3_DOMAINS * VCPU_PER_L3_DOMAIN == MACHINE_VCPU  # local (task 31): the world spans more than one domain


def fits(seat_vcpus: list[int], platform_vcpu: int = 0, extra_vcpu: int = 0) -> bool:
    """A match fits the machine: its player seats, its platform seat, the world, the system and any extra containers
    (e.g. practice players) within MACHINE_VCPU (a duel of 16-vCPU seats: 16 + 16 + 12 + 2 = 46)."""
    return sum(int(x) for x in seat_vcpus) + int(platform_vcpu) + WORLD_VCPU + SYSTEM_VCPU + int(extra_vcpu) \
        <= MACHINE_VCPU


def world_split(plan_seats: int) -> dict:
    """The world container's split for a task whose plan workers serve `plan_seats` seats (0: none, e.g. the Engineer
    track): {"physics_referee", "render", "plan", "plan_per_seat"}; the plan part a task does not use goes to
    rendering. ValueError when the seats' plan vCPUs do not fit the plan part."""
    plan = int(plan_seats) * PLAN_VCPU_PER_SEAT
    if plan > WORLD_SPLIT["plan"]:
        raise ValueError(f"{plan_seats} seats x {PLAN_VCPU_PER_SEAT} plan vCPU = {plan} > the world's plan part "
                         f"{WORLD_SPLIT['plan']} (core/machine.py)")
    return {"physics_referee": WORLD_SPLIT["physics_referee"],
            "render": WORLD_SPLIT["render"] + WORLD_SPLIT["plan"] - plan,
            "plan": plan, "plan_per_seat": PLAN_VCPU_PER_SEAT if plan else 0}


__all__ = ["MACHINE_VCPU", "L3_DOMAINS", "VCPU_PER_L3_DOMAIN", "WORLD_VCPU", "WORLD_SPLIT", "PLAN_VCPU_PER_SEAT",
           "SYSTEM_VCPU", "world_split", "fits"]
