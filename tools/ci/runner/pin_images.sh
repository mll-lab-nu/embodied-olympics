#!/usr/bin/env bash
# Keep the pinned sim images of tools/images/digests.json on this CI host, safe from the shared docker daemon's
# cleanups (an unused-image prune on one shared host once removed two sim images; golden.sh then failed every job that
# landed on that host's runner with "No such image" for days, while the other runners passed).
#
# For each pin (an image ID, the config digest the tools run by):
#   missing    pull its registry digest (repo_digests) and check that the image ID matches; a registry that no longer
#              holds it ("manifest unknown") is reported: copy it from a host that has it,
#                  ssh HOST docker save eo-ci-pin/NAME:ID12 | docker load
#   tag        eo-ci-pin/<name>:<id12>: a tagged image is never dangling, so `docker image prune` keeps it
#   anchor     a created, never started container eo-ci-pin-<name>-<id12> (no network, 16 pids, 64 MiB): an image a
#              container uses survives `docker image prune -a` too (`docker system prune -a` removes the anchor first;
#              run this script again afterwards, or from the runner's schedule)
# Nothing is deleted. Exit 1 when a pin is still missing.
#
#   tools/ci/runner/pin_images.sh [--check]     --check: report only (no pull, tag or container)
set -uo pipefail
cd "$(dirname "$0")/../../.."
check=0; [ "${1:-}" = "--check" ] && check=1
python3 - "$check" <<'PY'
import json, subprocess, sys
check = sys.argv[1] == "1"
pins = json.load(open("tools/images/digests.json"))["images"]


def sh(*a):
    return subprocess.run(list(a), capture_output=True, text=True)


def present(digest):
    return sh("docker", "image", "inspect", "-f", "{{.Id}}", digest).stdout.strip() == digest


missing = 0
for tag, p in sorted(pins.items()):
    digest = p["digest"]
    name = tag.rsplit("/", 1)[-1].split(":")[0]
    short = digest.split(":", 1)[1][:12]
    pin_tag, anchor = f"eo-ci-pin/{name}:{short}", f"eo-ci-pin-{name}-{short}"
    state = "present" if present(digest) else "missing"
    if state == "missing" and not check:
        for ref in p.get("repo_digests") or []:
            r = sh("docker", "pull", "-q", ref)
            if r.returncode == 0 and present(digest):
                state = f"pulled {ref}"
                break
            state = f"missing (pull {ref}: {(r.stderr or r.stdout).strip().splitlines()[-1:] or ['id differs']})"
    if not present(digest):
        missing += 1
        print(f"MISSING {tag} {digest}: {state}; copy it from a host that has it: "
              f"ssh HOST docker save {pin_tag} | docker load")
        continue
    if not check:
        sh("docker", "tag", digest, pin_tag)
        if sh("docker", "container", "inspect", anchor).returncode != 0:
            r = sh("docker", "create", "--name", anchor, "--network", "none", "--pids-limit", "16", "--memory", "64m",
                   "--label", "eo-ci-pin=1", "--entrypoint", "true", digest)
            if r.returncode != 0:
                print(f"WARN {tag}: anchor container not created: {r.stderr.strip()[-200:]}")
    tagged = pin_tag in sh("docker", "image", "inspect", "-f", "{{join .RepoTags \" \"}}", digest).stdout.split()
    anchored = sh("docker", "container", "inspect", anchor).returncode == 0
    print(f"ok {tag} {digest[:19]} ({state}; tag {'yes' if tagged else 'no'}, anchor {'yes' if anchored else 'no'})")
print(f"pinned images: {len(pins) - missing}/{len(pins)} present")
sys.exit(1 if missing else 0)
PY
