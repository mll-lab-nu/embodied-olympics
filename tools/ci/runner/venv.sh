#!/usr/bin/env bash
# Print the path of the CI venv's python (Python 3.12 + tools/ci/runner/requirements.txt), creating the venv when the
# requirements changed. Kept under $EO_CI_CACHE (default ~/.cache/eo-ci), keyed by the requirements' hash.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
req="$here/requirements.txt"
key=$(sha256sum "$req" | cut -c1-12)
root="${EO_CI_CACHE:-$HOME/.cache/eo-ci}"
venv="$root/venv-$key"
uv="$(command -v uv || echo "$HOME/.local/bin/uv")"
if [ ! -x "$venv/bin/python3" ] || [ ! -f "$venv/.ready" ]; then
  [ -x "$uv" ] || { echo "venv.sh: the CI venv needs uv (not on PATH, not at ~/.local/bin/uv): install it" \
    "(https://docs.astral.sh/uv/), then run again; the tests never fall back to another python" >&2; exit 1; }
  mkdir -p "$root"
  rm -rf "$venv"
  "$uv" venv -q -p 3.12 "$venv" >&2
  VIRTUAL_ENV="$venv" "$uv" pip install -q -r "$req" >&2
  touch "$venv/.ready"
fi
echo "$venv/bin/python3"
