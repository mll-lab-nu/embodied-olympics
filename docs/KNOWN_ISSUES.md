# Known issues in v1.0.1

The hardening of v1.0.1 is frozen. This page lists what is left. None of these issues changes a played match or its
result. Each one is either waiting for the next lock revision of the Tasks concerned, or is an edge case that the
checks report without fixing. They are scheduled for v1.0.2.

## Waiting for the next lock revision

These fixes touch files that are copied into every simulator, so making them would change Task releases:

- **`framework/skilleval/declare.py` names the withheld hidden-cases file.** If you run it directly on a sport of this
  release (`python3 framework/skilleval/declare.py sports/<sport>`), its row "hidden and public files exist" fails
  and quotes the declared path of the hidden skill cases. That file is withheld from this release. Run
  `python3 tools/skilleval_release.py sports/<sport>` instead: it gives the same rows, says the hidden requests are
  withheld without naming a path, and checks the public practice file. `tools/check`, `tools/ci/check-skilleval.py`
  and the sport tests read the rows this way.
- **`sport.toml` `[modes.low.cases] hidden` still names the withheld file** (see RELEASES.md, "Left for the next lock
  revision"). For the same reason `core/tests/test_package.py::test_sports_manifests` fails on a clone: the `[package]`
  manifests of 9 sports (athletics, baseball, basketball3x3, beachvolleyball, billiards_g1, curling_g1, drone, javelin,
  stuntcar) still name `lowlevel/cases/hidden.jsonl` (drone: `hidden.jsonl.gz`), which the release withholds. The test
  file is part of every Task package, so it is left as it is: the CI's core job records a skip of that one function
  (`tools/ci/runner/test_seconds.toml` `[core.skip]`, printed with its reason) and fails once it passes. Fixed with the
  next lock revision.
- **`bodies/__init__.py` still names `tianji_marvin_pro`** (see RELEASES.md).
- **Five unranked variant Tasks run on public dev seeds only:** `athletics-100m-duel-engineer-standard`,
  `athletics-110mh-duel-engineer-standard`, `soccer_hsl-match_b-engineer-standard`,
  `soccer_hsl-team_match-engineer-standard` and `soccer_hsl-team_match_b-engineer-standard`. They declare hidden
  cells (`100m-duel`, `110mh-duel`, `match_b`, `team_match`, `team_match_b`) that the sports' seed registrations do
  not have. `./eo series check` and the argument check of `./eo run` refuse a hidden reference for them, with one
  sentence. Registering the cells changes `sport.toml`, and so every Task release of these sports.

## Edge cases the checks report without fixing

- **Public skill requests of `billiards_g1` are checked only where its contract module imports.** That module,
  `skill_api.py`, needs `pooltool`. On a host without it, `tools/skilleval_release.py` checks the public file's form
  but not its requests against the contract, and says so in the row's detail. The sport's simulator image has
  `pooltool`.
- **Slurm array and heterogeneous job ids are not read.** The poll compares plain decimal job ids, which is what this
  backend submits. A row such as `123_4` or `123+1` makes the scheduler's answer incomplete. For as long as such a row
  is listed, an absent job reads UNKNOWN and never DONE. The unknown limit (`EO_SLURM_UNKNOWN_S`) bounds the wait.
- **A `remote:` credential file is placed by path on the submit side.** It is refused inside the site's work
  directory, and inside this checkout when the submit side is this machine. A checkout on a remote submit side is
  not known to the backend, so it is not refused. The file's mode is checked there and on the node.
- **The series reads its competition record twice.** It reads the record once for the Runner's options and once for
  the hash stored with the series' inputs. If the file is swapped between the two reads, the record a series ran on
  can differ from the one its state names. Keep competition records unchanged while a series runs.
- **The seat login's `chown` is best effort.** If it fails, the next check (the seat user must be able to read the
  login, and nobody else may) refuses the seat. The failure is reported by that check, not by the `chown` step.
