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
  revision").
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
- **The first conversion of an image into a shared SIF store takes no lock.** Two runs that start at the same time
  on one site (two series, or a series and a competition) can both find an image missing and convert it at once,
  into the same temporary files of the store. Both convert the same docker image (the store names a SIF by its docker
  image ID), so neither runs another image. One of them can fail: a broken build, or a SIF that does not match its
  provenance ("remove it and convert again"). A Run can also record the digest of its own conversion while the store
  keeps the other one's. Checkpoint Evaluation takes its own lock. Convert a new image once (one `./eo run` of the
  Task) before you start parallel runs.
- **Checkpoint Evaluation matches a stored result to its job by run id, not by the source Run's content.** A result
  in `WORK/res` counts for a planned job when the job it records names the same match Run as `<fixture>/run-N`, so
  results survive a moved runs archive. Two Runs share a run id only when a competition (fixture ids
  `<code>-F<n>`) is planned and played a second time into another runs directory, and that second play is then
  evaluated into the first one's `--work` directory: its old results are taken as this plan's. Use one `--work`
  directory per played competition. Planned for v1.0.2: record the source Run's evidence digest with each result and
  compare it.
- **`game start`, `game act` and `game ready` exit 0 on a refused reply.** A seat's command prints the world's reply,
  including a refusal (`"http_status": 409`, e.g. "the match opens when every seat's session has started"), and exits
  0. Read the reply's `http_status` and `error`, not the exit code. A saved program replayed by Checkpoint Evaluation
  is started through the launcher's `start_retry` repair, which reads the reply; the default launcher sends `start`
  once. Planned for v1.0.2 (core and the frozen launcher are part of the released Tasks).
- **`eo comp export STATE --check` reports errors on a competition of a release Task.** The spec checker's taskspec
  schema does not know the fields `post_match`, `sidecar.exposes`, `review.wake` and `tools.policies`, and says the
  Task's release is "not among the examples". The competition and its records are sound; the checker's schema is
  behind the Task format. Planned for v1.0.2.
- **A `remote:` credential file is placed by path on the submit side.** It is refused inside the site's work
  directory, and inside this checkout when the submit side is this machine. A checkout on a remote submit side is
  not known to the backend, so it is not refused. The file's mode is checked there and on the node.
- **The series reads its competition record twice.** It reads the record once for the Runner's options and once for
  the hash stored with the series' inputs. If the file is swapped between the two reads, the record a series ran on
  can differ from the one its state names. Keep competition records unchanged while a series runs.
- **The seat login's `chown` is best effort.** If it fails, the next check (the seat user must be able to read the
  login, and nobody else may) refuses the seat. The failure is reported by that check, not by the `chown` step.
