# Known issues in v1.0.1

The hardening of v1.0.1 is frozen. This page lists what is left. None of these issues changes a played match or its
result. Each one is either waiting for the next lock revision of the Tasks concerned, or is an edge case that the
checks report without fixing. They are scheduled for v1.0.2.

## Docker's containerd image store in v1.0.1 as released

Docker's containerd image store (the default of a fresh Docker Engine 29 install and of Docker Desktop) is supported
by the code on the `release/v1.0.1` branch after the v1.0.1 tag, and by every later release. The v1.0.1 tag as
released needs Docker's classic image store: under the containerd store an image's ID is its manifest digest, the
image ID each Task pins (the digest of the image configuration) names no local image, and `./eo images pull` refuses
every image ("image ID sha256:… is not the pinned sha256:…"), `python3 -m framework.task.images verify` reports every
image as not on this host, and no Docker match starts. The in-process matches (`tools/play_local.py`) are not
affected. The later code recognizes a pinned image on either store by its content (configuration digest, or a
manifest digest recorded for the pin). The `harbor` backend still needs the classic store and says so in one sentence;
`--backend compose` works on both.

Which store your Docker uses:

```bash
docker info -f '{{.Driver}} | {{.DriverStatus}}'
# containerd store:  overlayfs | [[driver-type io.containerd.snapshotter.v1]]
# classic store:     overlay2 | [[Backing Filesystem extfs] [Supports d_type true] ...]
```

With the v1.0.1 tag as released, switch Docker to the classic store. Docker Engine: add `{"features":
{"containerd-snapshotter": false}}` to `/etc/docker/daemon.json` (merge it with what is there), restart Docker (`sudo
systemctl restart docker`), check the line above, then pull again (`./eo images pull SPORT`). Docker Desktop:
Settings, General, untick "Use containerd for pulling and storing images", Apply & restart, then pull again. Images,
containers and volumes made under the containerd store are not visible under the classic store (and come back if you
switch back); they still take their disk space until you remove them under the store that made them.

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
- **Two soccer_ssl files name the internal build of the practice player image.** `sports/soccer_ssl/sport.toml` (a
  comment on the practice player's image) and `sports/soccer_ssl/fullload.json` (a load-test note) still give the
  name of the unpublished internal build that the public image
  `ghcr.io/mll-lab-nu/embodied-olympics:soccer-ssl-sumatra-1.0.1` replaced (same Sumatra commit and JDK). Both files are part of the sport's Task releases, so the text changes with
  the next lock revision.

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
- **A subscription login folder on a remote site.** v1.0.1 as released binds a seat's `login_dir` on the node at the
  path it has on this machine, so a login-folder subscription (Antigravity, Kimi Code) plays on a remote apptainer
  site only when both see the folder at the same path. The code on the `release/v1.0.1` branch after the tag adds
  `remote_login_dir`, a copy the operator places on the site (docs/APPTAINER.md, "Model seats").
- **The series reads its competition record twice.** It reads the record once for the Runner's options and once for
  the hash stored with the series' inputs. If the file is swapped between the two reads, the record a series ran on
  can differ from the one its state names. Keep competition records unchanged while a series runs.
- **The seat login's `chown` is best effort.** If it fails, the next check (the seat user must be able to read the
  login, and nobody else may) refuses the seat. The failure is reported by that check, not by the `chown` step.

## Operator scripts

- **The Harbor-backend run scripts keep an operator's account switch.** `tools/olympiad/run_solo.sh`,
  `run_duel.sh`, `run_team.sh` and `run_race.sh` (the scripts of Season 1's runs; the documented path is `./eo run`)
  switch Opus seats to a second Claude subscription when `.env.acct2` exists and `.env` holds
  `CLAUDE_CODE_OAUTH_TOKEN_2`. Without those files they behave as documented. The switch is to be removed or replaced by
  `--credential` per seat.

## Recovery edge cases (fix in v1.0.2)

- **A Run left sealed without a verdict is played again.** A driver can die in the seconds between sealing a Run's
  evidence and the Judge's verdict. The next start then treats that Run as no result and plays the match again, even
  though `./eo judge RUN` could still rule on the sealed evidence. A Run whose `verdict.json` was written is adopted.
- **Competition drivers on several hosts need cluster-wide file locks.** `eo comp run` keeps a second driver out with
  a file lock on the state directory. On a file system whose locks are local to each host (Lustre `localflock`, NFS
  `local_lock`), two drivers started from two login nodes both get it. The fixture claim (`<runs>/<fixture>/driver.json`,
  created exclusively) then still refuses a fixture another driver plays, but two drivers that start the same fixture
  within the same seconds can both pass it and play it twice. Keep the state directory on a file system with
  cluster-wide locks, or start every driver of a competition on one host.
- **A Run abandoned on a wrong assertion can still finish.** `eo comp run --abandon-running --abandon-unverified`
  (or `--abandon-unverified` for a compose Run when docker does not answer) closes a Run that its ended driver left
  under way on the operator's word. If the
  operator's check was wrong and the Run's job still plays, it can later write a valid verdict into its directory. The
  ledger keeps the result it recorded (the abandoned Run is recorded as no attempt); that verdict on disk is not used.
- **A killed driver's containers are not removed automatically.** After SIGKILL or the OOM killer, a Run's compose
  containers stay up (and keep their cores) until the operator removes them with `docker compose -p <project> down -v`;
  the next start's `whole_cores` refusal names the project. The pool reservation of a holder that has ended is freed
  at the next start once those containers are gone. The Run's record stays `running` (`eo show` says so).
- **`players/players.py check` accepts an unknown credential variable.** It passes a row whose `account_env` is not
  one of the frozen variable names, and the refusal comes later, from the generator. A new vendor's entrant cannot
  use its own variable name in v1.0.1 (players/README.md says so; docs/ENTERING.md does not yet).
- **`series retry` in `"skip"` mode, behind an outage.** With match K `no_result` and match K + 1 stopped by an
  outage before its start (its Fixture pending), `retry --match K` is refused until the series is started again,
  which plays match K + 1 first; if that match is valid, match K can no longer be retried (a written verdict stays
  final). The shipped examples use `"no_result": "stop"`, which does not reach this.
- **The running-job guard does not read a Run left `aborted`.** A driver that dies in the seconds between aborting a
  Run and sealing it leaves its record `aborted`; the next start does not look for that Run's job (it does for
  `created`, `provisioning`, `running` and `sealing`).
