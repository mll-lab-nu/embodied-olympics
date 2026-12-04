# Seeds

A match's seed decides everything random in it: the course, the wind, a serve or kickoff the rules leave to chance,
the execution scatter of actions. This page explains the three kinds of seeds the platform uses, the policy for
official evaluations, the commands, and how anyone can reproduce an official result once its seeds are revealed.
The cryptographic design is in `core/seeds.py` (its docstring); the steps a sport owner takes to freeze a sport are in
[CONTRIBUTING.md](../CONTRIBUTING.md) ("Freeze a sport").

## 1. Three kinds of seeds

| Kind | Where it lives | Who uses it | What for |
|---|---|---|---|
| **Public seeds** | `sport.toml [official] seeds`, in the repository. The first three are each task's dev seeds (`seeds.dev` in `tasks/<task>/taskspec.json`) | everyone | development, examples, golden replays, self-run matches; never an official result |
| **Hidden official set** | the seeds and their salts: one private file per sport, held by the maintainers outside git. In the repository: only the salted commitments (`sports/<sport>/seed_commitments.json`) and the registration (`sport.toml [official.hidden_seeds]`: `sha256` and `counts`) | the official run hosts | official matches only |
| **Calibration pool** | a second hidden set per sport, private file outside git; its registration is `sports/<sport>/calibration_commitments.json` | `tools/check` stage 5 | calibrating the practice player's levels and the reference check on seeds the sport was never tuned on; never an official match |

In plain words:

- **Cells.** A hidden set is split into cells, one per format and level: `duel`, `team`, `match/L1`, `match/L2`, ...
  Each cell has its own seeds. A match draws from its own cell by position: `hidden:INDEX` is entry INDEX of that cell
  (a competition writes the same thing as `hidden-pool/<cell>/<index>`, with the level in lower case:
  `hidden-pool/match/l1/3` is entry 3 of cell `match/L1`).
- **Salt and commitment.** Every hidden seed comes with a salt of 128 random bits. Its commitment is
  `sha256("ro-hidden-seeds/1|<sport>|<seed>|<salt>")`. The commitment is published before any match is played. It
  tells nothing about the seed, yet it fixes it: once the seed and salt are revealed, anyone can recompute the
  commitment and see that it is the one published earlier. The registered `sha256` covers every commitment of every
  cell, so the set cannot change after registration without the change showing.
- **Nothing in a match shows the seed.** Only the world's service receives the seed and its salt. The world plays a
  keyed seed derived from both (`core.seeds.world_seed`), so watching the match cannot reveal the hidden seed. No
  record carries the seed or the salt: the episode, `final.json` and `replay_check.json` write the seed as `-1` and
  keep the commitment and the index (`final.json` `seed_proof`).
- **A sport is frozen** (eligible for official matches) once its hidden set is registered and the commitments verify
  (`python3 tools/frozen.py`).

## 2. The policy for official evaluations

1. **The seeds are revealed when the sport's board version closes.** A sport's hidden seeds and salts are revealed
   after that sport's current board version closes to new entrants (a board stays open while new models can still
   join it: [OPEN_RANKING_PROTOCOL.md](OPEN_RANKING_PROTOCOL.md), section 6.3); until then the published commitments
   (the seeds' salted fingerprints) stand. The reveal publishes each sport's private set file,
   `<sport>.hidden_seeds.json`, next to the results. These files never enter this repository (`tools/ci/check-hidden-seeds.sh` refuses any
   private seed set in git). Anyone can then check the revealed set against the commitments registered before the
   matches were played (`sports/<sport>/seed_commitments.json` and `sport.toml [official.hidden_seeds]`) and replay
   every official match ([section 4](#4-reproducing-official-results)).
2. **Each later board version uses a fresh hidden set.** A revealed set is public from then on and never
   official again. Before the next evaluation the maintainers generate a new set
   (`tools/seeds.py new SPORT --count N --force` replaces the private file and rewrites the commitments and the
   registration) and commit the new registration as a new sport revision. `tools/seeds.py add SPORT --counts CELL=N`
   adds cells for a format added later and leaves every other cell unchanged. Results of different revisions are never
   ranked together.
3. **External teams in the Open Arena have two ways to take part.**
   - **(a) Official: submit the entry.** Send the entry as a `players/players.toml` row with its harness adapter
     (`players/harnesses/`; [CONTRIBUTING.md](../CONTRIBUTING.md), "Add a player") or as an `eo-entry/1` record.
     The maintainers run it on the official hosts with the hidden seeds, and the result is official.
   - **(b) Self-run: run it yourself.** Play with the public seeds (`./eo run --task TASK --entry ENTRY --seed N`;
     `eo run` takes the task's public dev seeds) or with seeds of your own in your own setup. The result is marked
     **self-run, unofficial**. The verdict of such a Run says so itself: `official.eligible` is `false`, and its
     blockers include `adhoc_fixture` and `dev_seed`.

## 3. Commands

Run them from the repository root. Only `resolve` and `check --private` need a private set; every other command
works on the public files alone.

```bash
python3 tools/frozen.py                           # every sport: frozen or not, its revision and hidden cells
python3 tools/seeds.py show SPORT                 # the registration: sha256, number of seeds per cell
python3 tools/seeds.py show SPORT --pool calibration
python3 tools/seeds.py check SPORT                # registration = public commitments (+ the private set, if present)
python3 tools/seeds.py check SPORT --private FILE # FILE (a private or revealed set) = the registration; exit 1 if not
python3 tools/seeds.py resolve TASK_DIR INDEX [--level L]   # "SEED SALT" of entry INDEX of the task's cell
python3 tools/seeds.py resolve SPORT INDEX --cell CELL      # the same, naming the cell
python3 tools/olympiad/plan.py show SPORT         # the hidden:INDEX entries each generated task's official matches use
./eo run --task TASK --entry ENTRY --seed N       # one match on public dev seed N (unofficial)
```

`resolve` and `check` read the private set from `$RO_SEEDS_DIR/<sport>.hidden_seeds.json` (default
`~/.roboolympics/seeds`; [ENV.md](ENV.md)). `plan.py show` needs the sport's generated tasks
(`python3 tools/generate.py SPORT`).

**A public seed or `hidden:INDEX`.** `--seed N` (an integer) plays public seed N: anyone may run it, anywhere, and the
result is unofficial. `--seed hidden:INDEX` plays entry INDEX of the match's cell of the hidden set. It works only on
a host that holds the private set, and only under an existing official competition that lists the task
(`python3 -m framework.run.legacy ... --seed hidden:INDEX --competition NAME`); the Runner resolves it with
`tools/seeds.py resolve`. An official competition (`eo comp plan`, `eo comp run`; [competitions/README.md](../competitions/README.md))
binds the same entries as `hidden-pool/<cell>/<index>` references and never writes a seed value.

## 4. Reproducing official results

After the reveal, anyone can check an official match end to end. You need:

- the repository at the commit the evaluation ran (the published results name it; a different source plays a
  different game, and the replay's `source_sha` shows it);
- the Run's published records: `fixture.json`, `world/episode.jsonl`, `world/final.json`, `world/replay_check.json`;
- the revealed set of the sport, `<sport>.hidden_seeds.json`;
- Docker and the sport's simulator image (the tag in `sport.toml [sport] image`, pinned by digest in
  `tools/images/digests.json`).

**1. Check the revealed set against the registered commitments.**

```bash
mkdir -p revealed && cp <sport>.hidden_seeds.json revealed/
RO_SEEDS_DIR=revealed python3 tools/seeds.py check SPORT     # "private set: the registered one"
```

"NOT the registered one" (exit 1) means the revealed file is not the set the matches were committed to.

**2. Find the match's seed and salt.** The Run's `fixture.json` names its seed as `hidden-pool/<cell>/<index>`;
`world/final.json` `seed_proof` has the commitment and the index.

```bash
read SEED SALT < <(RO_SEEDS_DIR=revealed python3 tools/seeds.py resolve SPORT INDEX --cell CELL)
```

The same pair comes from `resolve tasks/<task> INDEX --level L`, as the Runner calls it. Its commitment is entry
INDEX of cell CELL in `sports/<sport>/seed_commitments.json` and equals `seed_proof.commitment`.

**3. Replay the match in a fresh process.** The replay takes the pair from `RO_SEED` / `RO_SEED_SALT`
([ENV.md](ENV.md)) and refuses a pair that does not give the episode's commitment. Work on a copy without the
published `replay_check.json`, so the comparison reads only the one this replay writes (a failed replay writes none,
and the check then fails); the check exits 1 on `DIFFERENT`:

```bash
cp -r RUN_DIR/world ep && rm -f ep/replay_check.json
python3 -c 'import sys; sys.path.insert(0, "tools"); import sportlib; sportlib.assemble_sim(sys.argv[1], sportlib.Path(sys.argv[2])); print(sportlib.image(sys.argv[1]))' SPORT sim
#   -> writes the sport's simulator directory to sim/ and prints the pinned image (IMAGE below)
docker run --rm --network none --pids-limit 1024 --memory 16g --user "$(id -u):$(id -g)" \
  -v "$PWD/sim:/srv:ro" -v "$PWD/ep:/ep" -w /srv -e MUJOCO_GL=osmesa \
  -e RO_SEED="$SEED" -e RO_SEED_SALT="$SALT" IMAGE python3 -m core.episode /srv/sport/plugin.py /ep &&
python3 -c 'import json, sys; a, b = (json.load(open(p))["state_sha"] for p in sys.argv[1:]); print("same match" if a == b else "DIFFERENT"); sys.exit(a != b)' RUN_DIR/world/replay_check.json ep/replay_check.json
```

The replay restarts itself under the float settings the match recorded. Official matches were played in the portable
float mode, which gives the same result on every x86-64 CPU with AVX2 and FMA. On a CPU without them, or under an
emulator that lacks them (some setups for linux/amd64 images on Apple silicon), the replay runs but its state_sha
differs from the match's: use an x86-64 machine with AVX2 and FMA to verify.
`grep -o -w -e avx2 -e fma /proc/cpuinfo | sort -u` lists both on a suitable machine. A heavy sport may need the larger limits of
its `sport.toml [check]` (`pids_limit`, `memory`). For a sport whose Python dependencies are installed locally (the
example sport `hello`), the replay also runs without Docker:
`RO_SEED="$SEED" RO_SEED_SALT="$SALT" PYTHONPATH=.:framework:sports/SPORT python3 -m core.episode sports/SPORT/plugin.py ep`.

**4. Judge again.** `./eo judge RUN_DIR` recomputes the verdict from the sealed evidence and reports whether it
matches the published `verdict.json`.
