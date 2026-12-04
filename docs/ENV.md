# Environment variables

Every environment variable with the prefix `RO_`, `RCB_` or `EO_` that the code reads or sets, one row each.
`tools/ci/check-env-doc.py` checks this file against the code: a variable missing here, or a row whose variable the
code no longer has, fails the check.

**Where a variable is read.** Three places:

- **the world container** (the sim service of a match: `core/`, the sport's `plugin.py`, the practice service). The
  generated compose file of a task (`tools/generate.py`) sets most of them; some take a host value at run time
  (`${VAR:-default}` in the compose file).
- **the seat** (the player's container: `core/client.py`, `core/game.py`, the harness adapters under
  `players/harnesses/`, the metering proxy `players/metering/think_proxy.py`).
- **the host**: the Runner, the backends and the competition tools (`framework/`, `./eo`), the repository tools
  (`tools/`) and CI (`tools/ci/`).

**Prefixes.** `RO_` and `RCB_` are the older prefixes. They stay as they are in this release because recorded
results, task lock files and generated compose files carry them. **New variables use the `EO_` prefix only.**

**Notation.** In a name, `<SEAT>` is a seat id (`A`, `B`, `A1`, ...), `<KIND>` a worker kind in upper case (`CAMERA`,
`PLAN`, `RENDER`, ...), `<N>` a number, `<VAR>` another variable's name. "unset" in the Default column means the code
treats the variable as absent (no value, or the fallback the Meaning names). A TaskSpec override that differs from the
task's `taskspec.json` is recorded in `final.json` and makes the match unofficial (`core/taskspec.py`).

## Match core: TaskSpec overrides (world container)

Unset: the task's `taskspec.json` value. `core/taskspec.py` is the only reader in `core/`; each name is declared in
its `ENV` table.

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_SPORT` | set by compose | The sport (TaskSpec match.sport). | core/taskspec.py |
| `RO_FORMAT` | set by compose | The format of the sport (match.format). | core/taskspec.py |
| `RO_SEATS` | set by compose | Comma-separated seat ids of the match (match.seats). | core/taskspec.py |
| `RO_SIDES` | set by compose | `SEAT=side,...`: which side each seat plays for (match.sides). | core/taskspec.py |
| `RO_LEVEL` | `${RCB_LEVEL:-}` | The platform opponent's level (match.level). | core/taskspec.py |
| `RCB_ACTION_LEVEL` | set by compose | Action level of the seats: `low` (the Engineer track) or `high` (the skill layer) (match.action_level). | core/taskspec.py |
| `RCB_PLAY` | set by compose (`program`) | How the seat plays: `program` (match.play). | core/taskspec.py |
| `RO_PARAMS` | unset | A JSON object of format parameters (match.params). | core/taskspec.py |
| `RO_RENDERER` | sport's renderer (`mujoco`) | The players' camera renderer (match.renderer). | core/taskspec.py |
| `RO_SLOWDOWN` | `${RCB_SLOWDOWN:-<task value>}` | Real-time slowdown factor of the world (timing.slowdown). | core/taskspec.py |
| `RCB_SLOWDOWN` | unset | Host-side slowdown; the compose file passes it in as `RO_SLOWDOWN` (also read directly as an alias). | core/taskspec.py |
| `RO_T0` | task's timing.t0 | Start rule: `barrier` (start barrier) or `service_start`. | core/taskspec.py |
| `RO_WALL_CAP_S` | unset | The platform's safety cut-off in seconds (timing.wall_cap_s). | core/taskspec.py |
| `RO_READY_FROM_SHELL` | set by compose | Review source: `1` = the agent's shell, `0` = the seat (review.source). | core/taskspec.py |
| `RO_FINAL_PROGRAM` | unset | `optional`, `required` or `post_match`: the final program rule (final_program). | core/taskspec.py |
| `RO_ACT_LIMITS` | unset | The per-seat HTTP request limits (act.limits; `derived` = computed from the task). | core/taskspec.py |
| `RO_TEAM_CHANNEL` | `on` | `off` switches a declared team channel off (an experiment). | core/taskspec.py |
| `RO_CAMERA_LATENCY_STEPS` | unset | The cameras' delivery latency in control steps (sensors latency). | core/taskspec.py |

## Match core: fixture (world container)

The Runner's binding of one match: seed, first side, opponent codes. Never a task option.

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_SEED` | `1` | The match seed (a hidden official seed comes with `RO_SEED_SALT`). | core/taskspec.py |
| `RO_SEED_SALT` | empty | A hidden official seed's salt (the world only). | core/taskspec.py, core/seeds.py |
| `RO_SEED_INDEX` | empty | The hidden seed's index in its cell (information only). | core/taskspec.py |
| `RCB_SEED` | `1` | Host-side seed of a single-seat task; the compose file passes it in as `RO_SEED`. | tools/generate.py, framework/run/fixture.py |
| `RCB_SEED_SALT` | empty | Host-side seed salt; passed in as `RO_SEED_SALT`. | tools/generate.py, framework/run/fixture.py |
| `RCB_SEED_INDEX` | empty | Host-side seed index; passed in as `RO_SEED_INDEX`. | tools/generate.py, framework/run/fixture.py |
| `RCB_LEVEL` | empty | Host-side platform opponent level; passed in as `RO_LEVEL`. | tools/generate.py, framework/run/runner.py |
| `RO_FIRST` | unset | The side that starts. | core/taskspec.py |
| `RCB_PLAYER_MODE` | `model` | Every seat's player mode: `model`, `oracle` or `builtin`. | core/taskspec.py |
| `RO_PLAYER_CONFIG_<SEAT>` | empty | The seat's player configuration (information only). | core/taskspec.py |
| `RO_FIXTURE` | unset | Path of an `eo-fixture/1` file: fixture id, opponent codes, continuity. | core/taskspec.py |
| `RO_CONTINUITY` | empty | JSON continuity of a persistent Run (position, carried state, quota); a fixture file wins. | core/taskspec.py |
| `RO_SEAT_CODES` | empty | `SEAT=Opponent-N,...`: the entrants' pseudonyms when there is no fixture file. | core/taskspec.py |
| `RO_RUN_ID` | unset | The Run id for the records. | core/taskspec.py |
| `RO_DRAWS` | empty | `1`: the fixture allows a draw; empty: every match is decided. | core/taskspec.py |

## Match core: native modules and the reply path (world container and seat)

Core 0.5.41. Each switch turns one speed-up off ("0"); unset = on. Every one gives the same results either way (the
same reply bytes, the same objects for the program, the same world state at every step); off, or with its native module
missing or built from another source, the Python path of the previous revision runs, only slower. final.json
`runtime` records what a match ran with (`natives`, `encoder`, `wire`, `float_mode`).

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `EO_FASTENC` | on | `0`: replies are scrubbed and encoded in Python, not by the native encoder (`_ro_fastenc`). | core/natives.py, core/fastenc.py |
| `EO_FASTDEC` | on | Seat: `0`: replies are read with `json`, not by the native reader (`_ro_fastdec`). | core/natives.py, core/client.py |
| `EO_KEEPALIVE` | on | Seat: `0`: a new connection per call, not one kept connection per thread. | core/client.py |
| `EO_WIRE` | on | `0` at the world or at the seat: plain replies, no delta observation replies (`core/wire.py`). | core/wire.py, core/client.py |
| `EO_WIRE_CHECK` | unset | `1`: the world re-encodes every delta item at every use and counts changes (a test guard). | core/wire.py |
| `EO_WIRE_LOG` | `0` | Print the delta replies' counters to stderr every N delta replies. | core/wire.py |
| `EO_ALLOW_OPEN_SECRETS` | unset | `1`: skip the check that refuses a credentials file readable by group or others or inside the repository (test fixtures only). | framework/run/credperm.py |
| `EO_WRITE_SAMPLES` | unset | `1`: the protocol tests rewrite the sample history `tools/openrank/examples/history_episodic.json`. | tools/openrank/tests/test_protocol.py |
| `EO_EARLY_FINISH` | off | `1`: an act's request id is finished in the lock section that composes its reply (one lock section less; off by default: no measured gain on top of the other changes). | core/acts.py |
| `EO_NATIVE_TRAJ` | on | `0`: soccer_ssl's move planner bisection in Python, not in `_ro_traj`. | core/natives.py, bodies/ssl_robot/native.py |
| `EO_NATIVE_STEP` | on | `0`: soccer_ssl's physics loop and step helpers in Python, not in `_ro_sslstep`. | core/natives.py, bodies/ssl_robot/native.py, bodies/ssl_robot/rows.py, bodies/ssl_robot/body.py, sports/soccer_ssl/sim/world.py |
| `EO_NATIVE_PD` | on | `0`: the library robots' joint PD step in numpy, not in `_ro_pd` (a sport opts in by importing bodies/control/native_pd.py; native where the module loads). | bodies/control/native_pd.py |
| `EO_NATIVE_BEAM_CHECK` | unset | `1`: compare every native break-beam ray with MuJoCo's `mj_ray` (a check; slow). | bodies/ssl_robot/body.py |
| `EO_ACT_TRACE` | unset | A file path: write the act cycle's phase timestamps there (diagnostic; unset = every hook is one flag test). | core/acttrace.py |

## Match core: deployment (world container)

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_TASKSPEC` | `taskspec.json` next to `core/` | The TaskSpec file. | core/taskspec.py |
| `RO_PLUGIN` | set by compose | Path of the sport's `plugin.py`. | core/taskspec.py, core/serve.py |
| `RCB_DATA` | `/data` | The match's data directory. | core/taskspec.py, core/serve.py |
| `RCB_LOG` | `/logs/verifier` | The verifier's log directory. | framework/judge/verifier.py, core/grading.py |
| `RCB_PORT` | `8000` | The match service's port. | core/taskspec.py, core/serve.py |
| `RCB_ACT_RULE` | `per_response` | The metering's decision rule: `per_response` or `program`. | core/taskspec.py |
| `RO_METER_PROXY` | `metering/think_proxy.py` | The metering proxy script, relative to the sim directory. | core/launch.py |
| `RO_THINK_RAW` | empty | `1`: each seat's metering proxy logs its raw model traffic, credentials redacted. | core/launch.py |
| `RO_DEVWORLD_GATE` | unset | The practice gate file the world writes (practice access). | core/phases.py |
| `RO_TEAM_SPACE` | unset | Root of the team workspace the world syncs until kick-off. | core/teamspace.py |
| `RO_TEAM_SPACE_UID` | unset | The seats' user id, owner of the team workspace copies. | core/teamspace.py |
| `RO_SESSION_EVENTS` | unset | The backend's session events file (JSON lines: harness exits). | core/serve.py |
| `RO_ABORT_FILE` | unset | File in which the platform writes why it stops a match (SIGUSR2): `{reason, where}`. | core/serve.py |
| `RO_REPLAY_TIMEOUT_S` | `600` | Timeout of the fresh-process replay after the match. | core/service.py |
| `RO_TESTKIT_BUDGET_S` | unset | The sport's generic tests' whole budget in seconds (else sport.toml [check] stage_timeout_s). | core/testkit.py |
| `RO_TEST_TIMEOUT_S` | unset | One generic test's limit in seconds (else sport.toml [check] test_timeout_s). | core/testkit.py |
| `RO_FLOAT_REEXEC` | empty | Set by a replay entry point that restarted itself under the episode's float mode (prevents a second restart). | core/floatmode.py |

## Match core: CPUs, workers and the players' images (world container)

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_WORLD_CPU` | empty | The world thread's own CPU: `first` or a CPU number; worker processes then leave it free. | core/workers.py |
| `RO_WORLD_CORE` | `1` | With `RO_WORLD_CPU`: `1` keeps the CPU's SMT siblings free too, `0` the CPU only. | core/workers.py |
| `RO_WORLD_GC` | `young` | `young`: no full Python garbage collection during the match; `auto`: Python's own. | core/workers.py |
| `RO_HOST_CPUS` | `1` | With `RO_WORLD_CPU`: CPUs the world process's other threads get next to it. | core/workers.py |
| `RO_CPUS_ALL` | empty | The world container's CPUs, set by the world process for the processes it starts. | core/workers.py |
| `RO_<KIND>_<SEAT>_CPUS` | empty | CPUs one worker process of a seat is pinned to (e.g. `4-7,9`). | core/workers.py |
| `RO_PLAN_WORKERS` | `1` | Plan workers per seat (the platform's skill planning). | core/workers.py |
| `RO_PLAN_CPUS` | empty | CPUs per seat for its plan workers (exclusive); empty: not pinned apart. | core/workers.py |
| `RO_PLATFORM_CPUS` | empty | CPUs of a platform seat's planner process: `last:N` or a CPU list. | core/platform_seat.py |
| `RO_PLATFORM_UNDERSIZE` | `refuse` | A platform seat with fewer CPUs than its level needs: `refuse` (no start) or `allow` (a measurement). | core/platform_seat.py |
| `RO_PLATFORM_SEAT` | `process` | How a platform seat runs: `process` (own process) or `inline` (a diagnostic, never official). | core/platform_seat.py |
| `RO_LEND_PRACTICE` | empty | `SEAT=URL,...`: practice services that borrow the world's CPUs during preparation; the world asks them back before it runs. | core/lend.py |
| `RO_CAMERA_WORKERS` | `1` | Every-step camera: frames of a seat drawn at once, each in its own worker. | core/stream.py, core/realtime.py |
| `RO_CAMERA_PROCS` | `1` | Render processes per camera worker (tiles drawn side by side). | core/observe.py |
| `RO_PNG_LEVEL` | `6` | zlib level of the players' PNG images (lossless at any level). | core/observe.py |
| `RO_RENDER_BACKEND_OVERRIDE` | empty | `1`: draw the players' images with another backend than the task declares (recorded, never official). | core/taskspec.py |

## Spectator video and broadcast (world container)

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RCB_RENDER_VIDEO` | `0` (compose: `1`) | `1`: record the spectators' replay video (live: its frames only, no video). | core/spectator.py |
| `RCB_VIDEO_TIMEOUT_S` | `300` | Timeout of one replay video attempt. | core/spectator.py, core/service.py |
| `RCB_BROADCAST` | `1` | `1`: write the spectators' broadcast log. | core/spectator.py |
| `RO_VIDEO_SCENE` | `presentation` | The spectators' scene: `presentation` or `match`. | core/spectator.py |
| `RO_VIDEO_RENDERER` | unset | The spectators' renderer. | core/spectator.py |
| `RO_VIDEO_FPS` | unset | Replay video frame rate (else sport.toml [broadcast] fps, else 25). | core/spectator.py |
| `RO_VIDEO_SIZE` | unset | Replay video size `WxH` (else the camera's). | core/spectator.py |
| `RO_VIDEO_PROCS` | `1` | Render processes for the replay video (`0`: this process's CPUs, at most 16). | core/spectator.py |
| `RO_VIDEO_COMPLETE` | `0` | `1`: the video must be complete (every frame, checked, retried); the post-match window waits for it. | core/spectator.py |
| `RO_VIDEO_ATTEMPTS` | `3` | Attempts at a complete replay video. | core/service.py |

## Seat: client, session and harnesses

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_AGENT_SHELLS` | empty | The harness's own process names (players/adapters.toml shell_markers). | core/client.py, core/game.py |
| `RO_AGENT_SHELLS_<SEAT>` | empty | Host side: the seat's `RO_AGENT_SHELLS`, set by the Runner and mapped into the seat by compose. | framework/run/entries.py |
| `RO_PROGRAM_DIR` | `/app/output` | The seat's program files. | core/taskspec.py, core/game.py |
| `RO_PROGRAM_NAME` | empty | Set by `game program` for the program it starts: its name. | core/client.py |
| `RO_PROGRAM_LAUNCH` | empty | Set by `game program` for the program it starts: its launch number. | core/client.py |
| `RO_RULES` | `/opt/rules/RULES.md` | The task's full rules that `game rules` prints. | core/game.py |
| `RO_SESSION_WAIT_S` | `900` | `ro_client --session`: give up after this many seconds. | core/client.py |
| `RO_SESSION_CONNECT_S` | `300` | `ro_client --session`: wait this long for the service to answer. | core/taskspec.py (used by core/client.py) |
| `RO_PLAYER_SEED` | `0` | A built-in player's seed (`python -m core.client MODULE:FACTORY`). | core/taskspec.py (used by core/client.py) |
| `RO_SEAT_POLL_S` | `15` | Seat adapter: seconds between polls of the match state. | players/harnesses/seat_session.py |
| `RO_SEAT_GRACE_S` | `60` | Seat adapter: grace period after the match ends (the backend sets it). | players/harnesses/seat_session.py |
| `RO_SEAT_LOST_S` | `300` | Seat adapter: a world unreachable this long counts as over. | players/harnesses/seat_session.py |
| `RO_SEAT_HOLD_MAX_S` | `0` (no bound) | Seat adapter: never hold the seat past this many seconds (the backend's outer bound). | players/harnesses/seat_session.py |
| `RCB_THINK_PROXY_URL` | unset | URL of the seat's metering proxy that the model CLI is pointed at. | players/harnesses/claude_think.py |
| `RCB_MODEL_GUARD_FIRST_BYTE_S` | `120` | Model guard: seconds to wait for a response's first byte before a retry. | players/harnesses/model_guard.py |
| `RCB_MODEL_GUARD_RETRIES` | `3` | Model guard: retries of a model request. | players/harnesses/model_guard.py |
| `RCB_CODEX_STREAM_IDLE_S` | `150` | Codex stream idle timeout in seconds; `0` = Codex's own (300). | players/harnesses/model_guard.py |
| `RCB_OR_PROXY` | unset | passed to the seat driver for an adapter with a local OpenRouter proxy (`1`/`0` on/off); no current adapter has one. | framework/backends/model_seats.py |
| `RCB_DSH_TASK_<ID>` | generated | A one-off variable (random suffix) that carries the instruction into the DeepSeek harness command. | players/harnesses/dsh_think.py |
| `RCB_ZCODE_TASK_<ID>` | generated | A one-off variable (random suffix) that carries the instruction into the ZCode command. | players/harnesses/zcode_think.py |
| `EO_SEAT_LOG_LEVEL` | `INFO` | Log level of the seat driver. | framework/backends/seat_driver.py |
| `EO_SEAT_SETUP_TIMEOUT_S` | `360` | Harbor's agent setup timeout for a model seat. | framework/backends/model_seats.py |
| `EO_ADAPTER_PYTHON` | unset | Interpreter of the pinned Harbor fork (else the `#!` line of `$HARBOR` or `harbor`). | framework/backends/model_seats.py |
| `EO_CREDENTIALS` | `~/.config/eo/credentials.toml` | The file naming whose account each model seat plays on. | players/credentials.py |

## Seat: metering proxy and per-seat settings

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_SEAT_SELECT_<SEAT>` | empty | `VAR=SOURCE,...`: in that seat's proxy, VAR takes SOURCE's value (e.g. a second account). | core/launch.py |
| `RO_SEAT_ENV_<VAR>_<SEAT>` | empty | A non-empty value replaces VAR in that seat's proxy (e.g. the route of OpenAI-style calls). | core/launch.py |
| `EO_SELFHOST_ROUTES` | unset | `ROUTE=URL,...`: upstreams of the self-hosted model routes (also the egress allow-list). | players/metering/think_proxy.py, framework/backends/apptainer_site.py |

## Practice service and the seat's sandbox

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_PRACTICE_HOME` | the directory above `core/` | The sandbox tree. | core/sandbox.py |
| `RO_PRACTICE_LOG` | `/var/log/ro_practice/usage.jsonl` | The sandbox's usage log. | core/sandbox.py |
| `RO_PLUGIN_REL` | `sport/plugin.py` | The sport's `plugin.py` under the sandbox tree. | core/sandbox.py |
| `RO_SANDBOX_OPPONENTS` | `none` | The opponents the seat's sandbox builds. | core/sandbox.py |
| `RO_SERVICE_OPPONENTS` | empty | The practice service's opponents (information). | core/sandbox.py |

## Runner and competitions (host)

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `EO_RUNS_DIR` | `runs/` in the repository | Where the Runner writes Runs. | framework/run/runner.py |
| `EO_ENTRY_STORE` | `<runs>/_entries` | Where entries (players) are stored. | framework/run/entries.py |
| `EO_TASK_PATH` | empty | Extra task directories (`os.pathsep`-separated) after `tasks/` and `build/tasks/`. | framework/run/tasks.py |
| `EO_FLOAT_MODE` | `portable` | The world's float mode: `portable` (numpy's AVX-512 kernels off, OpenBLAS on its Haswell kernel; bit-identical on x86-64 CPUs with AVX2 and FMA) or `native` (the host's own kernels; replays bit for bit only on the same CPU model). | framework/run/runner.py |
| `EO_POST_MATCH_CHECK` | by backend | Where post-match checks run: `inline`, `record` (deferred) or `off`. | framework/run/runner.py |
| `EO_SAVE_EVERYTHING` | official fixtures only | `0`/`1`: save the seats' file systems and raw model traffic. | framework/run/fullsave.py |
| `EO_FS_CAPTURE_CAP` | 5 GB | Size cap of one seat's file-system capture (bytes or a size like `2G`). | framework/run/fullsave.py |
| `EO_INTEGRITY_ABORT` | `on` | `off`: do not stop a match on an integrity fault (diagnostic runs). | framework/run/monitor.py |
| `EO_MONITOR_POLL_S` | `5` | Seconds between the monitor's polls of a running match. | framework/run/monitor.py |
| `EO_SEAT_AUTH_MAX_CONSECUTIVE` | `5` | Model calls in a row a seat's account may reject (401 / 403) at any time of the session before the monitor stops the match (`seat_auth_lost`). | framework/run/monitor.py |
| `EO_SEAT_AUTH_NO_SUCCESS_S` | `120` | Seconds of rejected calls (at least 2) with none reaching the model before the monitor stops the match (`seat_auth_lost`). | framework/run/monitor.py |
| `EO_LINK_BACKOFF_MAX_S` | `60` | Longest back-off of the monitor when the match's host is unreachable. | framework/run/monitor.py |
| `EO_FORCE_END_S` | `60` | Seconds after an abort that the host did not carry out before the monitor forces the end. | framework/run/monitor.py |
| `EO_MAX_REFUSALS` | `6` | How many times a Run may be refused (host busy) before it gives up. | framework/run/runner.py |
| `EO_REFUSED_WAIT_S` | `300` | Seconds to wait after a refusal before the next try. | framework/run/runner.py |
| `EO_CREDENTIAL_PROBE` | `on` | `off`: no live credential probe of the model seats before each start of a Run. | framework/run/credprobe.py |
| `EO_CREDENTIAL_PROBE_TIMEOUT_S` | `30` | Seconds one seat's credential probe call may take (no answer: no verdict, the start goes ahead). | framework/run/credprobe.py |
| `EO_CREDENTIAL_WAIT_S` | `0` | Seconds the Runner waits for re-delivered credential files after a stale probe before it stops (0: stop at once). | framework/run/credprobe.py |
| `EO_GRACE_S` | `120` | The seat containers' grace after the end of a match. | framework/run/tasks.py |
| `EO_CPU_UNIT` | `thread` | Per-seat CPUs count logical CPUs (`thread`) or physical cores (`core`). | framework/run/tasks.py |
| `EO_JUDGE_LOCAL` | unset | `1`: run the verifier in this process even when its docker image is present. | framework/run/judging.py |
| `EO_MAX_LOAD` | `40` | Host admission: the highest 1-minute load average at which a Run may start. | framework/run/admission.py |
| `EO_OFFICIAL_HOSTS` | unset | Comma-separated host names allowed to run official fixtures. | framework/run/admission.py |
| `EO_HOSTS_FILE` | `~/.config/eo/hosts.toml` | File with the official host roster (`hosts = [...]`), when `EO_OFFICIAL_HOSTS` is unset. | framework/run/admission.py |
| `EO_BACKEND` | `harbor` | Backend of the legacy run command: `harbor` or `compose`. | framework/run/legacy.py |
| `EO_MAX_RUNS` | `2` | Legacy run command: attempts per fixture. | framework/run/legacy.py |
| `EO_RERUN_DELAYS` | `pool=300,env=120,rate=1800` | Pause before rerunning a void Run, by cause (seconds; `0` = none). | framework/run/legacy.py |
| `EO_COMPETITION` | unset | The competition an official fixture belongs to (`--competition`). | framework/run/legacy.py |
| `EO_COMPETITIONS_DIR` | `competitions/` | Directory of competition state. | framework/competition/cli.py |
| `EO_RELEASES` | `releases/` | Registry of frozen task releases. | framework/task/release.py, framework/competition/model.py |
| `EO_FWSPEC_DIR` | the package's snapshot | Directory of the record schemas (`fwspec/`). | framework/competition/records.py |
| `EO_CKPT` | `on` | `off` turns checkpoints off (tests). | framework/ckpt/__init__.py |
| `EO_CKPT_WEIGHTS_QUOTA` | unset | Overrides the checkpoint weights quota (development runs only). | framework/ckpt/__init__.py |
| `EO_GPU_SAMPLER` | auto | GPU usage sampler: `off`, `nvml` or `nvidia-smi` (default: the first that works). | framework/ckpt/gpu.py |
| `EO_REPLAY_LOGS` | `/logs/agent` | Log directory of a frozen controller's replay launcher. | framework/ckpt/replay.py |
| `EO_REPLAY_POLL_S` | `2` | Poll interval of a frozen controller's replay launcher. | framework/ckpt/replay.py |
| `EO_PYTHON` | first Python >= 3.11 found | The interpreter `./eo` and the growth queue use. | eo, framework/growth/queue.py |
| `EO_TRACEBACK` | unset | `1`: a command given a path it cannot read or write shows the traceback instead of one line. | framework/cli.py |
| `EO_GROWTH_CONFIG_DIR` | unset | A directory of corrected re-test config files (`<name>.toml`), the second choice after the tree's own. | framework/growth/config.py, framework/growth/cli.py |
| `EO_GROWTH_LAST_SPORTS` | empty | Comma list of sports whose re-test jobs the queue starts after all others. | framework/growth/queue.py |
| `EO_GROWTH_TIME_LIMITS` | `<work>/time_limits.json` | The operator's file of per-sport scheduler time limits (minutes) for re-test jobs. | framework/growth/runjob.py |
| `EO_RETEST_IDLE_CAP_S` | `600` | Re-test idle cap: a turn-sport seat with no action on its turn for this long resigns (a loss). | framework/growth/runjob.py |
| `EO_RETEST_IDLE_SPORTS` | unset | Comma list of the sports the re-test idle cap applies to (unset: every sport whose sport.toml declares `protocol = "turn"`). | framework/growth/runjob.py |
| `RO_RETEST_SEAT_MAP` | unset | `WAS=ME,...`: a frozen program's match seat mapped to the re-test task's one seat (the seat alias; set by the re-test runner). | framework/growth/runjob.py |

## Backends: compose, Harbor and the host's CPU / GPU pool (host)

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `EO_POOL` | on | `off`: reserve no CPUs or GPUs, use the compose defaults (tests and dry runs). | framework/backends/base.py |
| `EO_SERVICE_GUARANTEES` | `~/.config/eo/service_guarantees.json` | The operator's file of measured service guarantees per backend and sport. | framework/backends/base.py |
| `EO_BACKEND_CERTIFICATIONS` | `~/.config/eo/certifications.json` | The operator's file of backend certifications. | framework/backends/base.py |
| `EO_VERIFY_IMAGES` | `1` | `0`: skip the image check when a task is verified at the start. | framework/backends/base.py |
| `EO_WALL_CAP_MARGIN_S` | `300` | The backend's fallback cut-off, this many seconds after the host's own cap. | framework/backends/compose.py, framework/backends/apptainer.py |
| `EO_DOCKER_NETWORK_POOL` | from the docker daemon | How many networks the docker daemon can address. | framework/backends/docker.py |
| `EO_CRED_N` | `0` | Number of credential files handed to a container's start script. | framework/backends/docker.py |
| `EO_CRED_<N>_FILE` | unset | Credential file number N (with `EO_CRED_<N>_FROM` and `EO_CRED_<N>_TO`). | framework/backends/docker.py |
| `EO_CRED_<N>_FROM` | unset | Source name of credential N. | framework/backends/docker.py |
| `EO_CRED_<N>_TO` | unset | Destination of credential N in the container. | framework/backends/docker.py |
| `RCB_SIM_CPUS` | compose default | cpuset of the world container. | framework/backends/base.py, tools/pool_alloc.py |
| `RCB_PLATFORM_CPUS` | compose default, else `last:N` | Host side of the platform seat's CPUs; compose passes it in as `RO_PLATFORM_CPUS`. | framework/backends/base.py |
| `RCB_POOL_CPUS_<SEAT>` | compose default | cpuset of the seat's containers. | framework/backends/base.py, tools/pool_alloc.py |
| `RCB_POOL_GPU_<SEAT>` | unset | GPU device id (or MIG UUID) given to the seat. | framework/backends/base.py, tools/pool_alloc.py |
| `RCB_PRACTICE_CPUS_<SEAT>` | compose default | cpuset of the seat's practice container. | tools/generate.py, tools/pool_alloc.py |
| `RCB_POOL_LEDGER` | `/tmp/rcb_pool_ledger.json` | The CPU / GPU reservation ledger (flock-protected). | tools/pool_alloc.py |

## Backends: apptainer (host and node)

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `EO_APPTAINER_SITE` | unset | The site file of the apptainer backend (else `--site FILE`). | framework/backends/apptainer_site.py |
| `EO_APPTAINER` | `apptainer` | The apptainer binary on the site (the site file wins). | framework/backends/apptainer_site.py |
| `EO_LOCAL_APPTAINER` | `apptainer` | The apptainer binary on this machine for local image builds (the site file wins). | framework/backends/apptainer_site.py |
| `EO_APPTAINER_WORKDIR` | `~/.cache/eo-apptainer` | Working directory of the site (the site file wins). | framework/backends/apptainer_site.py |
| `EO_APPTAINER_READY_S` | `1800` | Seconds to wait for a match's job to become ready. | framework/backends/apptainer.py |
| `EO_APPTAINER_POLL_S` | `3` | Seconds between two reads of a running match's status files on the submit side (each read is one ssh command there; a larger value eases a shared login node). | framework/backends/apptainer.py |
| `EO_LINK_WARN_S` | `300` | The submit side unreachable this long: said once. | framework/backends/apptainer.py |
| `EO_LINK_PATIENCE_S` | `1800` | After the match: how long to wait for the submit side to come back. | framework/backends/apptainer.py |
| `EO_SSH_CONTROL_TAG` | empty | Opt-in: this run opens its own multiplexed ssh connection to the site. | framework/backends/apptainer_site.py |
| `EO_SLURM_POLL_S` | unset | Seconds between two scheduler queries of the apptainer backend's Slurm scheduler (one `squeue -u $USER` for all jobs); overrides the site file's `[slurm] poll_s` (default 300, at least 60). | framework/backends/apptainer_site.py |
| `EO_SLURM_UNKNOWN_S` | unset | Seconds a Slurm job's state may stay unknown (submit side unreachable, `squeue` output unreadable) while the apptainer backend waits for its start; then the Run fails (default: 4 poll intervals, at least 1800). | framework/backends/apptainer_site.py |
| `EO_SLURM_CACHE_DIR` | `~/.cache/eo-slurm` | Where that scheduler query is cached and locked, so every match driver on the host shares one query. | framework/backends/apptainer_site.py |
| `EO_R` | set by the job controller | The run directory, for the step scripts on the node. | framework/backends/apptainer_node/jobctl.py |
| `EO_NT` | set by the job controller | The node-local directory of the match. | framework/backends/apptainer_node/jobctl.py, framework/backends/apptainer_node/ckpt_node.py |
| `EO_STEP` | set by the job controller | The name of the step a script runs as. | framework/backends/apptainer_node/jobctl.py |

## Skill evaluation and drills (world container)

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RCB_SKILL_INLOOP_<SEAT>` | unset | The seat's skill service for in-loop skill evaluation (e.g. `unix:/skillipc/A/skill.sock`). | framework/skilleval/inloop.py |
| `RCB_SKILL_INLOOP` | unset | Single-seat shorthand for the first seat's `RCB_SKILL_INLOOP_<SEAT>`. | framework/skilleval/inloop.py |
| `RCB_SKILL_INLOOP_TIMING` | `wall` | Timing of the in-loop skill calls: `wall` or `free`. | framework/skilleval/inloop.py |
| `RCB_SKILL_INLOOP_LOG` | unset | Directory for the in-loop skill logs. | framework/skilleval/inloop.py |
| `RCB_DRILL` | unset | Selects a drill instead of a match (screening and growth jobs; e.g. `serve`, `receive`, `trial`). | sports/beachvolleyball/drill.py, sports/drone/drill.py |
| `RCB_DRILL_CASE` | empty | The drill case (e.g. the drone circuit index). | sports/drone/drill.py, framework/growth/plan.py |
| `RCB_DRILL_N` | all units | Number of drill units to run. | sports/beachvolleyball/drill.py |

## Rendering

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_ASSET_CACHE` | `<repo>/.cache/assets` | Cache of downloaded presentation assets. | renderers/presentation/assets.py |
| `RO_RENDERER_OFFLINE` | unset | `1`: the path-tracing renderer reports itself unavailable on this host. | renderers/pathtrace.py |

## Tasks generator and tools (host)

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_SEEDS_DIR` | `~/.roboolympics/seeds` | Directory of the private hidden and calibration seed sets (mode 0600). | tools/seeds.py |
| `RO_CHECK_TIMEOUT_S` | `3600` | `tools/check` stage timeout when sport.toml sets none. | tools/sportlib.py, framework/task/equivalence.py |
| `RO_GOLDEN_DATA` | unset | The golden-data store of legacy records (`--external`). | tools/golden.py |
| `RO_GOLDEN_CASE_TIMEOUT_S` | sport.toml, else `900` | Seconds one golden replay may take. | tools/golden.py |
| `RO_DOCKER_PIDS_LIMIT` | sport.toml, else `1024` | `--pids-limit` of the tools' docker runs. | tools/docker_limits.py |
| `RO_DOCKER_MEMORY` | sport.toml, else `16g` | `--memory` of the tools' docker runs. | tools/docker_limits.py |
| `RO_LIVE_CPUS` | `4` | `--cpus` of the live and prompt-smoke containers. | tools/live.py, tools/prompt_smoke.py |
| `RO_OFFLINE_SIM_CPUS` | unset | `--cpuset-cpus` of the offline evaluation's world container. | tools/offline_eval.py |
| `RO_OFFLINE_PLAYER_CPUS` | unset | `--cpuset-cpus` of the offline evaluation's player container. | tools/offline_eval.py |
| `RO_MATCH_PYTHON` | `python3` | The Python with the match's MuJoCo that GPU parity checks run the reference physics in. | bodies/gpu/parity.py |
| `RCB_IMAGE_REGISTRY` | the registry the tasks pin | Registry prefix of the images `tools/build_images.sh` tags. | tools/build_images.sh |
| `EO_SITE_CONFIG` | `~/.config/embodied-olympics/site.toml` | The site file with host-specific tool settings. | tools/site_config.py |
| `EO_CONFORMANCE_REMOTE_ROOT` | site file [conformance] remote_root | Where the repository copy and outputs live on the remote host of `tools/conformance.py --remote`. | tools/conformance.py |

## CI

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_CI_TAG` | set by the workflow | Tag in the names of a CI job's containers, so the job can remove them. | tools/golden.py, tools/ci/world_smoke.py |
| `RO_GENERATE_CHECKED` | `0` | `1`: `tools/generate.py check` already ran; `check-v02-shared.sh` skips it. | tools/ci/check-v02-shared.sh |
| `RO_MODEL_LOCK_IN_UNIT` | `0` | `1`: the model lock test runs with the unit tests; `run_all.sh` skips it. | tools/ci/run_all.sh |
| `RO_PR_BASE` | unset | Target ref of a pull request for the one-part-per-PR check (unset: skipped). | tools/ci/check-pr-scope.sh |
| `RO_PUBLIC_CLEAN_STRICT` | `1` | `0`: the public-clean check only reports. | tools/ci/run_all.sh |
| `RO_PUBLIC_DENYLIST` | empty | Extra denylist files for the public-clean check (`F1:F2`): a site's own names (hosts, clusters, people), kept outside the repository; the repository's list holds generic rules only. | tools/ci/check-public-clean.py, tools/ci/run_all.sh |
| `RCB_PROTOCOL_STRICT` | unset | `1`: the protocol check fails on `legacy:` rules too. | tools/ci/check-protocol-v1.py |
| `EO_CI_CACHE` | `~/.cache/eo-ci` | Cache of the CI runner's virtual environments. | tools/ci/runner/venv.sh |
| `EO_GOLDEN_JOBS` | `4` | Sports whose golden replays run at once. | tools/ci/runner/golden.sh |
| `EO_SMOKE_JOBS` | `4` | Sports whose world smoke runs at once. | tools/ci/runner/world_smoke.sh |
| `EO_STEST_JOBS` | `3` | Sport test files that run at once (each container has 4 CPUs). | tools/ci/runner/sport_tests.sh |
| `EO_UNIT_JOBS` | `6` | Unit test files that run at once. | tools/ci/runner/unit.sh |
| `EO_CORE_JOBS` | `tools/ci/runner/test_seconds.toml` [core] jobs | Core test units that run at once. | tools/ci/runner/core_tests.sh |
| `EO_GOLDEN_CASE_JOBS` | `1` (golden.sh: its job budget over its sports) | Golden cases of one sport that replay at once. | tools/ci/runner/tiers.py |
| `EO_CI_LOCK` | `/tmp/eo-ci-heavy-<uid>.lock` | The host's lock file: one heavy CI step at a time per host. | tools/ci/runner/heavy.sh |
| `EO_NIGHTLY_BRANCH` | `fw-v2` | Branch the nightly CI run checks out. | tools/ci/runner/nightly.sh |
| `EO_SIM_IMAGE` | the pinned simulator image | Image the core tests run in. | tools/ci/runner/core_tests.sh |
| `EO_RUNNER_ENV` | unset | A `KEY=VALUE` file with the CI runner's settings (kept outside the repository). | tools/ci/runner/setup.sh, tools/ci/runner/check_online.sh |
| `EO_RUNNER_REPO` | this checkout's GitHub origin | `OWNER/REPO` the self-hosted runner serves. | tools/ci/runner/setup.sh, tools/ci/runner/check_online.sh |
| `EO_RUNNER_NAME` | `eo-<short host name>` | The runner's name and own label. | tools/ci/runner/setup.sh |
| `EO_RUNNER_DIR` | `~/actions-runner/<name>` | Where the runner is installed. | tools/ci/runner/setup.sh |
| `EO_RUNNER_LABELS` | `eo-ci,<name>` | The runner's labels. | tools/ci/runner/setup.sh |
| `EO_RUNNER_START_WAIT_S` | `8` | Seconds `setup.sh start` waits to see the runner alive (it exits non-zero with the log's last lines when the runner died). | tools/ci/runner/setup.sh |

## Test knobs

Read by tests only.

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `EO_CONTRACT_BACKENDS` | unset (test skipped) | Backends the backend contract test runs on (e.g. `compose,harbor`). | framework/backends/tests/test_contract.py |
| `EO_CONTRACT_SCHEDULER` | site default | Scheduler for the apptainer contract test: `local` or `slurm`. | framework/backends/tests/test_contract.py |
| `EO_CONTRACT_TASK` | first turn-based duel | The task the contract test plays. | framework/backends/tests/test_contract.py |
| `EO_CONTRACT_WAIT_S` | `60` | Contract test: seconds to wait for room on a busy host. | framework/backends/tests/test_contract.py |
| `EO_TEST_DUEL`, `EO_TEST_TEAM`, `EO_TEST_SOLO`, `EO_TEST_TURN_DUEL` | auto-picked | The task the Runner tests use for each match shape. | framework/run/tests/shapes.py |
| `EO_TEST_GPU_SIF` | unset (test skipped) | An apptainer image with CUDA for the GPU test. | framework/backends/tests/test_apptainer.py |
| `EO_TEST_SEAT_IMAGE` | `python:3.12-slim` | Image for the harness exit test (never pulled). | framework/backends/tests/test_harness_exit.py |
| `RO_TEST_FIXTURE_IMAGES`, `RO_TEST_SPECTATOR_FAIL`, `RO_TEST_SPECTATOR_LOG` | set by the test | Hooks of the spectator video tests. | core/tests/test_core.py |
| `EO_NATIVES_REQUIRED` | unset | `1` (the CI's core tests in the native sim image): a native module that does not load fails its tests instead of skipping them. | core/natives.py, tools/ci/runner/core_tests.sh |
| `EO_SRV` | the repository | The tree the SSL robot's native tests import from (a task package's `sim` directory). | sports/soccer_ssl/tests/test_native_rnd.py, sports/soccer_ssl/tests/test_native_rows.py, sports/soccer_ssl/tests/test_native_small.py |
| `RO_TEST_SECRET` | set by the test | A dummy secret a sport test checks never leaks. | sports/hello/tests/test_hello.py |
| `RCB_SOCCER_FULLSTATE` | set by the test | Not read by soccer_hsl; a test sets it to check that it has no effect. | sports/soccer_hsl/tests/test_soccer_hsl.py |

## Sport-specific

### baseball

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RCB_BB_PHYS_MS` | `2` | Physics step in milliseconds. | sports/baseball/builtin_players.py, sports/baseball/simplify.py |
| `RCB_BB_CTRL_MS` | `10` at 1 ms physics, else `20` | Control step in milliseconds. | sports/baseball/builtin_players.py, sports/baseball/simplify.py |
| `RO_BASEBALL_PSEAT_LAT` | unset | A test's camera latency (steps) for the platform seat's observation. | sports/baseball/scripted.py |
| `RO_CORES` | `2` | Screening script: llvmpipe threads of the practice player's container. | sports/baseball/screen/practice_player_hooks.py |

### badminton_g1

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_WORLD_GL` | `auto` | The world's camera renderer backend: `auto`, `egl` or `osmesa`. | sports/badminton_g1/glsel.py |
| `RO_WORLD_GL_CHOSEN` | set by the world | The backend `RO_WORLD_GL` resolved to, inherited by the render workers. | sports/badminton_g1/glsel.py |
| `RO_INLINE_PLATFORM` | unset | `1`: the platform opponent plans in the world's process (diagnostics). | sports/badminton_g1/opponent.py |
| `RO_PP_TRUTH` | unset | `1`: the practice player reads the shuttle's true state. | sports/badminton_g1/plugin.py |

### beachvolleyball

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_SCENE_VARIANT` | sport.toml [scene] variant, else `outdoor` | The scene variant (visual only). | sports/beachvolleyball/scenery.py |
| `RO_GL` | `osmesa` | Screening script: the MuJoCo GL backend (`MUJOCO_GL`, `PYOPENGL_PLATFORM`) of its match container. | sports/beachvolleyball/screen/pp_duel.py |
| `RO_MAX_STEPS` | unset | Screening script: stop each match after this many control steps (`play.py --max-steps`). | sports/beachvolleyball/screen/pp_duel.py |

### billiards_g1

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_TABLE_PYTHON` | `/opt/table/bin/python`, else this Python | The Python with pooltool for the table batch. | sports/billiards_g1/seat/table_batch.py |
| `RO_TOOLKIT` | `/opt/robot` toolkit | A local run's `toolkit.toml` for the low-level evaluator. | sports/billiards_g1/lowlevel/evaluator.py |

### drone

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RCB_DRONE_FLOW` | unset | `1`: telemetry adds optical flow and range (screening only). | sports/drone/race.py |
| `RCB_SHARED_LEVEL` | unset | Screening only: another circuit level for the shared formats. | sports/drone/plugin.py |
| `RCB_RENDERER` | unset | Renderer of the peer pilot's camera. | sports/drone/plugin.py |
| `RO_PEER_<ROLE>_CPUS` | platform seat's CPUs | CPUs of the peer pilot's process (e.g. `RO_PEER_opponent_CPUS`). | sports/drone/opponent_pilot.py |
| `RO_PEER_PIN` | set by the parent | The CPU list the peer pilot's process pins itself to. | sports/drone/opponent_pilot.py |

### soccer_hsl

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_PP_TUNE` | unset | Screening only: JSON constants that override the practice player's tuning. | sports/soccer_hsl/practice_player/camera_team.py |

### soccer_ssl

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RCB_SSL_BODY` | `library` (set by the plugin) | `stub` forces the stand-in robot; `library` makes a missing library robot an error. | sports/soccer_ssl/sim/field.py |
| `RCB_SSL_REFEREE_RULES` | empty | Referee options under study (an experiment switch, recorded as an event). | sports/soccer_ssl/plugin.py |
| `RCB_SSL_VISION_PROC` | `1` | `0`: draw the vision packets on the world thread, not in their own process. | sports/soccer_ssl/plugin.py |
| `RO_SUMATRA_BOT_PARAMS` | `tigers` | Bot parameter set of the Sumatra practice player: `tigers`, `ours` or `shipped`. | sports/soccer_ssl/opponents/sumatra.py |
| `RO_SUMATRA_OPP_PARAMS` | `ours` | Robot model the Sumatra practice player predicts the other team's robots with (its OPPONENT label): `ours` (our robot's limits, soccer_ssl-19a) or `shipped` (the shipped selection). | sports/soccer_ssl/opponents/sumatra.py |
| `RO_SUMATRA_LOG` | `<root>/sumatra.log` | Sumatra's log file. | sports/soccer_ssl/opponents/sumatra.py |
| `RO_SUMATRA_SYNC_S` | `0.05` | Sumatra's simulation sync delay in seconds. | sports/soccer_ssl/opponents/sumatra.py |
| `RCB_SSL_SMOKE_HALF_S` | `300` | Smoke test: length of a half in seconds. | sports/soccer_ssl/tests/test_smoke.py |
| `RCB_SSL_SMOKE_OUT` | unset | Smoke test: directory for its JSON results. | sports/soccer_ssl/tests/test_smoke.py |

### tennis_g1

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_TENNIS_TILES_CPUS` | unset | CPU list (e.g. `4-7`) for the camera-tile render workers; unset: the core's worker placement (core/workers.py affinity). | sports/tennis_g1/sim/tilepool.py |

### Throwing events (sports/_kit/throwing: javelin and others)

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_THROWS_SCENE` | the sport's scene, else `arena` | Scene variant `arena` or `stadium` (visual only). | sports/_kit/throwing/scene.py |

### Images

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RCB_T1_ASSETS` | `/opt/sai_t1` | Set in the soccer image: where the T1 robot model files are. | tools/images/olympiad-soccer/Dockerfile |
