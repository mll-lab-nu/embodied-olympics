# Changelog of the match core (`core/`)

This file covers the match core (`core/`), the Host that runs every match: the seat protocol, the real-time and
turn-based services, the episode log and replay. Its version is `VERSION` in `core/__init__.py`. Each sport is
versioned separately by the `revision` in its `sport.toml`; match results record both. Newest first. "No match, replay
or score changes" means a match plays, replays and scores exactly as before. Some version numbers were never released
and are missing.

## 0.5.41
- Faster replies and a faster step, with the same results. A real-time match's chain from the control-step boundary
  to the program's next act is shorter, so on fast machines programs get close to one act per 10 ms control step, and
  older server CPUs come much closer to that. Every change is checked against the previous revision's Python path:
  replies byte for byte, the objects a program reads equal (types, key order, float bits), the world's state and every
  seat's observation equal at every step of soccer_ssl's golden matches in the portable float mode
  (`tools/realtime/replay_identity.py`, `tools/realtime/wire_identity.py`, `tools/realtime/release_gate.sh`).
- Native modules (`core/native/*.c`, built by `core/native/build.py`, loaded by `core/natives.py`): a reply's seed
  scrub and JSON encoding in one pass (`_ro_fastenc`), the client's reply reader (`_ro_fastdec`), and for soccer_ssl
  the move planner (`_ro_traj`) and the physics loop with its step helpers, run with the GIL released
  (`_ro_sslstep`), and for the G1 sports the library robots' joint PD step in one call (`_ro_pd`,
  `bodies/control/native_pd.py`; a sport opts in by importing it). A module is loaded only when it was built from the
  source next to it; without it (another platform, a switch, a stale build) the Python path runs. The sim image
  `eai-olympiad-native` (`tools/images/native/`: the base image plus one layer with the modules; a module that does not
  build fails the image) is the world image of soccer_ssl and of the G1 sports that opt in (table tennis, tennis, beach
  volleyball, sprint, hurdles, javelin, badminton, baseball, basketball); their seat images build `_ro_fastdec`
  against their own Python.
- The client keeps one connection per thread to the match service (`Connection: keep-alive`, no Nagle delay); a
  request without that header is served as before.
- Observation replies as deltas (`core/wire.py`): a client that asks for them (`X-RO-Wire: 1`) gets only the list items
  it does not hold yet (soccer_ssl: the vision packets) and rebuilds the full reply; the program sees the same objects
  as from a plain reply. Raw HTTP and older clients get the plain reply, byte for byte as before.
- Optional (`EO_EARLY_FINISH=1`, off by default): an act's request id is finished in the lock section that composes its
  reply, one lock section less (no measured gain on top of the other changes).
- soccer_ssl's referee checks, event views and the robots' setpoint generator do less repeated work (the same values).
- final.json `runtime`: the float mode, each native module `native` or `python`, the encoder's and the delta replies'
  counts, each seat's acts per control step, the host's CPU model. The fingerprint's world probe lists the image's
  native modules (`natives_installed`).
- Switches (`0` = off, the previous path): `EO_FASTENC`, `EO_FASTDEC`, `EO_KEEPALIVE`, `EO_WIRE`, `EO_NATIVE_TRAJ`,
  `EO_NATIVE_STEP`, `EO_NATIVE_PD`; `EO_EARLY_FINISH=1` turns the early request-id finish on; diagnostic: `EO_ACT_TRACE` (docs/ENV.md).
- No rule, replay or score changes: a match plays and replays exactly as on 0.5.40 under the same float mode. Played
  matches keep their revision and are not re-scored.

## 0.5.40
- A stepped practice world (`/step`) takes the practice player's batch `{"acts": [act, ...]}` (one act per entity), as
  in-process play, the realtime practice world (`/rt`) and the match already did: its acts are queued together, an act
  the action layer refuses is refused alone, and a malformed batch (an act without its entity, an entity twice) is
  refused whole. Before, every batch was refused whole, and a practice player that drives several robots with one
  answer did nothing in a stepped world. A single act is taken as before. A stepped world's `practice_player.acts` and
  `refused` count acts, not answers.
- Practice only; no match, replay or score changes.

## 0.5.39
- Stepped (synchronous) practice worlds honour the practice player's `realtime_images` / `realtime_images_scene`
  declaration, as realtime worlds already did: a practice player that reads no images in the world's mode gets none
  (its `images_every` defaults to 0, and no every-step frames are kept for its seats); a mode named in
  `realtime_images_scene` still gets its images; an explicit `images_every` still decides. Its play is unchanged (it
  never read them); stepped practice worlds of tennis, American football, baseball, table tennis, athletics,
  basketball and soccer run 1.5-10x faster.
- The practice player's seats due at one control step are asked in one call (`POST /act_many` of its container,
  answered in seat order, each from its own view): a world with several practice player seats (racing's race, the
  drone heats) makes one round trip a step instead of one a seat. A seat whose answer fails is that seat's fault only.
- Practice only; no match, replay or score changes.

## 0.5.38
- Renderers draw a render state's optional `markers`: visual-only shapes a sport adds to every picture of the state
  (players' cameras, practice and match videos), each a capsule `{type, from, to, radius, rgba}` in world coordinates,
  translucent when its alpha is below 1 (`renderers/mujoco` `add_markers`). The stunt car uses them for its thrust
  plumes. A state without markers draws exactly as before.
- No match, replay or score changes.

## 0.5.37
- An every-step camera may take a frame every N control steps (TaskSpec `sensors.cameras[].period_steps`; sport.toml
  `[observation] frame_every_steps`, default 1): frames only at the unit's first step plus a multiple of N; an
  observation returns the newest frame taken at or before its delay; the practice world keeps the same frames; the
  instruction's camera line states the rate.
- No sport, replay or hash changes.

## 0.5.36
- Evaluation matches can log each seat's raw model traffic (request bodies and whole responses, reasoning blocks as
  returned, credentials redacted) to `think_raw_<seat>.jsonl.zst`.
- The practice service keeps a hash-chained operation journal, saved with the match as `world/practice_<seat>.jsonl`;
  the in-seat sandbox's usage log also records scenes, resets and a short result for each step.
- Records only; no match, replay or score changes.

## 0.5.35
- Match videos, and the state log recorded for them and for the live channel, default to 25 frames per second (was
  10; `sport.toml [broadcast] fps` still overrides).
- Faster post-match drawing: more render processes, bounded by the world container's CPUs, memory and process limits;
  `[broadcast] render` options draw faster without changing the picture.
- No match, replay or score changes.

## 0.5.34
- Model-access outages during preparation are given back: a seat's own preparation deadline moves later by the access
  time it lost to service-side causes, up to the task's cap (`prep_giveback_max_s`; off when absent).
- `deadlines` and `game time` show each seat's `prepare_left_s` and `prepare_given_back_s`; `final.json` records
  `prep_giveback`. No match, replay or score changes.

## 0.5.33
- The team workspace is shared between teammates again in every review window (writable, synced) and read-only again
  when play resumes; `final.json team_space` records the windows. No match, replay or score changes.

## 0.5.32
- `game ready --unit N`: a review names its unit and is accepted only while that unit's review window is open (else
  409 `review_wrong_unit`). Before, a late review could be filed under the next window. `now` carries `review_unit`
  while a window is open. No match, replay or score changes.

## 0.5.31
- A format may declare its own tiebreak order (`[formats.<f>] tiebreaks_order`).
- Grid race formats are checked for fairness over series of races (`[fairness.grid]`: first grid by seeded lot, later
  grids by the previous finish).
- Camera speed-ups: geometry outside the view is not drawn (pixel-identical) and distant bodies may use a simplified
  look (`[observation.camera_lod]`). No changes for a sport that declares none of these.

## 0.5.30
- Team channel reads are indexed, so large team matches at real-time speed no longer fall behind.
- Messages while the world is frozen follow the sport's wall-clock limits; a per-side message budget shared by
  teammates (`[team_channel] side_max_messages`).
- Team workspace: each seat's copy is synced with its teammates' during preparation and frozen read-only at kick-off.
  No match, replay or score changes.

## 0.5.29
- Review windows by unit end reason (e.g. 600 s at half time) now reach the running world; before, the world held
  every review to the default window.

## 0.5.28
- The live channel's state log carries the spectator scene, camera and renderer, so another host can draw live frames
  without the match seed or a replay; the state log can be recorded without a post-match video.
  No match, replay, score or video changes.

## 0.5.27
- In-process play takes batch acts (`{"acts": [...]}`, one act per entity, all at one boundary) and an optional
  per-player cadence `local_every_s`. Opt-in.
- Real-time timing at full speed: a stream frame is taken with its state in one step, no automatic full garbage
  collection in the world during a match, mid-match percentiles over recent samples.
- Turn sports gain platform seats and practice players; world CPUs can be lent to practice services during
  preparation and are taken back, and checked, before the match.

## 0.5.26
- Post-match video rendering stays within the world's process limit (it could fail before); a match the platform ends
  between two frames is drawn to its last step.
- The post-match window opens at the whistle again while the video draws; `final.json video_ready` says when it is
  ready. No match, replay or score changes.

## 0.5.25
- The broadcast video is always complete: every frame of the whole match at the set rate, checked against the match
  (`video.json complete`, `sha256`), or no video at all. Partial and reduced-rate videos are gone.
  No match, replay or score changes.

## 0.5.24
- In a persistent series each seat sees a broadcast video of its previous match, never the opponent's commands.
  Frames are recorded live and drawn after the match in parallel, without a second replay.
- The seats' replay worlds (0.5.19) are removed: they could bypass a task's ground-truth switch. A sport without a
  broadcast camera has no video. No match, replay or score changes.

## 0.5.23
- Real-time practice worlds accept every practice opponent, including a practice player at another action level, and
  "self" (you drive every seat). A practice player that reads no images can get state only.
  No match, replay or score changes.

## 0.5.21
- Synchronous practice worlds deliver the every-step camera as the match does: at step k the frame of step k - L, at
  the match's image size.

## 0.5.20
- Per-sport request size limit (`[limits] request_max_kib`, 64-1024 KiB; default 64), applied by the match and
  practice services and stated in `/spec`. No match, replay or score changes.

## 0.5.19
- Replay worlds of the previous match in the practice service and sandbox (removed in 0.5.24).
  No match, replay or score changes.

## 0.5.18
- One refused act no longer refuses its whole batch: the other acts take effect and the refused one carries its error.
  Only a batch whose every act is refused is refused whole.

## 0.5.17
- A sport may serve several practice-player variants, each its own practice opponent, named at `/begin`.
  No match, replay or score changes.

## 0.5.16
- Replay streams the episode file instead of loading it whole, so multi-GB episodes replay within the world's memory.
  Every replay, digest and report is unchanged.

## 0.5.15
- `/spec cameras` no longer reveals the live pose of a robot-mounted camera. No match, replay or score changes.

## 0.5.14
- Real-time `status` carries `deadlines` (time left in preparation, review, match and wall cap), as the turn protocol
  did; `game time` prints the phase and the time left in one line. No match, replay or score changes.

## 0.5.13
- Platform seats can be sized per action level (`[platform_seat] level_cpus`); an undersized real-time platform seat
  refuses to start. No changes for a sport without `level_cpus`.

## 0.5.12
- The privileged-information parity check stays a warning; an action-timing advantage still fails.
  No match, replay or score changes.

## 0.5.11
- Faster checking of numeric act bodies; every body is accepted or refused exactly as before. World, records and
  replays unchanged.

## 0.5.10
- The world thread can run on a CPU of its own (`[observation] world_cpu`; `final.json integrity.world_cpu`); a task
  spec may carry its own sensors. World, records and replays unchanged.

## 0.5.9
- Every player seat and the platform seat get 16 vCPUs (one L3 cache domain); declared minimum seats: Athlete 4,
  Engineer 8. No replay differs.

## 0.5.8
- Test-kit time limits per test and a bounded seed spread, so a sport's checks always finish.
  No match, replay or score changes.

## 0.5.7
- One official match machine for every sport: 48 vCPUs = the player seats + a 12-vCPU world + the platform seat + 2
  for the system. The world's behaviour is unchanged.

## 0.5.6
- Platform opponents (the official scripted levels) play as seats: their own process and CPUs, the seat's observation
  latency and act timing, recorded and replayed (the replay never runs the program).
- Athlete-track skill planning runs in dedicated plan workers on each seat's own CPUs; a late plan is a late act.

## 0.5.5
- A sport that draws its own images can use the every-step camera too.

## 0.5.4
- Every-step camera: a task may deliver frames at every control step, drawn in background workers; an observation
  returns the frame of step k - L. `final.json integrity.camera_stream` reports frames and misses.
  World, records and replay unchanged.

## 0.5.3
- The seat's `game` command is much faster (about 13 ms median, was about 100 ms), with the same commands, output and
  exit status.

## 0.5.2
- Draws by fixture: a fixture may allow draws (e.g. a football round robin), so no shoot-out is played and both sides
  rank 1; other fixtures of the same task are decided as before.
- Review windows by unit end reason (e.g. a longer half-time review).

## 0.5.1
- The episode records the world's float mode; replay refuses another one and the offline replay tools restart under
  the recorded settings (a match replayed with other CPU features could diverge).

## 0.5.0
- No reaction delay: an act takes effect at e = r + L (r: the control step at which the service admits it; L: the
  action layer's planning budget, 0 on the joint layer). The declared delay D is removed and refused; a program's own
  compute and transport time is its own business. Platform sides follow the same rule.
- `/spec` and act replies drop the reaction-delay fields; `final.json reaction` reports `on_time` and
  `program_latency_steps`.

## 0.4.x
- 0.4.0: one reader of the task spec and environment; one action queue (e = r + D + L from the server's receipt, a
  fixed number in flight per robot, 409 on the same effect step); reviews auto-resume, resign, no-show at the deadline,
  the wall cap voids; plugin interface `eo-world/1`; `final.json integrity` (world lag, late steps, plan and render
  misses, observation age); observations at the declared camera latency.
- 0.4.1: planning never runs on the world thread; a platform side's commands come from its own planner and are recorded
  and replayed.
- 0.4.2: practice shows public content only; the official opponents are no longer practice black boxes.
- 0.4.3: soft cap on the persistent disk, shown in `/spec` and `game status`.
- 0.4.4: a hidden-seed match plays a keyed world seed that cannot be recovered from what a seat sees.
- 0.4.5: asynchronous acts in the client (`act(cmd, wait=False)`), so a program can act at every control step.
- 0.4.6: an unreadable model meter counts only if it stays so for 1 s (no spurious technical errors).
- 0.4.7: platform parity: a platform opponent gets the seat's latency and information; exceptions declared in
  `[[asymmetry]]`; `final.json integrity.platform_parity`.
- 0.4.8: `game program start | restart | stop | status`, safe restarts; acts name the program launch that sent them.
- 0.4.9: after the final whistle replies carry a `post_match` request (deliverable, window, budget); it never affects
  the result.

## 0.3.x
- One place for a task's options (`taskspec.json`) and one action pipeline: request ids (a resent act takes effect at
  most once), batches at one boundary, admission per seat and entity, HTTP limits derived from the robots and control
  period and shown in `/spec`.
- A start barrier `t0`; `final.json` schema `ro-final/1` (seat status, side outcome, failure hint).
- Every episode row records its source and trust; the verifier writes `verdict.json` with failure attribution (agent,
  infrastructure, external) and void flags.
- The core names no agent harness.

## 0.2.x
- A declared reaction delay (removed in 0.5.0); once a sport is frozen only registered hidden seeds are official.
- Team channel read with a read mark, never consumed; built-in players may talk on it; preview formats are never
  official.
- A seat's metering proxy holds no other seat's credentials.
- Reaction report in `final.json`; diagnostic records (never replayed, in no hash) and a post-match diagnosis tool.
- After the end, observe and act answer 409 with the final state.
- Replay video: a sport's own spectator scene, frame rate from `[broadcast] fps`, event frames.
- Model-API validity: recovered transient errors are only recorded; a seat fails the trial on an unrecovered error or
  above a sanity cap.
- The client retries a dropped connection, but never resends an act or a message.
- The practice service; two-phase preparation and match timing; a record of what each seat deployed.
- Ready barriers counted from the service start and the freeze; acts name their actor (agent, program, on-board);
  a model seat's review only from the agent's own shell.
