"""Embodied Olympics match core: hosts every match under one set of rules.

Flow (clock, slowdown, freeze and review, seats and turns), rules (formats, modes), records (episode log, replay,
metering) and judgement (outcome, validity). It names no sport and no harness (tools/ci/check-core-purity.sh), computes
no physics, and changes only in its own commits with a version bump (VERSION) and every sport's golden replay passing.
"""
VERSION = "0.5.37"  # 0.5.37 (X1 11-05, amfootball; numbered after #736's 0.5.35 and #723's 0.5.36 at the merge): the
# every-step camera may take a frame every N control steps, N = TaskSpec
# sensors.cameras[].period_steps (gen-1: sport.toml [observation] frame_every_steps; default 1 = unchanged): frames
# only at the unit's first step + a multiple of N (core/realtime.py take_frames, cam_base), an observation at step k
# returns the newest frame taken at or before k - L (frame_target; late only if older than that), the practice world
# keeps the same frames (core/practice.py keep_frames / kept), rate_hz = 1 / (N dt) and the instruction's camera line
# say so (framework/task/spec.py cameras_of, instruction.py, prompt_lint.py). No sport, replay or hash changes.
# 0.5.36 (FULLSAVE, "save everything"; numbered after #713's 0.5.32, #718's 0.5.33, #720's 0.5.34
# and #736's 0.5.35 at the merge): records only, no match, replay or score changes. (1) RO_THINK_RAW=1 (the Runner sets
# it for evaluation matches): each seat's metering proxy also logs its raw traffic, request bodies and whole responses
# (streams reassembled, thinking / reasoning blocks as given), credentials redacted, to think_raw_<seat>.jsonl.zst
# (core/launch.py; players/metering/think_proxy.py THINK_RAW_FILE); (2) the practice service's operation journal
# (core/practicelog.py, PRACTICE_JOURNAL in the service's own container, hash-chained; the backends copy it to
# world/practice_<seat>.jsonl); the in-seat sandbox's usage log also records a world's scene, resets and each step's
# short result summary.
# 0.5.35 (VIDEO25: match videos at 25 frames per second; numbered after #713's 0.5.32, #718's 0.5.33 and #720's 0.5.34
# at the merge): the spectators' video and so the StateLog the world records for it and for the live channel default to
# 25 frames a second (spectator.VIDEO_FPS; RO_VIDEO_FPS, else sport.toml [broadcast] fps, else 25; 10 before), e.g.
# every 2 control steps of a 20 ms sport, every 4 of a 10 ms one; a turn sport's held frame (the same state again) is
# drawn once and written as often as it is held. The draw after the match: RO_VIDEO_PROCS=0 is one render process per
# CPU of the world (all but one before), at most PROCS_MAX 16 (8 before) and as many as the container's memory (PROC_MEM
# 0.45 GiB, measured; the inactive page cache no longer counted as used) and pids (PROC_PIDS 12) hold. sport.toml
# [broadcast] render = {plane_grid, cull}: renderer options for the video that leave its picture as it is and draw it
# faster (HSL: the floor grid, 130 -> 81 ms a frame). No match, replay or score changes; only the video's frame count
# and its draw time.
# 0.5.34 (the rule for model-access outages; numbered after #714's
# 0.5.31, #713's 0.5.32 and #718's 0.5.33): the preparation give-back. The model access a seat lost
# in the preparation (its gateway log, core/metering/model_access.py: the judge's arithmetic, service-side causes,
# from t0 until the kick-off) is given back to that seat up to the Task's cap (TaskSpec integrity.tolerance.
# model_access_lost prep_giveback_max_s; absent or 0: off, the rule before): its own preparation deadline moves later
# by it, another seat's does not; the wall cap moves by the largest give-back. A seat whose own deadline passed while
# another is inside its give-back is out of time (its start 409 prepare_deadline_passed); the start window closes as
# before once nobody owes a start inside a deadline (at once when the last one starts). `deadlines` (status, start,
# wait, session) carry the seat's own prepare_left_s and prepare_given_back_s; `game time` shows given_back=; rows
# prep_giveback / prepare_expired; final.json prep_giveback. No match, replay or score changes.
# 0.5.33 (numbered after #714's 0.5.31 and #713's 0.5.32 at the
# merge): the team workspace (core/teamspace.py) is shared between teammates again in every review window, as in the
# preparation: when the world freezes for a review (realtime: a unit ended, e.g. a goal or half time; Service
# team_space_window) the copies are given back to the seats' user, writable, and the sync runs again (newer change
# wins, about 1 s); when the world resumes (team_space_resume, as at the kick-off) the sync stops at once (a copy
# under way is abandoned: the old file stays), every copy is read-only again (now top-down, the copy's root first)
# and a manifest row is written (/data/team_space.json `freezes`, `windows`; final.json team_space `windows`,
# `stops`); the match's end stops it for good. The sync thread stays in the world (the sim sidecar), the verifier
# mounts no team volume. No match, replay or score change.
# 0.5.32 (PR #704; numbered after #714's 0.5.31 at the
# merge): `game ready --unit N` (ready body `unit`): a review names the unit it is for and is taken only while that
# unit's review window is open; otherwise 409 review_wrong_unit (the open window's unit in the reply), counted
# (reviews_refused_unit, final.json review_counts refused_unit) and logged (a ready_refused row, reason unit). While a
# window is open `now` carries review_unit (the unit that just ended). A ready without unit goes to the open window as
# before (the instruction asks for --unit). Turn-based: reviews follow each action, a unit is refused (400). Before,
# a review sent after its window closed was filed under the next window (TGB-F02: point 15's text as point 16). No
# match, replay or score changes.
# 0.5.31 (a six-car race format's freeze; 0.5.26 on PR #649 and
# 0.5.27 on #694; renumbered after #693's 0.5.27-0.5.30): a format may declare its own tiebreaks, [formats.<f>]
# tiebreaks_order (core/outcome.py tiebreak_order; testkit tiebreaks_declared, /spec result.tiebreaks and the format's
# texts use it; the sport's one [tiebreaks] order stays every other format's: unchanged). Stage 4 of a grid format,
# sport.toml [fairness.grid] {formats, param, series}: grid formats are fair by lot (F1 / A2RL), so each seat's share of
# the points over series of races (race 1's grid by a seeded lot, every later one by the previous finish) is judged, the
# grid slot reported as information (testkit grid_series / grid_verdict). [observation.camera_lod] cull (a geom wholly
# outside a camera's view is not drawn: pixel-identical) and far_lod {distance_m, group} (a body's simplified look, a
# hidden geom group, drawn beyond that distance) in renderers/mujoco. No match, replay or score changes for a sport that
# declares none.
# 0.5.30 (numbered 0.5.25 on #663 and 0.5.27 on #687, renumbered after #686's 0.5.27,
# #688's 0.5.28 and #692's 0.5.29; the Engineer team format, one seat per robot): (1) the team channel reads from
# per-side and per-reader indexes (TEAMFIX's #581, never merged: O(log n + returned) instead of a scan of the log under
# the world lock; a 3v3 at x1 fell 230 s behind); (2) a frozen world's messages (preparation, reviews) follow the
# sport's wall-clock rule when declared ([team_channel] freeze_min_interval_s, freeze_max_messages per seat and freeze),
# outside the match's budget (before: one message per seat per freeze); (3) [team_channel] side_max_messages: a per-side
# budget shared by its seats (HSL Law 3: 12 000 per team); (4) the team workspace (core/teamspace.py, RO_TEAM_SPACE):
# each seat's own copy, synced with its teammates' by the world during the preparation, frozen (read-only, manifest in
# /data/team_space.json, final.json team_space) at the kick-off; nothing shared during the match. No match, replay or
# score changes.
# 0.5.29 (REVIEWWIN 11-04, numbered after #686's 0.5.27 and #688's 0.5.28): an ro-taskspec/1 file
# (the world's runtime TaskSpec, tools/generate.py taskspec) carries review.windows_s, the review windows by unit end
# reason (sport.toml [timing.review_windows]); read_ro reads them, so a unit that ends for half_time gets its own window
# (every sport that declares one: 600 s) as the instruction and the Task's TaskSpec state. Before, the
# world held the half-time review to timing.review_s (120 s / 300 s) and the seats' spec showed no
# review_timeout_by_reason_s. No other match, replay or score change.
# 0.5.28 (LIVEPROD 11-04, numbered after #686's 0.5.27): the StateLog for a live channel.
# Its header carries the spectator scene the video draws (`scene`: MJCF + assets inline up to 8 MiB, else digests),
# the [broadcast] camera at the video's size (`camera`) and the renderer, so a render host draws the live frames
# without the match's seed (a sport whose spectator scene is built from it) and without a replay
# (spectator.scene_from_header); each key is left out when it cannot be made. RCB_RENDER_VIDEO=live records the
# StateLog without the post-match video (every match can feed the channel; nothing is drawn after it). No match,
# replay, score or video changes.
# 0.5.27 (PLATFORM0527, 11-04, one platform PR before the sports freeze): main's 0.5.26
# (TEST1104) plus two branches that both called themselves 0.5.27, neither changing the other's code: (a) LOCALBATCH
# (PR #629: in-process play, core/local.py, realtime path) and (b) the unified core of the turn sports and x1 real
# time (d12ebdcc9: 0.5.26-u, 0.5.23-x1; core/local.py only on the turn
# path), plus the GPU kit library's bodies/sources.py (KIT_LIB; PRs #516 / #522). Opt-in: (a) local_every_s and a
# batch body; (b) [devworld] lend_world_cpus, [devworld.practice_player] toolkit / images_every, a turn sport's platform
# seats. On for every realtime sport, timing and records only: (b)'s no full GC in the world during a match, a drawn
# stream frame taken with its state in one lock section, frames passed out of band (JsonRaw), mid-match percentiles
# over the last samples; a practice world draws with the sport's render_procs / png_level. Their notes follow.
# (a) LOCALBATCH (11-03, first numbered 0.5.22 on its branch, renumbered after main's 0.5.26; the
# owner's approval: a coach seat whose several robots walk on the program's own walker, each needing a command every
# world step): in-process play (core/local.py) takes acts as the live service does: a player's batch body
# {"acts": [act, ...]} (core/acts.py batch_of: each act names its entity, one act per entity; an act its layer refuses,
# 400 / 409, refused alone as core 0.5.18's rule, the batch refused whole only when every act is; local.receive)
# queued together and taking effect at one boundary; and a realtime player's own in-process cadence, its
# `local_every_s` (game seconds, whole steps, at least 1; local.cadence), else the caller's `every`. Opt-in: a
# player's `every_s` stays core/client.py's live-loop wait (honouring it in process would change the cadence of every
# sport whose players declare one). Without local_every_s and with single acts local play is what it was
# (core/tests/test_actionqueue.py; core/tests/test_local_batch.py). No match, replay or score changes.
# (b) unified core:
# 0.5.26-u (a merge of two lines: ours kept, main's added): main 0.5.25
# (c21218810) merged with the local x1 core (X1RT 0.5.23 below: tasks 44 and 55) and the turn-based platform seat
# and practice player. Where both did one thing, ours: a realtime practice world draws the practising seat only
# (stream_seats) and also skips main's no_image_seats; an observation streams only for a seat with a stream. Main's
# 0.5.23-0.5.25 (realtime practice players, seat_levels, the spectators' live record, the complete video) added.
# Turn: TurnSeat (core/platform_seat.py), a turn status without the lock
# (core/turn.py), the practice player in turn sports and [devworld.practice_player] toolkit (tools/generate.py).
# 0.5.23-x1 (X1RT 11-03, tasks 44 and 55): real time at x1 for the G1 sports, on main's 0.5.21 (its
# stepped practice world's frame of k - L, keep_frames, is the one kept). (1) A stream observation whose frame of k - L
# is drawn takes it and composes its state in the same world-lock section (realtime.observe_stream): a right frame is
# no longer handed over a step late (a 4-robot duel's late observations 0.07-0.32 % -> 0). (2) A stream frame's
# base64 is made in the camera worker and passed out of band (pickle 5), written into the reply as it is
# (http.JsonRaw). (3) serve.py pins the host threads (pin_host_threads, 0.5.5); no drawing process on the world's
# physical core (RO_WORLD_CORE). (4) No automatic full garbage collection in the world process during a match
# (RO_WORLD_GC = young; final.json integrity.gc): one took 18-84 ms holding the GIL. (5) The development-world gate's
# file write precedes the run's time anchor (a 70 ms write was lag). (6) A realtime practice world writes one last
# final.json with the whole timing; after the end every final.json has the last step's percentiles. (7) A practice
# world draws with the sport's [observation] render_procs and png_level. (8) [devworld.practice_player] images_every:
# the practice player's images only at those steps. (9) While the world steps, final.json's percentiles are over each
# list's last MID_LAST (6000) samples (percentiles_of_last; maxima and counts: whole match; the graded final.json:
# whole match) and a frame stream's ready_steps percentiles come from its histogram: the reporter's 30 s refresh grew
# with the match (a 9-robot duel: 104 ms world stalls at step 90 000). (10) The world's vCPUs lent to the practice
# services in the preparation (core/lend.py; sport.toml [devworld] lend_world_cpus): a seat's practice service holds
# its pool plus a share of the world's whole cores (RCB_PRACTICE_CPUS_<seat>, tools/pool_alloc.py); before the world
# first runs it asks every one back (POST /lend/return: the service pins its whole process tree to the seat's own
# vCPUs and checks each task), records the replies (final.json integrity.lend) and a share not given back within
# lend.RETURN_S is a technical failure. Only platform code runs in a practice container; a seat's own container never
# holds a world vCPU. (11) A realtime practice world draws the every-step frames of the practising seat only
# (stream_seats; the other side's, which nobody drives, were drawn every step for nobody). (12) A stepped practice
# world stamps its kept frame with that frame's step (k - L, available at k: the match's stamps; 0.5.21 said k).
# With task 43's PNG by ISA-L's deflate (observe.png; zlib when the sim image has no isal). No match, replay or score changes.
# 0.5.26 (TEST1104, 11-04): the series video's render processes stay within the world's pids
# limit (256): llvmpipe's threads per process LP_NUM_THREADS = CPUs / processes (its default, one per visible CPU,
# times 8 processes ran the container out of tasks: "No ffmpeg exe could be found", broken pipes), one libx264 thread
# per process, ffmpeg found once (IMAGEIO_FFMPEG_EXE) before the processes start, the processes capped by pids.max
# (spectator._pids_procs). A match the platform ends between two frames (a stop, a check's end) is drawn to its own
# last step (StateLog records the service's forced end frame; the replay path adds it), and the check compares with
# that step (a recording without the forced frame: within one frame interval). Design correction: only
# the NEXT match needs the video, so the post-match window opens at the whistle again (its time runs from the end, as
# before 0.5.25; no `pending` request) while the world draws the video; final.json `video_ready` (epoch) replaces
# `post_match_opened`; the backend keeps the world, never the seats, until the video is ready. No match, replay or
# score changes.
# 0.5.25 (the broadcast video is the platform's output, so it is always complete): a
# video is every frame of the whole match at the set rate, the joined file checked against the match before it is kept
# (its frame count, the first and last step, no gap; video.json `complete`, `sha256`), or no video at all: the start
# of a match (`partial`) and a lower frame rate (`stride`) are gone. RO_VIDEO_COMPLETE=1 (a persistent series, set by
# the Runner): no budget of its own; up to RO_VIDEO_ATTEMPTS attempts within RCB_VIDEO_TIMEOUT_S each (half the render
# processes after one failed); final.json `video_state` pending -> drawing -> ready | failed and `post_match_opened`;
# the post-match window opens only then (its time starts then; until then each reply's `post_match` is
# {"pending": "video", "notice"} with no text, and `game` says so on stderr). No match, replay or score changes.
# 0.5.24 (a persistent series shows each seat a broadcast video of its
# previous match, never the other seat's commands): the spectators' video (core/spectator.py) records its frames live
# when it is on (StateLog: the spectator state every video frame, ~0.3 ms a frame, /data/spectator_states.pkl) and
# draws them after the match without a second replay (a long match's replay alone took most of the post-match window),
# in RO_VIDEO_PROCS spawned processes (0: the world's CPUs but one, at most 8), at RO_VIDEO_FPS / RO_VIDEO_SIZE, within
# its budget RCB_VIDEO_TIMEOUT_S (planned after the first frames; every n-th frame when all would not fit; video.json
# says what was drawn and why not); without a complete live record it replays as before. A sport's
# Match.spectator_state() is also drawn on the match scene of a sport without a spectator scene. No match, replay or
# score changes. LEAKAUDIT (11-04): the seats' replay worlds of 0.5.19 are gone (core/replayworld.py, the practice
# service's /replay/new and /replay/*, `game replay`, ro_practice.replay()): /replay/new took a seat-written recording
# and its truth bypassed the task's truth switch; the video has no fallback camera (no [broadcast] camera: no video,
# never a seat's own view). (0.5.22: another branch.)
# 0.5.23 (numbered after #629's 0.5.22): realtime practice worlds take
# every practice opponent. The practice player (and its variants) plays a realtime world: its program in its own
# container as in the synchronous worlds, its seat driven through the world's own seat routes on the wall clock
# (core/practice.py RTPracticePlayer: it decides at its `every` cadence when nothing of its is in flight, its thinking
# time passes in the world, its acts take effect by the seat's rule e = r + L at its own level; its seat's API is not
# the practising seat's; its counts in GET /worlds). The realtime service takes per-seat action levels
# (RealtimeService seat_levels: a Lane per other level with its own layer, L, K, limits, /spec and queue; the first
# queue no longer ticks a lane's seats; ActionQueue platform=False for a lane's queue), so a practice player at another
# level than the task's (mixed levels) plays too. Opponent self plays a realtime world: every seat is yours, each
# seat's API, plus POST /rt/<id>/act {"acts": {SEAT: [...]}}, POST /rt/<id>/start, GET /rt/<id>/status. GET / and
# the practice README say so. Without seat_levels (every match, a realtime world against none) the code path is the
# one before; synchronous worlds unchanged. A practice player that reads no images declares [devworld.practice_player]
# realtime_images = false (RTVAL 11-04; realtime_images_scene: the /new scene values of a mode that does): in a realtime
# world its seat gets the state only (RealtimeService no_image_seats: no render worker, no every-step frames, no reply
# images). tools/practice_check.py --realtime (core.practice --rt-check) takes the compose's memory and pids limits,
# --cpuset and --observe. GET / states the service's memory (its cgroup limit) and what a realtime world with cameras
# keeps in it. No match, replay or score changes.
# 0.5.21 (PCAM 11-03): a synchronous practice world draws the every-step camera as the match does:
# with the task's camera model "stream" a sport that draws its own images learns it (Match.camera_model = "stream":
# one frame of its cameras side by side, the match's image size), and an observation at step k shows the frame of step
# k - L (L: the declared latency), the frame the match delivers at its available step k (core/practice.py
# keep_frames, camera_job); before, it drew the request model's frames (another size) of the step itself
# 0.5.20: a per-sport request size limit. sport.toml [limits]
# request_max_kib = N (a whole number of KiB from 64 to 1024) with `measured` (where the measurement is: the x1 latency
# with the largest request, the post-match replay memory of the longest match); undeclared: 64 KiB, every sport's
# limit before. core/spec.request_max_kib reads it; the match service (core/http.py, Service.request_max) and the
# practice service (core/practice.py, Worlds.body_max) apply it, their refusals and the practice usage state it, /spec
# request_limits.body_max_kib states it (every seat, the turn protocol too), and a sport that declares one gets an
# instruction line; the generator and tools/check stage 1 refuse a bad declaration. No match, replay or score changes.
# 0.5.19 (numbered after 0.5.18; a persistent series shows each seat its previous match): replay
# worlds (core/replayworld.py): the previous match's recording (the episode's replayed rows, the header naming the world
# seed it played, never a hidden seed) rebuilt and played back step by step, as core.episode.replay drives it: seek to
# any time (backwards = from the start), step, the cameras of the seat it played (the match's observation path), a
# spectator still, the full recorded state. No program of either side runs and no act is taken: a recording, never an
# opponent. Served by the practice service (POST /replay/new with the file as the body, at most 512 MiB, then
# /replay/<op>; counts as an open world; ground truth in every task, the match being over) and by the sandbox
# (ro_practice.replay()); `game replay open|seek|step|observe|view|truth|info|close`. No match, replay or score changes.
# 0.5.18: an act batch's act that the action layer refuses (400: a bad value,
# e.g. a joint target out of the schema's range; 409: a robot that cannot act now) is refused alone, its result carries
# the error (code invalid / refused), the batch's other acts take effect; only a batch whose every act is refused is
# refused as a whole (as before). Before, one out-of-range value refused the whole batch (a model match: 1435 refused
# acts, the seat's three robots without new commands for 64.5 s). (Numbered 0.5.18
# after integration batch 2.)
# 0.5.17 (numbered after 0.5.16 in integration batch 2;
# practice players as strong as we can make them): a sport's practice player container may serve more practice players, each its own practice opponent: sport.toml
# [devworld.practice_player.variants.<name>] (player, level, every, begin_timeout_s; core/practice.py
# practice_player_decl(decl, name), practice_player_names); /begin names the variant (core/practice_player.py,
# practice_player_server.py PRACTICE_PLAYER_CLASSES), /end closes a player that has close(), a /begin that fails refuses
# the practice world with its reason (409). No match, replay or score changes.
# 0.5.16 (REPLAYOOM 11-02; after integration batch 1's 0.5.13-0.5.15, main 9aa96137b): the
# fresh-process replay streams the episode. core/episode.EpisodeRows reads the replayed rows (header, cmd,
# resume, forfeit, retire, end) one line at a time and skips the diagnostic rows from their first bytes unparsed;
# replay() walks them twice (the end and the order of the steps, then each row at its step) and folds commands_sha
# and the reaction report in as it goes, holding no row. read_rows had held the file's text, its lines and every row:
# about 5.6 x the file (a 2.05 GB SSL episode of 248k steps and a 1.42 GB one of 200k were killed at the world's
# 8 GiB). The live Episode keeps the digest, the count
# and the reaction report's four fields of each command row (ReactionLog, 32 bytes) instead of every command row;
# the spectator video replays the same way. Files whose steps go back (never written by the service) are replayed
# from memory as before. Every replay, digest and report is unchanged (core/tests/test_replay_stream.py: the old
# replay against the new; every sport's golden replay).
# 0.5.15 (SPECLEAK 11-02): /spec `cameras` (service.spec_cameras) never carries a live world
# pose: a camera with a `mount` (declared by the sport: it moves with a body) shows none, any other the pose of the
# core's first read of it and none once it has moved (the Service reads every seat's cameras when it builds the
# match, step 0). Before, every /spec read called Match.cameras(), so a robot-mounted camera gave the robot's true pose
# during play, also where the sport's observation withholds it. No match, replay or score changes. (Numbered 0.5.15
# in the 11-02 integration: #547 took 0.5.13, #549 0.5.14.)
# 0.5.14 (DRONESCORE 11-02): the real-time `status` reply carries `deadlines` (prepare_left_s,
# review_left_s, match_left_s, wall_cap_left_s), as the turn protocol's status and the frozen start / wait replies
# already did: the instruction says "`game status` shows the current phase and the time left in it", and on 11-01
# three real-time seats each looked there in vain (exprun 11-01). core/practice.compare_shapes sets the
# key aside (a practice world has no phase clock). The seat's `game time` (core/game.py): one `status`
# request, one line: the phase, the time left in it, the other clocks that count (`phase=prepare left=1442s
# wall_cap_left=29180s`); the turn protocol's deadlines gain `review_left_s` (the window of the review due). No match,
# replay or score changes. (Numbered 0.5.14 in the 11-02 integration: #547 took 0.5.13.)
# 0.5.13: a platform seat sized per level. sport.toml [platform_seat]
# level_cpus = {"L" = N} gives a level its own measured size (core/platform_seat.cpus_for(..., level)): MatchConfig.
# platform_seat.cpus is the match's level's (the episode header records it); a task is sized for the largest of the
# levels its format names, a run of another level (a held-out opponent) sizes its own. A real-time platform seat that
# the deployment pins (RO_PLATFORM_CPUS) to fewer CPUs than its match needs refuses to start, unless
# RO_PLATFORM_UNDERSIZE=allow (a measurement; integrity.platform_seat.<side>.undersized). No match, replay or score
# changes for a sport without level_cpus.
# 0.5.12: core/parity.py GATE = "warn" (was "warn_until 2026-11-01", which
# turned the t_parity rows into failures today): declared privileged information is an allowed difficulty lever for
# L1-L3, the gate stays at warning until the v0.1 freeze; an action-timing advantage still fails at once. No match,
# replay or score changes. (Numbered 0.5.12 in the 11-01 night integration: #523 took 0.5.11.)
# 0.5.11 (LATEACT 11-01). check_body and check_action check a list of plain numbers in one pass (C:
# set(map(type)), map(math.isfinite), max(map(abs))) instead of a Python call per number; anything else (a refusal, a
# bool, a NumPy scalar, a nested list at the depth limit) takes the item-by-item walk of 0.5.10, so every body is
# accepted or refused with the same text as before (core/tests/test_batch_check.py: 30 000 random bodies against
# 0.5.10's code). A 50-row joint-target batch of three robots (3 450 numbers) spent ~1 ms of the world process's GIL
# here. The world, the records and the replays are unchanged.
# 0.5.10 (#485 / #500, BMX1's 0.5.5 commits 95abb0885 / b714549b9, which
# main's 0.5.5 did not carry; integration round 2 11-01, after 0.5.9). The world thread on its own CPU (RO_WORLD_CPU =
# "first" or a CPU number of the world's container; sport.toml [observation] world_cpu = true): the realtime loop pins
# its thread there (core/workers.pin_world_thread, already in main since 0.5.6) and every worker process without its
# own RO_<KIND>_<SEAT>_CPUS leaves that CPU free; final.json integrity.world_cpu. And an ro-taskspec/1 file may carry
# the eo-taskspec/1 sensors group (a task whose cameras differ from its sport's: one track's every-step camera and
# latency). The world, the records and the replays are unchanged.
# 0.5.9 (CFGALIGN seats-16, #503 / #505, after #513's 0.5.8; integration round 2 11-01). Seats
# (seat size option B): every player seat and the platform seat 16 vCPU = one L3 domain of the machine
# (core/machine.py L3_DOMAINS x VCPU_PER_L3_DOMAIN); core/platform_seat.py TRACK_CPUS 16 / 16; machine.fits; declared
# minimum seat (min_seat_vcpu: Athlete 4, Engineer 8). The platform seat gets a whole L3 domain of its own (allocator
# RCB_PLATFORM_CPUS, RO_PLATFORM_CPUS names it); each GPU seat its own MIG instance (tools/pool_alloc.py). No replay
# differs.
# 0.5.8 (TKHANG 11-01; after main's 0.5.7): core/testkit.py time limits and seed spread. (1) Each generic test
# runs within a limit
# (sport.toml [check] test_timeout_s / $RO_TEST_TIMEOUT_S, else what is left of the run's budget $RO_TESTKIT_BUDGET_S =
# tools/check's stage limit): a test past it fails with its traceback (faulthandler), the next one runs; a test stuck
# in C ends the process (faulthandler.dump_traceback_later); res.json is written after every test. (2) no_draw and
# mirror_symmetry play test_seeds() seeds per combination (realtime 1, turn 4, [check] test_seeds), going round seeds
# 1-4: one realtime sport's stage 2 was 80 + 16 full camera matches (~35 h, past its 10 h stage limit) and its
# container, with tools/check gone, ran on for 22 h (another's for 36 h). The two limits are declared in
# core/taskspec.py ENV (RO_TESTKIT_BUDGET_S, RO_TEST_TIMEOUT_S). No match, replay or score changes.
# 0.5.7 ("one machine cap for every sport"; after #493's 0.5.6, which follows
# #482's 0.5.5): core/machine.py, the one place for the official match machine: one match per MACHINE_VCPU (48, a
# g4-standard-48) = the player seats + the world container (WORLD_VCPU 12 for every sport, split physics + referee 2 /
# rendering 8 / plan workers 2: PLAN_VCPU_PER_SEAT 1 per Athlete seat, a task without plan workers gives them to
# rendering) + the platform seat (a player seat's size) + SYSTEM_VCPU 2. The generator sizes the world's container
# from it (sport.toml sim_cpus / plan_cpus are refused) and records the parts in the TaskSpec's `machine`; the world's
# own behaviour is unchanged (no replay differs).
# 0.5.6 (two framework rules; after #482 / #483's 0.5.5, whose
# core/workers.py CPU helpers and RO_WORLD_CPU / RO_HOST_CPUS / RO_CPUS_ALL / RO_PLATFORM_CPUS declarations it carries
# verbatim). (1) Platform seats (core/platform_seat.py): a platform opponent (the official scripted levels L1-L3, any
# platform-side opponent) plays as a player seat: its program in a process of its own on CPUs of its own
# (RO_PLATFORM_CPUS "last:N", N the seat budget of the task's track: Athlete 4, Engineer 8; the generator adds them to
# the world's container and the world's other threads and processes leave them, core/workers.leave_platform_cpus), its
# observation through Match.platform_observe(side, k) after every step (the seat's latency: the plugin's channel), its
# commands received like a seat's acts (r = the step the world is at when the reply arrives, under the lock; in
# effect at r + L: acts.ActionQueue.platform_receive), applied through Match.apply(side, low), recorded and replayed
# (the replay never runs the program); without a wall clock (core/local.py, goldens) each reply is waited for and
# received at its observation's step. Declared by sport.toml [platform_seat]; MatchConfig.platform_seat (in the episode
# header); final.json integrity.platform_seat (observations, replies, program time, receipt steps, backlog, CPUs).
# (2) Plan workers: the Athlete track's platform skill planning (Sport.worker_call(obj, "plan", job)) runs
# in dedicated per-seat plan workers: RO_PLAN_WORKERS per seat (Service.plan_call: the first free one), pinned to the
# seat's own RO_PLAN_CPUS CPUs (core/workers.plan_cpus: the same N for every seat, below a platform seat's, exclusive:
# no render worker, world thread or other seat there); a plan back after r + L is a late act (plan_miss), its lowered
# command recorded as before (replays unchanged); sport.toml plan_workers (0: no planner; the Engineer track none),
# N = core/machine.py PLAN_VCPU_PER_SEAT inside the world's cap (tools/generate.py sim_cpus); final.json
# integrity.plan_workers
# 0.5.5 (BMX1 10-30): a sport that draws its own images (Match.camera_job) streams too: its
# Match gets camera_model = "stream" before its first camera job (its job then holds the current step's frame only),
# the extra camera workers are the sport's own render kind, and a stream observation carries the job's metadata.
# 0.5.4 (the every-step camera; core/stream.py): a task whose cameras are delivered
# every step (TaskSpec sensors.delivery = every_step; sport.toml [observation] camera_model = "stream") takes a frame
# of every seat at every control step (a job snapshot under the lock), draws it in the background in K camera workers
# (RO_CAMERA_WORKERS), and an observation returns at once the frame of step k - L (a frame still being drawn: the
# reply waits for it, a render miss; no frame of an earlier unit); final.json integrity.camera_stream (per seat: frames
# taken / drawn / dropped, ready_steps, miss_fraction) and observe_wall_s. The camera-only simplification
# [observation.camera_lod] (replacement meshes, floor-plane render grid, MSAA) for the players' images only; the PNG
# level (RO_PNG_LEVEL). The world, its steps, the records and the replay are unchanged.
# 0.5.3 ("the command-line tool must become fast"): the seat's `game` command
# costs the interpreter's start plus ~3 ms (official CPU tier: p50 ~13-14 ms, was ~95-100 ms in a seat image and ~0.3 s
# with the client modules on a shared file system): core/game.py imports only os and sys, sends the match calls over a
# plain socket with the C parts of json and hands everything else (a bare 429, a failed or dropped connection, a proxy)
# to ro_client.Seat with the same body and request_id; tools/generate.py ships it as ro_game, compiled in the image,
# behind a `python3 -S` launcher (core/taskspec.seat_defaults: the seat settings' defaults it reads without importing
# the TaskSpec reader). Same commands, output, exit status, identity headers and review rule (core/tests/
# test_game_fast.py: golden text of 0.5.0); the world, the records and the replays are unchanged
# 0.5.2 (match rules 10-28 / 10-30): (1) draws by fixture: a Run's fixture may
# allow a draw (eo-fixture/1 `draws`, the environment RO_DRAWS, a fixture-kind variable: a football round-robin
# fixture); for a sport that declares a draw point (sport.toml [tiebreaks] draw_after, e.g. "goals") the Host sets
# MatchConfig.draws to it (outcome.with_draws; a fixture allowing a draw for a sport without one is refused), the world
# does not play the later tiebreaks (no shoot-out) and a match level after it ends as a draw (core/outcome.py: winner
# None, decided_by "draw", Outcome.draw; final.json side_outcome "drew", result ranks 1 for both sides; grading counts
# it complete, reward `draw` 1); /spec `result` says whether this match may end in a draw; every other fixture of the
# same Task is decided as before (a playoff, an open board: the shoot-out); the episode header carries cfg.draws, so a
# replay decides the same; testkit t_draws. (2) review windows by unit end reason: eo-taskspec/1 review.windows_s
# {reason: seconds} (e.g. half_time 600) over review.window_s for a unit that ends for that Phase.reason (/spec
# ready.review_timeout_by_reason_s); a Task without it is unchanged
# 0.5.1 (offline replay in the world's float mode, REPLAYDIV 10-29; core/floatmode.py): the
# episode header records the world's float mode ("numeric": {float_mode, env}: NPY_DISABLE_CPU_FEATURES,
# OPENBLAS_CORETYPE, MKL_CBWR); episode.replay refuses another one (ValueError, float_check=False to skip), and
# `python -m core.episode` / `python -m core.spectator` restart themselves under the recorded settings (an episode of an
# earlier core: the Run's fingerprint.json next to its directory; --float-mode portable | native | ignore forces);
# replay_check.json has "numeric". A portable match replayed natively on an AVX-512 host had diverged at step 2.
# 0.5.0 (no reaction delay, decided 10-28): an act takes effect at e = r + L (r: the control
# step at which the service admits it, L: the action layer's planning budget, 0 on the joint layer); the declared
# reaction delay D (sport.toml [timing] reaction_delay_steps, eo-taskspec/1 action.reaction_delay_steps; core 0.2.18,
# e = r + D + L since 0.4.0) is removed and refused (core/spec.check_removed, core/taskspec.read_eo): a program's own
# compute and transport time is the program's business, the world does not wait. K = L + 1 in flight per robot by
# default; an act whose layer plans nothing is queued under the admission's lock, so at L = 0 it takes effect at the
# next boundary, never late; a platform side's commands follow the same rule: received at r (the
# boundary where Match.platform_commands hands them over), in effect at r + L; its planner's time is its program
# latency (final.json reaction.platform: effect - decision step), never a plan miss (plan_miss_fraction counts the
# seats' acts only; the Judge likewise) (core/parity.py; an episode header recorded with D keeps D + L for its
# replay); /spec timing and action carry no reaction_delay_steps; act replies no
# seen_step; final.json `reaction`: on_time (was within_d) and program_latency_steps (effect - seen, was delay_steps),
# a diagnostic; acts.ActionQueue(layer, *, delay, ..., plan) is keyword-only (no react); in-process screening can
# simulate a program's latency (tools/screen/play.py --program-latency / --program-latency-dist, off by default)
# 0.4.9 (post-match step, decided 10-24): with the TaskSpec option final_program = post_match (the
# new default) every reply that carries a seat's state after the final whistle has `post_match`: the TaskSpec's request
# (deliverables.post_match: text, file, window_s, token_budget), the window left (left_s) and affects_result false;
# nothing during the match, no change to the timing, the effect steps, the records or the result; the `game` command
# writes the request to stderr before the JSON
# 0.4.8 (replace a program, 10-24): `game program start | restart | stop | status` (core/game.py;
# ro_client.program_*): a program starts in a session of its own (setsid), a restart stops the running program's
# process group (TERM, KILL after a grace; never the caller or its parents: `pkill -f` had killed the agent's own
# shell three times on 10-23) and starts the new one; every start is a launch row in the seat
# (/app/output/.ro_program/launches.jsonl) and the program's acts carry {"program", "launch"} in X-RO-Proc, so the
# deploy rows name the launch (core/deploys.py); new seat variables RO_PROGRAM_NAME / RO_PROGRAM_LAUNCH
# 0.4.7 (platform parity, "the opponent and the player get the same latency and information"; core/parity.py): a platform
# side plays under the seat's timing and information: MatchConfig.timing carries the seat's D, L, camera and state
# latency (the Host sets it before it builds a match with a platform side; a replay reads it from the header);
# parity.PlatformLink (a side inside Match.step: sense() at the seat's latency, submit()/due() at k + D + L) and
# Match.platform_commands' decided_step / info_steps (acts.ActionQueue holds such a command until decided + D + L, like
# a seat's act, and strips the fields before Match.apply); Match.platform_report; final.json integrity.platform_parity
# (measured delay and observation age by channel, the differences, undeclared ones); sport.toml [[asymmetry]] declares
# the exceptions (tools/check stage 1), printed in the instruction, RULES.md and /spec slots opponents[].parity;
# core/testkit t_parity (stage 2; tools/parity_check.py for many sports)
# 0.4.6 (2026-10-24 void on a parallel file system): a model meter that cannot be read or is
# invalid counts only if it stays so for metering/think_clock.READ_RETRY_S (1 s); one failed read of the file the proxy
# is replacing no longer ends the match as technical_error; the error names why (e.g. FileNotFoundError, unparsable)
# 0.4.5 (act latency, 10-23): ro_client Seat.act(cmd, wait=False) sends an act from the Seat's
# sender threads and returns a Future of its reply at once (the same request id and at-most-once rule), so a program
# can keep up to in_flight_per_robot acts in flight and act at every control step; Seat's MIN_GAP_S pacing is
# thread-safe; /spec arbitration and the realtime instruction say that an act's reply comes after its effect (up to
# D + L + 1 control steps) and how to act every step; an act stops counting against in_flight_per_robot at the
# boundary where it takes effect (it was when its request thread woke after it: a program sending one act per step
# could meet 429 in_flight right after a boundary); no change to the timing, the effect steps or the records
# 0.4.4 (seed leak audit 10-23): a hidden-seed match's world plays the keyed world seed
# seeds.world_seed(sport, seed, salt) (2^62 + 62 bits of a salted sha256), never the six-digit seed, which the public
# world code inverts from what a seat sees early; the episode header names the scheme (seed_hidden.world), the replay
# rebuilds it, scrub() hides it too; development seeds, practice and golden replays unchanged
# 0.4.3 (spec1021b, decided 10-21): the persistent disk's soft cap: /spec continuity gives
# carried, disk_cap, warn_at; GET status of a persistent match gives disk {cap_bytes, warn_at, counts} and `game
# status` counts the carried state's use (client.disk_use: the snapshot's include / exclude / skip paths) and shows
# used_bytes, cap_bytes, warn (80 %), over and a note (the home from the passwd entry, as the backend finds it);
# taskspec.fixture keeps RO_CONTINUITY's disk and paths
# 0.4.2 (spec1021b): practice shows public content only (decided 10-21): the practice help and
# the sandbox's refusal no longer offer the official opponents as black boxes of the practice service
# 0.4.1 (impl/sports-rt): planning never on the world thread: sport.toml [timing]
# layer_delay_steps (the planning budget L when the TaskSpec declares none; the practice worlds keep it too), the
# action layer's lead_steps (D + L, set by the queue: plan for the effect step), Match.platform_commands (a platform
# side's commands from its own planner, recorded and replayed; waited for only without a wall clock; late ones count
# as plan misses in final.json integrity: platform_commands, platform_late; core 0.5.0: no longer plan misses)
# 0.4.0 (impl/core): core/taskspec.py is the one reader of the task
# and of the process environment (tools/ci/check-core-env.py; the allowed environment overrides are recorded; the
# slowdown has one path, TaskSpec -> MatchConfig; eo-taskspec/1 files are read too; the fixture's binding:
# taskspec.fixture); the seat ships ro_taskspec.py next to ro_client.py. Also in 0.4.0: acts.ActionQueue (core/local.py
# applies through it); e = r + D + L from the server's receipt, K = D + L + 1 in flight per robot, 409 on the same
# effect step; reviews auto-resume (missing: diagnostics), resign, harness exit is an event, no-show at the deadline,
# the wall cap voids (SIGUSR1 sessions ended / SIGUSR2 + RO_ABORT_FILE platform stop); /spec slots with the
# fixture's pseudonyms, game rules; the plugin interface eo-world/1 (MatchConfig robots / platform / track,
# Match.result() + final.json result, referee events, Match.failsafe, PluginFault for the plugin's own exceptions);
# the world thread only steps (final.json from a reporter thread, the episode file open, the commands digest kept as
# rows arrive), final.json integrity (world lag, late steps, plan / render misses, observation age, the world
# thread's costs, slow_step rows), observations delivered at the declared camera latency (frames, delivered_step)
# 0.3.0 (fw-v1, the framework refactor): core/taskspec.py, the one place
# the core reads a task's options from (taskspec.json + the legacy environment; runtime overrides recorded); one action
# pipeline core/acts.py (request ids: a resent act takes effect at most once; batches {"acts": [...]} at one boundary;
# admission per (seat, entity); acts.Scheduler; HTTP limits derived from the robots and the control period, /spec
# limits); the start barrier t0 (POST /<seat>/session, core/phases.py: the phase rules moved there) and final.json
# schema ro-final/1 (taskspec, t0, limits, seat_status, side_outcome, failure_hint); core/sources.py (review.source
# shell | seat; core names no harness: RO_AGENT_SHELLS from players/adapters.toml); every episode row has src and trust;
# the verifier writes verdict.json (+ reward flags failure_agent / _infrastructure / _external, void, t0_barrier);
# no on-board controller rows
# 0.2.39 (pilot-pkg1): a model seat's review only from the agent's own shell (RO_READY_FROM_SHELL)
# 0.2.38 (pilot-evalunit, on top of pilot-1018, not on main): the evaluation unit. Ready
# barriers: the preparation window (PREPARE_TIMEOUT_S, else START_TIMEOUT_S) always counts from the service start, the
# review window from the freeze, no seat's start / ready moves either (status / wait `review_left_s`); one action
# interface: /spec `arbitration`, deploys[] rows and act_received / effect rows name the `actor` (agent | program |
# program_raw | onboard), final.json control_sources; a diagnostic match_start row (tools/snapshot_watch.py freezes the
# controllers at the match start and end); the development access window devworld_access = throughout (default) |
# preparation | preparation_review (Service.devgate -> core/practice.py)
# 0.2.37 (pilot-1018, local integration branch, not on main): the practice service core/practice.py
# (D1; the observation path shared through service.Views), ready / start return at once with PREPARE_TIMEOUT_S /
# MATCH_TIMEOUT_S two-phase timing (D2), final.json deploys[] (D3, core/deploys.py); 0.2.36 is taken by #223
# 0.2.35: core/client.py retries a connection that drops before its reply (http.client.
# RemoteDisconnected, ConnectionResetError, BrokenPipeError raised while reading the reply, which urllib does not wrap),
# except act / say, which return http_status -1 instead of being sent twice (0.2.34 is taken by unmerged branches)
# 0.2.33: model-API validity (api_errors.py): recovered transient errors are only recorded
# (final.json api_retries / api_wait_s / api_failure_reason per seat, reward <seat>_api_retries / _api_wait_s); a seat's
# API fails the trial on an unrecovered error, or above the sanity cap (> 50 transient errors, or >= 60 s and > 20% of
# its model session lost to errors); before, > 5 transient errors did (0.2.30-0.2.32 are taken by unmerged branches)
# 0.2.29: the replay video's frame rate from sport.toml [broadcast] fps (default 10) and
# event frames (Match.spectator_frames(), drawn before a step's regular frame; core/spectator.py), spectators only
# 0.2.28: a sport's own spectator scene for the replay video (Sport.spectator_scene(cfg) with
# Match.spectator_state(); core/spectator.py), never the players' images (0.2.27 is skipped: an unmerged branch uses it)
# 0.2.26: after the end, observe / act answer 409 with the final state and draw nothing (realtime and
# turn); after finalization a late draw returns no images and a late failure is only logged, never an error
# 0.2.25: diagnostic records (information only, never replayed, in no hash; core/diaglog.py):
# observe rows carry k and view_steps (both protocols), act_received k / act_id / obs_id_last / seen, new rows effect,
# act_dropped, event (what Match.step() returns) and team_delivered; core/local.py writes the same; the post-match
# diagnosis python -m core.diagnose PLUGIN RUN_DIR (core/diagnose.py: load() -> rep with a replayed world(), the
# sport's diagnose.py). 0.2.24 is skipped (an unmerged branch uses it)
# 0.2.23: the reaction report (report only): final.json `reaction` per seat, acts within the
# declared reaction delay D (count, share) and the actual delay (median, p90, max); act rows log `seen`, the replay
# recomputes it (core/episode.reaction_report)
# 0.2.22: a seat's metering proxy holds no other seat's credentials (launch.seat_env), a ChatGPT-subscription seat no task-wide key
# 0.2.21: built-in players may talk on the team channel (message(view); core/client.py, core/local.py);
# a preview format ([formats.<f>] preview = true) is never an official configuration
# 0.2.20: the team channel is read with a read mark (seq, team_since, POST /team), never consumed
# 0.2.19: once frozen (hidden seeds registered) only a registered hidden seed is official, over the sport's own rule; 0.2.18: a declared reaction delay
PROTOCOLS = {"realtime": "eai-standard-realtime/1.0", "turn": "eai-standard-turn/1.0"}
