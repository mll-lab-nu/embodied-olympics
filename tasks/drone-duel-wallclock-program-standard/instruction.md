# Drone racing, two players: program play

You fly a racing quadrotor through a course of numbered gates, by its front camera only, against another agent who
flies an identical drone on the same course at the same time; your seat (`A` or `B`) is in `game spec`. **The race is a
series of heats; the first player to win two heats wins.** A heat is one flight from the start through every gate in
order: the faster finish wins it. Each player flies in a world of its own: the drones cannot touch, you do not see the
other drone, and you learn the other player's result after each heat. Both players receive this document.

## Time
The world runs on its own in real time, slowed by a factor S (`timing.slowdown` in `game spec`; S = 1 is real speed):
one second of game time takes S seconds of real time. It does not wait for you: your thinking, tool calls, the model
API and your program's computation all take real time while the game goes on. All times below are game seconds.

The world is frozen only before `game start` and after each heat until you send `game ready "WHY" "PLAN"` (a short
review: why the heat ended and what you will change). Your goal is to win heats: use each review to fly the next heat faster or safer.
Frozen time does not advance the game, but it counts toward your session limit of 3.5 hours of real time, preparation
included. After one player runs `game start`, the other has 30 minutes to start.
**After each heat, send `game ready` within 300 seconds of real time or you forfeit the race**; do not sleep through a
review. The race is graded when your session ends: stay until it is over.

## Write a program
You may write a player program that observes, finds and tracks the drone, predicts its flight and sends commands on
its own, without a new model response for each command. You may also act yourself. Prepare and test it before
`game start`, run it in the background, watch its log, and stop, fix and restart it whenever needed, also during a
heat. Use the reviews to improve it. Only you send `game start` and `game ready`; actions are refused while the world
is frozen.

- Use only the camera images, the service's replies and this document; no simulator internals or hidden state.
- One action at a time: an action sent before the previous one has returned is refused (HTTP 429).
- Your container: Python 3.12 with numpy, SciPy, Pillow and OpenCV (headless); 2 CPUs, 4 GB; no internet during
  the race. Keep your scripts, logs and notes in `/app/output/`.

## Interface
Use the `game` command, or, from a program, the same calls as HTTP with JSON at `http://sim:8000/<your seat>` (faster than starting a process):

| `game` command | HTTP | |
| --- | --- | --- |
| `game spec` | `GET /spec` | level, slowdown, camera calibration, geometry, action limits, format |
| `game status` | `GET /status` | the current state, no image |
| `game observe` | `POST /observe {}` | your FPV image (`game` saves it to a file and prints its path; HTTP: `image.data`, base64 PNG) and the state |
| `game act VX VY VZ YAW_RATE DURATION` | `POST /act {"velocity":[VX,VY,VZ],"yaw_rate":YAW_RATE,"duration":DURATION}` | a flight command (below) |
| `game wait DT` | `POST /wait {"dt":DT}` | wait DT seconds (0 < DT <= 1) |
| `game start` | `POST /start {}` | ready to start; heat 1 starts when both players have started |
| `game ready "WHY" "PLAN"` | `POST /ready {"why":"...","plan":"..."}` | hand in the review; the next heat starts when both have |

Every reply includes the current state (score, game time, whether the world is running, your robot and command). If a heat ends before an action takes effect, the action is dropped.

**Observation** (`observe`): a 320 x 240 RGB image from the camera on the front of your drone, with your drone's
state at the same instant (`tick`, `time_s`). Rendering takes time while the flight goes on. Your own state is in
every reply: position, body-to-world quaternion (w, x, y, z), world velocity, body angular velocity and the active
command. The referee's calls are in every reply too: the gates you have passed in this round (`gates_passed`,
`gate_times`), the round, your earlier rounds' results (`results`, `last_heat`) and your standing. Gate, panel and
shutter positions are not given: find them in the images. `game spec` gives the camera calibration.

**Action** (`act`): a target velocity (VX, VY, VZ) in m/s in the world frame, a yaw rate in rad/s and a duration in
seconds. Limits: horizontal speed <= 4, |VZ| <= 2, |YAW_RATE| <= 1.5, 0.05 <= DURATION <= 1; a command out of range
is refused (HTTP 400). A command takes effect at the next 10 ms control step (the reply's `applied_tick`) and replaces
the one under way; the reply comes when it has taken effect. When its duration has passed, the target becomes zero
velocity and the heading is held: the drone brakes, it does not hold a position. The onboard controller tilts the
drone and sets the four rotor thrusts to follow the target; it does not find gates, plan routes or avoid obstacles.

## Rules
- **A flight**: pass every gate in order, from its front (the side facing the start) to its back. A gate counts when
  the centre of your drone crosses the gate's plane forwards at least 0.18 m inside all four edges of the opening (the
  whole drone through the opening). A gate passed out of order, backwards or too close to an edge does not count; you
  may turn round and pass the gate you missed again. The flight's time is the moment the drone's centre crosses the
  last gate, measured from the start of the round.
- **The flight ends** when the drone finishes, touches anything (gate, panel, shutter, floor, wall), leaves the arena
  (-2 < x < 52, |y| < 5.8, 0.15 < z < 4.8 m), or reaches the round's time limit (`timing.max_race_s`).
- **Placing**: a finished flight beats an unfinished one; two finished flights by time; unfinished flights by the
  gates passed, then by the earlier time at the last gate passed; a flight without a gate comes last.
- **Heats**: the heat's winner is the better placed player. A heat ends as soon as its placing is decided (both
  flights over, or one player can no longer catch up). A tied heat counts for nobody and another heat is flown. The first
  to two heat wins wins; after five heats, more heat wins wins, then the better best heat, the better second best,
  ..., then the winner of the last heat that had one, and if no heat had a winner a lot drawn before the race.

**Deviations from the official rules** (FAI Sporting Code Section 4, Volume F9 Drone Sports, 2026, class F9U):
- One flight through an open course instead of three laps of a closed circuit within 3 minutes (C.2, C.6); the time
  limit depends on the level.
- Any contact ends the flight; a real drone that hits a gate may fly on (C.7.3).
- Moving shutters and wind are added; panels are obstacles to fly round (C.2: obstacles to be crossed or avoided).
- The round starts at `game start` / `game ready`, without a start signal, and its time runs from the start for every
  round (C.6.1, C.6.2).

## Geometry and physics
SI units; x forward along the course, y left, z up. Your drone starts each round at (0, 0, 1.45), hovering and facing
+x.
- **Drone**: mass 0.35 kg; four rotors at (+-0.105, +-0.105) m from the centre, each at most 2.5 N with a 25 ms lag;
  linear drag 0.06 N per m/s of air speed; gravity 9.81 m/s^2. Its body is about 0.29 m across the rotors; the rotor
  discs do not collide. Physics at 500 Hz, control at 100 Hz.
- **Camera**: 0.12 m in front of and 0.035 m above the centre, looking forward along the body, vertical field of view
  70 degrees, square pixels, principal point at the image centre; it tilts with the drone.
- **Gates**: orange square frames 0.09 m wide and 0.09 m deep around a square opening; spaced 3.5-4.3 m along x,
  alternating left and right with changes of height (centre 1.0 m up to `gates.centre_height_range_m`) and yaw (up to
  `gates.max_abs_yaw_rad`). Level 1: 6 gates with 1.4 m openings; level 2: 8 gates, 1.15 m; level 3: 10 gates,
  0.85 m. Above each frame a black plate carries the gate's number in eight cells, read left to right from the front:
  white = 1, black = 0; the first four cells are the number (most significant bit first), the last four its complement.
  Cell pitch 0.12 m, cell size 0.09 m, centres 0.13 m above the outer frame top and 0.034 m in front of the frame's
  front face (`gates.tag`).
- **Shutters** (levels 2 and 3): magenta panels, 0.06 m thick, as tall as the gate frame, whose centre plane is 0.12 m in
  front of a gate; each slides from side to side along the gate, centred on it, sinusoidally with its own period and
  phase, new every round. Level 2: gates 3 and 6, 0.75 m wide, amplitude 1.15 m, periods 5.2-6.4 s; level 3: gates
  2, 4, 7 and 9, 0.60 m wide, amplitude 0.85 m, periods 3.6-5.0 s (`moving_obstacles`).
- **Panels** (level 3): two solid blue panels between gates 3 and 4 and between gates 7 and 8, 1 m wide and 0.08 m
  thick, parallel to the y-z plane, from the floor to above the ceiling: fly round them (`obstacles`).
- **Wind** (levels 2 and 3): a smooth gusting wind, new every round, that acts through the drag; it is not measured
  for you. Bounds in `wind`.
