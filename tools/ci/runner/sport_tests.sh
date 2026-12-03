#!/usr/bin/env bash
# The sports' own test files (sports/<S>/tests/test_*.py; tools/ci/sport_test_runner.py runs every test_* function of
# a file and reports each failure) of the sports a change can affect, for the sports listed below, each file in its
# own container: the sport's simulator image (tools/sportlib.py image(): the
# pinned digest), the checkout read-only at /w, no network, 4 CPUs, the sport's docker limits (tools/docker_limits.py),
# at most SPORT_TEST_TIMEOUT seconds (default 1200; the container's own timeout, the client's 60 s more). Containers
# are named eo-stest-[$RO_CI_TAG-]... (golden_cleanup.sh removes a job's own).
#     tools/ci/runner/sport_tests.sh [--only a,b]
# EO_STEST_JOBS files at a time (default 3; each container has 4 CPUs): fw-ci.yml's sport-test time is then about the
# longest file or a third of the sum, not the sum (one file at a time, 72 of 80 minutes of a shard before 11-19). The
# output of each file is printed in one block after it ends.
# Until 10-31 no CI job ran these files: tools/check stage 2 runs only the [[exploits]] tests, and only by hand. Two
# soccer_hsl tests failed on main after #489 (implicit PD damping; a third until c7eb737f0) without any check turning
# red (TESTFIX3).
# (amfootball 11-05: its module-level test files, about 4 min; test_af_tasks.py / test_series_stats.py are unittest
# classes, run by the sport's own checks.)
# A sport joins the list once its files pass on main and are cheap (soccer_hsl: test_soccer_hsl.py about 4 min on a
# loaded CI host, test_gpu_kit.py 1 s: its GPU parity part skips itself without the GPU kit; racing_full, framework
# v0.1: test_racing_full.py about 1 min, test_platform_seat.py about 30 s on 4 CPUs, test_race.py about 1 min;
# tabletennis_g1 (g1tt-10, framework v0.1): test_tabletennis_g1.py about 1 min, test_gpu_kit.py 2 s, test_camera.py
# 6 s).
set -uo pipefail
cd "$(dirname "$0")/../../.."
py="$(bash tools/ci/runner/venv.sh)" || exit 1      # no CI venv: stop (never another python)
declare -A FILES=(
  [beachvolleyball]="tests/test_beachvolleyball.py tests/test_drill.py tests/test_gpu_kit.py tests/test_planner_speed.py tests/test_specleak.py tests/test_retest_level.py tests/test_series_stats.py"
  [curling_g1]="tests/test_curling_g1.py tests/test_delivery.py tests/test_feasibility.py tests/test_lowlevel.py tests/test_practice.py tests/test_gpu_kit.py tests/test_specleak.py tests/test_series_stats.py tests/test_retest_level.py"
  [billiards_g1]="tests/test_billiards_g1.py tests/test_b9.py tests/test_headcam.py tests/test_lowlevel.py tests/test_practice.py tests/test_gpu_kit.py tests/test_specleak.py tests/test_series_stats.py tests/test_retest_level.py"
  [javelin]="tests/test_javelin.py tests/test_javelin_field.py tests/test_javelin_b9.py tests/test_javelin_practice.py tests/test_gpu_kit.py tests/test_specleak.py tests/test_series_stats.py"
  [soccer_hsl]="tests/test_soccer_hsl.py tests/test_gpu_kit.py tests/test_specleak.py tests/test_pp_platform_level.py"
  [amfootball]="tests/test_amfootball.py tests/test_af_perf.py tests/test_af_ws2.py tests/test_af_ws3.py tests/test_af_twin.py"
  [athletics]="tests/test_athletics.py tests/test_gpu_kit.py tests/test_series_stats.py"
  [tabletennis_g1]="tests/test_tabletennis_g1.py tests/test_gpu_kit.py tests/test_camera.py tests/test_series_stats.py"
  [drone]="tests/test_specleak.py"
  [stuntcar]="tests/test_specleak.py"
  [soccer_ssl]="tests/test_specleak.py tests/test_native_rnd.py tests/test_native_rows.py tests/test_native_small.py tests/test_native_traj.py tests/test_native_replay.py tests/test_wire_identity.py"
  [badminton_g1]="tests/test_specleak.py"
  [racing_full]="tests/test_racing_full.py tests/test_platform_seat.py tests/test_specleak.py tests/test_practice.py tests/test_race.py"
  [baseball]="tests/test_series_stats.py tests/test_retest_metrics.py tests/test_official_fielding.py tests/test_rules.py tests/test_base_path.py tests/test_batting.py tests/test_receiving.py tests/test_practice_player.py tests/test_opponents.py tests/test_baseball.py tests/test_gpu_kit.py tests/test_platform_seat.py tests/test_calibrate.py tests/test_end_pitch.py tests/test_one_move.py tests/test_exploits.py tests/test_repitch.py tests/test_open_repitch.py tests/test_reference_cover.py tests/test_runner_height.py tests/test_specleak.py"
  [tennis_g1]="tests/test_tennis_g1.py tests/test_nothing.py tests/test_npc.py tests/test_gpu_kit.py tests/test_series_stats.py"
  [basketball3x3]="tests/test_basketball3x3.py tests/test_gpu_kit.py tests/test_series_stats.py tests/test_practice.py"
)
# tennis_g1 (STANDARDS E1.1, 11-04): every file of tests/ (in the image: test_tennis_g1 about 100 s, test_nothing about
# 110 s, test_npc about 60 s, test_gpu_kit and test_series_stats seconds; the GPU kit's twin tests skip themselves
# without the kit's Python)
# basketball3x3 (STANDARDS E1: every sport's own tests in CI): test_basketball3x3.py about 6 min on the dev host's CPU,
# test_gpu_kit.py seconds (its GPU parity part skips itself without the GPU kit), test_series_stats.py seconds (the
# persistent series' feed hook), test_practice.py (the practice world)
# test_specleak.py (core 0.5.15): nothing a seat reads in play (/spec, the observation) follows a true
# pose the observation contract withholds; a few hundred steps each, seconds
# Known failures left out until their fix lands (SKIP[sport:file], each with why; the runner fails when a name is
# no longer in the file):
# test_scripted_keeper_holds_its_line_at_a_penalty_kick: the Booster T2's scripted keeper leaves its line at about
# half of all untaken penalty kicks, with explicit PD damping (main 404505390) as with implicit (#489): its walking
# skill's stand creeps forward ~7 cm/s and turns ~5 deg/s, and lurches forward after a backward walk, so the keeper
# moves more than 0.1 m in set, gets the in-place penalty and stands off its line (TESTFIX3 10-31; the T1 holds).
# test_b9_receives_legal_services (beachvolleyball): not a failure, too long for a file's 1200 s: its 100 services take
# over an hour; run it in the sport's image (python3 -m skilleval.runtest /srv/sport/plugin.py <test>; tools/check
# stage 6 runs [modes] b9_test only for a legacy skill task), the CI its first 6 (test_b9_first_services_received).
# billiards_g1 test_exploit_out_of_turn: slow, not failing: it plays a service match per configuration, about 22 min
# alone on 4 CPUs of a cluster node, over the runner's 20 min a file (tools/check stage 2 runs it with the other exploit tests).
declare -A SKIP=(
  [beachvolleyball:tests/test_beachvolleyball.py]="test_b9_receives_legal_services"
  [billiards_g1:tests/test_billiards_g1.py]="test_exploit_out_of_turn"
  [soccer_hsl:tests/test_soccer_hsl.py]="test_scripted_keeper_holds_its_line_at_a_penalty_kick"
)
only=""
while [ $# -gt 0 ]; do
  case "$1" in --only) only=",$2,"; shift 2 ;; *) shift ;; esac
done
tag="${RO_CI_TAG:+$RO_CI_TAG-}"
# The client's `timeout` alone leaves the container running when this script is killed (once two tools/check
# containers ran on 22 h / 36 h after their parent was gone): the test also runs under the container's own `timeout`
# (+ 60 s), and every container this script started is removed on exit, SIGTERM or SIGINT (names in $work/names).
limit="${SPORT_TEST_TIMEOUT:-1200}"
work="$(mktemp -d)"
cleanup() { [ -f "$work/names" ] && while read -r n; do docker rm -f "$n" >/dev/null 2>&1; done < "$work/names"; rm -rf "$work"; }
trap 'cleanup' EXIT
trap 'cleanup; exit 143' TERM
trap 'cleanup; exit 130' INT
fail=0 n=0
: > "$work/jobs"
for s in $(printf '%s\n' "${!FILES[@]}" | sort); do
  [ -n "$only" ] && [[ "$only" != *",$s,"* ]] && continue
  img="$("$py" -c 'import sys; sys.path.insert(0, "tools"); import sportlib; print(sportlib.image(sys.argv[1]))' "$s")" || {
    echo "::error::sport tests $s: no simulator image"; fail=1; continue; }
  read -r -a lim < <("$py" -c 'import sys; sys.path.insert(0, "tools"); import docker_limits; print(" ".join(docker_limits.args(sys.argv[1])))' "$s")
  # the shared code beside the sport in its simulator (sportlib.assemble_sim): the toolbox as `kit` (uses_kit), the
  # two-mode library `skilleval` (two_modes)
  read -r uk tm < <("$py" -c 'import sys; sys.path.insert(0, "tools"); import sportlib as S; s = sys.argv[1]; print(int(S.uses_kit(s)), int(S.two_modes(S.decl(s))))' "$s")
  sim=() simpath=""
  [ "$uk" = 1 ] && sim+=(-v "$PWD/sports/_kit:/opt/eo-sim/kit:ro")
  [ "$tm" = 1 ] && sim+=(-v "$PWD/framework/skilleval:/opt/eo-sim/skilleval:ro")
  [ ${#sim[@]} -gt 0 ] && simpath=":/opt/eo-sim"
  for f in ${FILES[$s]}; do
    n=$((n + 1))
    name="eo-stest-${tag}${s}-$(basename "$f" .py)-$$"
    echo "$name" >> "$work/names"
    # line n of $work/jobs: n, sport, file, then the docker run argv, each word followed by \x1f
    printf '%s\t%s\t%s\t' "$n" "$s" "$f" >> "$work/jobs"
    printf '%s\x1f' timeout -k 30 "$((limit + 60))" docker run --rm --name "$name" --network none --cpus 4 "${lim[@]}" \
        --user "$(id -u):$(id -g)" -e HOME=/tmp -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa \
        -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH="/w:/w/sports/$s$simpath" -v "$PWD:/w:ro" "${sim[@]}" \
        -w "/w/sports/$s" "$img" \
        timeout -k 30 "$limit" python3 /w/tools/ci/sport_test_runner.py "$f" --skip "${SKIP[$s:$f]:-}" >> "$work/jobs"
    printf '\n' >> "$work/jobs"
  done
done
one() {   # job number $1 (line $1 of $work/jobs): run it, keep its output, exit code and seconds
  local id s f rest
  IFS=$'\t' read -r id s f rest < <(sed -n "${1}p" "$work/jobs")
  IFS=$'\x1f' read -r -a argv <<< "$rest"      # every word ends with \x1f (an empty --skip value too)
  local t0=$SECONDS
  "${argv[@]}" > "$work/$id.log" 2>&1; echo $? > "$work/$id.rc"
  echo "$((SECONDS - t0))" > "$work/$id.s"
}
export -f one
export work
[ "$n" -gt 0 ] && seq 1 "$n" | xargs -r -P "${EO_STEST_JOBS:-3}" -I{} bash -c 'one {}'
while IFS=$'\t' read -r id s f _; do
  [ -n "$id" ] || continue
  echo "::group::sport tests $s $f ($(cat "$work/$id.s" 2>/dev/null || echo '?') s)"
  cat "$work/$id.log" 2>/dev/null
  echo "::endgroup::"
  [ "$(cat "$work/$id.rc" 2>/dev/null)" = 0 ] || { echo "::error::FAILED: sports/$s/$f"; fail=1; }
done < "$work/jobs"
echo "sport tests: $n file(s), $([ $fail = 0 ] && echo all passed || echo FAILURES)"
exit $fail
