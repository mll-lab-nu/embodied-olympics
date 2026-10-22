#!/bin/bash
# A seat container of an apptainer match: no network but its own loopback; the world, its own gateway (metering
# proxy) and its own practice service only through the relays below. Before anything of the entrant runs: the
# isolation probe (/logs/agent/.eo_probe.json), then the seat says it is ready (.eo_ready) and waits for the
# platform's start (/eo/gate/go). Entries: oracle (the task's reference player, solution/solve.sh, as Harbor's oracle
# agent and ComposeBackend run it), nop (opens its session, then nothing), adapter (one of our seat adapters, driven by
# its seat driver in the driver step through the exec channel /eo/x/exec.sock). The seat then lives on until the
# platform reclaims it (match end + grace), its harness running or not.
#     seat_entry.sh NAME ENTRY
name=$1; entry=$2
L=/logs/agent
mkdir -p "$L" 2>/dev/null
specs=$(cat "/eo/ctl/relays/$name.txt" 2>/dev/null)
[ -n "$specs" ] && python3 /eo/ctl/relay.py $specs 2>>/eo/log/relay_$name.log &
python3 /eo/ctl/probe.py "/eo/ctl/probe_$name.json" > /eo/log/probe.json 2>>/eo/log/probe.err
if [ "$entry" = adapter ]; then
  python3 /eo/ctl/exec_agent.py /eo/x/exec.sock 2>>/eo/log/exec_agent.log &
fi
touch /eo/log/ready
while [ ! -e /eo/gate/go ]; do sleep 0.5; done
case "$entry" in
  oracle)
    ( cd /solution && bash /solution/solve.sh > "$L/oracle.txt" 2>&1; echo $? > "$L/harness_exit.code" ) & ;;
  nop)
    ( python3 -m ro_client --session > "$L/nop_session.txt" 2>&1 ) & ;;
esac
exec sleep infinity
