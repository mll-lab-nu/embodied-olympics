#!/bin/bash
# A platform container of an apptainer match (the world, a practice service, a practice player): no network but its own
# loopback. Its relays first (/eo/ctl/relays/<name>.txt: the unix sockets it offers to its callers and the ones it
# dials), the world's management helper (world_mgmt.py) in the world only, then the service's own command.
#     entry.sh NAME [--mgmt] -- COMMAND...
name=$1; shift
mgmt=0
[ "${1:-}" = "--mgmt" ] && { mgmt=1; shift; }
[ "${1:-}" = "--" ] && shift
specs=$(cat "/eo/ctl/relays/$name.txt" 2>/dev/null)
if [ -n "$specs" ]; then
  python3 /eo/ctl/relay.py $specs 2>>"/eo/log/relay_$name.log" &
fi
if [ $mgmt = 1 ]; then
  python3 /eo/ctl/world_mgmt.py /eo/mgmt 2>>/eo/log/mgmt.log &
fi
exec "$@"
