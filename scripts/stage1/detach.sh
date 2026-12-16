#!/usr/bin/env bash
# Starts a command detached from this session: detach.sh LOG CMD...   The PID goes to LOG.pid.
log=$1; shift
setsid nohup "$@" > "$log" 2>&1 < /dev/null &
echo $! > "$log.pid"
