#!/usr/bin/env bash
# Waits until LOG contains PATTERN or its process is gone: wait_for.sh LOG PATTERN
until grep -qE "$2" "$1" || ! kill -0 "$(cat "$1.pid")" 2>/dev/null; do sleep 5; done
