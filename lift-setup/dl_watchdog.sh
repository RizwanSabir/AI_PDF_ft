#!/usr/bin/env bash
# dl_watchdog.sh — download datalab-to/lift, restarting on stall.
# The Xet client hangs rather than errors when the CDN drops it (sockets go to
# CLOSE-WAIT, writes fall to ~0 B/s), so hf's own retry loop never fires.
# We watch the process's kernel write counter and restart if it flatlines.
set -uo pipefail

HF_CACHE="${HF_CACHE:-/workspace/hf_cache}"
LIFT_ROOT="${LIFT_ROOT:-$HOME/lift}"
MODEL="${MODEL:-datalab-to/lift}"
STALL_S="${STALL_S:-300}"          # 5 minutes with no meaningful progress = stuck
MIN_DELTA="${MIN_DELTA:-10000000}" # 10MB counts as progress
LOG=/workspace/lift-setup/dl_watchdog.log

: > "$LOG"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

weights_ok() {
  local f
  f=$(find "$HF_CACHE" -name model.safetensors -printf '%s\n' 2>/dev/null | head -1)
  [ -n "$f" ] && [ "$f" -gt 19000000000 ]
}

attempt=0
while ! weights_ok; do
  attempt=$((attempt + 1))
  # Adopt an already-running downloader rather than killing a healthy transfer;
  # only start a fresh one if nothing is in flight.
  rpid=$(pgrep -f "bin/hf download" | head -1)
  if [ -n "$rpid" ]; then
    say "attempt $attempt: adopting running downloader (pid $rpid)"
    dlpid=""
  else
    say "attempt $attempt: starting download"
    HF_HOME="$HF_CACHE" HF_XET_HIGH_PERFORMANCE=1 \
      "$LIFT_ROOT/env/bin/hf" download "$MODEL" >>"$LOG" 2>&1 &
    dlpid=$!
    sleep 5
    rpid=$(pgrep -f "bin/hf download" | head -1); rpid="${rpid:-$dlpid}"
  fi

  last=$(awk '/^wchar/{print $2}' /proc/$rpid/io 2>/dev/null || echo 0)
  quiet=0
  while kill -0 "$rpid" 2>/dev/null; do
    sleep 30
    now=$(awk '/^wchar/{print $2}' /proc/$rpid/io 2>/dev/null || echo "$last")
    if [ $((now - last)) -ge "$MIN_DELTA" ]; then
      quiet=0
      say "  progress: $(awk -v n="$now" 'BEGIN{printf "%.2f", n/1e9}') GB written"
    else
      quiet=$((quiet + 30))
      say "  no progress for ${quiet}s (need ${STALL_S}s to trigger restart)"
      if [ "$quiet" -ge "$STALL_S" ]; then
        say "  STALLED — killing and discarding partial for a clean re-download"
        kill -9 "$rpid" 2>/dev/null; pkill -9 -f "bin/hf download" 2>/dev/null
        sleep 2
        # Fresh download, not a resume: a partial left by a hung Xet reconstruction
        # is not trustworthy, so drop it and refetch from zero.
        find "$HF_CACHE" -name '*.incomplete' -delete 2>/dev/null
        rm -rf "$HF_CACHE/xet" 2>/dev/null
        say "  partial discarded; next attempt starts from zero"
        break
      fi
    fi
    last=$now
  done

  [ -n "$dlpid" ] && wait "$dlpid" 2>/dev/null
  if weights_ok; then break; fi
  say "attempt $attempt ended without complete weights; retrying"
  sleep 5
done

say "DONE: weights complete ($(find "$HF_CACHE" -name model.safetensors -printf '%s' 2>/dev/null) bytes) after $attempt attempt(s)"
