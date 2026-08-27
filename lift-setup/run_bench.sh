#!/usr/bin/env bash
# run_bench.sh — concurrency sweep against the running vLLM server.
# Sweeps --workers over 4/8/16/24/32, one chunk per run so all N documents are
# in flight together, and records wall-clock per run to a TSV.
#
# Server config is left exactly as production (prefix caching ON). The corpus is
# a single 9-page document replicated N times, so cache hits are expected and
# these numbers are a warm-cache best case, not typical distinct-document throughput.
set -euo pipefail

LIFT_ROOT="${LIFT_ROOT:-$HOME/lift}"
VOLUME="${VOLUME:-/workspace}"
SCHEMA="${SCHEMA:-$VOLUME/pdf_structure.json}"
PORT="${PORT:-8000}"
OUT_TSV="${OUT_TSV:-$VOLUME/bench_results.tsv}"
LEVELS="${LEVELS:-4 8 16 24 32}"

curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 \
  || { echo "vLLM server not healthy on :$PORT" >&2; exit 1; }

printf 'workers\tdocs\twall_s\ts_per_doc\tdocs_per_min\tfailed\tgpu_mem_mib\n' > "$OUT_TSV"

for n in $LEVELS; do
  src="$VOLUME/bench/n$n"
  out="$VOLUME/bench_out/n$n"
  rm -rf "$out"; mkdir -p "$out"
  echo "=== workers=$n docs=$n ==="

  # settle: let any queued work drain so runs do not bleed into each other
  drain=0
  until [ "$(curl -sf -m 5 "http://127.0.0.1:$PORT/metrics" 2>/dev/null \
        | awk '/^vllm:num_requests_running/{print int($2); exit}')" = "0" ] 2>/dev/null; do
    sleep 2; drain=$((drain + 2))
    [ "$drain" -ge 60 ] && { echo "    (drain wait capped at 60s)"; break; }
  done

  t0=$(date +%s.%N)
  log="$VOLUME/bench_out/n$n.log"
  ( cd "$VOLUME" && "$LIFT_ROOT/env/bin/python" "$LIFT_ROOT/batch_extract.py" \
      "$src" "$out" --schema "$SCHEMA" --workers "$n" --chunk "$n" ) >"$log" 2>&1 || true
  t1=$(date +%s.%N)

  wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')
  failed=$(grep -o '[0-9]* failed' "$log" | tail -1 | cut -d' ' -f1)
  failed="${failed:-?}"
  gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  spd=$(awk -v w="$wall" -v n="$n" 'BEGIN{printf "%.2f", w/n}')
  dpm=$(awk -v w="$wall" -v n="$n" 'BEGIN{printf "%.1f", n*60/w}')

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$n" "$wall" "$spd" "$dpm" "$failed" "$gpu" >> "$OUT_TSV"
  echo "    ${wall}s  (${spd}s/doc, ${dpm} docs/min, failed=$failed)"
done

echo; echo "results -> $OUT_TSV"; command -v column >/dev/null && column -t "$OUT_TSV" || cat "$OUT_TSV"
