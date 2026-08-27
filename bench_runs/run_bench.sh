#!/usr/bin/env bash
# Concurrency sweep against the running vLLM server.
# For each level N: N documents, all N in flight at once (--workers N --chunk N,
# so the whole corpus is one batch and concurrency == corpus size).
set -uo pipefail
BR=/workspace/bench_runs
PY=/home/claudeuser/lift/env/bin/python
SCHEMA=/workspace/pdf_structure.schema.json
RESULTS="$BR/results.csv"
echo "label,concurrency,docs,wall_s,infer_s,render_s,failed,tokens_total,gpu_mem_peak_mib,gpu_util_avg" > "$RESULTS"

sample_gpu() {  # $1 = outfile
  while true; do
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> "$1" 2>/dev/null
    sleep 1
  done
}

run_one() {  # $1=label $2=corpus $3=N
  local label="$1" corpus="$2" N="$3"
  local out="$BR/out_${label}" gpul="$BR/gpu_${label}.csv" log="$BR/log_${label}.txt"
  rm -rf "$out" "$gpul"; mkdir -p "$out"; : > "$gpul"
  sample_gpu "$gpul" & local sp=$!
  local t0 t1
  t0=$(date +%s.%N)
  ( cd /workspace && VOLUME=/workspace "$PY" /home/claudeuser/lift/batch_extract.py \
      "$corpus" "$out" --schema "$SCHEMA" --workers "$N" --chunk "$N" ) > "$log" 2>&1
  local rc=$?
  t1=$(date +%s.%N)
  kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null

  local wall infer failed tokens memp utila
  wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')
  # "  chunk 1: N docs in X.Xs" -> pure model.generate time (excludes PDF rendering)
  infer=$(grep -oE 'docs in [0-9.]+s' "$log" | head -1 | grep -oE '[0-9.]+' || echo "")
  [ -z "$infer" ] && infer="NA"
  failed=$(grep -oE '[0-9]+ failed' "$log" | grep -oE '^[0-9]+' || echo "NA")
  tokens=$("$PY" - "$out" <<'PY' 2>/dev/null || echo NA
import json,sys,glob
t=0
for f in glob.glob(sys.argv[1]+"/*_metadata.json"):
    d=json.load(open(f)); t+=int(d.get("token_count") or 0)
print(t)
PY
)
  memp=$(awk -F, 'BEGIN{m=0}{gsub(/ /,"");if($1+0>m)m=$1+0}END{print m}' "$gpul" 2>/dev/null || echo NA)
  utila=$(awk -F, 'BEGIN{s=0;n=0}{gsub(/ /,"");s+=$2+0;n++}END{if(n)printf "%.0f",s/n; else print "NA"}' "$gpul" 2>/dev/null || echo NA)
  local render
  render=$(awk -v w="$wall" -v i="$infer" 'BEGIN{ if(i=="NA") print "NA"; else printf "%.1f", w-i }')
  echo "$label,$N,$(ls "$corpus" | wc -l),$wall,$infer,$render,$failed,$tokens,$memp,$utila" >> "$RESULTS"
  printf '[%s] N=%-2s wall=%ss infer=%ss failed=%s tokens=%s peakmem=%sMiB util=%s%% rc=%s\n' \
    "$label" "$N" "$wall" "$infer" "$failed" "$tokens" "$memp" "$utila" "$rc"
}

echo "### warm-up (populates prefix cache; not recorded)"
( cd /workspace && VOLUME=/workspace "$PY" /home/claudeuser/lift/batch_extract.py \
    "$BR/corpus_warm_1" "$BR/out_warm" --schema "$SCHEMA" --workers 1 --chunk 1 ) >"$BR/log_warm.txt" 2>&1
echo "warm-up done: $(grep TOTAL "$BR/log_warm.txt" || echo 'see log')"

for N in 4 8 16 24 32; do
  echo "### identical corpus, concurrency $N"
  run_one "identical_$N" "$BR/corpus_identical_$N" "$N"
done

echo "### distinct corpus control, concurrency 8"
run_one "distinct_8" "$BR/corpus_distinct_8" 8

echo "### DONE"
cat "$RESULTS"
