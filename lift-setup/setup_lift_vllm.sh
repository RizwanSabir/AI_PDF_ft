#!/usr/bin/env bash
# setup_lift_vllm.sh — fetch the model, configure and start the vLLM server,
# then prove the whole stack works by extracting a real PDF.
# Idempotent: re-running skips the download, reuses a healthy server.
#
#   ./setup_lift_vllm.sh                          # uses $VOLUME/PDFS/A.pdf + pdf_structure.schema.json
#   ./setup_lift_vllm.sh mydoc.pdf myschema.json  # test on your own file
#   ./setup_lift_vllm.sh --no-test                # set up + start server only
set -euo pipefail

LIFT_ROOT="${LIFT_ROOT:-$HOME/lift}"     # container disk: fast, WIPED on pod restart
VOLUME="${VOLUME:-/workspace}"           # network volume: slow, PERSISTENT
DURABLE_HF="${DURABLE_HF:-$VOLUME/hf_cache}"
LOCAL_HF="$LIFT_ROOT/hf_cache"
MODEL="${MODEL:-datalab-to/lift}"
PORT="${PORT:-8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUN_TEST=1; ARGS=()
for a in "$@"; do
  case "$a" in
    --no-test) RUN_TEST=0 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) ARGS+=("$a") ;;
  esac
done
TEST_PDF="${ARGS[0]:-$VOLUME/PDFS/A.pdf}"
SCHEMA="${ARGS[1]:-$VOLUME/pdf_structure.schema.json}"

log()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[fail]\033[0m %s\n' "$*" >&2; exit 1; }

[ -x "$LIFT_ROOT/env/bin/lift_extract" ] || die "lift venv missing — run ./setup.sh first"
[ -x "$LIFT_ROOT/vllm-env/bin/vllm" ]    || die "vllm venv missing — run ./setup.sh first"

# --- 1. model weights --------------------------------------------------------
# Downloaded to the PERSISTENT volume so a pod restart never re-downloads 19GB,
# then copied to the container disk, which loads far faster than MooseFS.
snapshot_of() { ls -d "$1/hub/models--${MODEL//\//--}/snapshots/"*/ 2>/dev/null | head -1; }
weights_ok()  { local s; s=$(snapshot_of "$1"); [ -n "$s" ] && [ -s "$s/model.safetensors" ] \
                && [ "$(stat -Lc%s "$s/model.safetensors")" -gt 19000000000 ]; }

# Xet is the fast path but its reconstruction can fail transiently
# ("Internal Writer Error: Failed to send data: receiver dropped"), especially on
# unauthenticated (rate-limited) pulls. hf download resumes, so retries are cheap;
# after 3 Xet attempts we fall back to plain HTTPS rather than fail the whole setup.
fetch_weights() {
  local attempt
  for attempt in 1 2 3; do
    if HF_HOME="$DURABLE_HF" HF_XET_HIGH_PERFORMANCE=1 \
         "$LIFT_ROOT/env/bin/hf" download "$MODEL" >/dev/null 2>"$VOLUME/hf_download.err"; then
      return 0
    fi
    warn "Xet download attempt $attempt failed: $(tail -1 "$VOLUME/hf_download.err" | cut -c1-120)"
    sleep $(( attempt * 10 ))
  done
  warn "falling back to non-Xet transport (slower but steadier)"
  HF_HOME="$DURABLE_HF" HF_HUB_DISABLE_XET=1 \
    "$LIFT_ROOT/env/bin/hf" download "$MODEL" >/dev/null 2>"$VOLUME/hf_download.err"
}

if weights_ok "$DURABLE_HF"; then
  log "weights already on volume: $DURABLE_HF"
else
  vol_gb=$(df -BG --output=avail "$VOLUME" 2>/dev/null | tail -1 | tr -dc '0-9')
  [ "${vol_gb:-999}" -lt 25 ] && die "only ${vol_gb}GB free on $VOLUME; the model needs ~20GB. \
Set DURABLE_HF to a bigger disk, or SKIP_DURABLE=1 to keep weights only on the container disk."
  log "downloading $MODEL via Xet -> $DURABLE_HF (~19GB, one time)"
  mkdir -p "$DURABLE_HF"
  fetch_weights || die "model download failed after retries; see $VOLUME/hf_download.err"
  weights_ok "$DURABLE_HF" || die "download finished but weights look incomplete (see $VOLUME/hf_download.err)"
fi

if weights_ok "$LOCAL_HF"; then
  log "weights already on container disk: $LOCAL_HF"
else
  log "copying weights to container disk (fast local reads)"
  mkdir -p "$LOCAL_HF"
  cp -a "$DURABLE_HF/." "$LOCAL_HF/" || die "copy to container disk failed"
  weights_ok "$LOCAL_HF" || die "copy finished but weights look incomplete"
fi

# --- 2. settings -------------------------------------------------------------
# lift reads this via find_dotenv("local.env"), so commands must run with cwd=$VOLUME.
if [ -f "$VOLUME/local.env" ]; then
  log "local.env exists — leaving your settings untouched"
else
  log "writing $VOLUME/local.env"
  cat > "$VOLUME/local.env" <<ENV
# Lift pipeline settings.
# NOTE: lift's settings.py calls find_dotenv("local.env"), which searches upward
# from site-packages — NOT from your working directory — so this file is IGNORED
# unless it is exported into the environment first. Use the generated wrapper
# $LIFT_ROOT/lift_extract (or "set -a; . local.env; set +a") instead of calling
# $LIFT_ROOT/env/bin/lift_extract directly, or these values silently do nothing.

# Per-request output cap. A 9-page petition peaks ~2.3k tokens, so 5120 is
# headroom with no truncation risk. The stock 12384 lets runaway generations
# burn minutes per attempt.
MAX_OUTPUT_TOKENS=5120

# Retry loop. Each retry re-generates the ENTIRE document at a higher
# temperature, so a repeat-prone doc pays the full cap every attempt.
# Stock 6 (= 7 attempts) is the real stall amplifier.
MAX_VLLM_RETRIES=2

VLLM_API_BASE=http://127.0.0.1:$PORT/v1
VLLM_MODEL_NAME=lift
VLLM_GPUS=0
ENV
fi

# --- 3. server launcher, auto-tuned to this GPU ------------------------------
# Mirrors lift/scripts/vllm_launcher.py, which scales from an H100-80GB baseline.
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
[ -n "${VRAM_MIB:-}" ] || die "cannot read GPU memory — is a GPU attached?"
VRAM_GB=$(( VRAM_MIB / 1024 ))
read -r MAX_BATCHED MAX_SEQS <<<"$(awk -v v="$VRAM_GB" 'BEGIN{
  r=v/80; t=8192*r; p=1024; while(p*2<=t) p*=2; if(p<1024) p=1024;
  s=int(64*r); s=int(s/8)*8; if(s<8) s=8; print p, s }')"
log "GPU ${VRAM_GB}GB -> max-num-batched-tokens=$MAX_BATCHED max-num-seqs=$MAX_SEQS"

# FP8 + context sizing. Measured: the bf16 weights fill 15.53 GiB of this GPU's
# 15.58 GiB and vLLM dies 80 MiB short of loading them ("Failed to load model -
# not enough GPU memory ... or using --quantization"). Ada Lovelace (SM 8.9) has
# native FP8, so we quantize on load: ~19.3GB -> ~9.7GB, leaving room for KV cache.
# max-model-len 131072 is also unaffordable here; lift renders each page to an
# image of <=861696 px = ~1100 tokens, so 32768 covers ~28 pages per request.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_UTIL="${GPU_UTIL:-.92}"
log "fp8 quantization on, max-model-len=$MAX_MODEL_LEN gpu-memory-utilization=$GPU_UTIL"

# --- 3a. CUDA forward compatibility ------------------------------------------
# vLLM 0.28.0 pulls a torch built against CUDA 13, which needs a >=580 driver.
# RunPod pins the host driver (this pod: 570.x / CUDA 12.8) and a container cannot
# upgrade it, so torch aborts with "The NVIDIA driver on your system is too old
# (found version 12080)" and the engine core dies before loading any weights.
# NVIDIA's forward-compat package ships a userspace driver that runs CUDA 13 on an
# older 12.x kernel driver; it is supported on datacenter GPUs (A40/A100/H100).
# We extract it as a normal user and put it first on LD_LIBRARY_PATH for the
# SERVER ONLY — the system driver and every other process are untouched.
CUDA_COMPAT_DIR=""
TORCH_CUDA_MAJ=$("$LIFT_ROOT/vllm-env/bin/python" -c \
  'import torch; print((torch.version.cuda or "0").split(".")[0])' 2>/dev/null || echo "")
DRIVER_MAJ=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)
# CUDA 13 requires driver branch >=580; CUDA 12 requires >=525.
NEED_DRIVER=525; [ "${TORCH_CUDA_MAJ:-0}" -ge 13 ] 2>/dev/null && NEED_DRIVER=580

if [ -n "${TORCH_CUDA_MAJ:-}" ] && [ -n "${DRIVER_MAJ:-}" ] && [ "$DRIVER_MAJ" -lt "$NEED_DRIVER" ]; then
  COMPAT="$LIFT_ROOT/cuda-compat/usr/local/cuda-${TORCH_CUDA_MAJ}.0/compat"
  if [ -e "$COMPAT/libcuda.so.1" ]; then
    log "CUDA forward-compat already present: $COMPAT"
  else
    log "driver ${DRIVER_MAJ}.x is older than ${NEED_DRIVER} needed by torch CUDA ${TORCH_CUDA_MAJ} — installing forward-compat libs"
    # Cache the .deb on the persistent volume so a pod restart re-extracts offline.
    # NOTE: needs "|| true" — under `set -euo pipefail` a no-match `ls` exits 2 and
    # pipefail propagates that to the assignment, killing the script silently here.
    DEB=$(ls "$VOLUME"/cuda-compat-"${TORCH_CUDA_MAJ}"-0_*_amd64.deb 2>/dev/null | head -1 || true)
    if [ -n "$DEB" ]; then
      log "using cached $(basename "$DEB")"
    else
      tmpd=$(mktemp -d)
      ( cd "$tmpd" && apt-get download "cuda-compat-${TORCH_CUDA_MAJ}-0" >/dev/null 2>&1 ) \
        || die "could not download cuda-compat-${TORCH_CUDA_MAJ}-0 (no network, or package not in the NVIDIA repo)"
      DEB=$(ls "$tmpd"/*.deb 2>/dev/null | head -1 || true)
      [ -n "$DEB" ] || die "apt-get download produced no .deb"
      cp -f "$DEB" "$VOLUME/" 2>/dev/null || warn "could not cache the .deb on $VOLUME"
    fi
    dpkg-deb -x "$DEB" "$LIFT_ROOT/cuda-compat" || die "extracting $(basename "$DEB") failed"
  fi
  [ -e "$COMPAT/libcuda.so.1" ] || die "forward-compat libs missing at $COMPAT after install"
  CUDA_COMPAT_DIR="$COMPAT"
  # Prove CUDA initialises now, rather than failing 2 minutes into vLLM startup.
  LD_LIBRARY_PATH="$CUDA_COMPAT_DIR:${LD_LIBRARY_PATH:-}" "$LIFT_ROOT/vllm-env/bin/python" -c \
    'import torch; torch.cuda.init(); print("    CUDA ok via forward-compat:", torch.cuda.get_device_name(0))' \
    || die "forward-compat libs installed but torch still cannot initialise CUDA"
fi

# Line injected into serve_vllm.sh below (empty when the stock driver is new enough).
COMPAT_EXPORT=""
[ -n "$CUDA_COMPAT_DIR" ] && COMPAT_EXPORT="export LD_LIBRARY_PATH=$CUDA_COMPAT_DIR:\${LD_LIBRARY_PATH:-}"

cat > "$LIFT_ROOT/serve_vllm.sh" <<SERVE
#!/usr/bin/env bash
# Generated by setup_lift_vllm.sh. Native server: lift_vllm shells out to Docker,
# which RunPod pods do not have.
export HF_HOME=$LOCAL_HF
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-0}
# Runs torch's CUDA-13 build on this pod's older CUDA-12.8 driver. Without this the
# engine core dies with "The NVIDIA driver on your system is too old".
$COMPAT_EXPORT
# REQUIRED: vLLM JIT-compiles a Triton kernel during KV-cache profiling and dies
# with FileNotFoundError: 'ninja' unless the venv's bin is on PATH.
export PATH=$LIFT_ROOT/vllm-env/bin:\$PATH
exec $LIFT_ROOT/vllm-env/bin/vllm serve $MODEL \\
  --served-model-name lift \\
  --dtype bfloat16 \\
  --quantization fp8 \\
  --no-enforce-eager \\
  --max-model-len $MAX_MODEL_LEN \\
  --max-num-seqs $MAX_SEQS \\
  --max-num-batched-tokens $MAX_BATCHED \\
  --gpu-memory-utilization $GPU_UTIL \\
  --enable-prefix-caching \\
  --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 861696}' \\
  --limit-mm-per-prompt '{"image": 64}' \\
  --host 127.0.0.1 --port $PORT
SERVE
chmod +x "$LIFT_ROOT/serve_vllm.sh"

cat > "$LIFT_ROOT/stop_vllm.sh" <<STOP
#!/usr/bin/env bash
p=\$(cat $VOLUME/vllm.pid 2>/dev/null || true)
[ -n "\$p" ] && kill "\$p" 2>/dev/null && echo "stopped vLLM (pid \$p)" || echo "no vLLM pid recorded"
STOP
chmod +x "$LIFT_ROOT/stop_vllm.sh"

# Wrapper: exports local.env so lift honours MAX_OUTPUT_TOKENS / MAX_VLLM_RETRIES.
# Calling env/bin/lift_extract directly silently uses the stock defaults.
cat > "$LIFT_ROOT/lift_extract" <<WRAP
#!/usr/bin/env bash
set -a; [ -f "$VOLUME/local.env" ] && . "$VOLUME/local.env"; set +a
exec "$LIFT_ROOT/env/bin/lift_extract" "\$@"
WRAP
chmod +x "$LIFT_ROOT/lift_extract"
cp -f "$HERE/batch_extract.py" "$LIFT_ROOT/batch_extract.py"

# --- 4. start server ---------------------------------------------------------
if curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  log "server already healthy on port $PORT — reusing it"
else
  log "starting vLLM (first boot compiles kernels; typically 3-5 min)"
  nohup "$LIFT_ROOT/serve_vllm.sh" > "$VOLUME/vllm_server.log" 2>&1 &
  echo $! > "$VOLUME/vllm.pid"
  SPID=$(cat "$VOLUME/vllm.pid"); t0=$(date +%s)
  for _ in $(seq 1 120); do
    curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 "$SPID" 2>/dev/null || { tail -25 "$VOLUME/vllm_server.log"; die "server died during startup"; }
    sleep 10
  done
  curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 \
    || { tail -25 "$VOLUME/vllm_server.log"; die "server did not become healthy in 20min"; }
  log "server ready in $(( $(date +%s) - t0 ))s (pid $SPID)"
fi

# --- 5. end-to-end test ------------------------------------------------------
if [ "$RUN_TEST" = 1 ]; then
  if [ ! -f "$TEST_PDF" ] || [ ! -f "$SCHEMA" ]; then
    warn "skipping test — missing $TEST_PDF or $SCHEMA"
  else
    log "test extraction: $(basename "$TEST_PDF")"
    OUT="$VOLUME/out_setup_test"; mkdir -p "$OUT"
    t0=$(date +%s)
    ( cd "$VOLUME" && "$LIFT_ROOT/lift_extract" "$TEST_PDF" "$OUT" \
        --schema "$SCHEMA" --method vllm ) || die "extraction failed"
    el=$(( $(date +%s) - t0 ))
    "$LIFT_ROOT/env/bin/python" - "$OUT" "$TEST_PDF" "$el" <<'PY'
import json, sys
from pathlib import Path
out, pdf, el = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
meta = json.loads((out / f"{pdf.stem}_metadata.json").read_text())
data = json.loads((out / f"{pdf.stem}.json").read_text())
def leaves(o):
    if isinstance(o, dict):
        for v in o.values(): yield from leaves(v)
    elif isinstance(o, list):
        for v in o: yield from leaves(v)
    else: yield o
vals = list(leaves(data)); filled = sum(1 for v in vals if v not in (None, "", [], {}))
assert not meta["error"], "extraction reported an error"
print(f"    pages={meta['num_pages']} tokens={meta['token_count']} "
      f"fields={filled}/{len(vals)} populated  in {el}s")
PY
    log "output: $OUT"
  fi
fi

cat <<MSG

$(printf '\033[1;32m✓\033[0m') lift + vLLM ready.
    server   : http://127.0.0.1:$PORT/v1   (pid $(cat "$VOLUME/vllm.pid" 2>/dev/null || echo '?'), log $VOLUME/vllm_server.log)
    stop     : $LIFT_ROOT/stop_vllm.sh
    web UI   : ./run_app.sh   -> http://<pod>:7860

  single file (sequential):
    $LIFT_ROOT/lift_extract in.pdf ./out --schema schema.json --method vllm

  many files (concurrent — ~8x faster; the stock CLI sends one doc at a time):
    $LIFT_ROOT/env/bin/python $LIFT_ROOT/batch_extract.py PDFS ./out \\
        --schema schema.json --workers 8 --chunk 40
MSG
