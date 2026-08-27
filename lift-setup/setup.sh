#!/usr/bin/env bash
# setup.sh — install uv, Python 3.12 and all libraries for lift + vLLM.
# Idempotent: safe to re-run; existing venvs are reused unless --force.
#
#   ./setup.sh              # lift client + vLLM server
#   ./setup.sh --with-hf    # also install the local torch/transformers backend (~7GB)
#   ./setup.sh --force      # rebuild venvs from scratch
set -euo pipefail

# Container disk, NOT the network volume. The venv location dominates startup time:
# thousands of small imports + demand-paged CUDA .so files are far slower over MooseFS.
LIFT_ROOT="${LIFT_ROOT:-$HOME/lift}"
PYVER="${PYVER:-3.12}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WITH_HF=0; FORCE=0
for a in "$@"; do
  case "$a" in
    --with-hf) WITH_HF=1 ;;
    --force)   FORCE=1 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown arg: $a" >&2; exit 2 ;;
  esac
done

log()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[fail]\033[0m %s\n' "$*" >&2; exit 1; }

log "target root: $LIFT_ROOT"
mkdir -p "$LIFT_ROOT"

# --- 0. sanity ---------------------------------------------------------------
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/    GPU: /'
else
  warn "no nvidia-smi found — vLLM will not start without a GPU"
fi
avail_gb=$(df -BG --output=avail "$LIFT_ROOT" | tail -1 | tr -dc '0-9')
[ "${avail_gb:-0}" -lt 40 ] && warn "only ${avail_gb}GB free on $LIFT_ROOT; need ~40GB (19GB weights + venvs)"

# --- 1. uv -------------------------------------------------------------------
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  log "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || die "uv install failed"
else
  log "uv already present ($(uv --version))"
fi
command -v uv >/dev/null 2>&1 || die "uv not on PATH after install"

# --- 2. venvs ----------------------------------------------------------------
# lift-pdf requires Python >=3.12; the RunPod system python is usually 3.11,
# so uv fetches a managed 3.12 rather than using the system interpreter.
make_venv() {  # $1=path
  if [ "$FORCE" = 1 ] && [ -d "$1" ]; then log "removing $1 (--force)"; rm -rf "$1"; fi
  if [ -x "$1/bin/python" ]; then log "venv exists: $1"; else
    log "creating venv $1 (python $PYVER)"
    uv venv --python "$PYVER" "$1" >/dev/null || die "venv creation failed: $1"
  fi
}
make_venv "$LIFT_ROOT/env"
make_venv "$LIFT_ROOT/vllm-env"

log "installing lift client  (requirements.txt)"
uv pip install --python "$LIFT_ROOT/env/bin/python" -r "$HERE/requirements.txt" -q || die "lift install failed"

log "installing web UI + API (requirements-api.txt)"
uv pip install --python "$LIFT_ROOT/env/bin/python" -r "$HERE/requirements-api.txt" -q || die "api install failed"

if [ "$WITH_HF" = 1 ]; then
  log "installing local HF backend (requirements-hf.txt) — this pulls torch, be patient"
  uv pip install --python "$LIFT_ROOT/env/bin/python" -r "$HERE/requirements-hf.txt" -q || die "hf backend install failed"
fi

log "installing vLLM server (requirements-vllm.txt)"
uv pip install --python "$LIFT_ROOT/vllm-env/bin/python" -r "$HERE/requirements-vllm.txt" -q || die "vllm install failed"

# --- 3. verify ---------------------------------------------------------------
log "verifying"
"$LIFT_ROOT/env/bin/python" -c "import lift; print('    lift        ok')" || die "lift import failed"
[ -x "$LIFT_ROOT/env/bin/lift_extract" ] || die "lift_extract entrypoint missing"
"$LIFT_ROOT/vllm-env/bin/python" - <<'PY' || die "vllm verification failed"
import vllm, torch
from vllm.model_executor.models.registry import ModelRegistry
assert "Qwen3_5ForConditionalGeneration" in ModelRegistry.get_supported_archs(), \
    "this vLLM build cannot serve datalab-to/lift"
print(f"    vllm {vllm.__version__} / torch {torch.__version__}  ok")
print("    Qwen3_5ForConditionalGeneration supported  ok")
PY
[ -x "$LIFT_ROOT/vllm-env/bin/ninja" ] || warn "ninja missing — vLLM engine init will fail"

cat <<MSG

$(printf '\033[1;32m✓\033[0m') libraries installed.
    lift venv : $LIFT_ROOT/env
    vllm venv : $LIFT_ROOT/vllm-env
    hf backend: $([ "$WITH_HF" = 1 ] && echo installed || echo 'not installed (use --with-hf)')

Next:  ./setup_lift_vllm.sh     then  ./run_app.sh   (UI on :7860)
MSG
