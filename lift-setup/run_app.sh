#!/usr/bin/env bash
# run_app.sh — web UI + API on port 7860.
# Runs from $VOLUME so lift's find_dotenv("local.env") picks up your settings.
set -euo pipefail
LIFT_ROOT="${LIFT_ROOT:-$HOME/lift}"
VOLUME="${VOLUME:-/workspace}"
PORT="${APP_PORT:-7860}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -x "$LIFT_ROOT/env/bin/python" ] || { echo "run ./setup.sh first" >&2; exit 1; }
# export local.env so lift's settings are honoured (find_dotenv alone does not find it)
[ -f "$VOLUME/local.env" ] && { set -a; . "$VOLUME/local.env"; set +a; }
cd "$VOLUME"
echo "UI on http://0.0.0.0:$PORT  (model is loaded from the page, not at startup)"
exec "$LIFT_ROOT/env/bin/python" -m uvicorn server:app \
  --app-dir "$HERE/app" --host 0.0.0.0 --port "$PORT"
