"""FastAPI backend + UI for lift extraction.

Serves the web page and the API from one process on :7860. It never loads model
weights itself — "Load model" starts the vLLM server ($LIFT_ROOT/serve_vllm.sh)
and polls /health, so this process stays light and can be restarted freely.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

VOLUME = Path(os.environ.get("VOLUME", "/workspace"))
# lift's settings.py calls find_dotenv("local.env"), which walks up from
# site-packages/lift/ — NOT the cwd — so local.env is silently ignored and the stock
# defaults win. Loading it into the environment first makes pydantic-settings honour it.
from dotenv import load_dotenv
load_dotenv(VOLUME / "local.env")

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from lift.extract import resolve_schema
from lift.input import load_file
from lift.model import InferenceManager
from lift.model.schema import BatchInputItem
from lift.settings import settings

LIFT_ROOT = Path(os.environ.get("LIFT_ROOT", Path.home() / "lift"))
SERVE_SCRIPT = LIFT_ROOT / "serve_vllm.sh"
SERVER_LOG = VOLUME / "vllm_server.log"
PID_FILE = VOLUME / "vllm.pid"
WORKERS = int(os.environ.get("LIFT_WORKERS", "8"))
STATIC = Path(__file__).parent / "static"

_base = settings.VLLM_API_BASE.rstrip("/")
HEALTH_URL = (_base[:-3] if _base.endswith("/v1") else _base).rstrip("/") + "/health"

app = FastAPI(title="lift extraction")

# ---------------------------------------------------------------- model state
_lock = threading.Lock()
STATE = {"state": "idle", "detail": "Model not loaded", "elapsed": None, "pid": None}


def _set(**kw):
    with _lock:
        STATE.update(kw)


def server_healthy(timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _tail(path: Path, n: int = 12) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except Exception:
        return ""


def _load_worker():
    t0 = time.time()
    if server_healthy():
        _set(state="ready", detail="Model loaded (server was already running)", elapsed=0)
        return
    if not SERVE_SCRIPT.exists():
        _set(state="error", detail=f"{SERVE_SCRIPT} not found — run ./setup_lift_vllm.sh first")
        return

    _set(state="loading", detail="Starting vLLM server…", elapsed=None)
    log = open(SERVER_LOG, "ab")
    proc = subprocess.Popen([str(SERVE_SCRIPT)], stdout=log, stderr=log,
                            cwd=str(VOLUME), start_new_session=True)
    PID_FILE.write_text(str(proc.pid))
    _set(pid=proc.pid, detail="Loading weights and compiling kernels (3–5 min)…")

    deadline = time.time() + 1800
    while time.time() < deadline:
        if server_healthy():
            _set(state="ready", detail="Model loaded", elapsed=round(time.time() - t0))
            return
        if proc.poll() is not None:
            _set(state="error",
                 detail=f"Server exited (code {proc.returncode}).\n{_tail(SERVER_LOG)}")
            return
        time.sleep(3)
    _set(state="error", detail="Timed out waiting for the server to become healthy")


@app.on_event("startup")
def _startup():
    if server_healthy():
        _set(state="ready", detail="Model loaded (server already running)", elapsed=0)


@app.get("/api/status")
def status():
    with _lock:
        s = dict(STATE)
    # a server can die after becoming ready; reflect that instead of lying
    if s["state"] == "ready" and not server_healthy(timeout=2):
        _set(state="idle", detail="Server is no longer responding", elapsed=None)
        with _lock:
            s = dict(STATE)
    s["model"] = settings.VLLM_MODEL_NAME
    s["endpoint"] = settings.VLLM_API_BASE
    s["max_output_tokens"] = settings.MAX_OUTPUT_TOKENS
    return s


@app.post("/api/load")
def load_model():
    with _lock:
        if STATE["state"] == "loading":
            return {"ok": True, "detail": "already loading"}
    threading.Thread(target=_load_worker, daemon=True).start()
    return {"ok": True}


@app.post("/api/stop")
def stop_model():
    pid = STATE.get("pid")
    if not pid and PID_FILE.exists():
        pid = int(PID_FILE.read_text().strip() or 0)
    if pid:
        try:
            os.killpg(os.getpgid(pid), 15)
        except Exception:
            try:
                os.kill(pid, 15)
            except Exception:
                pass
    _set(state="idle", detail="Model not loaded", elapsed=None, pid=None)
    return {"ok": True}


# ------------------------------------------------------------------- extract
JOBS: dict[str, dict] = {}


def _render(path: str):
    """Render one file to page images. MUST run in a separate process: pypdfium2
    is not thread-safe and raises 'Failed to load page' when used concurrently."""
    return load_file(path, {})


def _extract_worker(job_id: str, paths: List[Path], schema: dict, tmpdir: str):
    job = JOBS[job_id]
    try:
        n = len(paths)
        job.update(phase="rendering", done=0, total=n)
        pages: list = [None] * n
        with ProcessPoolExecutor(max_workers=min(WORKERS, n)) as ex:
            futs = {ex.submit(_render, str(p)): i for i, p in enumerate(paths)}
            for f in as_completed(futs):
                i = futs[f]
                try:
                    pages[i] = f.result()
                except Exception as e:
                    job["results"][i].update(ok=False, error=f"render failed: {e}")
                job["done"] += 1

        job.update(phase="extracting", done=0)
        model = InferenceManager(method="vllm")

        def one(i: int):
            if pages[i] is None:
                return i, None
            item = BatchInputItem(images=pages[i], prompt_type="direct", schema=schema)
            return i, model.generate([item])[0]

        todo = [i for i in range(n) if pages[i] is not None]
        with ThreadPoolExecutor(max_workers=min(WORKERS, max(len(todo), 1))) as ex:
            for fut in as_completed([ex.submit(one, i) for i in todo]):
                i, res = fut.result()
                r = job["results"][i]
                if res is None:
                    r.update(ok=False, error="no pages rendered")
                elif res.error:
                    r.update(ok=False, error="extraction failed (see server log)",
                             raw=(res.raw or "")[:2000])
                else:
                    r.update(ok=True, data=res.extraction, tokens=res.token_count,
                             pages=len(pages[i]))
                job["done"] += 1
        job.update(phase="done", status="done", elapsed=round(time.time() - job["t0"], 1))
    except Exception as e:  # never leave the UI polling a wedged job
        job.update(status="error", phase="error", error=str(e))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@app.post("/api/extract")
async def extract(files: List[UploadFile] = File(...), schema: UploadFile = File(...)):
    if not server_healthy():
        return JSONResponse({"error": "Model is not loaded. Click “Load model” first."}, 409)
    try:
        schema_dict = resolve_schema(json.loads((await schema.read()).decode("utf-8")))
    except json.JSONDecodeError as e:
        return JSONResponse({"error": f"Schema is not valid JSON: {e}"}, 400)
    except Exception as e:
        return JSONResponse({"error": f"Schema rejected: {e}"}, 400)

    tmpdir = tempfile.mkdtemp(prefix="lift_ui_")
    paths: List[Path] = []
    for f in files:
        p = Path(tmpdir) / Path(f.filename).name
        p.write_bytes(await f.read())
        paths.append(p)
    if not paths:
        return JSONResponse({"error": "No documents uploaded."}, 400)

    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "status": "running", "phase": "queued", "done": 0, "total": len(paths),
        "t0": time.time(),
        "results": [{"name": p.name, "ok": None, "error": None, "data": None,
                     "tokens": None, "pages": None} for p in paths],
    }
    threading.Thread(target=_extract_worker,
                     args=(job_id, paths, schema_dict, tmpdir), daemon=True).start()
    return {"job_id": job_id, "total": len(paths)}


@app.get("/api/job/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return JSONResponse({"error": "unknown job"}, 404)
    return {k: v for k, v in job.items() if k != "t0"}


# ----------------------------------------------------------------------- UI
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
def index():
    return FileResponse(str(STATIC / "index.html"))
