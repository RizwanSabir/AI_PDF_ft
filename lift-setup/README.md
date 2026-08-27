# lift + vLLM — RunPod setup kit

Copy this folder onto a fresh pod's **persistent volume** (`/workspace`) and run:

```bash
cd /workspace/lift-setup
./setup.sh                 # uv, Python 3.12, lift, vLLM   (add --with-hf for the torch backend)
./setup_lift_vllm.sh       # weights, config, server, end-to-end test on a PDF
```

Both scripts are idempotent — re-run them any time.

## Why it is built this way

RunPod gives you two disks. `/workspace` is a **persistent** network volume (MooseFS);
`/` is an **ephemeral** container disk on local NVMe, wiped when the pod stops.

Measured on one 9-page PDF, A40 48GB:

| where the code and weights live | time |
|---|---:|
| venv + weights on the volume | 644 s (cold) / 344 s (warm) |
| weights on container disk, venv on volume | 275 s |
| both on container disk | 133 s |
| via the vLLM server, one doc at a time | 83 s |
| via the vLLM server, 8 concurrent | **10.5 s/doc** |

So: **weights and venvs go on the container disk, source data and settings stay on the volume.**
Moving the venv mattered more than moving the weights (142 s vs 69 s) — Python imports
thousands of small files and demand-pages CUDA `.so` libraries, which punishes a network FS.

## Web UI

```bash
./run_app.sh          # http://<pod-ip>:7860   (expose port 7860 on the pod)
```

FastAPI serves both the API and the page on 7860. **Load model** starts the vLLM
server and the status pill turns green when `/health` answers; the UI process itself
never loads weights, so you can restart it freely. Then upload one or many documents
plus a single JSON schema — the schema is applied to every document — and each result
can be downloaded individually or all at once.

API: `GET /api/status`, `POST /api/load`, `POST /api/stop`,
`POST /api/extract` (multipart: `files[]`, `schema`) → `{job_id}`, `GET /api/job/{id}`.

## Layout it creates

    ~/lift/env             lift client venv (Python 3.12)
    ~/lift/vllm-env        vLLM server venv (separate: its own torch pin)
    ~/lift/hf_cache        model weights, local copy (fast)
    ~/lift/serve_vllm.sh   auto-tuned server launcher
    ~/lift/stop_vllm.sh    stop the server
    ~/lift/batch_extract.py concurrent driver
    ~/lift/lift_extract    CLI wrapper that actually applies local.env
    /workspace/hf_cache    model weights, durable copy (survives restart)
    /workspace/local.env   lift settings (MAX_OUTPUT_TOKENS, MAX_VLLM_RETRIES, ...)

After a pod restart only the container disk is gone: re-running both scripts rebuilds
the venvs and re-copies the weights from `/workspace/hf_cache` without re-downloading.

## Gotchas these scripts already handle

- `lift-pdf` needs **Python >= 3.12**; RunPod's system python is 3.11.
- `lift_vllm` shells out to **Docker**, which pods do not have — we run `vllm serve` natively.
- vLLM dies at KV-cache profiling with `FileNotFoundError: 'ninja'` unless the venv's
  `bin` is on `PATH` (it invokes a compiler subprocess).
- lift packs **every page image into one request**, so the server needs
  `--limit-mm-per-prompt '{"image": 64}'`; the stock launcher never sets it.
- Server flags are scaled from the detected GPU's VRAM using lift's own formula.
- vLLM 0.28.0 pulls a **torch built against CUDA 13**, which needs a driver >= 580.
  Pods pin the host driver (A40 pods ship 570.x / CUDA 12.8) and a container cannot
  upgrade it, so the engine core dies before loading weights with `RuntimeError: The
  NVIDIA driver on your system is too old (found version 12080)`. Setup extracts
  NVIDIA's `cuda-compat-13-0` forward-compat userspace driver into
  `~/lift/cuda-compat` (no root needed) and puts it on `LD_LIBRARY_PATH` for the
  server only. The `.deb` is cached on the volume so a pod restart re-extracts it
  without network. Forward compatibility is only supported on datacenter GPUs
  (A40/A100/H100); on a consumer card (e.g. RTX 4090) the driver must be new enough
  on its own, or vLLM/torch must be reinstalled from a `cu128` index.

## Known limits

- `extract_cli.py` processes files **strictly sequentially**, one document per request,
  leaving `--max-num-seqs` unused. Use `batch_extract.py` for directories.
- **pypdfium2 is not thread-safe** — rendering PDFs in threads raises
  `PdfiumError: Failed to load page`. `batch_extract.py` uses processes.
- **`local.env` is ignored unless exported.** lift's `find_dotenv("local.env")` searches
  upward from `site-packages`, not from your working directory, so running
  `env/bin/lift_extract` directly silently uses the stock `MAX_OUTPUT_TOKENS=12384`
  and `MAX_VLLM_RETRIES=6`. Use the generated `~/lift/lift_extract` wrapper (or
  `set -a; . local.env; set +a`). `batch_extract.py` and the web app load it themselves.
- The vLLM backend emits `[]`/all-null objects where the HF backend emits `null`
  (`make_properties_nullable()` in `lift/model/vllm.py`). Normalize before diffing
  across backends or against ground truth.
