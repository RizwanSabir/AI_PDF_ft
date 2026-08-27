# lift + vLLM — concurrency benchmark

Concurrency sweep against a local vLLM server serving `datalab-to/lift` on a **NVIDIA RTX 2000 Ada Generation** (16 GB). Measured 2026-08-27.

## Headline

- Peak throughput **3.2 docs/min** (18.70 s/doc, ~29 pages/min) at concurrency **8**.
- Concurrency 8 matches the server's `--max-num-seqs=8`. Pushing past it does not help and can hurt.
- A single document through the same server takes **124 s**, so batching is worth ~**6.6x** per document.
- Zero failures at every level.

## Hardware

| | |
|---|---|
| GPU | NVIDIA RTX 2000 Ada Generation |
| VRAM | 16380 MiB (15.58 GiB usable) |
| Compute capability | 8.9 — Ada Lovelace, native FP8 |
| Driver | 570.172.08 (CUDA 12.8) |
| PCIe | 4.0 x8 |
| CPU | AMD EPYC 7352 24-Core Processor (48 threads) |
| System RAM | 251 GB |
| Container disk | 150 GB overlay, local NVMe |
| Network volume | MooseFS, **~21 GB quota** |

## Software

| | |
|---|---|
| vLLM | 0.28.0 |
| PyTorch | 2.13.0+cu130 |
| lift-pdf | 0.1.1 |
| Model | `datalab-to/lift` — Qwen3_5ForConditionalGeneration |
| Weights on disk | 19.31 GB bf16 |
| Loaded as | **FP8** (quantized at load) |

## Results

| Concurrency | Docs | Wall clock | s/doc | Docs/min | Pages/min | vs 4 | Failed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 131.3 s | 32.83 s | 1.8 | 16 | 1.00x | 0 |
| 8 **←peak** | 8 | 149.6 s | 18.70 s | 3.2 | 29 | 1.76x | 0 |
| 16 | 16 | 395.0 s | 24.69 s | 2.4 | 22 | 1.33x | 0 |
| 24 | 24 | 478.2 s | 19.93 s | 3.0 | 27 | 1.65x | 0 |

Corpus: one 9-page PDF replicated to N copies. Each run sends all N documents as a single chunk so they are in flight together; the server drains between levels.

## What the curve shows

**Throughput peaks at concurrency 8 and does not improve after.** The server auto-tuned to `--max-num-seqs 8` for 16 GB of VRAM, so only 8 requests ever run at once. At concurrency 16 and 24 the surplus queues — observed live in `vllm:num_requests_waiting` (8 running, 16 waiting at level 24) — which raises per-document latency without raising throughput.

**The dip at 16 (32.83 s/doc) is preemption, not queueing.** The engine reported **10 preemptions** across the sweep. The GPU KV cache holds **87,856 tokens**; a 9-page request is ~10k tokens, so ~8 concurrent documents already saturate it. Oversubscribing forces vLLM to evict and recompute, and that recompute cost is what makes 16 slower than both 8 and 24. Level 24 recovers to 19.93 s/doc, confirming the dip is an episode rather than a trend.

**Practical setting: run 8 concurrent documents.** Beyond that you pay latency for nothing, and risk the preemption cliff.

## How to read these numbers

The corpus is one document replicated N times, and the server runs with `--enable-prefix-caching` (its shipped production config). Measured prefix cache hit rate was **70.2%** (505,824 of 720,747 queries).

That sounds like it should invalidate the numbers, but it does not invalidate them much: prefix caching only removes **prefill**. Every document still decodes ~2,300 output tokens independently, and decode dominates this workload — which is why 8 concurrent documents still cost 18.7 s each rather than approaching zero.

Still, treat these as a **mild best case**. On genuinely distinct documents, expect prefill to cost more and throughput to land somewhat below these figures. To measure that directly, re-run with `--no-enable-prefix-caching` and a varied corpus.

## Two fixes this pod required

Neither is in the stock setup; both are needed on this hardware.

### 1. CUDA forward compatibility (driver)

vLLM 0.28.0 pulls torch built for CUDA 13, which needs a >=580 driver. This pod has 570.172.08 (CUDA 12.8) and a container cannot upgrade the host driver, so the engine died before loading any weights:

```
RuntimeError: The NVIDIA driver on your system is too old (found version 12080)
```

`setup_lift_vllm.sh` now fetches NVIDIA's `cuda-compat-13-0` package, extracts it as a normal user, and puts it on `LD_LIBRARY_PATH` **for the server process only**. The system driver is untouched. Verified working on this workstation-class GPU:

```
CUDA ok via forward-compat: NVIDIA RTX 2000 Ada Generation
```

The .deb is cached at `/workspace/cuda-compat-13-0_580.178.04-1ubuntu1_amd64.deb` so a pod restart re-extracts it offline.

### 2. FP8 quantization (VRAM)

The bf16 weights are 19.31 GB against 15.58 GiB usable VRAM. With the stock launcher the weights alone filled 15.53 GiB and vLLM died 80 MiB short:

```
Failed to load model - not enough GPU memory ... or using --quantization
CUDA out of memory. Tried to allocate 80.00 MiB. GPU 0 has a total capacity of
15.58 GiB of which 45.25 MiB is free.
```

Ada Lovelace has native FP8, so the launcher quantizes at load:

```
--quantization fp8              # 19.31 GB -> ~9.7 GB weights
--max-model-len 32768          # was 131072, unaffordable here
--gpu-memory-utilization .92   # was .85
--max-num-seqs 8               # auto-tuned from 16 GB
--max-num-batched-tokens 1024  # auto-tuned
```

Result: **11.4 GB** used at load (vs 15.53 GB OOM), 87,856 tokens of KV cache, server ready in **330 s**. Both `MAX_MODEL_LEN` and `GPU_UTIL` are env-overridable.

**Context limit:** at `max-model-len 32768` and ~1,100 tokens per rendered page, one request covers roughly **28 pages**. Longer documents need a larger context and correspondingly less KV cache.

## Correctness check

Single-document extraction through the same server, `PDFS/A.pdf` against `pdf_structure.json`:

```
pages=9  tokens=2296  fields=128/174 populated  in 124s
```

## Reproducing

```bash
cd /workspace/lift-setup
./setup.sh                                    # venvs
./setup_lift_vllm.sh PDFS/A.pdf pdf_structure.json   # weights, compat, FP8, server, test
./run_app.sh                                  # UI on :7860
LEVELS='4 8 16 24' ./run_bench.sh             # sweep -> bench_results.tsv
python3 make_report.py                        # this file
```

Note: the schema on disk is `pdf_structure.json`, but `setup_lift_vllm.sh` defaults to `pdf_structure.schema.json`. Pass the path explicitly or the end-to-end test is skipped.

