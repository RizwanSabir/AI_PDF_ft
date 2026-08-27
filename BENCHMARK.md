# lift + vLLM concurrency benchmark — NVIDIA A40

Measured 2026-08-26 on a RunPod pod, `datalab-to/lift` served natively by vLLM 0.28.0.
Every run completed with **0 failures**.

---

## 1. Hardware

| Component | Spec |
|---|---|
| GPU | NVIDIA A40 |
| VRAM | 46,068 MiB (45.0 GiB), GDDR6 w/ ECC |
| Compute capability | 8.6 (Ampere, GA102) |
| PCIe | Gen4 ×16 |
| Driver | 570.195.03 (CUDA 12.8) |
| CPU | 2× Intel Xeon Gold 6342 @ 2.80 GHz — 24 c / 48 t each, **96 threads total** |
| System RAM | 503 GiB |
| OS / kernel | Ubuntu 22.04.5 LTS / 6.8.0-65-generic |

## 2. Software

| Component | Version |
|---|---|
| vLLM | 0.28.0 |
| PyTorch | 2.13.0+cu130 (CUDA 13.0 build) |
| Python | 3.12 |
| Model | `datalab-to/lift` (`Qwen3_5ForConditionalGeneration`), bfloat16 |
| CUDA forward-compat | `cuda-compat-13-0` 580.178.04 — **required**, see §7 |

### Server flags

```
--dtype bfloat16  --no-enforce-eager  --max-model-len 131072
--max-num-seqs 32  --max-num-batched-tokens 4096
--gpu-memory-utilization 0.85  --enable-prefix-caching
--mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 861696}'
--limit-mm-per-prompt '{"image": 64}'
```

Engine init 195s (29.9s compile). Model weights 17.66 GiB.
**GPU KV cache: 611,155 tokens.**

## 3. Method

For each concurrency level **N**, a corpus of N documents was submitted with
`batch_extract.py --workers N --chunk N` — one batch, so all N documents are in
flight simultaneously and concurrency equals corpus size. N=32 is exactly the
server's `--max-num-seqs`.

A warm-up extraction ran first so every level starts with an equally warm prefix
cache. Without it, N=4 would have run cold and N=32 warm, and the "scaling" curve
would have measured cache state rather than concurrency.

- **wall** — end-to-end, including CPU-side PDF→image rendering.
- **infer** — `model.generate` only, i.e. pure GPU serving time.
- Unit document: **9 pages, 2,333 output tokens**.

## 4. Results

| N | wall (s) | infer (s) | s/doc | docs/min | pages/s | output tok/s | speedup | scaling eff. |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 76.1 | 74.3 | 76.10 | 0.79 | 0.118 | 31.4 | 1.0× | 100% |
| 4 | 82.8 | 81.0 | 20.70 | 2.90 | 0.435 | 115.2 | 3.7× | 92% |
| 8 | 86.1 | 83.9 | 10.76 | 5.57 | 0.836 | 222.5 | 7.1× | 89% |
| 16 | 100.9 | 97.8 | 6.31 | 9.51 | 1.427 | 381.7 | 12.2× | 76% |
| 24 | 121.5 | 117.3 | 5.06 | 11.85 | 1.778 | 477.3 | 15.2× | 63% |
| 32 | 136.9 | 131.6 | **4.28** | **14.02** | **2.104** | **567.3** | **18.1×** | 56% |

Speedup and scaling efficiency are computed on `infer` time against the N=1
baseline; efficiency is speedup ÷ N.

### Sustained rates at N=32

- **841 documents/hour**
- **7,573 pages/hour**
- 567 output tokens/s

### Supporting measurements

| Metric | Value |
|---|---|
| Peak GPU memory | 39,552 MiB (all levels) |
| Peak KV cache usage | **26.3%** |
| Peak concurrent requests served | 32 |
| Peak queue depth | 4 |
| Avg GPU utilisation | 96% (N=4) → 90% (N=32) |
| PDF render (CPU) share of wall | 2.2% (N=4) → 3.9% (N=32) |

## 5. Analysis

**Throughput scales 18.1× from sequential to N=32, but the per-request return
falls off sharply.** Efficiency holds at ~90% through N=8, then decays: 76% at
N=16, 63% at N=24, 56% at N=32. The knee is between N=8 and N=16.

Read that alongside the wall-clock column: going 4→32 documents is **8× the work
for 1.65× the wall time**. Batching is strongly worth doing — but past N≈16 you
are buying throughput with latency, since per-document time never improves
faster than the batch grows.

**The workload is decode-bound, not prefill-bound.** A single document takes
74.3s warm vs 75.2s cold — caching the entire image prefill saves under a second.
The 2,333 output tokens dominate. This is why GPU utilisation stays at 90-96%
throughout and why throughput keeps climbing to N=32 instead of collapsing.

**Rendering is not a bottleneck.** pdfium page rendering accounts for 1.8-5.3s of
wall time (≈4% at N=32), spread across a process pool on 96 threads.

### `--max-num-seqs 32` is the binding constraint, not memory

At N=32 the server reported `Running: 32 reqs` with a queue forming
(`Waiting: 4`), while **KV cache usage peaked at only 26.3%** of 611,155 tokens
and GPU memory never moved off its preallocated floor. The GPU still had roughly
three-quarters of its KV capacity idle at maximum load.

The sweep therefore did not find this configuration's ceiling — it found the
`--max-num-seqs` wall. Raising it (64 is a reasonable next step) should extend
the curve further, at continued cost to per-document latency.

Note that **peak GPU memory is constant at ~39.3 GiB across every level** because
it is vLLM's preallocated pool (`0.85 × 46,068 MiB ≈ 39,158 MiB`), not live
demand. It is not a concurrency signal and should not be read as one.

## 6. Caveats — read before quoting these numbers

1. **`/workspace/PDFS_bench` is 8 byte-identical copies of one file.** All eight
   share md5 `caefc17656b6da3adfc8935af2525028`, which is also `/workspace/PDFS/A.pdf`.
   The 16/24/32 levels were built by replicating it further, as only 8 files exist.
2. **Prefix caching inflates these figures by ~10%.** Measured directly: the same
   8-document distinct corpus took **92.2s cold vs 82.9s warm** — 10.1% saved,
   1.11× speedup. Cumulative server hit rate reached 92.5%. The effect is modest
   *because* the workload is decode-bound; on a prefill-heavy workload it would be
   far larger. Against a fully cold cache, expect roughly 10% worse than the table.
3. **Every document is identical in shape** (9 pages, 2,333 tokens), so the
   variance a real mixed corpus produces — stragglers pinning a batch, uneven
   decode lengths — is absent here. Real-world scaling efficiency will be lower.
4. A distinct-corpus control at N=8 (48 pages across 5 unique documents) ran
   94.6s wall / 92.2s infer. It is **not** directly comparable to the identical
   N=8 row: it has fewer pages and fewer tokens. Use the cold-vs-warm figure in
   point 2 for the cache effect, not this comparison.

## 7. Reproducing

The A40's host driver is 570.x (CUDA 12.8), but vLLM 0.28.0 pulls a torch built
against CUDA 13, which needs a ≥580 driver. Without NVIDIA's `cuda-compat-13-0`
forward-compatibility layer on `LD_LIBRARY_PATH`, the engine core dies at
`init_device()` with `RuntimeError: The NVIDIA driver on your system is too old
(found version 12080)`. `setup_lift_vllm.sh` installs and wires this up
automatically; see the README gotchas.

```bash
./setup_lift_vllm.sh          # weights, compat layer, server, end-to-end test
./run_app.sh                  # web UI on :7860
./bench_runs/run_bench.sh     # this sweep
```

Artifacts: `bench_runs/results.csv`, per-run `log_*.txt`, per-run GPU samples
`gpu_*.csv`, extracted JSON in `bench_runs/out_*/`.
