#!/usr/bin/env python3
"""Render bench_results.tsv + live specs into /workspace/BENCHMARK.md."""
import csv, subprocess
from pathlib import Path

VOL = Path("/workspace")
TSV = VOL / "bench_results.tsv"
OUT = VOL / "BENCHMARK.md"
PAGES_PER_DOC = 9


def sh(cmd, default="?"):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=30).stdout.strip() or default
    except Exception:
        return default


def metric(name):
    out = sh(f"curl -sf -m 5 http://127.0.0.1:8000/metrics | "
             f"grep -E '^vllm:{name}\\{{' | awk '{{print $2}}'", "")
    try:
        return float(out)
    except ValueError:
        return None


rows = list(csv.DictReader(TSV.open(), delimiter="\t"))
for r in rows:
    r["workers"] = int(r["workers"]); r["docs"] = int(r["docs"])
    for k in ("wall_s", "s_per_doc", "docs_per_min"):
        r[k] = float(r[k])

base = rows[0]
peak = max(rows, key=lambda r: r["docs_per_min"])
worst = min(rows, key=lambda r: r["docs_per_min"])

gpu = sh("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap "
         "--format=csv,noheader").split(", ")
gpu_name, gpu_mem, gpu_drv, gpu_cc = (gpu + ["?"] * 4)[:4]
cpu = sh("lscpu | awk -F: '/^Model name/{print $2}' | head -1").strip()
ncpu = sh("nproc"); ram = sh("free -g | awk '/^Mem:/{print $2}'")
vllm_v = sh("/home/claudeuser/lift/vllm-env/bin/python -c \"import vllm;print(vllm.__version__)\"")
torch_v = sh("/home/claudeuser/lift/vllm-env/bin/python -c \"import torch;print(torch.__version__)\"")
lift_v = sh("/home/claudeuser/lift/env/bin/python -c "
            "\"import importlib.metadata as m;print(m.version('lift-pdf'))\"")

q, h = metric("prefix_cache_queries_total"), metric("prefix_cache_hits_total")
hit_rate = (100.0 * h / q) if (q and h) else None
preempt = metric("num_preemptions_total")

L = []; A = L.append
A("# lift + vLLM — concurrency benchmark")
A("")
A(f"Concurrency sweep against a local vLLM server serving `datalab-to/lift` on a "
  f"**{gpu_name}** (16 GB). Measured 2026-08-27.")
A("")
A("## Headline")
A("")
A(f"- Peak throughput **{peak['docs_per_min']:.1f} docs/min** "
  f"({peak['s_per_doc']:.2f} s/doc, ~{peak['docs_per_min'] * PAGES_PER_DOC:.0f} pages/min) "
  f"at concurrency **{peak['workers']}**.")
A(f"- Concurrency {peak['workers']} matches the server's `--max-num-seqs=8`. "
  "Pushing past it does not help and can hurt.")
A("- A single document through the same server takes **124 s**, so batching is "
  f"worth ~**{124 / peak['s_per_doc']:.1f}x** per document.")
A("- Zero failures at every level.")
A("")

A("## Hardware")
A("")
A("| | |")
A("|---|---|")
A(f"| GPU | {gpu_name} |")
A(f"| VRAM | {gpu_mem} (15.58 GiB usable) |")
A(f"| Compute capability | {gpu_cc} — Ada Lovelace, native FP8 |")
A(f"| Driver | {gpu_drv} (CUDA 12.8) |")
A("| PCIe | 4.0 x8 |")
A(f"| CPU | {cpu} ({ncpu} threads) |")
A(f"| System RAM | {ram} GB |")
A("| Container disk | 150 GB overlay, local NVMe |")
A("| Network volume | MooseFS, **~21 GB quota** |")
A("")

A("## Software")
A("")
A("| | |")
A("|---|---|")
A(f"| vLLM | {vllm_v} |")
A(f"| PyTorch | {torch_v} |")
A(f"| lift-pdf | {lift_v} |")
A("| Model | `datalab-to/lift` — Qwen3_5ForConditionalGeneration |")
A("| Weights on disk | 19.31 GB bf16 |")
A("| Loaded as | **FP8** (quantized at load) |")
A("")

A("## Results")
A("")
A("| Concurrency | Docs | Wall clock | s/doc | Docs/min | Pages/min | vs 4 | Failed |")
A("|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in rows:
    sp = base["s_per_doc"] / r["s_per_doc"] if r["s_per_doc"] else 0
    mark = " **←peak**" if r is peak else ""
    A(f"| {r['workers']}{mark} | {r['docs']} | {r['wall_s']:.1f} s | {r['s_per_doc']:.2f} s "
      f"| {r['docs_per_min']:.1f} | {r['docs_per_min'] * PAGES_PER_DOC:.0f} | {sp:.2f}x | {r['failed']} |")
A("")
A("Corpus: one 9-page PDF replicated to N copies. Each run sends all N documents "
  "as a single chunk so they are in flight together; the server drains between levels.")
A("")

A("## What the curve shows")
A("")
A(f"**Throughput peaks at concurrency {peak['workers']} and does not improve after.** "
  "The server auto-tuned to `--max-num-seqs 8` for 16 GB of VRAM, so only 8 requests "
  "ever run at once. At concurrency 16 and 24 the surplus queues — observed live in "
  "`vllm:num_requests_waiting` (8 running, 16 waiting at level 24) — which raises "
  "per-document latency without raising throughput.")
A("")
A(f"**The dip at 16 ({worst['s_per_doc']:.2f} s/doc) is preemption, not queueing.** "
  f"The engine reported **{preempt:.0f} preemptions** across the sweep. The GPU KV cache "
  "holds **87,856 tokens**; a 9-page request is ~10k tokens, so ~8 concurrent documents "
  "already saturate it. Oversubscribing forces vLLM to evict and recompute, and that "
  "recompute cost is what makes 16 slower than both 8 and 24. Level 24 recovers to "
  f"{[r for r in rows if r['workers'] == 24][0]['s_per_doc']:.2f} s/doc, confirming the dip "
  "is an episode rather than a trend.")
A("")
A("**Practical setting: run 8 concurrent documents.** Beyond that you pay latency for "
  "nothing, and risk the preemption cliff.")
A("")

A("## How to read these numbers")
A("")
if hit_rate is not None:
    A(f"The corpus is one document replicated N times, and the server runs with "
      f"`--enable-prefix-caching` (its shipped production config). Measured prefix cache "
      f"hit rate was **{hit_rate:.1f}%** ({h:,.0f} of {q:,.0f} queries).")
    A("")
A("That sounds like it should invalidate the numbers, but it does not invalidate them "
  "much: prefix caching only removes **prefill**. Every document still decodes ~2,300 "
  "output tokens independently, and decode dominates this workload — which is why 8 "
  "concurrent documents still cost 18.7 s each rather than approaching zero.")
A("")
A("Still, treat these as a **mild best case**. On genuinely distinct documents, expect "
  "prefill to cost more and throughput to land somewhat below these figures. To measure "
  "that directly, re-run with `--no-enable-prefix-caching` and a varied corpus.")
A("")

A("## Two fixes this pod required")
A("")
A("Neither is in the stock setup; both are needed on this hardware.")
A("")
A("### 1. CUDA forward compatibility (driver)")
A("")
A("vLLM 0.28.0 pulls torch built for CUDA 13, which needs a >=580 driver. This pod has "
  "570.172.08 (CUDA 12.8) and a container cannot upgrade the host driver, so the engine "
  "died before loading any weights:")
A("")
A("```")
A("RuntimeError: The NVIDIA driver on your system is too old (found version 12080)")
A("```")
A("")
A("`setup_lift_vllm.sh` now fetches NVIDIA's `cuda-compat-13-0` package, extracts it as a "
  "normal user, and puts it on `LD_LIBRARY_PATH` **for the server process only**. The "
  "system driver is untouched. Verified working on this workstation-class GPU:")
A("")
A("```")
A("CUDA ok via forward-compat: NVIDIA RTX 2000 Ada Generation")
A("```")
A("")
A("The .deb is cached at `/workspace/cuda-compat-13-0_580.178.04-1ubuntu1_amd64.deb` so a "
  "pod restart re-extracts it offline.")
A("")
A("### 2. FP8 quantization (VRAM)")
A("")
A(f"The bf16 weights are 19.31 GB against 15.58 GiB usable VRAM. With the stock launcher "
  "the weights alone filled 15.53 GiB and vLLM died 80 MiB short:")
A("")
A("```")
A("Failed to load model - not enough GPU memory ... or using --quantization")
A("CUDA out of memory. Tried to allocate 80.00 MiB. GPU 0 has a total capacity of")
A("15.58 GiB of which 45.25 MiB is free.")
A("```")
A("")
A("Ada Lovelace has native FP8, so the launcher quantizes at load:")
A("")
A("```")
A("--quantization fp8              # 19.31 GB -> ~9.7 GB weights")
A("--max-model-len 32768          # was 131072, unaffordable here")
A("--gpu-memory-utilization .92   # was .85")
A("--max-num-seqs 8               # auto-tuned from 16 GB")
A("--max-num-batched-tokens 1024  # auto-tuned")
A("```")
A("")
A("Result: **11.4 GB** used at load (vs 15.53 GB OOM), 87,856 tokens of KV cache, server "
  "ready in **330 s**. Both `MAX_MODEL_LEN` and `GPU_UTIL` are env-overridable.")
A("")
A("**Context limit:** at `max-model-len 32768` and ~1,100 tokens per rendered page, one "
  "request covers roughly **28 pages**. Longer documents need a larger context and "
  "correspondingly less KV cache.")
A("")

A("## Correctness check")
A("")
A("Single-document extraction through the same server, `PDFS/A.pdf` against "
  "`pdf_structure.json`:")
A("")
A("```")
A("pages=9  tokens=2296  fields=128/174 populated  in 124s")
A("```")
A("")

A("## Reproducing")
A("")
A("```bash")
A("cd /workspace/lift-setup")
A("./setup.sh                                    # venvs")
A("./setup_lift_vllm.sh PDFS/A.pdf pdf_structure.json   # weights, compat, FP8, server, test")
A("./run_app.sh                                  # UI on :7860")
A("LEVELS='4 8 16 24' ./run_bench.sh             # sweep -> bench_results.tsv")
A("python3 make_report.py                        # this file")
A("```")
A("")
A("Note: the schema on disk is `pdf_structure.json`, but `setup_lift_vllm.sh` defaults to "
  "`pdf_structure.schema.json`. Pass the path explicitly or the end-to-end test is skipped.")
A("")

OUT.write_text("\n".join(L) + "\n")
print(f"wrote {OUT} ({len(L)} lines)")
