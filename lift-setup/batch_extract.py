#!/usr/bin/env python
"""Concurrent directory extraction against a running vLLM server.

lift's own CLI (extract_cli.py:131) loops files strictly sequentially and calls
model.generate([one_item]), so max-num-seqs on the server is never exercised.
This driver renders pages in a thread pool and hands generate_vllm a real batch,
which is the path its max_workers argument was written for.
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# lift's find_dotenv("local.env") searches upward from site-packages, not the cwd,
# so local.env must be loaded into the environment before lift.settings is imported.
from dotenv import load_dotenv
load_dotenv(Path(os.environ.get("VOLUME", "/workspace")) / "local.env")

from lift.extract import resolve_schema
from lift.input import load_file
from lift.model import InferenceManager
from lift.model.schema import BatchInputItem

EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".webp"}


def _render(args):
    """Render one file to page images. Runs in a separate PROCESS: pdfium is not
    thread-safe, and rendering concurrently in threads raises
    'PdfiumError: Failed to load page'."""
    path, cfg = args
    return load_file(path, cfg)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("output"); ap.add_argument("--schema", required=True)
    ap.add_argument("--workers", type=int, default=8, help="concurrent requests in flight")
    ap.add_argument("--chunk", type=int, default=40, help="files per batch")
    ap.add_argument("--page-range", default=None)
    a = ap.parse_args()

    inp, out = Path(a.input), Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in ([inp] if inp.is_file() else inp.iterdir()) if p.suffix.lower() in EXTS)
    schema = resolve_schema(a.schema)
    model = InferenceManager(method="vllm")   # no weights loaded locally
    cfg = {"page_range": a.page_range} if a.page_range else {}
    print(f"{len(files)} file(s), workers={a.workers}, chunk={a.chunk}")

    t0 = time.time(); done = 0; failed = 0
    for i in range(0, len(files), a.chunk):
        group = files[i:i + a.chunk]
        with ProcessPoolExecutor(max_workers=min(8, len(group))) as ex:
            page_sets = list(ex.map(_render, [(str(f), cfg) for f in group]))
        items = [BatchInputItem(images=pgs, prompt_type="direct", schema=schema)
                 for pgs in page_sets]
        ts = time.time()
        results = model.generate(items, max_workers=a.workers)
        el = time.time() - ts
        for f, pgs, r in zip(group, page_sets, results):
            (out / f"{f.stem}.json").write_text(json.dumps(r.extraction, indent=2))
            (out / f"{f.stem}_metadata.json").write_text(json.dumps(
                {"file_name": f.name, "num_pages": len(pgs),
                 "token_count": r.token_count, "error": r.error}, indent=2))
            done += 1; failed += bool(r.error)
        print(f"  chunk {i//a.chunk+1}: {len(group)} docs in {el:.1f}s ({el/len(group):.1f}s/doc)")
    t = time.time() - t0
    print(f"TOTAL {done} docs in {t:.1f}s ({t/max(done,1):.1f}s/doc), {failed} failed")

if __name__ == "__main__":
    main()
