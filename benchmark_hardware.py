# benchmark_hardware.py
"""Reproducible hardware & speed benchmark for a live Marceline server.

Usage:
    python benchmark_hardware.py [--url http://127.0.0.1:8000]

Outputs a copy-pasteable Markdown row for the README Hardware Compatibility table.
"""

import argparse
import json
import time
import requests


BENCH_PROMPT = (
    "Explain in 4 concise bullet points how 4-bit NF4 quantization and FP16 embeddings "
    "can share an 8 GB VRAM GPU without running out of memory."
)


def format_readme_row(
    gpu_name: str,
    vram_total,
    backend: str,
    model: str,
    peak_vram,
    tok_s: float,
    ttft_s: float,
) -> str:
    """Format a 6-column Markdown row matching the README.md Benchmarks table."""
    has_vram = vram_total not in (None, "", "N/A")
    gpu_label = f"{gpu_name} ({vram_total} GB)" if has_vram else str(gpu_name)
    vram_label = f"{peak_vram} GB" if peak_vram not in (None, "", "N/A") else "N/A"
    return f"| {gpu_label} | `{backend}` | `{model}` | {vram_label} | ~{tok_s} tok/s | {ttft_s}s |"


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark a running Marceline instance")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Marceline base URL")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    status = requests.get(f"{base}/api/status", timeout=15).json()
    gpu = status.get("gpu") or {}
    gpu_name = gpu.get("name", "CPU / Non-NVIDIA")
    vram_total = gpu.get("vram_total_gb", "N/A")
    vram_used = gpu.get("vram_used_gb", "N/A")
    backend = status.get("backend", "unknown")
    model = status.get("model", "unknown")

    print(f"Connected to Marceline ({backend} | {model})")
    print(f"GPU: {gpu_name} | VRAM: {vram_used} / {vram_total} GB | Chunks: {status.get('total_chunks', 0)}")

    # 1. Measure streaming TTFT and generation speed via /v1/chat/completions
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    with requests.post(
        f"{base}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": BENCH_PROMPT}],
            "max_tokens": 180,
            "temperature": 0.0,
            "stream": True,
        },
        stream=True,
        timeout=120,
    ) as resp:
        resp.raise_for_status()
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            data_str = raw[5:].strip()
            if data_str == "[DONE]":
                break
            pkt = json.loads(data_str)
            delta = (pkt.get("choices") or [{}])[0].get("delta") or {}
            txt = delta.get("content")
            if txt:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(txt)
    t_end = time.perf_counter()

    full_text = "".join(chunks)
    est_tokens = max(1, len(full_text.split()) * 4 // 3)
    ttft_s = round((t_first - t0) if t_first else (t_end - t0), 2)
    gen_s = max(t_end - (t_first or t0), 1e-3)
    tok_s = round(est_tokens / gen_s, 1)

    # 2. Measure peak VRAM right after generation
    status_after = requests.get(f"{base}/api/status", timeout=15).json()
    gpu_after = status_after.get("gpu") or {}
    peak_vram = gpu_after.get("vram_used_gb", vram_used)

    print(f"\nStreaming /v1/chat/completions: TTFT={ttft_s}s | ~{est_tokens} tokens | ~{tok_s} tok/s | Peak VRAM={peak_vram} GB")
    print("\nMarkdown row for README.md:")
    print(format_readme_row(gpu_name, vram_total, backend, model, peak_vram, tok_s, ttft_s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
