# bootstrap.py
"""First-run hardware detector, dependency doctor, and sample knowledge base bootstrap."""

import argparse
import os
import platform
import subprocess
import sys

import requests

from llm_backend import get_gpu_vram_info


def recommend_preset(vram_gb: float) -> str:
    if vram_gb <= 0:
        return "CPU / Apple Silicon / AMD -> Ollama default (e.g. MARCELINE_MODEL=qwen3:4b or qwen3:8b)"
    if vram_gb < 7.0:
        return "6 GB VRAM tier -> Ollama qwen3:4b or MARCELINE_MAX_SEQ_LENGTH=2048"
    if vram_gb < 11.0:
        return "8 GB VRAM tier (RTX 3060 Ti / 4060) -> Ollama qwen3:8b OR Unsloth 4-bit Qwen3-8B (MAX_SEQ_LENGTH=4096)"
    return "12+ GB VRAM tier -> Ollama qwen3:8b/14b OR Unsloth 4-bit (MAX_SEQ_LENGTH=8192)"


def check_ollama(base_url: str) -> bool:
    tags_url = base_url.replace("/v1", "").rstrip("/") + "/api/tags"
    try:
        resp = requests.get(tags_url, timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Marceline hardware check and first-run bootstrap")
    parser.add_argument("--check", action="store_true", help="Only run diagnostics without generating/indexing sample docs")
    args = parser.parse_args()

    print("=== Marceline Hardware & Environment Check ===")
    print(f"OS:     {platform.system()} {platform.release()}")
    print(f"Python: {sys.version.split()[0]}")

    gpu = get_gpu_vram_info()
    if gpu:
        print(
            f"GPU:    {gpu['name']} "
            f"({gpu['vram_total_gb']} GB total, {gpu['vram_free_gb']} GB free)"
        )
        vram_gb = float(gpu["vram_total_gb"])
    else:
        print("GPU:    No NVIDIA CUDA GPU detected (Ollama / Apple Silicon / CPU mode supported)")
        vram_gb = 0.0

    print(f"Preset: {recommend_preset(vram_gb)}")

    base_url = os.environ.get("MARCELINE_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    ollama_up = check_ollama(base_url)
    print(f"Ollama: {'reachable' if ollama_up else 'not detected at ' + base_url}")

    has_adapter = os.path.isfile(os.path.join("marceline_qwen3_lora", "adapter_config.json"))
    print(f"LoRA:   {'found (./marceline_qwen3_lora)' if has_adapter else 'not found (optional; base model + persona prompt will be used)'}")

    has_local_minilm = os.path.isdir(os.path.join("models", "all-MiniLM-L6-v2"))
    print(
        f"Embed:  {'local ./models/all-MiniLM-L6-v2' if has_local_minilm else 'ChromaDB built-in ONNX MiniLM (zero-PyTorch)'}"
    )

    if args.check:
        return 0

    docs_dir = "docs"
    os.makedirs(docs_dir, exist_ok=True)
    existing_docs = [
        f for f in os.listdir(docs_dir)
        if not f.startswith(".") and os.path.isfile(os.path.join(docs_dir, f))
    ]
    if not existing_docs and os.path.isfile("make_test_docs.py"):
        print("\nGenerating sample technical documents in ./docs ...")
        subprocess.check_call([sys.executable, "make_test_docs.py"])

    print("\nSyncing ./docs into ChromaDB vector store ...")
    subprocess.check_call([sys.executable, "rag_manager.py"])

    print("\nBootstrap complete! Launch Marceline with:")
    if ollama_up:
        print("  python server.py")
    else:
        print("  1. Start Ollama and pull a model:  ollama pull qwen3:8b")
        print("  2. Launch Marceline:               python server.py")
        print("  (Or for NVIDIA Unsloth 4-bit mode: MARCELINE_BACKEND=unsloth python server.py)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
