<div align="center">

# Marceline

**8 GB VRAM Air-Gapped RAG Workbench, OpenAI-Compatible `/v1` Server & Ops Console**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI + SSE](https://img.shields.io/badge/FastAPI-SSE_%2B_OpenAI_v1-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Dual Backend](https://img.shields.io/badge/Backend-Ollama_%7C_Unsloth_4bit-6366F1?style=flat-square)](#quick-start)
[![CI](https://github.com/danielharderpi-png/Marceline/actions/workflows/ci.yml/badge.svg)](https://github.com/danielharderpi-png/Marceline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA043?style=flat-square)](LICENSE)

</div>

<p align="center">
  <img src="assets/rag-citation-console.png" alt="Marceline RAG Console with inline citations and guardrail refusal" width="100%" />
</p>

Self-hosted local AI workbench built for consumer hardware (6 GB to 12+ GB GPUs, Apple Silicon, or CPU).

- **Grounded RAG with Refusal:** `0.95` cosine cutoff, header-bound table chunking, pronoun query rewriting, inline `[source - section]` citations, and strict abstention when the docs lack the answer.
- **Dual Backends:** Zero-PyTorch default via Ollama / LM Studio + ONNX MiniLM, or self-contained Unsloth 4-bit NF4 + optional QLoRA on NVIDIA CUDA.
- **OpenAI-Compatible `/v1` API:** Exposes `/v1/models` and `/v1/chat/completions` behind one `asyncio.Lock` GPU guard for Cursor, Continue, Cline, or any OpenAI SDK.
- **Deterministic Morning Briefing:** Concurrent Python collectors gather RAM/disk, GPU VRAM (`torch` or `nvidia-smi`), GitHub Actions CI, and RSS feeds without burning tool-call tokens.

## Quick Start

```bash
# 1. Pull a local model (or qwen3:4b for 6 GB VRAM / laptops)
ollama pull qwen3:8b

# 2. Clone & bootstrap (creates .venv, indexes sample docs)
git clone https://github.com/danielharderpi-png/Marceline.git
cd Marceline
./install.sh          # Windows PowerShell: .\install.ps1

# 3. Launch (http://127.0.0.1:8000)
python server.py
```

- **LAN mobile UI:** set `MARCELINE_HOST=0.0.0.0` before `python server.py`.
- **IDE / OpenAI SDK:** point your client base URL to `http://127.0.0.1:8000/v1`.
- **Unsloth 4-bit CUDA mode:** run `.\install.ps1 -Unsloth` (or `pip install -r requirements-unsloth.txt`) and set `MARCELINE_BACKEND=unsloth`. Optional QLoRA fine-tuning: edit `training_data.jsonl` and run `python build_marceline.py`.

## Benchmarks & Hardware

Measured with `python benchmark_hardware.py` (LLM + RAG embeddings loaded concurrently) and `python evaluate_benchmark.py` (**22 / 22** on the Northstar SOP Benchmark v1.2):

| GPU | Backend | Model | Peak VRAM | Speed | TTFT |
| --- | --- | --- | --- | --- | --- |
| RTX 3060 Ti (8 GB) | `unsloth` | Qwen3 8B 4-bit NF4 + QLoRA + FP16 MiniLM | 7.48 GB | ~8.0 tok/s | 2.13s |

> Running Marceline on another GPU, Apple Silicon, or CPU? Run `python benchmark_hardware.py` and share your row in [Community Hardware Benchmarks (#1)](https://github.com/danielharderpi-png/Marceline/issues/1)!

- **6 GB / Apple Silicon / CPU:** `ollama` + `qwen3:4b` (no PyTorch required)
- **8 GB (RTX 3060 Ti / 4060):** `ollama` (`qwen3:8b`) or `unsloth` (`MARCELINE_MAX_SEQ_LENGTH=4096`)
- **12+ GB (RTX 3060 12G / 4070+):** either backend with `MARCELINE_MAX_SEQ_LENGTH=8192`

## Verify & Test

```bash
python -m unittest discover -s tests -v   # Zero-GPU API & backend tests
python bootstrap.py --check               # Hardware doctor
python benchmark_hardware.py              # Live VRAM / tok/s / TTFT check
python evaluate_benchmark.py              # 22-scenario adversarial RAG suite
```

<details>
<summary><strong>Environment Variables & Optional Config</strong></summary>

| Variable | Default | Purpose |
| --- | --- | --- |
| `MARCELINE_BACKEND` | `auto` | `ollama`, `openai`, `unsloth`, or `auto` |
| `MARCELINE_LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible local LLM endpoint |
| `MARCELINE_MODEL` | `qwen3:8b` | Model ID (`LastMachine/Qwen3-8B-ZeroZero-Heretic` in Unsloth mode) |
| `MARCELINE_ADAPTER_DIR` | `./marceline_qwen3_lora` | Optional PEFT LoRA adapter path |
| `MARCELINE_NO_ADAPTER` | `0` | Set `1` to skip loading a local adapter |
| `MARCELINE_MAX_SEQ_LENGTH` | `4096` | Context window budget for prompt pruning |
| `MARCELINE_HOST` / `MARCELINE_PORT` | `127.0.0.1` / `8000` | Server bind address and port |
| `MARCELINE_API_KEY` | *(unset)* | Optional Bearer token required on `/v1/*` and mutating `/api/*` endpoints (recommended when `MARCELINE_HOST=0.0.0.0`) |

For Morning Briefing repos/feeds, copy `collectors_config.example.json` to `collectors_config.json` (and set `GITHUB_TOKEN` for private CI status).

</details>

## License

MIT License (see [LICENSE](LICENSE)). Default Unsloth base model: [`LastMachine/Qwen3-8B-ZeroZero-Heretic`](https://huggingface.co/LastMachine/Qwen3-8B-ZeroZero-Heretic) (Apache 2.0, derived from `Qwen/Qwen3-8B`). Embeddings: `all-MiniLM-L6-v2` (Apache 2.0).
