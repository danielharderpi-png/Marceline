<div align="center">

# Marceline

**8 GB VRAM Air-Gapped RAG Workbench, OpenAI-Compatible Local Server & Deterministic Ops Console**

[![Python 3.12](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI + SSE](https://img.shields.io/badge/FastAPI-SSE_%2B_OpenAI_v1-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Dual Backend](https://img.shields.io/badge/Backend-Ollama_%7C_Unsloth_4bit-6366F1?style=flat-square)](#60-second-quick-start-lightweight-mode)
[![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB_Cosine-F59E0B?style=flat-square)](https://www.trychroma.com/)
[![VRAM Target](https://img.shields.io/badge/VRAM-8GB_Consumer_GPU-76B900?style=flat-square&logo=nvidia&logoColor=white)](#hardware-compatibility--measured-benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA043?style=flat-square)](LICENSE)

*A self-hosted local AI workbench built for real consumer hardware (6 GB to 12 GB GPUs, Apple Silicon, or CPU). Enforces strict source citations, header-bound table RAG, hallucination abstention, LAN mobile access, an OpenAI-compatible `/v1` API, and zero-token deterministic morning telemetry.*

</div>

---

<p align="center">
  <img src="assets/rag-citation-console.png" alt="Marceline RAG Console showing grounded multi-document citations, expanded ChromaDB context sources, and negative guardrail refusal" width="100%" />
</p>

## Hardware Compatibility & Measured Benchmarks

Real numbers captured with `python benchmark_hardware.py` (LLM + RAG embeddings loaded concurrently):

| GPU | VRAM | Backend | Model | Peak VRAM | Gen Speed | TTFT |
| --- | --- | --- | --- | --- | --- | --- |
| NVIDIA GeForce RTX 3060 Ti | 8.0 GB | `unsloth` | `LastMachine/Qwen3-8B-ZeroZero-Heretic` (4-bit NF4 + QLoRA + FP16 MiniLM) | 7.48 GB | ~8.0 tok/s | 2.13s |

**Recommended presets by hardware tier:**
- **6 GB VRAM / Apple Silicon / AMD / CPU:** Lightweight `ollama` backend (`MARCELINE_MODEL=qwen3:4b`, zero PyTorch required).
- **8 GB VRAM (RTX 3060 Ti / 4060):** Lightweight `ollama` (`qwen3:8b`) or self-contained `unsloth` 4-bit (`LastMachine/Qwen3-8B-ZeroZero-Heretic`, `MARCELINE_MAX_SEQ_LENGTH=4096`).
- **12+ GB VRAM (RTX 3060 12 GB / 4070+):** Either backend with `MARCELINE_MAX_SEQ_LENGTH=8192`.

*Want to add your GPU to this table? Run `python benchmark_hardware.py` and open a PR (see [CONTRIBUTING.md](CONTRIBUTING.md)).*

---

## Why Marceline Exists

Most local LLM wrappers are thin chat UIs wrapped around naive fixed-size chunking. In real engineering environments, they break down in three predictable ways:

1. **Uncited Answers & Confident Hallucinations:** Standard RAG pipelines stuff low-similarity chunks into the prompt and let the model fabricate missing runbook numbers. Marceline enforces a `0.95` cosine distance cutoff, binds markdown table headers to every serialized row, injects inline `[source_file - section]` citations, and explicitly refuses when the indexed corpus lacks the answer.
2. **VRAM Exhaustion on 8 GB Consumer GPUs:** Running an 8B LLM and a dense embedding model simultaneously on an RTX 3060 Ti requires deliberate memory budgeting. Marceline uses an `asyncio.Lock` GPU execution guard, reverse-chronological token budget pruning, and dual backends (zero-PyTorch Ollama/OpenAI HTTP + ONNX MiniLM by default, or self-contained Unsloth 4-bit NF4 + FP16 CUDA MiniLM).
3. **Fragmented Morning Ops Checks:** Rather than burning tokens on tool-calling loops to inspect CI pipelines, GPU headroom, and technical feeds, deterministic Python workers (`collectors.py`) gather system vitals, GitHub Actions workflow runs, and RSS/Atom feeds concurrently in a `ThreadPoolExecutor` before handing a single compact JSON snapshot to the local model.

---

## 60-Second Quick Start (Lightweight Mode)

No PyTorch or CUDA wheel wrestling required. Works on Windows, macOS, and Linux with Ollama, LM Studio, or any OpenAI-compatible local server.

### 1. Pull a local model (Ollama example)

```bash
ollama pull qwen3:8b
# Or for 6 GB VRAM / laptops: ollama pull qwen3:4b
```

### 2. Install & Bootstrap

**Windows (PowerShell):**
```powershell
git clone https://github.com/danielharderpi-png/Marceline.git
cd Marceline
.\install.ps1
```

**Linux / macOS:**
```bash
git clone https://github.com/danielharderpi-png/Marceline.git
cd Marceline
chmod +x install.sh
./install.sh
```

`install.ps1` / `install.sh` creates `.venv`, installs the lightweight core (`requirements.txt`), detects your GPU/VRAM via `bootstrap.py`, generates sample technical docs, and indexes them into ChromaDB.

### 3. Launch Marceline

```bash
python server.py
# Open http://127.0.0.1:8000
```

To expose the mobile-friendly UI on your local network (LAN):

```powershell
$env:MARCELINE_HOST = "0.0.0.0"
python server.py
```

---

## NVIDIA Unsloth 4-Bit & Optional QLoRA Mode

If you have an NVIDIA CUDA GPU (`>= 8 GB VRAM`) and want self-contained 4-bit NF4 inference plus local QLoRA fine-tuning without Ollama:

```powershell
# Install PyTorch for your CUDA version, then:
.\install.ps1 -Unsloth
# Or: pip install -r requirements-unsloth.txt

$env:MARCELINE_BACKEND = "unsloth"
python server.py
```

- By default, `unsloth` mode loads `LastMachine/Qwen3-8B-ZeroZero-Heretic` in 4-bit NF4.
- **LoRA adapter is optional:** If `./marceline_qwen3_lora` exists, it is loaded automatically; otherwise Marceline runs the base model directly with the Marceline persona system prompt.
- **Fine-tune your own persona on 8 GB VRAM:** Edit `training_data.jsonl` and run `python build_marceline.py` (Unsloth 4-bit QLoRA, `r=16`, `adamw_8bit`, response-only loss masking).

---

## OpenAI-Compatible Local API (`/v1`)

Marceline exposes `/v1/models` and `/v1/chat/completions` (streaming and non-streaming) sharing the same loaded model and GPU lock. Point Cursor, Continue, Cline, or any OpenAI SDK client directly at `http://127.0.0.1:8000/v1`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:8b",
    "messages": [{"role": "user", "content": "Give me 3 rules for 8 GB VRAM RAG."}],
    "stream": false
  }'
```

---

## Configuration (Environment Variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `MARCELINE_BACKEND` | `auto` | `ollama`, `openai`, `unsloth`, or `auto` (uses `unsloth` if installed with local adapter, else `ollama`). |
| `MARCELINE_LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible endpoint for Ollama, LM Studio, or `llama-server`. |
| `MARCELINE_MODEL` | `qwen3:8b` / `LastMachine/Qwen3-8B-ZeroZero-Heretic` | Model ID for the active backend. |
| `MARCELINE_ADAPTER_DIR` | `./marceline_qwen3_lora` | Optional PEFT LoRA adapter directory (Unsloth mode). |
| `MARCELINE_NO_ADAPTER` | `0` | Set to `1` to force base-model-only mode even if an adapter directory exists. |
| `MARCELINE_MAX_SEQ_LENGTH` | `4096` | Context window budget for prompt pruning. |
| `MARCELINE_HOST` | `127.0.0.1` | Bind host (`0.0.0.0` for LAN mobile UI). |
| `MARCELINE_PORT` | `8000` | HTTP server port. |

*(Optional Morning Briefing config: copy `collectors_config.example.json` to `collectors_config.json` and add your GitHub repos / RSS feeds. Set `GITHUB_TOKEN` for private repo CI status.)*

---

## Feature Walkthrough

### 1. Grounded RAG, Pronoun Resolution & Hallucination Guardrails

- **Anaphoric Query Rewriting (`resolve_query_with_history`):** Detects pronouns and relative references (`it`, `that`, `previous`, `former`) in follow-up turns and runs a deterministic rewrite pass against recent history before querying ChromaDB.
- **Header-Bound Table Serialization (`format_table_for_rag`):** Parses markdown and pipe-delimited tables and rewrites every row as `Header: Cell` pairs so table columns never detach during chunking.
- **Inspectable Provenance & Abstention:** Every grounded answer carries inline `[source_file - section]` badges plus a collapsible **Sources** drawer. When no chunk clears the cosine threshold, Marceline abstains instead of fabricating figures.

### 2. Deterministic Morning Briefing & Rig Telemetry

<p align="center">
  <img src="assets/morning-briefing.png" alt="Marceline Morning Briefing synthesizing GitHub Actions CI status, GPU VRAM vitals, and frontier AI feeds" width="100%" />
</p>

Triggered via **Morning Briefing** or natural phrases (*"catch me up"*, *"health check"*, *"system status"*), `collectors.py` runs outside `inference_lock` via `asyncio.to_thread(collect_all)` to gather GitHub Actions CI status, host RAM/disk/GPU VRAM vitals (via CUDA or `nvidia-smi`), and configured RSS/Atom feeds with per-collector fault isolation.

### 3. Content-Addressable Knowledge Base & Audit Timeline

<p align="center">
  <img src="assets/document-manager-audit.png" alt="Knowledge Base Document Manager modal, Log Retention TTL settings drawer, and upload confirmation toast" width="100%" />
</p>

- **SHA-256 Incremental Sync (`sync_docs_folder`):** Hashes `.txt`, `.md`, `.pdf`, and `.docx` files on disk and only re-embeds new or modified files; deleted files are purged automatically.
- **In-Memory Audit Scrubber:** Logs `UPLOAD`, `DELETE`, `QUERY`, `WEB`, and `SESSION` events with a user-configurable retention TTL (15 minutes to 7 days).
- **One-Click VRAM Release:** `POST /api/shutdown` terminates the daemon cleanly and frees GPU memory.

### 4. Automated 22-Scenario Adversarial Benchmark Suite

<p align="center">
  <img src="assets/benchmark-validation.png" alt="Automated 22-question Northstar Warehouse SOP Validation Benchmark runner and category breakdown" width="100%" />
</p>

`evaluate_benchmark.py` streams all 22 scenarios from `benchmark.json` (**Northstar Warehouse SOP Validation Benchmark v1.2**) against `POST /api/chat` and grades direct lookups, shop-floor slang, multi-step safety procedures, cross-document synthesis, and negative guardrail refusals.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Ingestion ["1. Local Document Ingestion (rag_manager.py)"]
        Docs["Local Files (.txt, .md, .pdf, .docx)"] --> Hash["SHA-256 Content Hash Diff"]
        Hash --> Split["Regex Section Splitter &<br/>Header-Bound Table Serializer"]
        Split --> Embed["ONNX MiniLM (Zero-PyTorch Default)<br/>or Local FP16 CUDA MiniLM"]
        Embed --> Chroma[("ChromaDB Persistent Store<br/>hnsw:space = cosine")]
    end

    subgraph Inference ["2. Query, Budget & Dual-Backend Core (server.py + llm_backend.py)"]
        User["Web / LAN Mobile Console"] --> Router{"Route Intent"}
        DevTools["Cursor / Continue / OpenAI SDK"] --> OpenAI["/v1/chat/completions"]
        Router -- "RAG Query" --> Rewrite["Pronoun Trigger &<br/>T=0 Query Rewriter"]
        Rewrite --> Retrieve["Top-7 Cosine Retrieval<br/>(Distance <= 0.95)"]
        Retrieve --> Chroma
        Retrieve --> Budget["Reverse-Chronological<br/>Token Budget Pruner"]
        Router -- "Morning Briefing" --> Collectors["ThreadPoolExecutor Collectors<br/>(Vitals + GitHub CI + RSS)"]
        Collectors --> Budget
        Budget --> Lock["asyncio.Lock() GPU Guard"]
        OpenAI --> Lock
        Lock --> LLM["Ollama / OpenAI HTTP Backend<br/>or Unsloth 4-Bit NF4 + Optional LoRA"]
        LLM --> SSE["SSE Streaming Response"]
    end
```

---

## Testing & Verification

```bash
# 1. Automated unit & API tests (zero GPU required)
python -m unittest discover -s tests -v

# 2. Hardware doctor
python bootstrap.py --check

# 3. Live hardware benchmark (with server.py running)
python benchmark_hardware.py

# 4. 22-scenario adversarial RAG benchmark (with server.py running)
python evaluate_benchmark.py
```

---

## Upstream Attribution & License

- **Marceline code:** [MIT License](LICENSE) (Daniel Harder).
- **Default Unsloth base model:** [`LastMachine/Qwen3-8B-ZeroZero-Heretic`](https://huggingface.co/LastMachine/Qwen3-8B-ZeroZero-Heretic) (Apache 2.0), derived from [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) (Apache 2.0).
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0) / ChromaDB ONNX MiniLM.
