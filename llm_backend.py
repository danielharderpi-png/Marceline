# llm_backend.py
"""Pluggable LLM inference backends for Marceline.

Supports two execution modes:
1. OpenAICompatibleBackend (default for lightweight installs):
   Talks to Ollama, LM Studio, llama-server, or any OpenAI-compatible HTTP endpoint
   with zero PyTorch/CUDA Python dependencies.
2. UnslothLocalBackend (MARCELINE_BACKEND=unsloth):
   Loads a 4-bit NF4 model directly into CUDA VRAM via Unsloth, with optional
   PEFT QLoRA adapter loading.
"""

import importlib.util
import json
import os
import subprocess
import sys
import threading
from typing import Any, Dict, Iterator, List, Optional

import requests

STOP_STRINGS = ["<|im_end|>", "<|endoftext|>"]


def get_gpu_vram_info() -> Optional[Dict[str, Any]]:
    """Return device-wide NVIDIA VRAM metrics via torch or nvidia-smi fallback."""
    gb = 1024 ** 3
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            used_b = total_b - free_b
            return {
                "name": torch.cuda.get_device_name(0),
                "vram_total_gb": round(total_b / gb, 2),
                "vram_used_gb": round(used_b / gb, 2),
                "vram_free_gb": round(free_b / gb, 2),
                "vram_used_percent": round(100.0 * used_b / total_b, 1),
            }
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 4:
                total_mb = float(parts[1])
                used_mb = float(parts[2])
                free_mb = float(parts[3])
                return {
                    "name": parts[0],
                    "vram_total_gb": round(total_mb / 1024.0, 2),
                    "vram_used_gb": round(used_mb / 1024.0, 2),
                    "vram_free_gb": round(free_mb / 1024.0, 2),
                    "vram_used_percent": round(100.0 * used_mb / max(total_mb, 1.0), 1),
                }
    except Exception:
        pass

    return None


class BaseLLMBackend:
    """Common interface implemented by all Marceline inference backends."""

    backend_name: str = "base"
    model_name: str = ""
    adapter_loaded: bool = False
    max_seq_length: int = 4096

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(1, len(text) // 4)

    def count_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        total = 4
        for msg in messages:
            total += 8 + self.count_tokens(msg.get("content", ""))
        return total

    def generate_sync(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 20,
        temperature: float = 0.0,
    ) -> str:
        raise NotImplementedError

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 768,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        raise NotImplementedError


class OpenAICompatibleBackend(BaseLLMBackend):
    """Lightweight HTTP backend for Ollama, LM Studio, llama.cpp server, or vLLM."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1",
        model_name: str = "qwen3:8b",
        api_key: str = "local",
        max_seq_length: int = 4096,
        backend_name: str = "ollama",
        timeout: int = 120,
    ):
        self.backend_name = backend_name
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.max_seq_length = max_seq_length
        self.adapter_loaded = False
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        stream: bool,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "stream": stream,
            "stop": STOP_STRINGS,
        }
        return payload

    def generate_sync(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 20,
        temperature: float = 0.0,
    ) -> str:
        payload = self._build_payload(messages, max_new_tokens, temperature, stream=False)
        resp = requests.post(
            self._chat_url(),
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return (msg.get("content") or "").strip()

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 768,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        payload = self._build_payload(messages, max_new_tokens, temperature, stream=True)
        try:
            with requests.post(
                self._chat_url(),
                headers=self._headers(),
                json=payload,
                stream=True,
                timeout=self.timeout,
            ) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if text:
                        yield text
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Cannot reach local LLM endpoint at {self._chat_url()} "
                f"(model='{self.model_name}'): {exc}. "
                "Ensure Ollama or your OpenAI-compatible server is running."
            ) from exc


class UnslothLocalBackend(BaseLLMBackend):
    """Self-contained 4-bit NF4 CUDA backend using Unsloth and optional PEFT LoRA."""

    def __init__(
        self,
        model_name: str = "LastMachine/Qwen3-8B-ZeroZero-Heretic",
        adapter_dir: Optional[str] = "./marceline_qwen3_lora",
        max_seq_length: int = 4096,
        load_in_4bit: bool = True,
        dtype: Any = None,
    ):
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

        # Unsloth on Windows with PyTorch 2.6+ uses native SDPA.
        sys.modules["xformers"] = None
        sys.modules["xformers.ops"] = None
        sys.modules["xformers.ops.fmha"] = None

        from peft import PeftModel
        from transformers import TextIteratorStreamer
        from unsloth import FastLanguageModel

        self._TextIteratorStreamer = TextIteratorStreamer
        self.backend_name = "unsloth"
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.adapter_loaded = False

        print(f"Loading Marceline model '{model_name}' into GPU memory (4-bit={load_in_4bit})...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=dtype,
            load_in_4bit=load_in_4bit,
        )

        no_adapter = os.environ.get("MARCELINE_NO_ADAPTER", "").strip().lower() in ("1", "true", "yes")
        if (
            not no_adapter
            and adapter_dir
            and os.path.isdir(adapter_dir)
            and os.path.isfile(os.path.join(adapter_dir, "adapter_config.json"))
        ):
            print(f"Loading PEFT LoRA adapter from '{adapter_dir}'...")
            model = PeftModel.from_pretrained(model, adapter_dir)
            self.adapter_loaded = True
        else:
            if adapter_dir and not no_adapter:
                print(
                    f"[info] LoRA adapter not found at '{adapter_dir}'; "
                    "running base model directly with Marceline persona prompt."
                )

        FastLanguageModel.for_inference(model)
        self.model = model
        self.tokenizer = tokenizer
        self.terminators = [tokenizer.convert_tokens_to_ids(s) for s in STOP_STRINGS]
        self.pad_token_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else self.terminators[-1]
        )

    def _apply_template(self, messages: List[Dict[str, str]], **kwargs: Any) -> Any:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                enable_thinking=False,
                **kwargs,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def count_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        ids = self._apply_template(messages, tokenize=True, add_generation_prompt=True)
        return len(ids)

    def generate_sync(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 20,
        temperature: float = 0.0,
    ) -> str:
        inputs = self._apply_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to("cuda")
        do_sample = temperature > 0.0
        gen_kwargs: Dict[str, Any] = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            max_length=None,
            do_sample=do_sample,
            eos_token_id=self.terminators,
            pad_token_id=self.pad_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
        output = self.model.generate(**gen_kwargs)
        decoded = self.tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        return decoded

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 768,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        inputs = self._apply_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to("cuda")

        streamer = self._TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        do_sample = temperature > 0.0
        generation_kwargs: Dict[str, Any] = dict(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            max_length=None,
            eos_token_id=self.terminators,
            pad_token_id=self.pad_token_id,
            do_sample=do_sample,
            repetition_penalty=1.05,
            use_cache=True,
        )
        if do_sample:
            generation_kwargs["temperature"] = temperature

        gen_thread = threading.Thread(target=self.model.generate, kwargs=generation_kwargs)
        gen_thread.start()

        stopped = False
        try:
            for token in streamer:
                for stop_str in STOP_STRINGS:
                    idx = token.find(stop_str)
                    if idx != -1:
                        token = token[:idx]
                        stopped = True
                if token:
                    yield token
                if stopped:
                    break
        finally:
            if stopped:
                for _ in streamer:
                    pass
            gen_thread.join()


def create_backend_from_env() -> BaseLLMBackend:
    """Instantiate the configured LLM backend from environment variables."""
    mode = os.environ.get("MARCELINE_BACKEND", "auto").strip().lower()
    max_seq = int(os.environ.get("MARCELINE_MAX_SEQ_LENGTH", "4096"))
    adapter_dir = os.environ.get("MARCELINE_ADAPTER_DIR", "./marceline_qwen3_lora")

    if mode == "auto":
        has_unsloth = importlib.util.find_spec("unsloth") is not None
        has_local_adapter = os.path.isfile(os.path.join(adapter_dir, "adapter_config.json"))
        mode = "unsloth" if (has_unsloth and has_local_adapter) else "ollama"

    if mode == "unsloth":
        model_name = os.environ.get(
            "MARCELINE_MODEL", "LastMachine/Qwen3-8B-ZeroZero-Heretic"
        )
        return UnslothLocalBackend(
            model_name=model_name,
            adapter_dir=adapter_dir,
            max_seq_length=max_seq,
        )

    if mode in ("ollama", "openai", "http"):
        base_url = os.environ.get("MARCELINE_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        model_name = os.environ.get("MARCELINE_MODEL", "qwen3:8b")
        api_key = os.environ.get("MARCELINE_LLM_API_KEY", "local")
        return OpenAICompatibleBackend(
            base_url=base_url,
            model_name=model_name,
            api_key=api_key,
            max_seq_length=max_seq,
            backend_name=mode,
        )

    raise ValueError(
        f"Unsupported MARCELINE_BACKEND='{mode}'. Use 'auto', 'ollama', 'openai', or 'unsloth'."
    )
