import json
import os
import unittest
from unittest.mock import MagicMock, patch

os.environ["MARCELINE_SKIP_STARTUP_LOAD"] = "1"

from fastapi.testclient import TestClient  # noqa: E402
import benchmark_hardware  # noqa: E402
import collectors  # noqa: E402
import llm_backend  # noqa: E402
import rag_manager  # noqa: E402
import server  # noqa: E402
import tempfile


class FakeBackend(llm_backend.BaseLLMBackend):
    backend_name = "mock"
    model_name = "mock-qwen3-8b"
    adapter_loaded = False
    max_seq_length = 4096

    def generate_sync(self, messages, max_new_tokens=20, temperature=0.0):
        return "Mock sync reply"

    def stream_chat(self, messages, max_new_tokens=768, temperature=0.0):
        for chunk in ["Hello ", "from ", "Marceline."]:
            yield chunk


class FakeCollection:
    def count(self):
        return 2

    def get(self, include=None):
        return {"metadatas": [{"source_file": "sop.md"}, {"source_file": "runbook.txt"}]}


class TestMarcelineAPIAndBackends(unittest.TestCase):
    def setUp(self):
        server.llm_backend = FakeBackend()
        server.knowledge_col = FakeCollection()
        self.client = TestClient(server.app)

    def test_status_endpoint_reports_backend_and_chunks(self):
        resp = self.client.get("/api/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "online")
        self.assertEqual(data["backend"], "mock")
        self.assertEqual(data["model"], "mock-qwen3-8b")
        self.assertFalse(data["adapter_loaded"])
        self.assertEqual(data["total_chunks"], 2)
        self.assertEqual(data["indexed_files"], ["runbook.txt", "sop.md"])

    def test_openai_models_endpoint(self):
        resp = self.client.get("/v1/models")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["object"], "list")
        self.assertEqual(data["data"][0]["id"], "mock-qwen3-8b")

    def test_openai_chat_completions_non_streaming(self):
        resp = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "mock-qwen3-8b",
                "messages": [{"role": "user", "content": "ping"}],
                "stream": False,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["object"], "chat.completion")
        self.assertEqual(data["choices"][0]["message"]["content"], "Mock sync reply")
        self.assertGreater(data["usage"]["total_tokens"], 0)

    def test_openai_chat_completions_streaming(self):
        resp = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "mock-qwen3-8b",
                "messages": [{"role": "user", "content": "ping"}],
                "stream": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        lines = [ln for ln in resp.text.splitlines() if ln.startswith("data:")]
        self.assertEqual(lines[-1], "data: [DONE]")
        collected = []
        for ln in lines[:-1]:
            pkt = json.loads(ln[5:].strip())
            txt = pkt["choices"][0]["delta"].get("content")
            if txt:
                collected.append(txt)
        self.assertEqual("".join(collected), "Hello from Marceline.")

    def test_openai_compatible_backend_stream_parsing(self):
        mock_resp = MagicMock()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.raise_for_status.return_value = None
        mock_resp.iter_lines.return_value = [
            'data: {"choices":[{"delta":{"content":"Hi "}}]}',
            'data: {"choices":[{"delta":{"content":"there"}}]}',
            "data: [DONE]",
        ]
        backend = llm_backend.OpenAICompatibleBackend(
            base_url="http://127.0.0.1:11434/v1",
            model_name="qwen3:8b",
        )
        with patch("llm_backend.requests.post", return_value=mock_resp):
            out = list(backend.stream_chat([{"role": "user", "content": "hi"}]))
        self.assertEqual("".join(out), "Hi there")

    def test_collectors_default_config_has_no_personal_repos(self):
        self.assertEqual(collectors.DEFAULT_CONFIG["github"]["owner"], "")
        self.assertEqual(collectors.DEFAULT_CONFIG["github"]["repos"], [])

    def test_rag_chunking_preserves_content(self):
        chunks = rag_manager.chunk_text("word " * 400, chunk_size=100, overlap=20)
        self.assertGreaterEqual(len(chunks), 4)

    def test_benchmark_readme_row_matches_six_column_table(self):
        gpu_row = benchmark_hardware.format_readme_row(
            "RTX 3060 Ti", 8.0, "unsloth", "qwen3:8b", 7.48, 8.0, 2.13
        )
        # 6 columns => 7 pipe separators
        self.assertEqual(gpu_row.count("|"), 7)
        self.assertIn("RTX 3060 Ti (8.0 GB)", gpu_row)
        self.assertIn("7.48 GB", gpu_row)

        cpu_row = benchmark_hardware.format_readme_row(
            "Apple M2", "N/A", "ollama", "qwen3:4b", "N/A", 18.5, 0.9
        )
        self.assertEqual(cpu_row.count("|"), 7)
        self.assertIn("| Apple M2 |", cpu_row)
        self.assertIn("| N/A |", cpu_row)
class TestStructuredFileExtraction(unittest.TestCase):
    def extract(self, filename, content):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, filename)
            with open(path, "wb") as f:
                f.write(content)
            return rag_manager.extract_text_from_file(path)

    def test_csv_binds_headers_to_values(self):
        sections, warnings = self.extract("a.csv", b'name,note\nweb,"slow, retry"\n')
        self.assertEqual(sections[0]["content"], "name: web, note: slow, retry")
        self.assertEqual(warnings, [])

    def test_large_csv_keeps_headers_on_every_row(self):
        sections, _ = self.extract("a.csv", b"host,status\n" + b"web,ok\n" * 200)
        lines = [line for s in sections for line in s["content"].split("\n")]
        self.assertGreater(len(sections), 1)
        self.assertEqual(lines, ["host: web, status: ok"] * 200)

    def test_plain_text_formats_are_extracted(self):
        samples = {
            "a.json": b'{"service": "api", "port": 8000}',
            "a.yaml": b"service: api\nport: 8000",
            "a.yml": b"services:\n  - api\n  - worker",
            "a.log": b"2026-12-23 10:15:00 ERROR database timeout",
        }

        for name, content in samples.items():
            with self.subTest(name=name):
                sections, warnings = self.extract(name, content)

                self.assertEqual(len(sections), 1)
                self.assertEqual(sections[0]["content"], content.decode("utf-8"))
                self.assertEqual(warnings, [])
                
    def test_large_log_is_chunked(self):
        sections, _ = self.extract("a.log", b"ERROR disk full\n" * 500)

        self.assertGreater(len(sections), 1)
        for section in sections:
            # Ponytail: split() counts words, and 350 is the chunk limit.
            self.assertLessEqual(len(section["content"].split()), 350)

    def test_non_utf8_file_uses_fallback(self):
        # Ponytail: these bytes are not valid UTF-8, so Latin-1 is used.
        sections, _ = self.extract("a.log", "café".encode("latin-1"))

        self.assertEqual(sections[0]["content"], "café")

    def test_empty_files_return_a_warning(self):
        for name in ("a.csv", "a.log"):
            with self.subTest(name=name):
                sections, warnings = self.extract(name, b"")

                self.assertEqual(sections, [])
                self.assertEqual(len(warnings), 1)

if __name__ == "__main__":
    unittest.main()
