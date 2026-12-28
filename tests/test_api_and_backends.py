import asyncio
import json
import os
import unittest
from unittest.mock import MagicMock, patch

os.environ["MARCELINE_SKIP_STARTUP_LOAD"] = "1"

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.requests import Request  # noqa: E402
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
        self._env_patch = patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop("MARCELINE_API_KEY", None)
        server.llm_backend = FakeBackend()
        server.knowledge_col = FakeCollection()
        self.client = TestClient(server.app)

    def tearDown(self):
        self._env_patch.stop()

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


class TestApiKeyAuthentication(unittest.TestCase):
    def setUp(self):
        self._env_patch = patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop("MARCELINE_API_KEY", None)
        server.llm_backend = FakeBackend()
        server.knowledge_col = FakeCollection()
        self.client = TestClient(server.app)

    def tearDown(self):
        self._env_patch.stop()

    def test_open_access_when_api_key_unset_or_empty(self):
        for configured in (None, "", "   "):
            if configured is None:
                os.environ.pop("MARCELINE_API_KEY", None)
            else:
                os.environ["MARCELINE_API_KEY"] = configured

            with self.subTest(configured=configured):
                self.assertEqual(self.client.get("/v1/models").status_code, 200)
                self.assertEqual(
                    self.client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "mock-qwen3-8b",
                            "messages": [{"role": "user", "content": "ping"}],
                            "stream": False,
                        },
                    ).status_code,
                    200,
                )
                self.assertEqual(self.client.post("/api/session/reset").status_code, 200)

    def test_protected_endpoints_return_401_without_or_with_wrong_key(self):
        os.environ["MARCELINE_API_KEY"] = "super-secret-token"

        protected_requests = [
            ("GET", "/v1/models", {}),
            (
                "POST",
                "/v1/chat/completions",
                {
                    "json": {
                        "model": "mock-qwen3-8b",
                        "messages": [{"role": "user", "content": "ping"}],
                        "stream": False,
                    }
                },
            ),
            ("POST", "/api/chat", {"json": {"message": "hi"}}),
            ("POST", "/api/upload", {}),
            ("DELETE", "/api/documents/sop.md", {}),
            ("POST", "/api/shutdown", {}),
            ("POST", "/api/session/reset", {}),
            ("POST", "/api/logs/settings", {"json": {"retention_seconds": 120}}),
            ("POST", "/api/logs/clear", {}),
        ]
        bad_headers_cases = [
            {},
            {"Authorization": "Bearer wrong-token"},
            {"Authorization": "Basic c3VwZXI6c2VjcmV0"},
            {"Authorization": "Bearer "},
            {"Authorization": "Bearer"},
            {"Authorization": "Token super-secret-token"},
        ]

        for method, path, kwargs in protected_requests:
            for headers in bad_headers_cases:
                with self.subTest(method=method, path=path, headers=headers):
                    resp = self.client.request(method, path, headers=headers, **kwargs)
                    self.assertEqual(resp.status_code, 401)
                    self.assertEqual(resp.headers.get("www-authenticate"), "Bearer")

    def test_require_api_key_handles_non_ascii_token_safely(self):
        os.environ["MARCELINE_API_KEY"] = "super-secret-token"
        req = Request({"type": "http", "headers": [(b"authorization", "Bearer café".encode("latin-1"))]})
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(server.require_api_key(req))
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(ctx.exception.headers.get("WWW-Authenticate"), "Bearer")

    def test_api_key_comparison_uses_constant_time_hmac(self):
        os.environ["MARCELINE_API_KEY"] = "super-secret-token"
        with patch("server.hmac.compare_digest", wraps=server.hmac.compare_digest) as mock_cmp:
            resp = self.client.get(
                "/v1/models", headers={"Authorization": "Bearer super-secret-token"}
            )
            self.assertEqual(resp.status_code, 200)
            mock_cmp.assert_called_once()

    def test_read_only_status_endpoint_remains_open_when_key_set(self):
        os.environ["MARCELINE_API_KEY"] = "super-secret-token"
        resp = self.client.get("/api/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "online")
        self.assertTrue(data["auth_required"])

        os.environ.pop("MARCELINE_API_KEY", None)
        open_resp = self.client.get("/api/status")
        self.assertEqual(open_resp.status_code, 200)
        self.assertFalse(open_resp.json()["auth_required"])

    def test_dashboard_html_serves_auth_prompt_without_leaking_key(self):
        os.environ["MARCELINE_API_KEY"] = "super-secret-token"
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn("super-secret-token", resp.text)
        self.assertIn("auth-modal-overlay", resp.text)
        self.assertIn("apiFetch(", resp.text)

    def test_valid_bearer_token_allows_v1_and_mutating_api_endpoints(self):
        os.environ["MARCELINE_API_KEY"] = "super-secret-token"
        auth_headers = {"Authorization": "Bearer super-secret-token"}

        models_resp = self.client.get("/v1/models", headers=auth_headers)
        self.assertEqual(models_resp.status_code, 200)
        self.assertEqual(models_resp.json()["data"][0]["id"], "mock-qwen3-8b")

        chat_v1_resp = self.client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={
                "model": "mock-qwen3-8b",
                "messages": [{"role": "user", "content": "ping"}],
                "stream": False,
            },
        )
        self.assertEqual(chat_v1_resp.status_code, 200)
        self.assertEqual(chat_v1_resp.json()["choices"][0]["message"]["content"], "Mock sync reply")

        chat_v1_stream_resp = self.client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={
                "model": "mock-qwen3-8b",
                "messages": [{"role": "user", "content": "ping"}],
                "stream": True,
            },
        )
        self.assertEqual(chat_v1_stream_resp.status_code, 200)
        self.assertIn("data: [DONE]", chat_v1_stream_resp.text)

        chat_api_resp = self.client.post(
            "/api/chat",
            headers=auth_headers,
            json={"message": "hello", "history": []},
        )
        self.assertEqual(chat_api_resp.status_code, 200)
        self.assertIn("Hello ", chat_api_resp.text)

        self.assertEqual(self.client.post("/api/session/reset", headers=auth_headers).status_code, 200)
        self.assertEqual(
            self.client.post(
                "/api/logs/settings",
                headers=auth_headers,
                json={"retention_seconds": 120},
            ).status_code,
            200,
        )
        self.assertEqual(self.client.post("/api/logs/clear", headers=auth_headers).status_code, 200)

        with tempfile.TemporaryDirectory() as tmp_docs:
            fake_sync = MagicMock(
                return_value={"added": 1, "purged": 0, "warnings": [], "files": ["note.txt"]}
            )
            with patch.object(server, "DOCS_DIR", tmp_docs), patch.object(
                server, "sync_docs_folder", fake_sync
            ):
                upload_resp = self.client.post(
                    "/api/upload",
                    headers=auth_headers,
                    files={"files": ("note.txt", b"hello marceline", "text/plain")},
                )
                self.assertEqual(upload_resp.status_code, 200)
                self.assertEqual(upload_resp.json()["uploaded_files"], ["note.txt"])

                fake_sync.return_value = {"added": 0, "purged": 1, "warnings": [], "files": []}
                delete_resp = self.client.delete("/api/documents/note.txt", headers=auth_headers)
                self.assertEqual(delete_resp.status_code, 200)
                self.assertEqual(delete_resp.json()["deleted"], "note.txt")

        with patch("server.threading.Thread") as mock_thread:
            shutdown_resp = self.client.post("/api/shutdown", headers=auth_headers)
            self.assertEqual(shutdown_resp.status_code, 200)
            mock_thread.assert_called_once()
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

    def test_sync_docs_folder_handles_uppercase_extensions(self):
        class RecordingCollection:
            def __init__(self):
                self.records = {}

            def get(self, include=None):
                return {
                    "ids": list(self.records.keys()),
                    "metadatas": [v["meta"] for v in self.records.values()],
                }

            def delete(self, ids):
                for cid in ids:
                    self.records.pop(cid, None)

            def upsert(self, ids, documents, metadatas):
                for cid, doc, meta in zip(ids, documents, metadatas):
                    self.records[cid] = {"doc": doc, "meta": meta}

        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "NOTE.TXT"), "w", encoding="utf-8") as f:
                f.write("Uppercase text document.")
            with open(os.path.join(folder, "DATA.CSV"), "w", encoding="utf-8") as f:
                f.write("host,status\nweb,ok\n")
            with open(os.path.join(folder, "IGNORE.EXE"), "wb") as f:
                f.write(b"binary")

            col = RecordingCollection()
            result = rag_manager.sync_docs_folder(col, folder_path=folder)

            self.assertEqual(result["files"], ["DATA.CSV", "NOTE.TXT"])
            self.assertEqual(result["added"], 2)


class TestUploadValidation(unittest.TestCase):
    def setUp(self):
        self._env_patch = patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop("MARCELINE_API_KEY", None)
        server.llm_backend = FakeBackend()
        server.knowledge_col = FakeCollection()
        self.client = TestClient(server.app)

    def tearDown(self):
        self._env_patch.stop()

    def test_upload_unsupported_extension_returns_400(self):
        with tempfile.TemporaryDirectory() as tmp_docs:
            with patch.object(server, "DOCS_DIR", tmp_docs):
                resp = self.client.post(
                    "/api/upload",
                    files={"files": ("bad.exe", b"mz", "application/octet-stream")},
                )
                self.assertEqual(resp.status_code, 400)
                self.assertIn("Unsupported extension", resp.json()["detail"])
                self.assertEqual(os.listdir(tmp_docs), [])

    def test_upload_mixed_batch_rejects_without_partial_write(self):
        with tempfile.TemporaryDirectory() as tmp_docs:
            with patch.object(server, "DOCS_DIR", tmp_docs):
                resp = self.client.post(
                    "/api/upload",
                    files=[
                        ("files", ("good.txt", b"hello", "text/plain")),
                        ("files", ("bad.exe", b"mz", "application/octet-stream")),
                    ],
                )
                self.assertEqual(resp.status_code, 400)
                self.assertEqual(os.listdir(tmp_docs), [])

    def test_upload_missing_filename_returns_400(self):
        fake_file = MagicMock()
        fake_file.filename = None
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(server.upload_documents(files=[fake_file], request=None))
        self.assertEqual(ctx.exception.status_code, 400)

if __name__ == "__main__":
    unittest.main()
