import json
import os
import socket
import stat
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from local_coder.ollama_home import OllamaError, discover_ollama, ensure_ollama, fetch_model_names


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/tags"):
            body = json.dumps({"models": [{"name": "qwen2.5-coder:7b"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, fmt, *args):
        return


FAKE_OLLAMA = """#!/usr/bin/env python3
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

record = os.environ.get("FAKE_ENV_FILE")
if record:
    with open(record, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "argv": sys.argv,
                "host": os.environ.get("OLLAMA_HOST"),
                "models": os.environ.get("OLLAMA_MODELS"),
                "ld": os.environ.get("LD_LIBRARY_PATH", ""),
            },
            handle,
        )
if len(sys.argv) < 2 or sys.argv[1] != "serve":
    raise SystemExit(2)
host_value = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
host, port_text = host_value.rsplit(":", 1)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/tags"):
            body = b'{"models":[{"name":"from-server:latest"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, fmt, *args):
        return

ThreadingHTTPServer((host, int(port_text)), Handler).serve_forever()
"""


class OllamaHomeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _binary(self, relative: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(FAKE_OLLAMA, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
        return path

    def _manifest(self, *parts: str) -> None:
        path = self.root.joinpath("models", "manifests", *parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")

    def test_folder_with_binary_and_models(self):
        binary = self._binary("bin/ollama")
        (binary.parent.parent / "lib" / "ollama").mkdir(parents=True)
        self._manifest("registry.ollama.ai", "library", "qwen2.5-coder", "7b")
        self._manifest("registry.ollama.ai", "library", "llama3.1", "latest")
        found = discover_ollama(self.root, which=lambda name: None)
        self.assertEqual(found.binary, binary.resolve())
        self.assertEqual(found.binary_source, "folder")
        self.assertEqual(found.models_dir, (self.root / "models").resolve())
        self.assertEqual(found.models, ("llama3.1:latest", "qwen2.5-coder:7b"))

    def test_models_folder_uses_ollama_on_path(self):
        models = self.root / "models"
        self._manifest("registry.ollama.ai", "library", "phi3", "latest")
        program = self.root / "elsewhere" / "ollama"
        found = discover_ollama(models, which=lambda name: str(program) if name == "ollama" else None)
        self.assertEqual(found.binary, program)
        self.assertEqual(found.binary_source, "path")
        self.assertEqual(found.models, ("phi3:latest",))

    def test_empty_folder_is_rejected(self):
        with self.assertRaises(OllamaError):
            discover_ollama(self.root, which=lambda name: None)

    def test_namespaced_manifest(self):
        self._binary("ollama")
        self._manifest("registry.ollama.ai", "alice", "coder", "q4")
        found = discover_ollama(self.root, which=lambda name: None)
        self.assertEqual(found.models, ("alice/coder:q4",))

    def test_server_starts_from_the_folder_and_stops(self):
        binary = self._binary("bin/ollama")
        (binary.parent.parent / "lib" / "ollama").mkdir(parents=True)
        self._manifest("registry.ollama.ai", "library", "qwen2.5-coder", "7b")
        install = discover_ollama(self.root, which=lambda name: None)
        record = self.root / "env.json"
        env = os.environ.copy()
        env["FAKE_ENV_FILE"] = str(record)
        port = _free_port()
        server = ensure_ollama(install, port=port, ready_timeout=5, environ=env)
        try:
            self.assertTrue(server.started)
            self.assertEqual(server.base_url, f"http://127.0.0.1:{port}/v1")
            recorded = json.loads(record.read_text(encoding="utf-8"))
            self.assertEqual(recorded["argv"][1], "serve")
            self.assertEqual(recorded["host"], f"127.0.0.1:{port}")
            self.assertEqual(recorded["models"], str((self.root / "models").resolve()))
            self.assertIn(str((self.root / "lib" / "ollama").resolve()), recorded["ld"])
            self.assertEqual(fetch_model_names(port=port), ["from-server:latest"])
        finally:
            server.close()
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=1).close()

    def test_existing_server_is_left_running(self):
        binary = self._binary("ollama")
        install = discover_ollama(self.root, which=lambda name: None)
        port = _free_port()
        httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        server = ensure_ollama(install, port=port, ready_timeout=2)
        server.close()
        self.assertFalse(server.started)
        self.assertEqual(fetch_model_names(port=port), ["qwen2.5-coder:7b"])

    def test_failed_start_includes_the_log(self):
        crash = self.root / "ollama"
        crash.write_text("#!/bin/sh\necho boom >&2\nexit 7\n", encoding="utf-8")
        crash.chmod(crash.stat().st_mode | stat.S_IEXEC)
        install = discover_ollama(self.root, which=lambda name: None)
        with self.assertRaises(OllamaError) as caught:
            ensure_ollama(install, port=_free_port(), ready_timeout=3)
        self.assertIn("boom", str(caught.exception))


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


if __name__ == "__main__":
    unittest.main()
