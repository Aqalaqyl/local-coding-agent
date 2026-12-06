import json
import os
import socket
import stat
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout

from local_coder.client import ModelError
from local_coder.gguf import find_llama_server, start_gguf_server, validate_gguf
from local_coder.cli import main

FAKE_SERVER = """#!/usr/bin/env python3
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def flag(name):
    return sys.argv[sys.argv.index(name) + 1]

argv_path = os.environ.get("FAKE_ARGV_FILE")
if argv_path:
    with open(argv_path, "w", encoding="utf-8") as handle:
        json.dump(sys.argv, handle)
pid_path = os.environ.get("FAKE_PID_FILE")
if pid_path:
    with open(pid_path, "w", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))

port = int(flag("--port"))

class Handler(BaseHTTPRequestHandler):
    calls = 0

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send({"status": "ok"})
            return
        if self.path.startswith("/v1/models"):
            self._send({"data": [{"id": "gguf-local"}]})
            return
        self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        Handler.calls += 1
        if Handler.calls == 1:
            arguments = json.dumps({"path": "hello.py", "content": "print('hello')\\n"})
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_create",
                    "type": "function",
                    "function": {"name": "create_file", "arguments": arguments},
                }],
            }
        else:
            arguments = json.dumps({"summary": "Created hello.py."})
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_finish",
                    "type": "function",
                    "function": {"name": "finish", "arguments": arguments},
                }],
            }
        self._send({"choices": [{"message": message}]})

    def _send(self, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        return

ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


class GgufTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.gguf = self.root / "qwen.gguf"
        self.gguf.write_bytes(b"GGUF" + b"not-a-real-model")
        self.script = self.root / "llama-server"
        self.script.write_text(FAKE_SERVER, encoding="utf-8")
        self.script.chmod(self.script.stat().st_mode | stat.S_IEXEC)

    def test_validate_rejects_other_files(self):
        other = self.root / "notes.txt"
        other.write_text("hello", encoding="utf-8")
        self.assertEqual(validate_gguf(self.gguf), self.gguf.resolve())
        with self.assertRaises(ModelError):
            validate_gguf(other)

    def test_missing_server_is_reported(self):
        with self.assertRaises(ModelError) as caught:
            find_llama_server({"LLAMA_SERVER": str(self.root / "missing")})
        self.assertIn("LLAMA_SERVER", str(caught.exception))

    def test_server_starts_with_tool_calling_flags_and_stops(self):
        argv_file = self.root / "argv.json"
        env = os.environ.copy()
        env["FAKE_ARGV_FILE"] = str(argv_file)
        server = start_gguf_server(
            self.gguf,
            ctx_size=2048,
            ready_timeout=5,
            binary=str(self.script),
            environ=env,
        )
        try:
            self.assertEqual(server.model, "gguf-local")
            self.assertTrue(server.base_url.startswith("http://127.0.0.1:"))
            self.assertTrue(server.base_url.endswith("/v1"))
            argv = json.loads(argv_file.read_text(encoding="utf-8"))
            self.assertIn(str(self.gguf.resolve()), argv)
            self.assertIn("--jinja", argv)
            self.assertIn("--host", argv)
            self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
            self.assertEqual(argv[argv.index("-c") + 1], "2048")
            port = int(argv[argv.index("--port") + 1])
        finally:
            server.close()
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=1).close()

    def test_server_exit_includes_its_log(self):
        crash = self.root / "crash-server"
        crash.write_text("#!/bin/sh\necho boom >&2\nexit 3\n", encoding="utf-8")
        crash.chmod(crash.stat().st_mode | stat.S_IEXEC)
        with self.assertRaises(ModelError) as caught:
            start_gguf_server(self.gguf, ctx_size=1024, ready_timeout=3, binary=str(crash))
        self.assertIn("boom", str(caught.exception))

    def test_main_runs_a_gguf_model_and_forgets_the_server_port(self):
        argv_file = self.root / "argv.json"
        pid_file = self.root / "pid"
        config_file = self.root / "config.json"
        project = self.root / "work"
        old = {
            "LLAMA_SERVER": os.environ.get("LLAMA_SERVER"),
            "LOCAL_CODER_CONFIG": os.environ.get("LOCAL_CODER_CONFIG"),
            "FAKE_ARGV_FILE": os.environ.get("FAKE_ARGV_FILE"),
            "FAKE_PID_FILE": os.environ.get("FAKE_PID_FILE"),
        }
        os.environ["LLAMA_SERVER"] = str(self.script)
        os.environ["LOCAL_CODER_CONFIG"] = str(config_file)
        os.environ["FAKE_ARGV_FILE"] = str(argv_file)
        os.environ["FAKE_PID_FILE"] = str(pid_file)
        self.addCleanup(self._restore_env, old)
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(
                [
                    "--gguf",
                    str(self.gguf),
                    "--project",
                    str(project),
                    "--create-project",
                    "--gguf-ready-timeout",
                    "5",
                    "--timeout",
                    "5",
                    "Create hello.py that prints hello",
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual((project / "hello.py").read_text(encoding="utf-8"), "print('hello')\n")
        self.assertIn("Created hello.py.", stdout.getvalue())
        saved = json.loads(config_file.read_text(encoding="utf-8"))
        self.assertEqual(saved["preset"], "gguf")
        self.assertEqual(saved["gguf"], str(self.gguf.resolve()))
        self.assertIsNone(saved["base_url"])
        self.assertIsNone(saved["model"])
        pid = int(pid_file.read_text(encoding="utf-8"))
        with self.assertRaises(OSError):
            os.kill(pid, 0)

    def _restore_env(self, old):
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    unittest.main()
