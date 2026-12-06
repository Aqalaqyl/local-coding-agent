import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from local_coder.cli import ConfigError, build_parser, resolve_config, should_open_gui
from local_coder.client import ModelError
from local_coder.endpoint import list_server_models, locate_server
from local_coder.gui import SetupRequest, execute_setup


class FinishHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/tags":
            payload = {"models": [{"name": "qwen2.5-coder:7b"}, {"name": "llama3.1:latest"}]}
        elif self.path == "/v1/models":
            payload = {"data": [{"id": "qwen2.5-coder"}]}
        else:
            self.send_response(404)
            self.end_headers()
            return
        self._send(payload)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.server.posts.append(self.path)
        self._send(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "finish", "arguments": '{"summary": "done"}'},
                                }
                            ],
                        }
                    }
                ]
            }
        )

    def _send(self, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class EndpointTests(unittest.TestCase):
    def test_ollama_ip_uses_port_11434(self):
        located = locate_server("192.168.1.20")
        self.assertEqual(located.kind, "ollama")
        self.assertEqual(located.host, "192.168.1.20")
        self.assertEqual(located.port, 11434)
        self.assertEqual(located.base_url, "http://192.168.1.20:11434/v1")

    def test_llama_cpp_defaults_to_port_8080(self):
        located = locate_server("10.0.0.8", kind="llama")
        self.assertEqual(located.base_url, "http://10.0.0.8:8080/v1")

    def test_oogabooga_defaults_to_port_5000(self):
        located = locate_server("127.0.0.1", kind="oogabooga")
        self.assertEqual(located.origin, "http://127.0.0.1:5000")
        self.assertEqual(located.base_url, "http://127.0.0.1:5000/v1")
        from_url = locate_server("http://127.0.0.1:5000/v1", kind="oogabooga")
        self.assertEqual(from_url.base_url, "http://127.0.0.1:5000/v1")

    def test_address_can_include_a_port_or_a_url(self):
        with_port = locate_server("192.168.1.20:9000")
        self.assertEqual(with_port.port, 9000)
        as_url = locate_server("http://192.168.1.20:11434/v1")
        self.assertEqual(as_url.base_url, "http://192.168.1.20:11434/v1")
        ipv6 = locate_server("[::1]")
        self.assertEqual(ipv6.origin, "http://[::1]:11434")

    def test_explicit_port_overrides_the_address(self):
        located = locate_server("192.168.1.20:11434", port=8080, kind="llama")
        self.assertEqual(located.port, 8080)
        self.assertEqual(located.base_url, "http://192.168.1.20:8080/v1")

    def test_rejects_a_blank_address_and_a_key_in_the_url(self):
        with self.assertRaises(ModelError):
            locate_server("  ")
        with self.assertRaises(ModelError):
            locate_server("http://user:secret@192.168.1.20:11434/v1")

    def test_lists_models_from_ollama_and_llama_cpp(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), FinishHandler)
        server.posts = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        host, port = server.server_address
        ollama = locate_server(host, port=port, kind="ollama")
        self.assertEqual(list_server_models(ollama), ["qwen2.5-coder:7b", "llama3.1:latest"])
        llama = locate_server(host, port=port, kind="llama")
        self.assertEqual(list_server_models(llama), ["qwen2.5-coder"])
        textgen = locate_server(host, port=port, kind="oogabooga")
        self.assertEqual(list_server_models(textgen), ["qwen2.5-coder"])

    def test_cli_points_at_a_remote_ollama_without_an_api_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "work"
            project.mkdir()
            args = build_parser().parse_args(
                [
                    "--api-host",
                    "192.168.1.20",
                    "--model",
                    "qwen2.5-coder:7b",
                    "--project",
                    str(project),
                    "Create hello.py",
                ]
            )
            config = resolve_config(args, environ={}, isatty=False, prompter=None)
        self.assertEqual(config.base_url, "http://192.168.1.20:11434/v1")
        self.assertEqual(config.model, "qwen2.5-coder:7b")
        self.assertIsNone(config.api_key)
        self.assertIsNone(config.gguf_path)
        self.assertFalse(should_open_gui(args, {"DISPLAY": ":0"}))

    def test_cli_llama_cpp_server_uses_port_8080(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "work"
            project.mkdir()
            args = build_parser().parse_args(
                [
                    "--api-host",
                    "10.1.2.3",
                    "--api-kind",
                    "llama",
                    "--model",
                    "qwen",
                    "--project",
                    str(project),
                    "Create hello.py",
                ]
            )
            config = resolve_config(args, environ={}, isatty=False, prompter=None)
        self.assertEqual(config.base_url, "http://10.1.2.3:8080/v1")

    def test_cli_oogabooga_uses_the_local_textgen_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "work"
            project.mkdir()
            args = build_parser().parse_args(
                ["--api-kind", "oogabooga", "--model", "my-model", "--project", str(project), "Create hello.py"]
            )
            config = resolve_config(args, environ={}, isatty=False, prompter=None)
        self.assertEqual(config.base_url, "http://127.0.0.1:5000/v1")
        self.assertEqual(config.model, "my-model")
        self.assertIsNone(config.api_key)
        self.assertEqual(config.preset, "oogabooga")
        self.assertFalse(should_open_gui(args, {"DISPLAY": ":0"}))

    def test_cli_rejects_mixing_the_ip_with_a_base_url_or_a_gguf_file(self):
        args = build_parser().parse_args(
            ["--api-host", "192.168.1.20", "--base-url", "http://127.0.0.1:11434/v1", "--model", "m"]
        )
        with self.assertRaises(ConfigError):
            resolve_config(args, environ={}, isatty=False, prompter=None)
        args = build_parser().parse_args(["--api-host", "192.168.1.20", "--gguf", "model.gguf", "--model", "m"])
        with self.assertRaises(ConfigError):
            resolve_config(args, environ={}, isatty=False, prompter=None)

    def test_setup_run_talks_to_the_given_server(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), FinishHandler)
        server.posts = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        host, port = server.server_address
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "work"
            project.mkdir()
            request = SetupRequest(
                source="server",
                ollama_dir=None,
                model_name="qwen2.5-coder:7b",
                gguf_path=None,
                project=project,
                task="Create hello.py",
                install=None,
                base_url=f"http://{host}:{port}/v1",
                server_kind="ollama",
                server_host=host,
                server_port=port,
            )
            result = execute_setup(request)
        self.assertTrue(result.completed)
        self.assertEqual(server.posts, ["/v1/chat/completions"])


if __name__ == "__main__":
    unittest.main()
