import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from local_coder.client import ChatClient, ModelError, resolve_api_key, validate_base_url


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": body,
            }
        )
        if self.server.fail_status:
            payload = json.dumps({"error": "nope"}).encode("utf-8")
            self.send_response(self.server.fail_status)
        else:
            payload = json.dumps(self.server.reply).encode("utf-8")
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        return


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.requests = []
        self.server.fail_status = None
        self.server.reply = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "finish",
                                    "arguments": '{"summary": "done"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.server_close)
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}/v1"

    def test_complete_parses_tool_call_and_sends_key(self):
        client = ChatClient(model="demo", base_url=self.base_url, api_key="secret", timeout=5)
        message = client.complete(
            [{"role": "user", "content": "hi"}],
            [{"type": "function", "function": {"name": "finish"}}],
        )
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "finish")
        recorded = self.server.requests[0]
        self.assertEqual(recorded["path"], "/v1/chat/completions")
        self.assertEqual(recorded["authorization"], "Bearer secret")
        self.assertEqual(recorded["body"]["model"], "demo")
        self.assertEqual(recorded["body"]["tool_choice"], "auto")

    def test_http_error_has_no_key_in_the_message(self):
        self.server.fail_status = 401
        client = ChatClient(model="demo", base_url=self.base_url, api_key="secret", timeout=5)
        with self.assertRaises(ModelError) as caught:
            client.complete([{"role": "user", "content": "hi"}], [])
        self.assertIn("401", str(caught.exception))
        self.assertNotIn("secret", str(caught.exception))

    def test_api_key_selection(self):
        self.assertEqual(
            resolve_api_key("https://api.openai.com/v1", {"OPENAI_API_KEY": "openai"}),
            "openai",
        )
        self.assertIsNone(
            resolve_api_key("https://api.groq.com/openai/v1", {"OPENAI_API_KEY": "openai"})
        )
        self.assertEqual(
            resolve_api_key(
                "https://api.groq.com/openai/v1",
                {"OPENAI_API_KEY": "openai", "CODER_API_KEY": "groq"},
            ),
            "groq",
        )
        self.assertIsNone(resolve_api_key("http://127.0.0.1:11434/v1", {"OPENAI_API_KEY": "openai"}))

    def test_base_url_rejects_secrets_and_bad_schemes(self):
        self.assertEqual(validate_base_url("http://127.0.0.1:11434/v1/"), "http://127.0.0.1:11434/v1")
        with self.assertRaises(ModelError):
            validate_base_url("http://user:password@127.0.0.1:11434/v1")
        with self.assertRaises(ModelError):
            validate_base_url("file:///tmp/model")


if __name__ == "__main__":
    unittest.main()
