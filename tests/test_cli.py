import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout

from local_coder.cli import ConfigError, build_parser, main, resolve_config
from local_coder.presets import PRESETS


class ScriptedPrompter:
    def __init__(self, answers):
        self.answers = list(answers)

    def text(self, prompt):
        if not self.answers:
            raise AssertionError(f"unexpected prompt: {prompt}")
        return self.answers.pop(0)

    def secret(self, prompt):
        return self.text(prompt)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        step = len(self.server.requests)
        self.server.requests.append(step)
        if step == 0:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_create",
                        "type": "function",
                        "function": {
                            "name": "create_file",
                            "arguments": json.dumps(
                                {"path": "hello.py", "content": "print('hello')\n"}
                            ),
                        },
                    }
                ],
            }
        else:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_finish",
                        "type": "function",
                        "function": {
                            "name": "finish",
                            "arguments": json.dumps({"summary": "Created hello.py."}),
                        },
                    }
                ],
            }
        payload = json.dumps({"choices": [{"message": message}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        return


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.config_file = self.home / "config.json"
        self._old_config = os.environ.get("LOCAL_CODER_CONFIG")
        os.environ["LOCAL_CODER_CONFIG"] = str(self.config_file)
        self.addCleanup(self._restore_config)

    def _restore_config(self):
        if self._old_config is None:
            os.environ.pop("LOCAL_CODER_CONFIG", None)
        else:
            os.environ["LOCAL_CODER_CONFIG"] = self._old_config

    def test_list_presets(self):
        stdout = StringIO()
        with redirect_stdout(stdout):
            code = main(["--list-presets"])
        self.assertEqual(code, 0)
        self.assertIn("ollama-qwen2.5-coder", stdout.getvalue())
        self.assertIn("openai-gpt-4.1-mini", stdout.getvalue())
        self.assertIn("gguf", stdout.getvalue())
        self.assertIn("file explorer", stdout.getvalue())

    def test_missing_task_exits_with_usage(self):
        project = self.home / "proj"
        project.mkdir()
        stderr = StringIO()
        with redirect_stderr(stderr):
            code = main(
                [
                    "--model",
                    "demo",
                    "--base-url",
                    "http://127.0.0.1:9/v1",
                    "--project",
                    str(project),
                    "--no-api-key",
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("task", stderr.getvalue())

    def test_interactive_choices(self):
        project = self.home / "work"
        prompter = ScriptedPrompter(
            [
                "4",
                str(project),
                "y",
                "Create hello.py",
            ]
        )
        args = build_parser().parse_args([])
        config = resolve_config(
            args,
            environ={"LOCAL_CODER_CONFIG": str(self.config_file)},
            isatty=True,
            prompter=prompter,
        )
        self.assertEqual(config.model, "qwen2.5-coder:7b")
        self.assertEqual(config.base_url, "http://127.0.0.1:11434/v1")
        self.assertEqual(config.project, project.resolve())
        self.assertEqual(config.task, "Create hello.py")
        self.assertIsNone(config.api_key)
        self.assertTrue(project.is_dir())
        self.assertEqual(prompter.answers, [])

    def test_openrouter_prompts_for_model_and_key(self):
        project = self.home / "app"
        project.mkdir()
        prompter = ScriptedPrompter(["meta-llama/llama-3.1-8b-instruct", "router-key"])
        args = build_parser().parse_args(
            ["--preset", "openrouter", "--project", str(project), "Add a file"]
        )
        config = resolve_config(
            args,
            environ={"LOCAL_CODER_CONFIG": str(self.config_file)},
            isatty=True,
            prompter=prompter,
        )
        self.assertEqual(config.model, "meta-llama/llama-3.1-8b-instruct")
        self.assertEqual(config.base_url, "https://openrouter.ai/api/v1")
        self.assertEqual(config.api_key, "router-key")
        self.assertEqual(config.task, "Add a file")

    def test_main_runs_a_local_model_until_the_file_exists(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.requests = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        host, port = server.server_address
        project = self.home / "demo"
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(
                [
                    "--model",
                    "fake-model",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                    "--project",
                    str(project),
                    "--create-project",
                    "--no-api-key",
                    "--timeout",
                    "5",
                    "Create hello.py that prints hello",
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual((project / "hello.py").read_text(encoding="utf-8"), "print('hello')\n")
        self.assertIn("Created hello.py.", stdout.getvalue())
        saved = json.loads(self.config_file.read_text(encoding="utf-8"))
        self.assertEqual(saved["model"], "fake-model")
        self.assertNotIn("api_key", saved)
        self.assertGreaterEqual(len(server.requests), 2)

    def test_gguf_menu_opens_the_file_picker(self):
        project = self.home / "proj"
        project.mkdir()
        gguf = self.home / "models" / "qwen.gguf"
        gguf.parent.mkdir()
        gguf.write_bytes(b"GGUF-model")
        seen = {}

        def picker(initial_dir):
            seen["initial"] = initial_dir
            return gguf

        self.config_file.write_text(json.dumps({"gguf": str(gguf)}), encoding="utf-8")
        index = next(number for number, preset in enumerate(PRESETS, start=1) if preset.id == "gguf")
        prompter = ScriptedPrompter([str(index)])
        args = build_parser().parse_args(["--project", str(project), "Create hello.py"])
        stderr = StringIO()
        with redirect_stderr(stderr):
            config = resolve_config(
                args,
                environ={"LOCAL_CODER_CONFIG": str(self.config_file)},
                isatty=True,
                prompter=prompter,
                file_picker=picker,
            )
        self.assertEqual(config.gguf_path, gguf.resolve())
        self.assertEqual(config.preset, "gguf")
        self.assertIsNone(config.api_key)
        self.assertEqual(config.base_url, "")
        self.assertEqual(seen["initial"], gguf.parent)
        self.assertEqual(prompter.answers, [])

    def test_gguf_path_skips_the_picker(self):
        project = self.home / "proj"
        project.mkdir()
        gguf = self.home / "model.gguf"
        gguf.write_bytes(b"GGUFdata")

        def picker(initial_dir):
            raise AssertionError("the file explorer should stay closed when --gguf is set")

        args = build_parser().parse_args(
            ["--gguf", str(gguf), "--project", str(project), "Create hello.py"]
        )
        config = resolve_config(
            args,
            environ={"LOCAL_CODER_CONFIG": str(self.config_file)},
            isatty=False,
            prompter=ScriptedPrompter([]),
            file_picker=picker,
        )
        self.assertEqual(config.gguf_path, gguf.resolve())
        self.assertEqual(config.model, "model")

    def test_cancelled_picker_stops(self):
        project = self.home / "proj"
        project.mkdir()
        args = build_parser().parse_args(["--preset", "gguf", "--project", str(project), "Create hello.py"])
        with self.assertRaises(ConfigError) as caught:
            resolve_config(
                args,
                environ={"LOCAL_CODER_CONFIG": str(self.config_file)},
                isatty=True,
                prompter=ScriptedPrompter([]),
                file_picker=lambda initial_dir: None,
            )
        self.assertIn("no GGUF file was selected", str(caught.exception))

    def test_non_gguf_file_is_rejected(self):
        project = self.home / "proj"
        project.mkdir()
        fake = self.home / "notes.txt"
        fake.write_text("hello", encoding="utf-8")
        stderr = StringIO()
        with redirect_stderr(stderr):
            code = main(
                ["--gguf", str(fake), "--project", str(project), "--no-api-key", "Create hello.py"]
            )
        self.assertEqual(code, 2)
        self.assertIn("not a GGUF file", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
