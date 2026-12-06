import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from local_coder.cli import build_parser, should_open_gui
from local_coder.gui import SetupError, SetupWindow
from local_coder.ollama_home import discover_ollama


def _display_works() -> bool:
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        root.destroy()
        return True
    except Exception:
        return False


@unittest.skipUnless(_display_works(), "a graphical display is required")
class SetupWindowTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root_path = Path(self.tmp.name)
        self.config = self.root_path / "config.json"
        self.old_config = os.environ.get("LOCAL_CODER_CONFIG")
        os.environ["LOCAL_CODER_CONFIG"] = str(self.config)
        self.addCleanup(self._restore_config)
        self.tk = tk
        self.window_root = tk.Tk()
        self.window_root.withdraw()
        self.addCleanup(self.window_root.destroy)

    def _restore_config(self):
        if self.old_config is None:
            os.environ.pop("LOCAL_CODER_CONFIG", None)
        else:
            os.environ["LOCAL_CODER_CONFIG"] = self.old_config

    def _install(self):
        binary = self.root_path / "bin" / "ollama"
        binary.parent.mkdir()
        binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
        manifest = (
            self.root_path
            / "models"
            / "manifests"
            / "registry.ollama.ai"
            / "library"
            / "qwen2.5-coder"
            / "7b"
        )
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}", encoding="utf-8")
        return discover_ollama(self.root_path, which=lambda name: None)

    def test_ollama_folder_fills_the_model_list_and_start_uses_it(self):
        install = self._install()
        project = self.root_path / "work"
        project.mkdir()
        started = []
        window = SetupWindow(
            self.window_root,
            on_start=started.append,
            saved={},
            names_from_server=lambda: None,
        )
        window.ollama_var.set(str(self.root_path))
        window._scan_ollama()
        self.window_root.update()
        self.assertEqual(window.install.binary, install.binary)
        self.assertEqual(window.models.get(0), "qwen2.5-coder:7b")
        self.assertIn("Found ollama in this folder", window.found.get())
        window.project_var.set(str(project))
        window.task.insert("1.0", "Create hello.py")
        window._on_start()
        self.assertEqual(len(started), 1)
        request = started[0]
        self.assertEqual(request.source, "ollama")
        self.assertEqual(request.model_name, "qwen2.5-coder:7b")
        self.assertEqual(request.project, project)
        self.assertEqual(request.task, "Create hello.py")
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(saved["ollama_dir"], str(install.root))
        self.assertEqual(saved["project"], str(project))
        self.assertEqual(saved["base_url"], "http://127.0.0.1:11434/v1")

    def test_browse_buttons_open_the_right_selection_windows(self):
        seen = []

        def ask_directory(*, title, initial):
            seen.append(title)
            if "Ollama" in title:
                return str(self.root_path)
            return str(self.root_path / "app")

        def ask_file(*, title, initial):
            seen.append(title)
            target = self.root_path / "model.gguf"
            target.write_bytes(b"GGUF")
            return str(target)

        self._install()
        window = SetupWindow(
            self.window_root,
            on_start=lambda request: None,
            saved={},
            ask_directory=ask_directory,
            ask_file=ask_file,
            names_from_server=lambda: None,
        )
        window._browse_ollama()
        window._browse_project()
        window._browse_gguf()
        self.assertEqual(
            seen,
            ["Select the Ollama folder", "Select the project folder", "Select a GGUF model"],
        )
        self.assertEqual(window.source.get(), "gguf")
        self.assertTrue(window.gguf_var.get().endswith("model.gguf"))
        self.assertEqual(window.models.size(), 1)

    def test_api_server_ip_fills_the_model_list(self):
        project = self.root_path / "work"
        project.mkdir()
        started = []

        def names_from_endpoint(location):
            self.assertEqual(location.host, "192.168.1.20")
            self.assertEqual(location.port, 11434)
            self.assertEqual(location.kind, "ollama")
            return ["qwen2.5-coder:7b"]

        window = SetupWindow(
            self.window_root,
            on_start=started.append,
            saved={},
            names_from_server=lambda: None,
            names_from_endpoint=names_from_endpoint,
        )
        window.source.set("server")
        window.server_kind.set("ollama")
        window.address_var.set("192.168.1.20")
        window._lookup_server()
        self.assertEqual(window.models.get(0), "qwen2.5-coder:7b")
        self.assertEqual(window.model_var.get(), "qwen2.5-coder:7b")
        self.assertIn("192.168.1.20:11434", window.server_note.get())
        window.project_var.set(str(project))
        window.task.insert("1.0", "Create hello.py")
        window._on_start()
        request = started[0]
        self.assertEqual(request.source, "server")
        self.assertEqual(request.base_url, "http://192.168.1.20:11434/v1")
        self.assertEqual(request.server_host, "192.168.1.20")
        self.assertIsNone(request.install)
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(saved["api_host"], "192.168.1.20")
        self.assertEqual(saved["api_port"], 11434)
        self.assertEqual(saved["api_kind"], "ollama")
        self.assertEqual(saved["base_url"], "http://192.168.1.20:11434/v1")

    def test_llama_cpp_server_uses_port_8080(self):
        window = SetupWindow(self.window_root, on_start=lambda request: None, saved={}, names_from_server=lambda: None)
        self.assertEqual(window.port_var.get(), "11434")
        window.server_kind.set("llama")
        window._on_server_kind()
        self.assertEqual(window.port_var.get(), "8080")
        window.address_var.set("10.0.0.4")
        window.project_var.set(str(self.root_path))
        window.model_var.set("qwen")
        window.task.insert("1.0", "Create hello.py")
        request = window.build_request()
        self.assertEqual(request.base_url, "http://10.0.0.4:8080/v1")
        self.assertEqual(request.server_kind, "llama")

    def test_oogabooga_fills_the_local_textgen_address(self):
        window = SetupWindow(self.window_root, on_start=lambda request: None, saved={}, names_from_server=lambda: None)
        window.server_kind.set("oogabooga")
        window._on_server_kind()
        self.assertEqual(window.address_var.get(), "127.0.0.1")
        self.assertEqual(window.port_var.get(), "5000")
        self.assertEqual(window.source.get(), "server")
        window.project_var.set(str(self.root_path))
        window.model_var.set("my-model")
        window.task.insert("1.0", "Create hello.py")
        request = window.build_request()
        self.assertEqual(request.base_url, "http://127.0.0.1:5000/v1")
        self.assertEqual(request.server_kind, "oogabooga")
        self.assertEqual(request.server_host, "127.0.0.1")
        self.assertEqual(request.server_port, 5000)

    def test_start_requires_a_project_and_a_task(self):
        window = SetupWindow(self.window_root, on_start=lambda request: None, saved={}, names_from_server=lambda: None)
        with self.assertRaises(SetupError):
            window.build_request()
        window.project_var.set(str(self.root_path))
        with self.assertRaises(SetupError) as caught:
            window.build_request()
        self.assertIn("task", str(caught.exception).lower())


class GuiChoiceTests(unittest.TestCase):
    def test_display_without_flags_opens_the_window(self):
        args = build_parser().parse_args([])
        self.assertTrue(should_open_gui(args, {"DISPLAY": ":0"}))
        self.assertFalse(should_open_gui(args, {}))

    def test_cli_flag_and_explicit_setup_stay_in_the_terminal(self):
        cli_args = build_parser().parse_args(["--cli"])
        self.assertFalse(should_open_gui(cli_args, {"DISPLAY": ":0"}))
        project_args = build_parser().parse_args(["--project", "/tmp/demo", "Create hello.py"])
        self.assertFalse(should_open_gui(project_args, {"DISPLAY": ":0"}))
        gui_args = build_parser().parse_args(["--gui"])
        self.assertTrue(should_open_gui(gui_args, {}))


if __name__ == "__main__":
    unittest.main()
