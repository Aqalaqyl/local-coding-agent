import subprocess
import tempfile
import unittest
from pathlib import Path

from local_coder.picker import PickerError, pick_gguf_file


class PickerTests(unittest.TestCase):
    def test_no_display_raises(self):
        with self.assertRaises(PickerError):
            pick_gguf_file(environ={}, which=lambda name: "/usr/bin/zenity")

    def test_zenity_returns_the_selected_file(self):
        start = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: start.rmdir())

        def which(name):
            return "/usr/bin/zenity" if name == "zenity" else None

        def run(command, **kwargs):
            self.assertEqual(command[0], "zenity")
            self.assertIn("--file-selection", command)
            self.assertTrue(any("*.gguf" in part for part in command))
            self.assertIn(f"--filename={start}/", command)
            return subprocess.CompletedProcess(command, 0, stdout=f"{start}/coder.gguf\n", stderr="")

        selected = pick_gguf_file(
            initial_dir=start,
            environ={"DISPLAY": ":0"},
            which=which,
            run=run,
            tk_pick=lambda initial_dir: (_ for _ in ()).throw(AssertionError("tk")),
        )
        self.assertEqual(selected, start / "coder.gguf")

    def test_cancel_does_not_try_the_next_dialog(self):
        calls = []

        def which(name):
            return f"/usr/bin/{name}"

        def run(command, **kwargs):
            calls.append(command[0])
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="")

        selected = pick_gguf_file(
            environ={"WAYLAND_DISPLAY": "wayland-0"},
            which=which,
            run=run,
            tk_pick=lambda initial_dir: (_ for _ in ()).throw(AssertionError("tk")),
        )
        self.assertIsNone(selected)
        self.assertEqual(calls, ["zenity"])

    def test_failed_zenity_falls_through_to_kdialog(self):
        def which(name):
            return f"/usr/bin/{name}" if name in {"zenity", "kdialog"} else None

        def run(command, **kwargs):
            if command[0] == "zenity":
                return subprocess.CompletedProcess(command, 255, stdout="", stderr="no display")
            self.assertEqual(command[0], "kdialog")
            self.assertIn("*.gguf|GGUF models (*.gguf)", command)
            return subprocess.CompletedProcess(command, 0, stdout="/home/me/model.gguf\n", stderr="")

        selected = pick_gguf_file(environ={"DISPLAY": ":0"}, which=which, run=run)
        self.assertEqual(selected, Path("/home/me/model.gguf"))

    def test_tk_is_the_fallback(self):
        seen = {}

        def tk_pick(initial_dir):
            seen["initial"] = initial_dir
            return "/tmp/fallback.gguf"

        selected = pick_gguf_file(
            environ={"DISPLAY": ":0"},
            which=lambda name: None,
            tk_pick=tk_pick,
        )
        self.assertEqual(selected, Path("/tmp/fallback.gguf"))
        self.assertTrue(seen["initial"].is_dir())


if __name__ == "__main__":
    unittest.main()
