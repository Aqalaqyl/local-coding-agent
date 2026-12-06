"""Linux file-explorer dialogs for choosing a GGUF model."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


class PickerError(Exception):
    """No file explorer could be opened."""


def pick_gguf_file(
    *,
    initial_dir: Path | None = None,
    environ: dict[str, str] | None = None,
    which=None,
    run=None,
    tk_pick=None,
) -> Path | None:
    """Open a file explorer filtered to ``*.gguf``.

    Returns the selected file, or ``None`` when the dialog is cancelled.
    """

    env = environ if environ is not None else os.environ
    which = which or shutil.which
    run = run or subprocess.run
    if not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        raise PickerError("no graphical display is available for the file chooser")
    start = _start_dir(initial_dir)
    if which("zenity"):
        selected = _from_command(
            run,
            _zenity_command(start),
        )
        if selected is not _FAILED:
            return _as_path(selected)
    if which("kdialog"):
        selected = _from_command(run, _kdialog_command(start))
        if selected is not _FAILED:
            return _as_path(selected)
    opener = tk_pick or _tk_pick
    try:
        selected = opener(initial_dir=start)
    except Exception as exc:
        raise PickerError(
            "the file explorer could not be opened. Install zenity, or pass --gguf PATH."
        ) from exc
    return _as_path(selected)


class _Failed:
    pass


_FAILED = _Failed()


def _from_command(run, command: list[str]):
    completed = run(command, capture_output=True, text=True)
    if completed.returncode == 0:
        return (completed.stdout or "").strip()
    if completed.returncode == 1:
        return None
    return _FAILED


def _zenity_command(start: Path) -> list[str]:
    command = [
        "zenity",
        "--file-selection",
        "--title=Select a GGUF model",
        "--file-filter=GGUF models (*.gguf) | *.gguf",
        "--file-filter=All files | *",
    ]
    if start.is_dir():
        command.append(f"--filename={start}/")
    return command


def _kdialog_command(start: Path) -> list[str]:
    directory = str(start if start.is_dir() else Path.home())
    return [
        "kdialog",
        "--getopenfilename",
        directory,
        "*.gguf|GGUF models (*.gguf)",
        "--title",
        "Select a GGUF model",
    ]


def _tk_pick(*, initial_dir: Path) -> str:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except tk.TclError:
        pass
    try:
        return filedialog.askopenfilename(
            title="Select a GGUF model",
            initialdir=str(initial_dir if initial_dir.is_dir() else Path.home()),
            filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")],
        )
    finally:
        root.destroy()


def _start_dir(initial_dir: Path | None) -> Path:
    if initial_dir is None:
        return Path.home()
    if initial_dir.is_dir():
        return initial_dir
    if initial_dir.parent.is_dir():
        return initial_dir.parent
    return Path.home()


def _as_path(selected) -> Path | None:
    if selected is None:
        return None
    text = str(selected).strip()
    if not text:
        return None
    return Path(text).expanduser()
