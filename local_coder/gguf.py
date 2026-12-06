"""Run a local GGUF model through llama.cpp's OpenAI-compatible server."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from local_coder.client import ModelError

GGUF_MAGIC = b"GGUF"


class GgufServer:
    """A llama-server process started for one agent run."""

    def __init__(self, proc: subprocess.Popen, base_url: str, model: str, log_file, log_path: Path):
        self.proc = proc
        self.base_url = base_url
        self.model = model
        self.log_file = log_file
        self.log_path = log_path

    def close(self) -> None:
        _terminate(self.proc)
        try:
            self.log_file.close()
        except OSError:
            pass
        self.log_path.unlink(missing_ok=True)


def validate_gguf(path: Path) -> Path:
    """Return the resolved model file when it starts with the GGUF magic bytes."""

    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = Path.cwd() / expanded
    resolved = expanded.resolve()
    if not resolved.is_file():
        raise ModelError(f"{resolved} is not a file")
    try:
        with resolved.open("rb") as handle:
            magic = handle.read(4)
    except OSError as exc:
        raise ModelError(f"could not read {resolved}: {exc.strerror}") from exc
    if magic != GGUF_MAGIC:
        raise ModelError(f"{resolved} is not a GGUF file")
    return resolved


def find_llama_server(environ: dict[str, str] | None = None) -> str:
    env = environ if environ is not None else os.environ
    override = env.get("LLAMA_SERVER", "").strip()
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(override)
        if found:
            return found
        raise ModelError(f"LLAMA_SERVER does not point to a program: {override}")
    for name in ("llama-server", "llama-cpp-server"):
        found = shutil.which(name)
        if found:
            return found
    raise ModelError(
        "llama-server was not found. Install llama.cpp and put llama-server on PATH, "
        "or set LLAMA_SERVER to the binary."
    )


def start_gguf_server(
    gguf: Path,
    *,
    ctx_size: int,
    ready_timeout: float,
    binary: str | None = None,
    environ: dict[str, str] | None = None,
) -> GgufServer:
    """Start llama-server for ``gguf`` and wait until its health check succeeds."""

    program = binary or find_llama_server(environ)
    model_file = validate_gguf(gguf)
    port = _free_port()
    command = [
        program,
        "-m",
        str(model_file),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "--jinja",
    ]
    descriptor, name = tempfile.mkstemp(prefix="local-coder-gguf-", suffix=".log")
    os.close(descriptor)
    log_path = Path(name)
    log_file = log_path.open("w", encoding="utf-8")
    handed_off = False
    proc: subprocess.Popen | None = None
    try:
        try:
            proc = subprocess.Popen(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=environ,
                start_new_session=True,
            )
        except OSError as exc:
            raise ModelError(f"could not start llama-server: {exc.strerror}") from exc
        root = f"http://127.0.0.1:{port}"
        _wait_until_ready(proc, log_file, log_path, f"{root}/health", ready_timeout)
        base_url = f"{root}/v1"
        server = GgufServer(
            proc=proc,
            base_url=base_url,
            model=_discover_model(base_url, model_file.stem),
            log_file=log_file,
            log_path=log_path,
        )
        handed_off = True
        return server
    finally:
        if not handed_off:
            if proc is not None:
                _terminate(proc)
            log_file.close()
            log_path.unlink(missing_ok=True)


def _wait_until_ready(proc, log_file, log_path: Path, health_url: str, ready_timeout: float) -> None:
    deadline = time.monotonic() + ready_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise ModelError(_failure_text(log_file, log_path, proc.returncode))
        if _health_ok(health_url):
            return
        time.sleep(0.2)
    raise ModelError(
        f"llama-server did not become ready within {ready_timeout:g} seconds. "
        + _log_tail(log_file, log_path)
    )


def _health_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1) as response:
            return response.status == 200
    except urllib.error.HTTPError:
        return False
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _discover_model(base_url: str, fallback: str) -> str:
    try:
        with urllib.request.urlopen(f"{base_url}/models", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError, UnicodeError):
        return fallback
    data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        model_id = data[0].get("id")
        if isinstance(model_id, str) and model_id.strip():
            return model_id.strip()
    return fallback


def _failure_text(log_file, log_path: Path, return_code: int | None) -> str:
    tail = _log_tail(log_file, log_path)
    message = f"llama-server exited with status {return_code}"
    if tail:
        return f"{message}\n{tail}"
    return message


def _log_tail(log_file, log_path: Path) -> str:
    try:
        log_file.flush()
    except OSError:
        pass
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    tail = "\n".join(lines[-40:]).strip()
    return tail


def _terminate(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        proc.wait(timeout=5)


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
