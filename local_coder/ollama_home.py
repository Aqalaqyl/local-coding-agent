"""Find an Ollama install inside a folder the user selects, and start it."""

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
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS = {".git", "blobs", "node_modules", "__pycache__", ".cache"}
MAX_DIRS = 4000
MAX_DEPTH = 6


class OllamaError(Exception):
    """The selected folder cannot be used to run Ollama."""


@dataclass(frozen=True)
class OllamaInstall:
    """What was found in the folder the user selected."""

    root: Path
    binary: Path
    binary_source: str
    models_dir: Path | None
    models: tuple[str, ...]


class OllamaProcess:
    """An Ollama server used for one run. An already-running server is left alone."""

    def __init__(self, proc: subprocess.Popen | None, base_url: str, started: bool, log_file, log_path: Path | None):
        self.proc = proc
        self.base_url = base_url
        self.started = started
        self.log_file = log_file
        self.log_path = log_path

    def close(self) -> None:
        if not self.started or self.proc is None:
            return
        _terminate(self.proc)
        if self.log_file is not None:
            try:
                self.log_file.close()
            except OSError:
                pass
        if self.log_path is not None:
            self.log_path.unlink(missing_ok=True)


def discover_ollama(folder: Path, *, which=None) -> OllamaInstall:
    """Look through ``folder`` for the ollama program and its model manifests."""

    which = which or shutil.which
    root = folder.expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    root = root.resolve()
    if not root.is_dir():
        raise OllamaError(f"{root} is not a folder")
    binary = _find_binary(root)
    binary_source = "folder"
    models_dir = _find_models_dir(root)
    if binary is None and models_dir is None:
        raise OllamaError("This folder does not contain the ollama program or its models.")
    if binary is None:
        found = which("ollama") if which else None
        if not found:
            raise OllamaError(
                "The models are in this folder, but the ollama program was not found here or on PATH."
            )
        binary = Path(found)
        binary_source = "path"
    models = _models_from_manifests(models_dir) if models_dir else ()
    return OllamaInstall(
        root=root,
        binary=binary,
        binary_source=binary_source,
        models_dir=models_dir,
        models=models,
    )


def fetch_model_names(host: str = "127.0.0.1", port: int = 11434) -> list[str] | None:
    """Return model names from a running Ollama, or None when it is not reachable."""

    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/tags", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError, UnicodeError):
        return None
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return None
    names = []
    for item in models:
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip():
            names.append(item["name"].strip())
    return sorted(set(names))


def ensure_ollama(
    install: OllamaInstall,
    *,
    host: str = "127.0.0.1",
    port: int = 11434,
    ready_timeout: float = 60,
    environ: dict[str, str] | None = None,
) -> OllamaProcess:
    """Use a running Ollama server, or start ``ollama serve`` from the selected folder."""

    base_url = f"http://{host}:{port}/v1"
    if _health_ok(host, port):
        return OllamaProcess(None, base_url, False, None, None)
    env = dict(os.environ if environ is None else environ)
    env["OLLAMA_HOST"] = f"{host}:{port}"
    if install.models_dir is not None:
        env["OLLAMA_MODELS"] = str(install.models_dir)
    env["PATH"] = str(install.binary.parent) + os.pathsep + env.get("PATH", "")
    lib_path = _library_path(install.binary, env.get("LD_LIBRARY_PATH", ""))
    if lib_path:
        env["LD_LIBRARY_PATH"] = lib_path
    descriptor, name = tempfile.mkstemp(prefix="local-coder-ollama-", suffix=".log")
    os.close(descriptor)
    log_path = Path(name)
    log_file = log_path.open("w", encoding="utf-8")
    handed_off = False
    proc: subprocess.Popen | None = None
    try:
        try:
            proc = subprocess.Popen(
                [str(install.binary), "serve"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        except OSError as exc:
            raise OllamaError(f"could not start ollama: {exc.strerror}") from exc
        _wait_until_ready(proc, log_file, log_path, host, port, ready_timeout)
        server = OllamaProcess(proc, base_url, True, log_file, log_path)
        handed_off = True
        return server
    finally:
        if not handed_off:
            if proc is not None:
                _terminate(proc)
            log_file.close()
            log_path.unlink(missing_ok=True)


def describe_install(install: OllamaInstall, *, server_running: bool) -> str:
    if install.binary_source == "folder":
        found = f"Found ollama in this folder: {install.binary}"
    else:
        found = f"Using ollama from {install.binary} with models from this folder"
    if install.models_dir is not None:
        found += f"\nModels directory: {install.models_dir}"
    else:
        found += "\nNo models directory was found in this folder."
    if server_running:
        found += "\nOllama is already running."
    else:
        found += "\nOllama will start from this folder when you click Start."
    return found


def _find_binary(root: Path) -> Path | None:
    direct = (
        root / "ollama",
        root / "bin" / "ollama",
        root / "usr" / "bin" / "ollama",
        root / "usr" / "local" / "bin" / "ollama",
    )
    for candidate in direct:
        if _is_program(candidate):
            return candidate.resolve()
    root_depth = len(root.parts)
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        seen += 1
        if seen > MAX_DIRS:
            break
        depth = len(Path(dirpath).parts) - root_depth
        if depth >= MAX_DEPTH:
            dirnames.clear()
            continue
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS and not name.startswith(".")]
        if "ollama" not in filenames:
            continue
        candidate = Path(dirpath) / "ollama"
        if _is_program(candidate):
            return candidate.resolve()
    return None


def _is_program(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _find_models_dir(root: Path) -> Path | None:
    if (root / "manifests").is_dir() and ((root / "blobs").is_dir() or root.name == "models"):
        return root
    for candidate in (root / "models", root / ".ollama" / "models"):
        if (candidate / "manifests").is_dir():
            return candidate
    root_depth = len(root.parts)
    seen = 0
    for dirpath, dirnames, _filenames in os.walk(root, followlinks=False):
        seen += 1
        if seen > MAX_DIRS:
            break
        depth = len(Path(dirpath).parts) - root_depth
        if depth >= MAX_DEPTH:
            dirnames.clear()
            continue
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        current = Path(dirpath)
        if "manifests" in dirnames and current.name == "models":
            return current
    return None


def _models_from_manifests(models_dir: Path) -> tuple[str, ...]:
    manifests = models_dir / "manifests"
    if not manifests.is_dir():
        return ()
    names: set[str] = set()
    for path in manifests.rglob("*"):
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(manifests)
        except ValueError:
            continue
        name = _model_name(relative.parts)
        if name:
            names.add(name)
    return tuple(sorted(names))


def _model_name(parts: tuple[str, ...]) -> str | None:
    body = parts[1:] if parts and "." in parts[0] else parts
    if len(body) >= 3 and body[0] == "library":
        return f"{body[-2]}:{body[-1]}"
    if len(body) >= 3:
        return f"{body[-3]}/{body[-2]}:{body[-1]}"
    if len(body) == 2:
        return f"{body[0]}:{body[1]}"
    return None


def _library_path(binary: Path, current: str) -> str:
    candidates = (
        binary.parent / "lib" / "ollama",
        binary.parent.parent / "lib" / "ollama",
        binary.parent / "lib",
        binary.parent.parent / "lib",
    )
    found = [str(path) for path in candidates if path.is_dir()]
    if not found:
        return current
    prefix = os.pathsep.join(found)
    return prefix + (os.pathsep + current if current else "")


def _health_ok(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/tags", timeout=1) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _wait_until_ready(proc, log_file, log_path: Path, host: str, port: int, ready_timeout: float) -> None:
    deadline = time.monotonic() + ready_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise OllamaError(_failure_text(log_file, log_path, proc.returncode))
        if _health_ok(host, port):
            return
        time.sleep(0.2)
    raise OllamaError(
        f"ollama did not become ready within {ready_timeout:g} seconds. " + _log_tail(log_file, log_path)
    )


def _failure_text(log_file, log_path: Path, return_code: int | None) -> str:
    tail = _log_tail(log_file, log_path)
    message = f"ollama exited with status {return_code}"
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
    return "\n".join(lines[-40:]).strip()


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
