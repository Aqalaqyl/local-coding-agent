"""Project sandbox. Every file operation stays inside the project root."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

MAX_READ_BYTES = 100_000
MAX_WRITE_BYTES = 200_000
MAX_LIST_ENTRIES = 200
SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".tox",
    "dist",
    "build",
}
SECRET_DIR_NAMES = {".ssh", ".gnupg", ".aws", ".kube"}
SECRET_FILE_NAMES = {
    ".env",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
}
SECRET_EXAMPLE_SUFFIXES = (".example", ".sample", ".template")
BLOCKED_PROJECT_PREFIXES = (
    "/proc",
    "/sys",
    "/dev",
    "/etc",
    "/boot",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/root",
    "/run",
    "/usr/bin",
    "/usr/sbin",
    "/usr/lib",
    "/usr/lib64",
)


class ToolError(Exception):
    """A file operation the agent is not allowed to complete."""


def assert_safe_project(path: Path) -> None:
    """Reject filesystem roots and system directories as the project."""

    resolved = path.resolve()
    text = resolved.as_posix()
    if text == "/":
        raise ToolError("Refusing to use / as the project directory")
    for prefix in BLOCKED_PROJECT_PREFIXES:
        if text == prefix or text.startswith(prefix + "/"):
            raise ToolError(f"Refusing to use {text} as the project directory")


def prepare_project(path: Path, *, create: bool) -> Path:
    """Return a usable project directory, creating it when asked.

    New directories are created from a parent file descriptor with
    ``O_NOFOLLOW``, and the real path is checked before the directory is made.
    """

    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = Path.cwd() / expanded
    expanded = Path(os.path.normpath(expanded))
    if expanded.exists():
        resolved = expanded.resolve()
        if not resolved.is_dir():
            raise ToolError(f"{expanded} is not a directory")
    elif not create:
        raise ToolError(f"{expanded} does not exist. Pass --create-project to create it.")
    else:
        resolved = _create_project_dir(expanded)
    assert_safe_project(resolved)
    if not os.access(resolved, os.R_OK | os.W_OK | os.X_OK):
        raise ToolError(f"{resolved} is not readable and writable")
    return resolved


def _create_project_dir(path: Path) -> Path:
    path = Path(os.path.normpath(path))
    if path.parent == path:
        raise ToolError("Refusing to use / as the project directory")
    if path.exists():
        if path.is_symlink() or not path.is_dir():
            raise ToolError(f"{path} is not a directory")
        return path.resolve()
    parent = path.parent
    if not parent.exists():
        parent_real = _create_project_dir(parent)
    else:
        parent_real = parent.resolve()
        if not parent_real.is_dir():
            raise ToolError(f"{parent} is not a directory")
    intended = parent_real / path.name
    assert_safe_project(intended)
    dir_fd = os.open(parent_real, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.mkdir(path.name, 0o755, dir_fd=dir_fd)
        except FileExistsError:
            pass
        except OSError as exc:
            raise ToolError(_explain(exc, path.name)) from exc
        try:
            child = os.open(
                path.name,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=dir_fd,
            )
        except OSError as exc:
            raise ToolError(_explain(exc, path.name)) from exc
        os.close(child)
    finally:
        os.close(dir_fd)
    return intended.resolve()


class ProjectSandbox:
    """Read and create files without leaving the project root.

    Directory walks use ``O_NOFOLLOW`` from a file descriptor rooted at the
    project, so a symlink cannot redirect a read or a create outside it.
    """

    def __init__(self, root: Path):
        resolved = root.expanduser().resolve()
        if not resolved.is_dir():
            raise ToolError(f"{resolved} is not a directory")
        assert_safe_project(resolved)
        self.root = resolved

    def list_files(self, path: str = ".") -> dict:
        parts = self.parts_for(path)
        self._assert_real_directory(parts)
        base = self.root.joinpath(*parts)
        entries: list[dict] = []
        truncated = False
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            current = Path(dirpath)
            kept: list[str] = []
            for name in sorted(dirnames):
                if name in SKIP_DIRS:
                    continue
                child = current / name
                relative = self._relative(child)
                if child.is_symlink():
                    entries.append({"path": relative, "type": "symlink"})
                    if len(entries) >= MAX_LIST_ENTRIES:
                        truncated = True
                        break
                    continue
                kept.append(name)
                entries.append({"path": relative, "type": "dir"})
                if len(entries) >= MAX_LIST_ENTRIES:
                    truncated = True
                    break
            dirnames[:] = [] if truncated else kept
            if truncated:
                break
            for name in sorted(filenames):
                child = current / name
                if child.is_symlink():
                    kind = "symlink"
                    size = None
                elif child.is_file():
                    kind = "file"
                    size = child.stat().st_size
                else:
                    kind = "other"
                    size = None
                item = {"path": self._relative(child), "type": kind}
                if size is not None:
                    item["bytes"] = size
                entries.append(item)
                if len(entries) >= MAX_LIST_ENTRIES:
                    truncated = True
                    break
            if truncated:
                break
        entries.sort(key=lambda item: item["path"])
        return {
            "ok": True,
            "path": self._relative(base),
            "entries": entries,
            "truncated": truncated,
        }

    def read_file(self, path: str) -> dict:
        parts = self.parts_for(path)
        if not parts:
            raise ToolError("path must be a file")
        self._reject_secret(parts)
        fd = self._open_leaf(parts, os.O_RDONLY | os.O_NOFOLLOW, create_parents=False)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ToolError("path is not a regular file")
            truncated = info.st_size > MAX_READ_BYTES
            data = _read_exact(fd, min(info.st_size, MAX_READ_BYTES))
        finally:
            os.close(fd)
        if b"\x00" in data:
            raise ToolError("refusing to read a binary file")
        return {
            "ok": True,
            "path": "/".join(parts),
            "content": data.decode("utf-8", errors="replace"),
            "truncated": truncated,
        }

    def create_file(self, path: str, content: str) -> dict:
        parts = self.parts_for(path)
        if not parts:
            raise ToolError("path must be a file")
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        self._reject_secret(parts)
        data = content.encode("utf-8")
        if len(data) > MAX_WRITE_BYTES:
            raise ToolError(
                f"content is larger than {MAX_WRITE_BYTES} bytes"
            )
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = self._open_leaf(parts, flags, create_parents=True)
        try:
            _write_all(fd, data)
        finally:
            os.close(fd)
        return {"ok": True, "path": "/".join(parts), "bytes": len(data)}

    def parts_for(self, user_path: str) -> list[str]:
        if not isinstance(user_path, str):
            raise ToolError("path must be a string")
        if user_path.strip() == "":
            raise ToolError("path is required")
        if "\x00" in user_path:
            raise ToolError("path contains a null byte")
        if user_path.startswith("~"):
            raise ToolError("path is outside the project directory")
        raw = Path(user_path)
        if raw.is_absolute():
            norm = Path(os.path.normpath(user_path))
            try:
                relative = norm.relative_to(self.root)
            except ValueError:
                raise ToolError("path is outside the project directory") from None
            parts = [part for part in relative.parts if part not in ("", ".")]
        else:
            parts = []
            for part in raw.parts:
                if part in ("", "."):
                    continue
                if part == "..":
                    if not parts:
                        raise ToolError("path is outside the project directory")
                    parts.pop()
                    continue
                parts.append(part)
        for part in parts:
            _check_name(part)
        return parts

    def _relative(self, path: Path) -> str:
        relative = path.relative_to(self.root).as_posix()
        return "." if relative == "" else relative

    def _reject_secret(self, parts: list[str]) -> None:
        if parts and parts[0] in SECRET_DIR_NAMES:
            raise ToolError("refusing to touch a secrets directory")
        name = parts[-1]
        if name in SECRET_FILE_NAMES or _is_secret_env(name):
            raise ToolError("refusing to touch a secrets file")
        if name.endswith(".pem") or name.endswith(".key"):
            raise ToolError("refusing to touch a secrets file")

    def _assert_real_directory(self, parts: list[str]) -> None:
        dir_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for part in parts:
                _check_name(part)
                try:
                    next_fd = os.open(
                        part,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        dir_fd=dir_fd,
                    )
                except OSError as exc:
                    raise ToolError(_explain(exc, part)) from exc
                os.close(dir_fd)
                dir_fd = next_fd
        finally:
            os.close(dir_fd)

    def _open_leaf(self, parts: list[str], flags: int, *, create_parents: bool) -> int:
        if not parts:
            raise ToolError("path must be a file")
        dir_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        opened = dir_fd
        try:
            for part in parts[:-1]:
                _check_name(part)
                if create_parents:
                    try:
                        os.mkdir(part, 0o755, dir_fd=opened)
                    except FileExistsError:
                        pass
                    except OSError as exc:
                        raise ToolError(_explain(exc, part)) from exc
                try:
                    next_fd = os.open(
                        part,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        dir_fd=opened,
                    )
                except OSError as exc:
                    raise ToolError(_explain(exc, part)) from exc
                os.close(opened)
                opened = next_fd
            name = parts[-1]
            _check_name(name)
            try:
                return os.open(name, flags, 0o644, dir_fd=opened)
            except OSError as exc:
                raise ToolError(_explain(exc, name)) from exc
        finally:
            os.close(opened)


def _check_name(part: str) -> None:
    if part in ("", ".", "..") or "/" in part or "\x00" in part:
        raise ToolError("path is outside the project directory")
    if len(part) > 255:
        raise ToolError("path component is too long")


def _is_secret_env(name: str) -> bool:
    if name == ".env" or name.startswith(".env."):
        return not name.endswith(SECRET_EXAMPLE_SUFFIXES)
    return False


def _explain(exc: OSError, name: str) -> str:
    if exc.errno == errno.ELOOP:
        return f"refusing to follow a symlink: {name}"
    if exc.errno in (errno.EEXIST,):
        return f"file already exists: {name}"
    if exc.errno == errno.ENOTDIR:
        return f"not a directory: {name}"
    if exc.errno in (errno.EACCES, errno.EPERM):
        return f"permission denied: {name}"
    if exc.errno == errno.ENOENT:
        return "path does not exist"
    return f"cannot open {name}: {exc.strerror}"


def _read_exact(fd: int, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = os.read(fd, remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise ToolError("failed to write the file")
        view = view[written:]
