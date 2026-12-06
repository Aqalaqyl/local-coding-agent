"""Tool schemas and the dispatcher the agent loop calls."""

from __future__ import annotations

from local_coder.sandbox import ProjectSandbox, ToolError

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files and directories inside the project. "
                "Paths in the result are relative to the project root. "
                "Symlinks are listed and are not followed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory relative to the project root. Use '.' for the root.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the project. Fails for missing files, binary files, and secrets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the project root.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": (
                "Create a new text file inside the project. "
                "Parent directories are created when needed. "
                "Fails when the file already exists."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "New file path relative to the project root.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full file contents. End source files with a newline.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Stop the loop. Call this when the task is done, or when it cannot be done with these tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Short summary of the files you created and what they do.",
                    },
                    "completed": {
                        "type": "boolean",
                        "description": "True when the task is done. False when you have to stop early.",
                    },
                },
                "required": ["summary"],
            },
        },
    },
]


def dispatch(sandbox: ProjectSandbox, name: str, arguments: dict) -> dict:
    """Run one file tool. Errors come back as ``{"ok": false, "error": ...}``."""

    try:
        if not isinstance(arguments, dict):
            raise ToolError("arguments must be a JSON object")
        if name == "list_files":
            path = arguments.get("path", ".")
            if path is None:
                path = "."
            if not isinstance(path, str):
                raise ToolError("path must be a string")
            return sandbox.list_files(path)
        if name == "read_file":
            path = arguments.get("path")
            if not isinstance(path, str):
                raise ToolError("path is required")
            return sandbox.read_file(path)
        if name == "create_file":
            path = arguments.get("path")
            content = arguments.get("content")
            if not isinstance(path, str):
                raise ToolError("path is required")
            if not isinstance(content, str):
                raise ToolError("content is required")
            return sandbox.create_file(path, content)
        raise ToolError(f"unknown tool: {name}")
    except ToolError as exc:
        return {"ok": False, "error": str(exc)}
    except OSError as exc:
        return {"ok": False, "error": exc.strerror or "file operation failed"}
