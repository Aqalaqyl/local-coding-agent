"""Agent loop: call the model, run tools, and stop when the task is finished."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from local_coder.sandbox import ProjectSandbox
from local_coder.tools import TOOL_SCHEMAS, dispatch

NUDGE = (
    "The task is not finished. Use list_files, read_file, and create_file to do the work. "
    "When you are done, call finish with a short summary."
)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    raw_arguments: str
    invalid: str | None = None


@dataclass
class AgentResult:
    completed: bool
    summary: str
    steps: int
    created_files: list[str] = field(default_factory=list)
    stop_reason: str = ""


def system_prompt(project: str) -> str:
    return (
        "You are a coding agent running on Linux. You work only inside the project directory.\n"
        f"Project directory: {project}\n\n"
        "You can list files, read text files, and create new files. "
        "You cannot change an existing file, delete a file, or run shell commands.\n\n"
        "When you need context, call list_files and read_file. "
        "When you need to add code, call create_file with the full file contents. "
        "Paths are relative to the project root. "
        "create_file fails if that file already exists, so choose a new path.\n\n"
        "After the task is done, call finish with a short summary of what you created. "
        "If the task cannot be completed with these tools, call finish with completed set to false "
        "and explain why.\n\n"
        "Do not claim that a file exists unless a tool result showed it. "
        "End source files with a trailing newline."
    )


def run_agent(
    *,
    client,
    sandbox: ProjectSandbox,
    task: str,
    max_steps: int,
    on_event=None,
) -> AgentResult:
    """Loop model calls and tool results until finish, a final message, or the step limit."""

    def emit(event: dict) -> None:
        if on_event is not None:
            on_event(event)

    messages: list[dict] = [
        {"role": "system", "content": system_prompt(str(sandbox.root))},
        {"role": "user", "content": task},
    ]
    created: list[str] = []
    nudges = 0
    for step in range(1, max_steps + 1):
        emit({"kind": "request", "step": step, "detail": getattr(client, "model", "")})
        message = client.complete(messages, TOOL_SCHEMAS)
        calls = parse_tool_calls(message)
        messages.append(assistant_message(message, calls))
        if not calls:
            text = text_of(message).strip()
            emit({"kind": "message", "step": step, "detail": text})
            if nudges < 1 and step < max_steps:
                nudges += 1
                messages.append({"role": "user", "content": NUDGE})
                emit({"kind": "nudge", "step": step})
                continue
            return AgentResult(
                completed=bool(text),
                summary=text or "The model stopped without a summary.",
                steps=step,
                created_files=created,
                stop_reason="message",
            )
        finished: str | None = None
        completed_flag = True
        for call in calls:
            emit(
                {
                    "kind": "tool_call",
                    "step": step,
                    "name": call.name,
                    "detail": _call_detail(call),
                    "content": call.arguments.get("content")
                    if call.name == "create_file" and isinstance(call.arguments.get("content"), str)
                    else None,
                }
            )
            if call.invalid:
                result = {"ok": False, "error": call.invalid}
            elif call.name == "finish":
                result, finished, completed_flag = _finish(call.arguments)
            else:
                result = dispatch(sandbox, call.name, call.arguments)
                if result.get("ok") and call.name == "create_file":
                    created.append(result["path"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result),
                }
            )
            emit(
                {
                    "kind": "tool_result",
                    "step": step,
                    "name": call.name,
                    "detail": _result_detail(result),
                    "ok": bool(result.get("ok")),
                }
            )
        if finished is not None:
            return AgentResult(
                completed=completed_flag,
                summary=finished,
                steps=step,
                created_files=created,
                stop_reason="finish",
            )
    return AgentResult(
        completed=False,
        summary=f"Stopped after {max_steps} steps. The task is not finished.",
        steps=max_steps,
        created_files=created,
        stop_reason="max_steps",
    )


def parse_tool_calls(message: dict) -> list[ToolCall]:
    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        return []
    parsed: list[ToolCall] = []
    for index, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        function = call.get("function") or {}
        if not isinstance(function, dict):
            function = {}
        name = function.get("name") or ""
        raw_arguments = function.get("arguments", "{}")
        invalid = None
        arguments: dict = {}
        if isinstance(raw_arguments, dict):
            arguments = raw_arguments
            raw_text = json.dumps(raw_arguments)
        elif isinstance(raw_arguments, str):
            raw_text = raw_arguments
            try:
                loaded = json.loads(raw_arguments) if raw_arguments.strip() else {}
            except json.JSONDecodeError:
                loaded = None
            if isinstance(loaded, dict):
                arguments = loaded
            else:
                invalid = "arguments must be a JSON object"
        else:
            raw_text = str(raw_arguments)
            invalid = "arguments must be a JSON object"
        if not isinstance(name, str) or not name:
            invalid = invalid or "tool name is required"
            name = name if isinstance(name, str) else ""
        parsed.append(
            ToolCall(
                id=str(call.get("id") or f"call_{index}"),
                name=name,
                arguments=arguments,
                raw_arguments=raw_text,
                invalid=invalid,
            )
        )
    return parsed


def assistant_message(message: dict, calls: list[ToolCall]) -> dict:
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        content = text_of(message) or None
    outgoing: dict = {"role": "assistant", "content": content}
    if calls:
        outgoing["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.raw_arguments if call.invalid else json.dumps(call.arguments),
                },
            }
            for call in calls
        ]
    return outgoing


def text_of(message: dict) -> str:
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                chunks.append(part["text"])
        return "".join(chunks)
    return str(content)


def _finish(arguments: dict) -> tuple[dict, str | None, bool]:
    if not isinstance(arguments, dict):
        return {"ok": False, "error": "arguments must be a JSON object"}, None, True
    summary = arguments.get("summary", "")
    if not isinstance(summary, str) or not summary.strip():
        return {"ok": False, "error": "summary is required"}, None, True
    completed = arguments.get("completed", True)
    if not isinstance(completed, bool):
        return {"ok": False, "error": "completed must be a boolean"}, None, True
    return {"ok": True}, summary.strip(), completed


def _call_detail(call: ToolCall) -> str:
    if call.name == "create_file":
        path = call.arguments.get("path", "")
        content = call.arguments.get("content", "")
        size = len(content.encode("utf-8")) if isinstance(content, str) else 0
        return f"{path} ({size} bytes)"
    if call.name == "finish":
        return str(call.arguments.get("summary", ""))[:120]
    path = call.arguments.get("path", ".")
    return str(path)


def _result_detail(result: dict) -> str:
    if not result.get("ok"):
        return str(result.get("error", "failed"))
    if "path" in result and "bytes" in result:
        return f"created {result['path']} ({result['bytes']} bytes)"
    if "entries" in result:
        return f"{len(result['entries'])} entries"
    if "content" in result:
        return f"read {result.get('path', 'file')}"
    return "ok"
