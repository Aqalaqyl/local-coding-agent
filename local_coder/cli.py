"""Command line interface for the local coding agent."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from local_coder import __version__
from local_coder.client import (
    ChatClient,
    ModelError,
    host_is_loopback,
    resolve_api_key,
    validate_base_url,
)
from local_coder.endpoint import DEFAULT_HOSTS, OLLAMA, OOGABOOGA, locate_server
from local_coder.gguf import find_llama_server, start_gguf_server, validate_gguf
from local_coder.loop import AgentResult, run_agent
from local_coder.picker import PickerError, pick_gguf_file
from local_coder.presets import PRESETS, format_preset_list, preset_by_id
from local_coder.sandbox import ProjectSandbox, ToolError, prepare_project

MAX_STEPS_LIMIT = 100


class ConfigError(Exception):
    """The command line or the prompts did not produce a runnable configuration."""


@dataclass
class RunConfig:
    model: str
    base_url: str
    api_key: str | None
    project: Path
    task: str
    max_steps: int
    timeout: float
    preset: str | None
    quiet: bool
    verbose: bool
    gguf_path: Path | None = None
    gguf_ctx: int = 8192
    gguf_ready_timeout: float = 300.0


class StdioPrompter:
    def text(self, prompt: str) -> str:
        return input(prompt)

    def secret(self, prompt: str) -> str:
        return getpass.getpass(prompt)


def config_path(environ: dict[str, str] | None = None) -> Path:
    env = environ if environ is not None else os.environ
    override = env.get("LOCAL_CODER_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "local-coder" / "config.json"


def load_saved(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_saved(path: Path, config: RunConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = load_saved(path)
    payload.update(
        {
            "model": None if config.gguf_path else config.model,
            "base_url": None if config.gguf_path else config.base_url,
            "project": str(config.project),
            "preset": config.preset,
            "gguf": str(config.gguf_path) if config.gguf_path else None,
        }
    )
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-coder",
        description=(
            "Run a local coding agent. Pick a model and a project directory. "
            "The agent lists files, reads files, and creates files until the task is done."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  local-coder\n"
            "  local-coder --gui\n"
            "  local-coder --cli\n"
            "  local-coder --list-presets\n"
            "  local-coder --preset ollama-qwen2.5-coder --project ~/src/demo "
            '--create-project "Create hello.py that prints hello"\n'
            "  local-coder --gguf ~/models/qwen2.5-coder.gguf --project ~/src/demo "
            '"Create hello.py that prints hello"\n'
            "  local-coder --gguf-picker --project ~/src/demo "
            '"Create hello.py that prints hello"\n'
            "  local-coder --api-host 192.168.1.20 --model qwen2.5-coder:7b --project ~/src/demo "
            '"Create hello.py that prints hello"\n'
            "  local-coder --api-host 192.168.1.20 --api-kind llama --model qwen "
            "--project ~/src/demo "
            '"Create hello.py that prints hello"\n'
            "  local-coder --api-kind oogabooga --model my-model --project ~/src/demo "
            '"Create hello.py that prints hello"\n'
            "\n"
            "Set CODER_API_KEY for hosted models. OPENAI_API_KEY is used only for api.openai.com.\n"
            "The base URL is an OpenAI-compatible /v1 root, and the model must support tool calls.\n"
            "A GGUF file is served with llama-server. Install llama.cpp and put llama-server on PATH."
        ),
    )
    parser.add_argument("task", nargs="*", help="Task for the agent. You are prompted when this is omitted.")
    parser.add_argument("--preset", help="Model preset id. See --list-presets.")
    parser.add_argument("--model", help="Model id sent to the endpoint.")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL, for example https://api.openai.com/v1.")
    parser.add_argument(
        "--api-host",
        help="IP or hostname of an Ollama, llama.cpp, or Oogabooga server that is already running. Oogabooga defaults to 127.0.0.1.",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        help="Port of that server. Ollama defaults to 11434, llama.cpp to 8080, and Oogabooga to 5000.",
    )
    parser.add_argument(
        "--api-kind",
        choices=("ollama", "llama", "oogabooga"),
        help="Which API that server speaks: ollama (default), llama, or oogabooga.",
    )
    parser.add_argument("--gguf", help="Path to a local .gguf model. llama-server runs it for this session.")
    parser.add_argument(
        "--gguf-picker",
        action="store_true",
        help="Open a file explorer and choose a .gguf model.",
    )
    parser.add_argument(
        "--gguf-ctx",
        type=int,
        default=8192,
        help="Context size passed to llama-server (default 8192).",
    )
    parser.add_argument(
        "--gguf-ready-timeout",
        type=float,
        default=300,
        help="Seconds to wait while llama-server loads the GGUF file.",
    )
    parser.add_argument("--project", help="Project directory the agent works in.")
    parser.add_argument(
        "--create-project",
        action="store_true",
        help="Create the project directory when it does not exist.",
    )
    parser.add_argument("--task-file", help="Read the task from this file.")
    parser.add_argument("--max-steps", type=int, default=20, help="Maximum model calls (1-100, default 20).")
    parser.add_argument("--timeout", type=float, default=180, help="Seconds to wait for each model response.")
    parser.add_argument(
        "--no-api-key",
        action="store_true",
        help="Do not send an API key. Use this for a local server that does not check one.",
    )
    parser.add_argument("--gui", action="store_true", help="Open the setup window.")
    parser.add_argument("--cli", action="store_true", help="Ask for setup in the terminal.")
    parser.add_argument("--list-presets", action="store_true", help="Print the model presets and exit.")
    parser.add_argument("--quiet", action="store_true", help="Print only the final summary.")
    parser.add_argument("--verbose", action="store_true", help="Print file contents the model asks to write.")
    parser.add_argument("--version", action="version", version=f"local-coder {__version__}")
    return parser


def resolve_config(
    args: argparse.Namespace,
    *,
    environ: dict[str, str],
    isatty: bool,
    prompter,
    file_picker=None,
) -> RunConfig:
    if args.max_steps < 1 or args.max_steps > MAX_STEPS_LIMIT:
        raise ConfigError(f"--max-steps must be from 1 to {MAX_STEPS_LIMIT}")
    if args.timeout <= 0:
        raise ConfigError("--timeout must be greater than 0")
    if args.gguf_ctx < 256 or args.gguf_ctx > 1_048_576:
        raise ConfigError("--gguf-ctx must be from 256 to 1048576")
    if args.gguf_ready_timeout <= 0:
        raise ConfigError("--gguf-ready-timeout must be greater than 0")
    saved = load_saved(config_path(environ))
    preset_id = args.preset or None
    preset = preset_by_id(preset_id) if preset_id else None
    if preset_id and preset is None:
        known = ", ".join(item.id for item in PRESETS)
        raise ConfigError(f"unknown preset {preset_id}. Presets: {known}")

    api_location = _api_location(args)
    if api_location is not None:
        if args.gguf or args.gguf_picker or _first(environ.get("CODER_GGUF")) or (preset and preset.local_gguf):
            raise ConfigError("an API server replaces a local GGUF file")
        if args.base_url:
            raise ConfigError("pass --api-host or --base-url, not both")
        model = _first(args.model, preset.model if preset else None, environ.get("CODER_MODEL"))
        if not model and isatty:
            model = _ask(prompter, "Model id", _saved_str(saved, "model"))
        if not model or not str(model).strip():
            raise ConfigError("a model is required. Pass --model.")
        model = str(model).strip()
        base_url = api_location.base_url
        api_key = None if args.no_api_key else resolve_api_key(base_url, environ)
        gguf_path = None
        if not preset_id:
            if api_location.kind == OLLAMA:
                preset_id = "ollama"
            elif api_location.kind == OOGABOOGA:
                preset_id = "oogabooga"
    else:
        explicit_gguf = _first(args.gguf, environ.get("CODER_GGUF"))
        gguf_path, model, base_url, api_key, preset_id = _resolve_local_or_preset(
            args,
            environ,
            isatty,
            prompter,
            file_picker,
            saved,
            preset,
            preset_id,
            explicit_gguf,
        )

    project_text = _first(args.project, environ.get("CODER_PROJECT"))
    if not project_text:
        if not isatty:
            raise ConfigError("a project directory is required. Pass --project.")
        project_text = _ask(prompter, "Project directory", _saved_str(saved, "project") or str(Path.cwd()))
    create = bool(args.create_project)
    project_path = Path(str(project_text)).expanduser()
    if not project_path.is_absolute():
        project_path = Path.cwd() / project_path
    if not project_path.exists() and not create:
        if not isatty:
            raise ConfigError(f"{project_path} does not exist. Pass --create-project to create it.")
        answer = prompter.text(f"Create {project_path}? [Y/n]: ").strip().lower()
        create = answer in ("", "y", "yes")
        if not create:
            raise ConfigError("a project directory is required")
    try:
        project = prepare_project(project_path, create=create or project_path.exists())
    except ToolError as exc:
        raise ConfigError(str(exc)) from exc

    task = _task_from(args, isatty, prompter)
    return RunConfig(
        model=model,
        base_url=base_url,
        api_key=api_key,
        project=project,
        task=task,
        max_steps=args.max_steps,
        timeout=args.timeout,
        preset=preset_id,
        quiet=bool(args.quiet),
        verbose=bool(args.verbose),
        gguf_path=gguf_path,
        gguf_ctx=args.gguf_ctx,
        gguf_ready_timeout=args.gguf_ready_timeout,
    )


def should_open_gui(args, environ: dict[str, str]) -> bool:
    """Open the setup window when a display is available and no CLI setup was given."""

    if getattr(args, "cli", False):
        return False
    if getattr(args, "gui", False):
        return True
    if any(
        (
            getattr(args, "preset", None),
            getattr(args, "model", None),
            getattr(args, "base_url", None),
            getattr(args, "api_host", None),
            getattr(args, "api_kind", None),
            getattr(args, "gguf", None),
            getattr(args, "gguf_picker", False),
            getattr(args, "project", None),
            getattr(args, "task_file", None),
            getattr(args, "task", None),
        )
    ):
        return False
    return bool(environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY"))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_presets:
        print(format_preset_list())
        return 0
    if args.gui and args.cli:
        print("Pass --gui or --cli.", file=sys.stderr)
        return 2
    if should_open_gui(args, os.environ):
        from local_coder.gui import launch_setup

        return launch_setup()
    isatty = sys.stdin.isatty()
    try:
        config = resolve_config(args, environ=dict(os.environ), isatty=isatty, prompter=StdioPrompter())
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        save_saved(config_path(), config)
    except OSError as exc:
        print(f"could not save settings: {exc}", file=sys.stderr)
    server = None
    try:
        model_name, base_url, api_key, server = _open_model(config)
        if not config.quiet:
            print(
                f"Model: {model_name}\nEndpoint: {base_url}\nProject: {config.project}",
                file=sys.stderr,
            )
        client = ChatClient(
            model=model_name,
            base_url=base_url,
            api_key=api_key,
            timeout=config.timeout,
        )
        result = run_agent(
            client=client,
            sandbox=ProjectSandbox(config.project),
            task=config.task,
            max_steps=config.max_steps,
            on_event=lambda event: _print_event(event, quiet=config.quiet, verbose=config.verbose),
        )
    except ModelError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    finally:
        if server is not None:
            server.close()
    _print_result(result, quiet=config.quiet)
    return 0 if result.completed else 1


def _api_location(args):
    kind = args.api_kind or OLLAMA
    host = _first(getattr(args, "api_host", None))
    if not host:
        host = DEFAULT_HOSTS.get(kind)
    if not host:
        if args.api_kind:
            raise ConfigError("pass --api-host with --api-kind")
        return None
    try:
        return locate_server(host, port=args.api_port, kind=kind)
    except ModelError as exc:
        raise ConfigError(str(exc)) from exc


def _resolve_local_or_preset(args, environ, isatty, prompter, file_picker, saved, preset, preset_id, explicit_gguf):
    if args.gguf_picker or explicit_gguf or (preset and preset.local_gguf):
        if args.model or args.base_url:
            raise ConfigError("a GGUF file replaces --model and --base-url")
        preset = preset_by_id("gguf")
        preset_id = "gguf"
    else:
        model = _first(args.model, preset.model if preset else None, environ.get("CODER_MODEL"))
        base_url = _first(args.base_url, preset.base_url if preset else None, environ.get("CODER_BASE_URL"))
        if preset is not None:
            if not model and isatty:
                model = _ask(prompter, "Model id", _saved_str(saved, "model"))
            if not base_url and isatty:
                base_url = _ask(prompter, "Base URL", _saved_str(saved, "base_url") or "https://api.openai.com/v1")
        elif (not model or not base_url) and isatty:
            chosen_id, model, base_url = _prompt_model(
                prompter,
                model,
                base_url,
                _saved_str(saved, "preset"),
                _saved_str(saved, "model"),
                _saved_str(saved, "base_url"),
            )
            preset_id = chosen_id
            preset = preset_by_id(chosen_id) if chosen_id else None
            if preset and preset.local_gguf:
                explicit_gguf = None

    if preset and preset.local_gguf:
        gguf_path = _select_gguf(
            explicit=explicit_gguf,
            force_picker=bool(args.gguf_picker),
            saved_gguf=_saved_str(saved, "gguf"),
            isatty=isatty,
            prompter=prompter,
            file_picker=file_picker or pick_gguf_file,
        )
        return gguf_path, gguf_path.stem, "", None, preset_id

    if not model or not str(model).strip():
        raise ConfigError("a model is required. Pass --model or --preset, or run in a terminal to choose one.")
    if not base_url or not str(base_url).strip():
        raise ConfigError("a base URL is required. Pass --base-url or --preset.")
    try:
        base_url = validate_base_url(str(base_url))
    except ModelError as exc:
        raise ConfigError(str(exc)) from exc
    model = str(model).strip()
    if args.no_api_key:
        api_key = None
    else:
        api_key = resolve_api_key(base_url, environ)
        if api_key is None and not host_is_loopback(base_url):
            if not isatty:
                raise ConfigError(
                    "an API key is required. Set CODER_API_KEY. "
                    "OPENAI_API_KEY is used only for api.openai.com."
                )
            api_key = prompter.secret("API key: ").strip()
            if not api_key:
                raise ConfigError("an API key is required")
    return None, model, base_url, api_key, preset_id


def _open_model(config: RunConfig):
    if config.gguf_path is None:
        return config.model, config.base_url, config.api_key, None
    if not config.quiet:
        print(f"GGUF: {config.gguf_path}", file=sys.stderr)
        print("Starting llama-server...", file=sys.stderr)
    server = start_gguf_server(
        config.gguf_path,
        ctx_size=config.gguf_ctx,
        ready_timeout=config.gguf_ready_timeout,
        binary=find_llama_server(),
    )
    return server.model, server.base_url, None, server


def _select_gguf(*, explicit, force_picker, saved_gguf, isatty, prompter, file_picker) -> Path:
    start = _picker_start(explicit, saved_gguf)
    chosen = explicit
    if force_picker or not explicit:
        try:
            picked = file_picker(initial_dir=start)
        except PickerError as exc:
            picked = exc
        if picked is None:
            raise ConfigError("no GGUF file was selected")
        if isinstance(picked, PickerError):
            if not isatty:
                raise ConfigError(f"{picked} Pass --gguf PATH.")
            hint = f" [{explicit}]" if explicit else ""
            typed = prompter.text(f"GGUF file{hint}: ").strip()
            chosen = typed or explicit
            if not chosen:
                raise ConfigError("a GGUF file is required. Pass --gguf PATH.")
        else:
            chosen = str(picked)
    if not chosen:
        raise ConfigError("a GGUF file is required. Pass --gguf PATH.")
    try:
        return validate_gguf(Path(chosen))
    except ModelError as exc:
        raise ConfigError(str(exc)) from exc


def _picker_start(explicit: str | None, saved_gguf: str | None) -> Path:
    for text in (explicit, saved_gguf):
        if not text:
            continue
        candidate = Path(text).expanduser()
        if candidate.is_dir():
            return candidate
        if candidate.parent.is_dir():
            return candidate.parent
    home_models = Path.home() / "models"
    if home_models.is_dir():
        return home_models
    return Path.home()


def _task_from(args: argparse.Namespace, isatty: bool, prompter) -> str:
    words = [part for part in args.task if part.strip()]
    inline = " ".join(words).strip()
    from_file = ""
    if args.task_file:
        path = Path(args.task_file).expanduser()
        try:
            from_file = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ConfigError(f"could not read {path}: {exc}") from exc
    if inline and from_file:
        raise ConfigError("pass the task as arguments or with --task-file, not both")
    task = inline or from_file
    if task:
        return task
    if not isatty:
        raise ConfigError("a task is required. Pass it as an argument or with --task-file.")
    task = prompter.text("Task: ").strip()
    if not task:
        raise ConfigError("a task is required")
    return task


def _prompt_model(prompter, model, base_url, default_preset, default_model, default_url):
    print(format_preset_list(), file=sys.stderr)
    default_choice = ""
    if default_preset:
        for index, preset in enumerate(PRESETS, start=1):
            if preset.id == default_preset:
                default_choice = str(index)
                break
    choice = _ask(prompter, "Choose a model", default_choice)
    preset = _preset_from_choice(choice) if choice else None
    chosen_id = preset.id if preset else None
    if preset and preset.local_gguf:
        return chosen_id, None, None
    if preset:
        model = model or preset.model
        base_url = base_url or preset.base_url
    if not model:
        model = _ask(prompter, "Model id", default_model)
    if not base_url:
        base_url = _ask(prompter, "Base URL", default_url or "https://api.openai.com/v1")
    return chosen_id, model, base_url


def _preset_from_choice(choice: str):
    if choice.isdigit():
        index = int(choice)
        if 1 <= index <= len(PRESETS):
            return PRESETS[index - 1]
        raise ConfigError(f"choose a preset from 1 to {len(PRESETS)}")
    preset = preset_by_id(choice)
    if preset is None:
        raise ConfigError(f"unknown preset {choice}")
    return preset


def _ask(prompter, label: str, default: str | None) -> str | None:
    hint = f" [{default}]" if default else ""
    entered = prompter.text(f"{label}{hint}: ").strip()
    if entered:
        return entered
    return default


def _saved_str(saved: dict, key: str) -> str | None:
    value = saved.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _first(*values):
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _print_event(event: dict, *, quiet: bool, verbose: bool) -> None:
    if quiet:
        return
    kind = event.get("kind")
    step = event.get("step")
    if kind == "request":
        print(f"[{step}] contacting {event.get('detail')}", file=sys.stderr)
    elif kind == "tool_call":
        print(f"[{step}] {event.get('name')} {event.get('detail') or ''}".rstrip(), file=sys.stderr)
        if verbose and event.get("name") == "create_file" and event.get("content"):
            print(event["content"], file=sys.stderr)
    elif kind == "tool_result":
        print(f"[{step}] {event.get('detail')}", file=sys.stderr)
    elif kind == "message" and event.get("detail"):
        print(event["detail"], file=sys.stderr)
    elif kind == "nudge":
        print(f"[{step}] asking the model to continue", file=sys.stderr)


def _print_result(result: AgentResult, *, quiet: bool) -> None:
    if result.summary:
        print(result.summary)
    if quiet:
        return
    if result.created_files:
        print("Created: " + ", ".join(result.created_files), file=sys.stderr)
    state = "finished" if result.completed else "stopped"
    print(f"{state} in {result.steps} steps ({result.stop_reason})", file=sys.stderr)
