"""A small setup window for choosing Ollama, a model file, and the project folder."""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from local_coder.client import ChatClient, ModelError
from local_coder.endpoint import (
    DEFAULT_HOSTS,
    DEFAULT_PORTS,
    KIND_LABELS,
    LLAMA,
    OLLAMA,
    OOGABOOGA,
    embedded_port,
    list_server_models,
    locate_server,
)
from local_coder.gguf import start_gguf_server, validate_gguf
from local_coder.loop import run_agent
from local_coder.ollama_home import (
    OllamaError,
    OllamaInstall,
    describe_install,
    discover_ollama,
    ensure_ollama,
    fetch_model_names,
)
from local_coder.sandbox import ProjectSandbox, ToolError, prepare_project


class SetupError(Exception):
    """The setup form is not ready to run."""


@dataclass
class SetupRequest:
    source: str
    ollama_dir: Path | None
    model_name: str
    gguf_path: Path | None
    project: Path
    task: str
    install: OllamaInstall | None
    base_url: str | None = None
    server_kind: str | None = None
    server_host: str | None = None
    server_port: int | None = None
    create_project: bool = False


def launch_setup() -> int:
    """Open the setup window. Returns 2 when the window cannot be created."""

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"The setup window could not open: {exc}", file=sys.stderr)
        return 2
    window = SetupWindow(root)
    root.mainloop()
    return window.exit_code


class SetupWindow:
    def __init__(
        self,
        root: tk.Tk,
        *,
        on_start=None,
        saved: dict | None = None,
        ask_directory=None,
        ask_file=None,
        names_from_server=None,
        names_from_endpoint=None,
    ):
        self.root = root
        self.on_start = on_start
        self.ask_directory = ask_directory or _ask_directory
        self.ask_file = ask_file or _ask_file
        self.names_from_server = names_from_server or fetch_model_names
        self.names_from_endpoint = names_from_endpoint or list_server_models
        self.exit_code = 0
        self.install: OllamaInstall | None = None
        self.model_list_source = "ollama"
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        if saved is None and on_start is None:
            saved = _load_saved()
        saved = saved or {}
        source = saved.get("source") or ""
        if source not in {"ollama", "gguf", "server"}:
            source = "gguf" if saved.get("gguf") else "ollama"
        model_value = saved.get("model") or ""
        if source == "gguf":
            model_value = ""
        server_kind = saved.get("api_kind") if saved.get("api_kind") in KIND_LABELS else OLLAMA
        saved_port = saved.get("api_port")
        port_value = str(saved_port) if isinstance(saved_port, int) else str(DEFAULT_PORTS[server_kind])

        root.title("local-coder setup")
        root.minsize(640, 760)
        root.geometry("720x860")
        frame = ttk.Frame(root, padding=16)
        frame.grid(row=0, column=0, sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Setup", font=("", 16, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(
            frame,
            text="Choose an Ollama folder, a GGUF file, or the IP of a server that is already running the model. Then choose the project folder.",
            wraplength=660,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 12))

        self.source = tk.StringVar(value=source)
        source_row = ttk.Frame(frame)
        source_row.grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 10))
        ttk.Label(source_row, text="Run with").pack(side="left", padx=(0, 8))
        ttk.Radiobutton(source_row, text="Ollama folder", value="ollama", variable=self.source).pack(side="left")
        ttk.Radiobutton(source_row, text="GGUF model file", value="gguf", variable=self.source).pack(side="left", padx=(12, 0))
        ttk.Radiobutton(source_row, text="API server", value="server", variable=self.source).pack(side="left", padx=(12, 0))

        ttk.Label(frame, text="Ollama folder").grid(row=3, column=0, sticky="w", pady=4)
        self.ollama_var = tk.StringVar(value=saved.get("ollama_dir") or "")
        ttk.Entry(frame, textvariable=self.ollama_var).grid(row=3, column=1, sticky="ew", padx=8)
        ttk.Button(frame, text="Browse…", command=self._browse_ollama).grid(row=3, column=2, sticky="ew")

        self.found = tk.StringVar(value="Point this at the Ollama folder. The program looks inside it for ollama and the models.")
        ttk.Label(frame, textvariable=self.found, wraplength=660, justify="left").grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(2, 8)
        )

        ttk.Label(frame, text="API").grid(row=5, column=0, sticky="w", pady=4)
        server_row = ttk.Frame(frame)
        server_row.grid(row=5, column=1, columnspan=2, sticky="w")
        self.server_kind = tk.StringVar(value=server_kind)
        ttk.Radiobutton(
            server_row, text="Ollama", value=OLLAMA, variable=self.server_kind, command=self._on_server_kind
        ).pack(side="left")
        ttk.Radiobutton(
            server_row, text="llama.cpp", value=LLAMA, variable=self.server_kind, command=self._on_server_kind
        ).pack(side="left", padx=(12, 0))
        ttk.Radiobutton(
            server_row, text="Oogabooga", value=OOGABOOGA, variable=self.server_kind, command=self._on_server_kind
        ).pack(side="left", padx=(12, 0))
        ttk.Label(frame, text="Server IP").grid(row=6, column=0, sticky="w", pady=4)
        address_row = ttk.Frame(frame)
        address_row.grid(row=6, column=1, columnspan=2, sticky="ew", pady=(4, 0))
        address_row.columnconfigure(0, weight=1)
        self.address_var = tk.StringVar(value=saved.get("api_host") or "")
        ttk.Entry(address_row, textvariable=self.address_var).grid(row=0, column=0, sticky="ew")
        ttk.Label(address_row, text="Port").grid(row=0, column=1, padx=(8, 4))
        self.port_var = tk.StringVar(value=port_value)
        ttk.Entry(address_row, textvariable=self.port_var, width=8).grid(row=0, column=2)
        ttk.Button(address_row, text="Look up models", command=self._lookup_server).grid(row=0, column=3, padx=(8, 0))
        self.server_note = tk.StringVar(
            value="IP of the computer running the model. Ollama uses port 11434, llama.cpp uses 8080, and Oogabooga textgen uses http://127.0.0.1:5000/v1."
        )
        ttk.Label(frame, textvariable=self.server_note, wraplength=660, justify="left").grid(
            row=7, column=0, columnspan=3, sticky="w", pady=(2, 8)
        )

        ttk.Label(frame, text="Model").grid(row=8, column=0, sticky="nw")
        model_frame = ttk.Frame(frame)
        model_frame.grid(row=8, column=1, columnspan=2, sticky="ew", pady=4)
        model_frame.columnconfigure(0, weight=1)
        self.model_var = tk.StringVar(value=model_value)
        ttk.Entry(model_frame, textvariable=self.model_var).grid(row=0, column=0, sticky="ew")
        list_frame = ttk.Frame(model_frame)
        list_frame.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        list_frame.columnconfigure(0, weight=1)
        self.models = tk.Listbox(list_frame, height=5, exportselection=False)
        self.models.grid(row=0, column=0, sticky="ew")
        scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.models.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.models.configure(yscrollcommand=scroll.set)
        self.models.bind("<<ListboxSelect>>", self._select_model)

        ttk.Label(frame, text="Model file").grid(row=9, column=0, sticky="w", pady=4)
        self.gguf_var = tk.StringVar(value=saved.get("gguf") or "")
        ttk.Entry(frame, textvariable=self.gguf_var).grid(row=9, column=1, sticky="ew", padx=8)
        ttk.Button(frame, text="Browse…", command=self._browse_gguf).grid(row=9, column=2, sticky="ew")

        ttk.Label(frame, text="Project folder").grid(row=10, column=0, sticky="w", pady=4)
        self.project_var = tk.StringVar(value=saved.get("project") or "")
        ttk.Entry(frame, textvariable=self.project_var).grid(row=10, column=1, sticky="ew", padx=8)
        ttk.Button(frame, text="Browse…", command=self._browse_project).grid(row=10, column=2, sticky="ew")
        ttk.Label(
            frame,
            text="The agent reads and creates files in this folder.",
        ).grid(row=11, column=0, columnspan=3, sticky="w", pady=(0, 8))

        ttk.Label(frame, text="Task").grid(row=12, column=0, sticky="nw")
        self.task = tk.Text(frame, height=4, wrap="word")
        self.task.grid(row=12, column=1, columnspan=2, sticky="ew", pady=4)

        buttons = ttk.Frame(frame)
        buttons.grid(row=13, column=0, columnspan=3, sticky="w", pady=(8, 4))
        self.start_button = ttk.Button(buttons, text="Start", command=self._on_start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(buttons, text="Stop", command=self._on_stop, state="disabled")
        self.stop_button.pack(side="left", padx=(8, 0))

        self.status = tk.StringVar(value="")
        ttk.Label(frame, textvariable=self.status, wraplength=660).grid(row=14, column=0, columnspan=3, sticky="w")

        ttk.Label(frame, text="Activity").grid(row=15, column=0, sticky="w", pady=(8, 0))
        self.log = ScrolledText(frame, height=8, wrap="word", state="disabled")
        self.log.grid(row=16, column=0, columnspan=3, sticky="nsew", pady=(4, 0))
        frame.rowconfigure(16, weight=1)
        root.after(150, self._drain)
        if self.ollama_var.get().strip():
            root.after(50, self._scan_ollama)

    def _browse_ollama(self) -> None:
        current = self.ollama_var.get().strip()
        selected = self.ask_directory(
            title="Select the Ollama folder",
            initial=_initial_dir(current),
        )
        if not selected:
            return
        self.source.set("ollama")
        self.ollama_var.set(selected)
        self._scan_ollama()

    def _browse_gguf(self) -> None:
        current = self.gguf_var.get().strip()
        selected = self.ask_file(
            title="Select a GGUF model",
            initial=_initial_dir(current),
        )
        if not selected:
            return
        self.source.set("gguf")
        self.gguf_var.set(selected)

    def _browse_project(self) -> None:
        current = self.project_var.get().strip()
        selected = self.ask_directory(
            title="Select the project folder",
            initial=_initial_dir(current) or str(Path.home()),
        )
        if not selected:
            return
        self.project_var.set(selected)

    def _scan_ollama(self) -> None:
        text = self.ollama_var.get().strip()
        self.model_list_source = "ollama"
        self.models.delete(0, "end")
        self.install = None
        if not text:
            self.found.set("Point this at the Ollama folder. The program looks inside it for ollama and the models.")
            return
        try:
            install = discover_ollama(Path(text))
        except OllamaError as exc:
            self.found.set(str(exc))
            return
        self.install = install
        live = self.names_from_server()
        names = live if live is not None else list(install.models)
        for name in names:
            self.models.insert("end", name)
        self.found.set(describe_install(install, server_running=live is not None))
        current = self.model_var.get().strip()
        if current in names:
            index = names.index(current)
            self.models.selection_set(index)
            self.models.see(index)
        elif names and not current:
            self.models.selection_set(0)
            self.model_var.set(names[0])

    def _select_model(self, _event=None) -> None:
        selection = self.models.curselection()
        if not selection:
            return
        self.model_var.set(self.models.get(selection[0]))
        self.source.set(self.model_list_source)

    def _on_server_kind(self) -> None:
        chosen = self.server_kind.get()
        current = self.port_var.get().strip()
        defaults = {str(port) for port in DEFAULT_PORTS.values()}
        if not current or current in defaults:
            self.port_var.set(str(DEFAULT_PORTS[chosen]))
        if chosen == OOGABOOGA and not self.address_var.get().strip():
            self.address_var.set(DEFAULT_HOSTS[OOGABOOGA])
        self.source.set("server")

    def _lookup_server(self) -> None:
        self.source.set("server")
        try:
            location = self._server_location()
            names = self.names_from_endpoint(location)
        except ModelError as exc:
            self.server_note.set(str(exc))
            return
        self.port_var.set(str(location.port))
        self.model_list_source = "server"
        self.models.delete(0, "end")
        for name in names:
            self.models.insert("end", name)
        current = self.model_var.get().strip()
        if current in names:
            index = names.index(current)
            self.models.selection_set(index)
            self.models.see(index)
        elif names:
            self.models.selection_set(0)
            self.model_var.set(names[0])
        label = KIND_LABELS.get(location.kind, location.kind)
        noun = "model" if len(names) == 1 else "models"
        self.server_note.set(f"{label} at {location.origin} has {len(names)} {noun}.")

    def _server_location(self):
        address = self.address_var.get().strip()
        kind = self.server_kind.get()
        if not address and kind in DEFAULT_HOSTS:
            address = DEFAULT_HOSTS[kind]
            self.address_var.set(address)
        port = None
        if embedded_port(address) is None:
            port_text = self.port_var.get().strip()
            if port_text:
                if not port_text.isdigit():
                    raise ModelError("Port must be a number from 1 to 65535.")
                port = int(port_text)
        return locate_server(address, port=port, kind=kind)

    def _on_start(self) -> None:
        try:
            request = self.build_request()
        except SetupError as exc:
            self.status.set(str(exc))
            return
        project = Path(request.project)
        if not project.exists():
            if not messagebox.askyesno("Create project folder", f"Create {project}?", parent=self.root):
                self.status.set("Choose the project folder.")
                return
            request.create_project = True
        self._remember(request)
        if self.on_start is not None:
            self.on_start(request)
            self.status.set("Ready.")
            return
        self._stop = threading.Event()
        self.start_button.state(["disabled"])
        self.stop_button.state(["!disabled"])
        self.status.set("Working…")
        self._append("Starting.\n")
        self._worker = threading.Thread(target=self._run, args=(request,), daemon=True)
        self._worker.start()

    def _on_stop(self) -> None:
        self._stop.set()
        self.status.set("Stopping…")

    def build_request(self) -> SetupRequest:
        source = self.source.get()
        project_text = self.project_var.get().strip()
        task = self.task.get("1.0", "end").strip()
        if not project_text:
            raise SetupError("Choose the project folder. That is where the agent creates files.")
        if not task:
            raise SetupError("Enter a task.")
        project = Path(project_text).expanduser()
        ollama_text = self.ollama_var.get().strip()
        gguf_text = self.gguf_var.get().strip()
        if source == "ollama":
            if not ollama_text:
                raise SetupError("Choose the Ollama folder.")
            selected_root = Path(ollama_text).expanduser()
            try:
                selected_root = selected_root.resolve()
            except OSError:
                selected_root = Path(ollama_text).expanduser()
            if self.install is None or self.install.root != selected_root:
                self._scan_ollama()
            if self.install is None:
                raise SetupError(self.found.get() or "Choose the Ollama folder.")
            model_name = self.model_var.get().strip()
            if not model_name:
                raise SetupError("Choose an Ollama model from the list, or type its name.")
            return SetupRequest(
                source="ollama",
                ollama_dir=self.install.root,
                model_name=model_name,
                gguf_path=Path(gguf_text).expanduser() if gguf_text else None,
                project=project,
                task=task,
                install=self.install,
            )
        if source == "server":
            try:
                location = self._server_location()
            except ModelError as exc:
                raise SetupError(str(exc)) from exc
            model_name = self.model_var.get().strip()
            if not model_name:
                raise SetupError("Choose a model from the server, or type its name.")
            self.port_var.set(str(location.port))
            return SetupRequest(
                source="server",
                ollama_dir=Path(ollama_text).expanduser() if ollama_text else None,
                model_name=model_name,
                gguf_path=Path(gguf_text).expanduser() if gguf_text else None,
                project=project,
                task=task,
                install=None,
                base_url=location.base_url,
                server_kind=location.kind,
                server_host=location.host,
                server_port=location.port,
            )
        if source == "gguf":
            if not gguf_text:
                raise SetupError("Choose a GGUF model file.")
            try:
                gguf_path = validate_gguf(Path(gguf_text))
            except ModelError as exc:
                raise SetupError(str(exc)) from exc
            return SetupRequest(
                source="gguf",
                ollama_dir=Path(ollama_text).expanduser() if ollama_text else None,
                model_name=gguf_path.stem,
                gguf_path=gguf_path,
                project=project,
                task=task,
                install=self.install,
            )
        raise SetupError("Choose Ollama, a model file, or an API server.")

    def _run(self, request: SetupRequest) -> None:
        def on_event(event: dict) -> None:
            self._queue.put(("log", format_event(event)))

        try:
            result = execute_setup(request, on_event=on_event, stop_event=self._stop)
        except (ModelError, OllamaError, ToolError, SetupError, OSError) as exc:
            self._queue.put(("error", str(exc)))
            return
        self._queue.put(("done", result))

    def _remember(self, request: SetupRequest) -> None:
        try:
            from local_coder.cli import config_path, load_saved

            path = config_path()
            payload = load_saved(path)
            if request.source == "server":
                if request.server_kind == OLLAMA:
                    preset = "ollama"
                elif request.server_kind == OOGABOOGA:
                    preset = "oogabooga"
                else:
                    preset = "custom"
                model = request.model_name
                base_url = request.base_url
            elif request.source == "ollama":
                preset = "ollama"
                model = request.model_name
                base_url = "http://127.0.0.1:11434/v1"
            else:
                preset = "gguf"
                model = None
                base_url = None
            port_text = self.port_var.get().strip()
            payload.update(
                {
                    "project": str(request.project),
                    "source": request.source,
                    "preset": preset,
                    "model": model,
                    "base_url": base_url,
                    "gguf": str(request.gguf_path) if request.gguf_path else None,
                    "ollama_dir": str(request.ollama_dir) if request.ollama_dir else None,
                    "api_host": request.server_host or self.address_var.get().strip() or None,
                    "api_port": request.server_port if request.server_port is not None else (int(port_text) if port_text.isdigit() else None),
                    "api_kind": request.server_kind or self.server_kind.get(),
                }
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            import json

            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            self.status.set(f"Could not save settings: {exc}")

    def _drain(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log" and payload:
                    self._append(payload + "\n")
                elif kind == "error":
                    self._append(payload + "\n")
                    self.status.set(payload)
                    self.exit_code = 1
                    self._finish_buttons()
                elif kind == "done":
                    summary = payload.summary or "Finished."
                    self._append(summary + "\n")
                    state = "Finished" if payload.completed else "Stopped"
                    self.status.set(f"{state} in {payload.steps} steps.")
                    self.exit_code = 0 if payload.completed else 1
                    self._finish_buttons()
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(150, self._drain)

    def _finish_buttons(self) -> None:
        self.start_button.state(["!disabled"])
        self.stop_button.state(["disabled"])

    def _append(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")


def execute_setup(request: SetupRequest, *, on_event=None, stop_event=None):
    """Run one task from a completed setup form."""

    project = prepare_project(request.project, create=request.create_project or request.project.exists())
    server = None
    try:
        if request.source == "ollama":
            if request.install is None:
                raise SetupError("Choose the Ollama folder.")
            server = ensure_ollama(request.install)
            client = ChatClient(model=request.model_name, base_url=server.base_url, api_key=None)
        elif request.source == "gguf":
            if request.gguf_path is None:
                raise SetupError("Choose a GGUF model file.")
            server = start_gguf_server(request.gguf_path, ctx_size=8192, ready_timeout=300)
            client = ChatClient(model=server.model, base_url=server.base_url, api_key=None)
        elif request.source == "server":
            if not request.base_url:
                raise SetupError("Enter the IP address of the API server.")
            client = ChatClient(model=request.model_name, base_url=request.base_url, api_key=None)
        else:
            raise SetupError("Choose Ollama, a model file, or an API server.")
        if stop_event is not None:
            client = _StoppableClient(client, stop_event)
        return run_agent(
            client=client,
            sandbox=ProjectSandbox(project),
            task=request.task,
            max_steps=20,
            on_event=on_event,
        )
    finally:
        if server is not None:
            server.close()


class _StoppableClient:
    def __init__(self, inner, stop_event: threading.Event):
        self.inner = inner
        self.model = inner.model
        self.stop_event = stop_event

    def complete(self, messages, tools):
        if self.stop_event.is_set():
            raise ModelError("Stopped.")
        return self.inner.complete(messages, tools)


def format_event(event: dict) -> str:
    kind = event.get("kind")
    step = event.get("step")
    if kind == "request":
        return f"[{step}] contacting {event.get('detail')}"
    if kind == "tool_call":
        return f"[{step}] {event.get('name')} {event.get('detail') or ''}".rstrip()
    if kind == "tool_result":
        return f"[{step}] {event.get('detail')}"
    if kind == "message" and event.get("detail"):
        return str(event["detail"])
    if kind == "nudge":
        return f"[{step}] asking the model to continue"
    return ""


def _load_saved() -> dict:
    from local_coder.cli import config_path, load_saved

    return load_saved(config_path())


def _ask_directory(*, title: str, initial: str) -> str:
    selected = filedialog.askdirectory(title=title, initialdir=initial or str(Path.home()), mustexist=False)
    return selected or ""


def _ask_file(*, title: str, initial: str) -> str:
    selected = filedialog.askopenfilename(
        title=title,
        initialdir=initial or str(Path.home()),
        filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")],
    )
    return selected or ""


def _initial_dir(text: str) -> str:
    if not text:
        return str(Path.home())
    path = Path(text).expanduser()
    if path.is_dir():
        return str(path)
    if path.parent.is_dir():
        return str(path.parent)
    return str(Path.home())
