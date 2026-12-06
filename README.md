# local-coder

A coding agent you run on Linux. You choose the model and the project directory. The agent lists files, reads files, and creates files, then repeats that until the task is done.

It uses the Python standard library and talks to any server that implements the OpenAI chat completions API with tool calls. That includes OpenAI, Groq, OpenRouter, Ollama, and a server you run yourself.

## Run it

Python 3.11 or newer. The setup window also needs Tk (`sudo apt install python3-tk` on Debian and Ubuntu).

```bash
./local-coder
```

On a Linux desktop this opens the setup window. The same program is `python3 -m local_coder`. Use `./local-coder --cli` when you want the terminal prompts instead.

In the setup window:

1. Choose how to reach the model.
   - **Ollama folder.** Browse to the folder where Ollama is installed.
   - **GGUF model file.** Browse to a `.gguf` file. The program starts llama.cpp for that file.
   - **API server.** Enter the IP of a computer that is already running Ollama, llama.cpp, or Oogabooga text-generation-webui. Pick which one. The usual ports are 11434 for Ollama, 8080 for llama.cpp, and 5000 for Oogabooga. Oogabooga on this computer is `http://127.0.0.1:5000/v1`. Click **Look up models**.
2. Pick a model from the list, or type its name.
3. Browse to the project folder. The agent reads and creates files there.
4. Enter the task and click Start.

Point the Ollama field at the folder that contains the `ollama` program, its `lib` directory, or its `models` directory. The program searches that folder and starts `ollama serve` when it is not already running. A normal install can also be `~/.ollama` when `ollama` is on `PATH`: the models are read from the folder you selected.

The last folder, model, and project are remembered in `~/.config/local-coder/config.json`. The API key is not written there.

With no extra arguments in a terminal that has no display, it asks you to:

1. Choose a model preset, or type a model id and a base URL.
2. Enter an API key when the endpoint is not on your machine. The key is not saved.
3. Choose the project directory. Confirm to create it when it is missing.
4. Describe the task.

The last model, endpoint, and project are remembered in `~/.config/local-coder/config.json` and offered as the defaults next time. The API key is not written there.

List the built-in models:

```bash
./local-coder --list-presets
```

Point at an Ollama or llama.cpp server that is already running on another computer. No API key is required for that server unless `CODER_API_KEY` is set:

```bash
./local-coder \
  --api-host 192.168.1.20 \
  --model qwen2.5-coder:7b \
  --project ~/src/demo \
  --create-project \
  "Create hello.py that prints hello"
```

`--api-kind llama` talks to a llama.cpp server. Its default port is 8080. `--api-port` sets a different port. The address can also be `192.168.1.20:11434` or `http://192.168.1.20:11434`.

Oogabooga text-generation-webui uses its OpenAI API at `http://127.0.0.1:5000/v1`. `--api-kind oogabooga` uses that address when you do not pass `--api-host`:

```bash
./local-coder \
  --api-kind oogabooga \
  --model my-model \
  --project ~/src/demo \
  --create-project \
  "Create hello.py that prints hello"
```

Run against a local Ollama server:

```bash
./local-coder \
  --preset ollama-qwen2.5-coder \
  --project ~/src/demo \
  --create-project \
  "Create hello.py that prints hello"
```

Run against OpenAI:

```bash
export CODER_API_KEY="sk-..."
./local-coder \
  --preset openai-gpt-4.1-mini \
  --project ~/src/demo \
  --create-project \
  "Create a Python package that adds two numbers and a test file"
```

`OPENAI_API_KEY` is read only when the base URL host is `api.openai.com`. For Groq, OpenRouter, or another host, set `CODER_API_KEY`.

A custom endpoint:

```bash
export CODER_API_KEY="..."
./local-coder \
  --model my-model \
  --base-url https://example.com/v1 \
  --project ~/src/demo \
  "Create src/app.py with a main function"
```

`--no-api-key` is for a local server that does not check a key, including one that is not on localhost.

## GGUF models

A `.gguf` file runs locally through [llama.cpp](https://github.com/ggml-org/llama.cpp). Install it and put `llama-server` on `PATH`, or set `LLAMA_SERVER` to the binary.

Open a file explorer and choose the model:

```bash
./local-coder --gguf-picker --project ~/src/demo --create-project \
  "Create hello.py that prints hello"
```

The same chooser opens when you pick **Local GGUF file** from the model menu. On Linux it uses `zenity`, then `kdialog`, then a Tk file dialog. The dialog shows `*.gguf` files. Cancelling the dialog stops the run. When no graphical display is available, the program asks for a path instead.

You can also pass the file directly:

```bash
./local-coder \
  --gguf ~/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  --project ~/src/demo \
  "Create hello.py that prints hello"
```

`local-coder` checks the GGUF magic bytes, starts `llama-server` on `127.0.0.1` with `--jinja` so tool calls work, and stops that server when the task ends. The context size is `--gguf-ctx` (default 8192). The model has to fit in memory, and its chat template has to support tools. Qwen 2.5 Coder and Llama 3.1 GGUF builds are good fits.

## What the agent can do

Each step sends the conversation to the model. The model can call:

| Tool | Effect |
| --- | --- |
| `list_files` | List files and directories under the project. |
| `read_file` | Read a text file. |
| `create_file` | Create a new text file and any missing parent directories. |
| `finish` | Stop the loop and return a short summary. |

If the model replies with text and does not call a tool, the agent asks it once to keep going. The loop then stops when the model calls `finish`, when it answers with text after that reminder, or when it reaches `--max-steps` (default 20, maximum 100).

Progress is printed on stderr. The final summary is printed on stdout.

```bash
./local-coder --quiet --project ~/src/demo "Create notes.md" > summary.txt
```

`--verbose` also prints the contents of files the model creates.

## Project boundary

Every path is resolved from the project root. A `..` path, an absolute path outside the project, or a symlink that leaves the project is rejected. `create_file` does not replace a file that already exists. The agent does not delete files and does not run shell commands.

These paths are refused so their contents are not sent to the model endpoint: `.env` files (`.env.example`, `.env.sample`, and `.env.template` are allowed), private key names, `.pem` and `.key` files, and the directories `.ssh`, `.gnupg`, `.aws`, and `.kube`.

The project directory cannot be `/` or a system directory such as `/etc`, `/usr/bin`, or `/proc`.

## Useful flags

```text
--preset NAME         Built-in model and endpoint
--model ID            Model id
--base-url URL        OpenAI-compatible /v1 URL
--project DIR         Project directory
--create-project      Create the project directory
--task-file FILE      Read the task from a file
--max-steps N         Model calls before stopping
--timeout SECONDS     Wait time for each response
--no-api-key          Do not send Authorization
--quiet               Summary only
--verbose             Show created file contents
--list-presets        Show models and exit
--gui                 Open the setup window
--cli                 Use terminal prompts on a desktop
--gguf PATH           Run this .gguf file with llama-server
--gguf-picker         Open a file explorer for a .gguf file
--gguf-ctx N          Context size for llama-server (default 8192)
--gguf-ready-timeout  Seconds to wait while the GGUF file loads
```

Environment variables: `CODER_MODEL`, `CODER_BASE_URL`, `CODER_PROJECT`, `CODER_API_KEY`, `CODER_GGUF`, `LLAMA_SERVER`. `LOCAL_CODER_CONFIG` overrides the path of the saved settings file.

The endpoint must accept `tools` on `POST /v1/chat/completions` when `--base-url` ends in `/v1`.
