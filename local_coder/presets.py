"""Model presets for OpenAI-compatible chat endpoints."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPreset:
    """One selectable model and the endpoint that serves it."""

    id: str
    label: str
    model: str | None
    base_url: str | None
    detail: str
    local_gguf: bool = False


PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        id="openai-gpt-4.1-mini",
        label="OpenAI gpt-4.1-mini",
        model="gpt-4.1-mini",
        base_url="https://api.openai.com/v1",
        detail="Fast OpenAI model with tool calling.",
    ),
    ModelPreset(
        id="openai-gpt-4.1",
        label="OpenAI gpt-4.1",
        model="gpt-4.1",
        base_url="https://api.openai.com/v1",
        detail="Larger OpenAI model with tool calling.",
    ),
    ModelPreset(
        id="openai-gpt-4o-mini",
        label="OpenAI gpt-4o-mini",
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        detail="Small OpenAI model with tool calling.",
    ),
    ModelPreset(
        id="ollama-qwen2.5-coder",
        label="Ollama qwen2.5-coder",
        model="qwen2.5-coder:7b",
        base_url="http://127.0.0.1:11434/v1",
        detail="Local Ollama model. Start it with: ollama serve",
    ),
    ModelPreset(
        id="ollama-llama3.1",
        label="Ollama llama3.1",
        model="llama3.1:8b",
        base_url="http://127.0.0.1:11434/v1",
        detail="Local Ollama model. Start it with: ollama serve",
    ),
    ModelPreset(
        id="gguf",
        label="Local GGUF file",
        model=None,
        base_url=None,
        detail="Open a file explorer and run a .gguf model with llama-server.",
        local_gguf=True,
    ),
    ModelPreset(
        id="groq-llama-3.3-70b",
        label="Groq llama-3.3-70b",
        model="llama-3.3-70b-versatile",
        base_url="https://api.groq.com/openai/v1",
        detail="Groq hosted model. Set CODER_API_KEY to a Groq key.",
    ),
    ModelPreset(
        id="openrouter",
        label="OpenRouter",
        model=None,
        base_url="https://openrouter.ai/api/v1",
        detail="Type any OpenRouter model id. Set CODER_API_KEY to an OpenRouter key.",
    ),
    ModelPreset(
        id="custom",
        label="Custom endpoint",
        model=None,
        base_url=None,
        detail="Type a model id and an OpenAI-compatible base URL.",
    ),
    ModelPreset(
        id="oogabooga",
        label="Oogabooga textgen",
        model=None,
        base_url="http://127.0.0.1:5000/v1",
        detail="text-generation-webui on this computer. Its OpenAI API is http://127.0.0.1:5000/v1.",
    ),
)


def preset_by_id(preset_id: str) -> ModelPreset | None:
    for preset in PRESETS:
        if preset.id == preset_id:
            return preset
    return None


def format_preset_list() -> str:
    lines = []
    for index, preset in enumerate(PRESETS, start=1):
        if preset.local_gguf:
            model = "choose a .gguf file in the file explorer"
            url = "local llama-server"
        else:
            model = preset.model or "you type the model id"
            url = preset.base_url or "you type the base URL"
        lines.append(f"{index:2}) {preset.id}")
        lines.append(f"    {preset.label}: {model}")
        lines.append(f"    {url}")
        lines.append(f"    {preset.detail}")
    return "\n".join(lines)
