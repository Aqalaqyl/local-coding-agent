"""OpenAI-compatible chat client. The standard library is the only dependency."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

from local_coder import __version__


class ModelError(Exception):
    """The model endpoint could not complete a request."""


class ChatClient:
    """POST ``/chat/completions`` and return the assistant message."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 180,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or None
        self.timeout = timeout

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"local-coder/{__version__}",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise ModelError(
                f"model request failed with HTTP {exc.code}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ModelError(
                f"could not reach {self.base_url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise ModelError(f"model request timed out after {self.timeout} seconds") from exc
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelError("model response was not JSON") from exc
        try:
            message = parsed["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelError("model response did not include an assistant message") from exc
        if not isinstance(message, dict):
            raise ModelError("model response did not include an assistant message")
        return message


def resolve_api_key(base_url: str, environ: dict[str, str]) -> str | None:
    """Pick an API key without sending an OpenAI key to another host."""

    own = environ.get("CODER_API_KEY", "").strip()
    if own:
        return own
    host = urllib.parse.urlparse(base_url).hostname or ""
    if host == "api.openai.com":
        openai = environ.get("OPENAI_API_KEY", "").strip()
        if openai:
            return openai
    return None


def host_is_loopback(base_url: str) -> bool:
    host = urllib.parse.urlparse(base_url).hostname or ""
    return host in {"localhost", "127.0.0.1", "::1"}


def validate_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ModelError(
            "base URL must be an http(s) URL, for example https://api.openai.com/v1"
        )
    if parsed.username or parsed.password:
        raise ModelError("put the API key in CODER_API_KEY, not in the base URL")
    return cleaned
