"""Turn an IP address into the API of a running Ollama, llama.cpp, or Oogabooga server."""

from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from local_coder.client import ModelError

OLLAMA = "ollama"
LLAMA = "llama"
OOGABOOGA = "oogabooga"
KINDS = (OLLAMA, LLAMA, OOGABOOGA)
DEFAULT_PORTS = {OLLAMA: 11434, LLAMA: 8080, OOGABOOGA: 5000}
DEFAULT_HOSTS = {OOGABOOGA: "127.0.0.1"}
KIND_LABELS = {OLLAMA: "Ollama", LLAMA: "llama.cpp", OOGABOOGA: "Oogabooga"}


@dataclass(frozen=True)
class ServerLocation:
    """Where a model API is already running."""

    kind: str
    host: str
    port: int
    origin: str
    base_url: str


def embedded_port(address: str) -> int | None:
    """Return a port written in ``address``, if the text includes one."""

    text = (address or "").strip()
    if not text:
        return None
    if "://" in text:
        return urllib.parse.urlparse(text).port
    try:
        _host, port = _split_host_port(text)
    except ModelError:
        return None
    return port


def locate_server(address: str, *, port: int | None = None, kind: str = OLLAMA) -> ServerLocation:
    """Build the OpenAI-compatible base URL for ``address``.

    ``address`` may be an IP, a hostname, ``ip:port``, or an ``http(s)`` URL.
    ``port`` overrides a port written in ``address``. When neither is set,
    Ollama uses port 11434, llama.cpp uses port 8080, and Oogabooga uses port 5000.
    """

    if kind not in KINDS:
        raise ModelError("choose Ollama, llama.cpp, or Oogabooga for the API server")
    text = (address or "").strip()
    if not text:
        raise ModelError("enter the IP address of the API server")
    if port is not None and not 1 <= port <= 65535:
        raise ModelError("port must be from 1 to 65535")

    scheme = "http"
    embedded: int | None = None
    if "://" in text:
        parsed = urllib.parse.urlparse(text)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ModelError("server address must be an IP, or an http(s) URL")
        if parsed.username or parsed.password:
            raise ModelError("put an API key in CODER_API_KEY, not in the server address")
        scheme = parsed.scheme
        host = _check_host(parsed.hostname)
        embedded = parsed.port
    else:
        host_text, embedded = _split_host_port(text)
        host = _check_host(host_text)

    chosen = port if port is not None else (embedded if embedded is not None else DEFAULT_PORTS[kind])
    if not 1 <= chosen <= 65535:
        raise ModelError("port must be from 1 to 65535")
    origin = _origin(scheme, host, chosen)
    return ServerLocation(kind=kind, host=host, port=chosen, origin=origin, base_url=f"{origin}/v1")


def list_server_models(location: ServerLocation, *, timeout: float = 3) -> list[str]:
    """Ask a running server for its model names."""

    if location.kind == OLLAMA:
        url = f"{location.origin}/api/tags"
    else:
        # llama.cpp and Oogabooga textgen both speak the OpenAI /v1/models API.
        url = f"{location.base_url}/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ModelError(f"could not reach {location.origin}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ModelError(f"could not reach {location.origin}") from exc
    except json.JSONDecodeError as exc:
        raise ModelError(f"{location.origin} did not return a model list") from exc
    names = _ollama_names(payload) if location.kind == OLLAMA else _llama_names(payload)
    if not names:
        raise ModelError(f"{location.origin} answered, but it has no models")
    return names


def _ollama_names(payload) -> list[str]:
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return []
    names = []
    for item in models:
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip():
            names.append(item["name"].strip())
    return names


def _llama_names(payload) -> list[str]:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return []
    names = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip():
            names.append(item["id"].strip())
    return names


def _split_host_port(text: str) -> tuple[str, int | None]:
    if text.startswith("["):
        end = text.find("]")
        if end < 0:
            raise ModelError("an IPv6 address needs brackets, for example [::1]:11434")
        host = text[1:end]
        rest = text[end + 1 :]
        if not rest:
            return host, None
        if not rest.startswith(":") or not rest[1:].isdigit():
            raise ModelError("an IPv6 address needs brackets, for example [::1]:11434")
        return host, int(rest[1:])
    if text.count(":") == 1:
        host, raw = text.rsplit(":", 1)
        if raw.isdigit():
            return host, int(raw)
    return text, None


def _check_host(host: str) -> str:
    cleaned = host.strip().rstrip(".")
    if not cleaned or any(character.isspace() for character in cleaned):
        raise ModelError("enter the IP address of the API server")
    try:
        ipaddress.ip_address(cleaned)
    except ValueError:
        labels = cleaned.split(".")
        if (
            not labels
            or len(cleaned) > 253
            or any(not label or len(label) > 63 or label.startswith("-") or label.endswith("-") for label in labels)
            or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-." for character in cleaned)
        ):
            raise ModelError("enter an IP address, for example 192.168.1.20") from None
    return cleaned


def _origin(scheme: str, host: str, port: int) -> str:
    try:
        numeric = ipaddress.ip_address(host)
    except ValueError:
        numeric = None
    if isinstance(numeric, ipaddress.IPv6Address):
        return f"{scheme}://[{host}]:{port}"
    return f"{scheme}://{host}:{port}"
