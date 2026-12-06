from __future__ import annotations

from dataclasses import asdict, dataclass
import html
import json
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_ENDPOINT = "https://learn.microsoft.com/api/mcp?maxTokenBudget=3000"
PROTOCOL_VERSION = "2025-03-26"


class MicrosoftLearnError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExternalResult:
    title: str
    excerpt: str
    url: str
    provider: str = "Microsoft Learn"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _clean_markdown(text: str, limit: int = 1400) -> str:
    cleaned = html.unescape(text)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cleaned)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("**", "").replace("__", "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) > limit:
        cleaned = cleaned[:limit].rsplit(" ", 1)[0].rstrip() + "…"
    return cleaned


class MicrosoftLearnClient:
    """Cliente MCP para a documentação oficial da Microsoft.

    O endpoint é público e não exige chave. A integração usa o protocolo MCP
    por HTTP streamable: initialize, tools/list e tools/call.
    """

    def __init__(self, endpoint: str | None = None, timeout: float = 25.0) -> None:
        self.endpoint = endpoint or os.getenv("MICROSOFT_LEARN_MCP_ENDPOINT", DEFAULT_ENDPOINT)
        self.timeout = timeout
        self._session_id: str | None = None
        self._sequence = 0
        self._initialized = False

    def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        notification: bool = False,
    ) -> dict[str, Any] | None:
        self._sequence += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notification:
            payload["id"] = self._sequence
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            "User-Agent": "assistente-suporte-rag/2.0",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                self._session_id = response.headers.get("Mcp-Session-Id") or self._session_id
                body = response.read().decode("utf-8", errors="replace")
        except (HTTPError, URLError, TimeoutError) as exc:
            raise MicrosoftLearnError("Microsoft Learn indisponível no momento.") from exc
        if not body.strip():
            return None
        for line in body.splitlines():
            if line.startswith("data:"):
                data = json.loads(line.removeprefix("data:").strip())
                break
        else:
            data = json.loads(body)
        if "error" in data:
            message = data["error"].get("message", "erro desconhecido")
            raise MicrosoftLearnError(f"Microsoft Learn retornou erro: {message}")
        return data

    def _initialize(self) -> None:
        if self._initialized:
            return
        self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "assistente-suporte-rag", "version": "2.0.0"},
            },
        )
        self._request("notifications/initialized", notification=True)
        tools = self._request("tools/list") or {}
        names = {
            tool.get("name")
            for tool in tools.get("result", {}).get("tools", [])
            if isinstance(tool, dict)
        }
        if "microsoft_docs_search" not in names:
            raise MicrosoftLearnError("Ferramenta de busca do Microsoft Learn não disponível.")
        self._initialized = True

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self._initialize()
        response = self._request(
            "tools/call", {"name": name, "arguments": arguments}
        ) or {}
        content = response.get("result", {}).get("content", [])
        texts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        if not texts:
            raise MicrosoftLearnError("Microsoft Learn não retornou conteúdo.")
        return "\n".join(texts)

    def search(self, query: str, limit: int = 3) -> list[ExternalResult]:
        raw = self._call_tool("microsoft_docs_search", {"query": query})
        try:
            payload = json.loads(raw)
            items = payload.get("results", [])
        except json.JSONDecodeError:
            items = []
        results: list[ExternalResult] = []
        seen_urls: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            url = str(item.get("contentUrl") or item.get("url") or "").strip()
            title = str(item.get("title") or "Microsoft Learn").strip()
            excerpt = _clean_markdown(str(item.get("content") or ""))
            if not url or not excerpt or url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(ExternalResult(title=title, excerpt=excerpt, url=url))
            if len(results) >= limit:
                break
        return results

    def fetch(self, url: str) -> str:
        if not url.startswith("https://learn.microsoft.com/"):
            raise MicrosoftLearnError("Somente páginas do Microsoft Learn podem ser importadas.")
        return self._call_tool("microsoft_docs_fetch", {"url": url})
