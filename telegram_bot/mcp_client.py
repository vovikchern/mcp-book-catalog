"""Клиент MCP-сервера: получение списка инструментов и вызов инструментов по HTTP."""
import requests

import config

_TIMEOUT = 30


def get_tools() -> list[dict]:
    """Возвращает список MCP-инструментов с сервера."""
    response = requests.get(f"{config.MCP_SERVER_URL}/tools", timeout=_TIMEOUT)
    response.raise_for_status()
    return response.json().get("tools", [])


def call_tool(name: str, arguments: dict | None = None) -> dict:
    """Вызывает MCP-инструмент и возвращает ответ сервера.

    Формат ответа: {"ok": true, "tool": "...", "result": ...}
              или {"ok": false, "tool": "...", "error": "..."}
    """
    payload = {"name": name, "arguments": arguments or {}}
    response = requests.post(
        f"{config.MCP_SERVER_URL}/tools/call", json=payload, timeout=_TIMEOUT
    )
    response.raise_for_status()
    return response.json()
