"""MCP-сервер каталога книг на FastAPI.

Эндпоинты:
    GET  /health      — проверка работоспособности
    GET  /tools       — список MCP-инструментов (JSON Schema)
    POST /tools/call  — вызов инструмента: {"name": "...", "arguments": {...}}

Запуск: python server.py  (или uvicorn server:app --host 0.0.0.0 --port 8000)
"""
from fastapi import FastAPI
from pydantic import BaseModel

import db
import tools

app = FastAPI(title="book-mcp", description="MCP-сервер каталога книг")


class ToolCallRequest(BaseModel):
    name: str
    arguments: dict = {}


@app.on_event("startup")
def on_startup() -> None:
    db.init_db()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/tools")
def get_tools() -> dict:
    return {"tools": tools.MCP_TOOLS}


@app.post("/tools/call")
def call_tool(request: ToolCallRequest) -> dict:
    return tools.call_tool(request.name, request.arguments)


if __name__ == "__main__":
    import uvicorn

    db.init_db()
    uvicorn.run(app, host="0.0.0.0", port=8000)
