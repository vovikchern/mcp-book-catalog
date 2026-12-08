"""Конфигурация бота: ключи и настройки читаются из файла .env.

Файл .env ищется в двух местах (первый найденный используется):
1. рядом с config.py (папка telegram_bot);
2. в корне проекта (родительская папка).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

_BOT_DIR = Path(__file__).parent
_PROJECT_ROOT = _BOT_DIR.parent

for _env_path in (_BOT_DIR / ".env", _PROJECT_ROOT / ".env"):
    if _env_path.exists():
        load_dotenv(_env_path)
        break

TELEGRAM_API_TOKEN = os.getenv("TELEGRAM_API_TOKEN", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# Базовый URL OpenAI-совместимого API (например, прокси-сервис).
# Если не задан — используется официальный API OpenAI.
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "") or None
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8000")


def validate() -> None:
    missing = [
        name
        for name, value in (
            ("TELEGRAM_API_TOKEN", TELEGRAM_API_TOKEN),
            ("OPENAI_API_KEY", OPENAI_API_KEY),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Не заданы переменные окружения: " + ", ".join(missing)
            + ". Заполните файл .env (пример — в .env.example)."
        )
