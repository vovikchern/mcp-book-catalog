"""Telegram-бот каталога книг.

Логика работы:
    1. Пользователь пишет сообщение обычным языком.
    2. Текст вместе с историей диалога и списком MCP-инструментов
       отправляется в LLM.
    3. LLM решает, нужен ли инструмент, и возвращает JSON вида
       {"tool": "...", "arguments": {...}} либо обычный текст.
    4. Если получен JSON — бот вызывает MCP-инструмент и форматирует ответ.
    5. Бот отправляет финальный ответ пользователю.

Запуск: python bot.py
"""
import json
import logging
import re
from typing import Any

from openai import OpenAI
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

import config
import mcp_client

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
# Приглушаем технические логи HTTP-клиента и фреймворка, чтобы не засорять вывод
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram.ext.Application").setLevel(logging.WARNING)
logger = logging.getLogger("book-bot")

SYSTEM_PROMPT = """Ты — умный помощник для работы с каталогом книг.
Ты можешь использовать следующие инструменты:
list_books - показать все книги
find_book - найти книги по названию (требует параметр "name")
find_books_by_genre - найти книги по жанру (требует параметр "genre")
add_book - добавить книгу (требует параметры "title", "author", "genre", "price")
get_book_by_id - получить книгу по ID (требует параметр "book_id")
find_similar_books - найти похожие книги для книги с указанным ID (требует параметр "book_id")
get_stats - статистика по каталогу (количество книг по жанрам, средняя цена)
get_random_book - случайная книга из каталога
search_open_library - поиск информации о книгах в открытой онлайн-библиотеке (требует параметр "query"; библиотека англоязычная — ПЕРЕВЕДИ запрос пользователя на английский язык, например "книги Толкина" → "books by Tolkien", "Мастер и Маргарита" → "Master and Margarita")
calculate - вычислить математическое выражение (требует параметр "expression")

Когда пользователь просит что-то сделать, определи, какой инструмент нужен,
и верни ТОЛЬКО JSON в формате:
{"tool": "название_инструмента", "arguments": {"параметр": "значение"}}

Если инструмент не нужен, просто ответь пользователю обычным текстом.

ВАЖНО: если пользователь просит действие, для которого НЕТ подходящего
инструмента (например, удалить книгу, изменить цену), НЕ вызывай другие
инструменты для видимости деятельности. Честно ответь, что такая функция
пока не поддерживается, и предложи, что ты умеешь вместо этого.

Примеры:
"покажи все книги" → {"tool": "list_books", "arguments": {}}
"найди книгу Мастер и Маргарита" → {"tool": "find_book", "arguments": {"name": "Мастер и Маргарита"}}
"покажи книги в жанре фантастика" → {"tool": "find_books_by_genre", "arguments": {"genre": "Фантастика"}}
"добавь книгу Дюна Фрэнк Герберт 900 фантастика" → {"tool": "add_book", "arguments": {"title": "Дюна", "author": "Фрэнк Герберт", "genre": "Фантастика", "price": 900}}
"что за книга с ID 5" → {"tool": "get_book_by_id", "arguments": {"book_id": 5}}
"похожие книги для ID 5" → {"tool": "find_similar_books", "arguments": {"book_id": 5}}
"какая статистика по каталогу" → {"tool": "get_stats", "arguments": {}}
"посоветуй что-нибудь почитать" → {"tool": "get_random_book", "arguments": {}}
"найди информацию о книге Дюна в открытой библиотеке" → {"tool": "search_open_library", "arguments": {"query": "Dune Frank Herbert"}}
"сколько будет 2+2" → {"tool": "calculate", "arguments": {"expression": "2+2"}}

Отвечай на русском языке, будь дружелюбным и полезным.
Верни ровно один JSON-объект без пояснений, если выбран инструмент."""

MAX_HISTORY_MESSAGES = 12  # сколько последних сообщений хранить в контексте

# История диалога: chat_id -> [{"role": ..., "content": ...}, ...]
_history: dict[int, list[dict]] = {}

client: OpenAI | None = None


# ---------------------------------------------------------------------------
# Работа с LLM
# ---------------------------------------------------------------------------

def build_messages(chat_id: int, user_text: str) -> list[dict]:
    """Собирает сообщения для запроса: системный промпт + история + новое сообщение."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(_history.get(chat_id, []))
    messages.append({"role": "user", "content": user_text})
    return messages


def ask_llm(chat_id: int, user_text: str) -> str:
    """Отправляет запрос в LLM и возвращает текст ответа."""
    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        messages=build_messages(chat_id, user_text),
        temperature=0.2,
    )
    return response.choices[0].message.content or ""


def remember(chat_id: int, role: str, content: str) -> None:
    """Сохраняет сообщение в истории диалога (контекст последних сообщений)."""
    history = _history.setdefault(chat_id, [])
    history.append({"role": role, "content": content})
    if len(history) > MAX_HISTORY_MESSAGES:
        del history[: len(history) - MAX_HISTORY_MESSAGES]


# ---------------------------------------------------------------------------
# Разбор ответа LLM и вызов MCP-инструментов
# ---------------------------------------------------------------------------

def parse_tool_call(text: str) -> dict | None:
    """Пытается извлечь из ответа LLM JSON вида {"tool": ..., "arguments": ...}."""
    cleaned = text.strip()
    # Убираем markdown-обрамление ```json ... ```
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)
    try:
        data = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        return None
    if isinstance(data, dict) and "tool" in data:
        return data
    return None


def format_result(tool_name: str, result: Any) -> str:
    """Форматирует результат инструмента в читаемый текст для пользователя."""
    if result is None:
        return "Ничего не найдено."

    if isinstance(result, list):
        if not result:
            return "Ничего не найдено."
        lines = []
        for item in result:
            if isinstance(item, dict) and "title" in item:
                lines.append(
                    f"ID {item.get('id')}: «{item.get('title')}» — "
                    f"{item.get('author')}, жанр: {item.get('genre')}, "
                    f"цена: {item.get('price')} руб."
                )
            else:
                lines.append(str(item))
        return "\n".join(lines)

    if isinstance(result, dict):
        if "title" in result:  # одна книга
            return (
                f"ID {result.get('id')}: «{result.get('title')}» — "
                f"{result.get('author')}, жанр: {result.get('genre')}, "
                f"цена: {result.get('price')} руб."
            )
        if "total" in result and "by_genre" in result:  # статистика
            lines = [f"Всего книг: {result['total']}", f"Средняя цена: {result['avg_price']} руб."]
            for row in result.get("by_genre", []):
                lines.append(f"• {row['genre']}: {row['count']} шт. (средняя цена {row['avg_price']} руб.)")
            return "\n".join(lines)
        if "base_book" in result:  # похожие книги
            base = result.get("base_book")
            if not base:
                return "Книга с таким ID не найдена, похожие не искались."
            lines = [
                f"Похожие на ID {base.get('id')}: «{base.get('title')}» — "
                f"{base.get('author')} (жанр: {base.get('genre')}):"
            ]
            similar = result.get("similar", [])
            if not similar:
                lines.append("Похожих книг не нашлось.")
            for item in similar:
                lines.append(
                    f"• ID {item.get('id')}: «{item.get('title')}» — "
                    f"{item.get('author')}, {item.get('genre')}, "
                    f"{item.get('price')} руб."
                )
            return "\n".join(lines)
        if "num_found" in result:  # Open Library
            lines = [f"Найдено в Open Library: {result['num_found']}"]
            for item in result.get("results", []):
                year = item.get("first_publish_year") or "—"
                lines.append(f"• «{item.get('title')}» — {item.get('authors') or 'автор неизвестен'} ({year})")
            return "\n".join(lines)
        return json.dumps(result, ensure_ascii=False, indent=2)

    return str(result)


TELEGRAM_MESSAGE_LIMIT = 4096  # максимальная длина сообщения в Telegram


async def send_long_message(update: Update, text: str) -> None:
    """Отправляет текст, при необходимости разбивая его на части по лимиту Telegram."""
    for start in range(0, len(text), TELEGRAM_MESSAGE_LIMIT):
        await update.message.reply_text(text[start:start + TELEGRAM_MESSAGE_LIMIT])


async def process_user_message(update: Update, user_text: str) -> None:
    """Полный цикл обработки сообщения: LLM → инструмент → ответ."""
    chat_id = update.effective_chat.id
    remember(chat_id, "user", user_text)

    llm_reply = ask_llm(chat_id, user_text)
    logger.info("Ответ LLM: %s", llm_reply)

    tool_call = parse_tool_call(llm_reply)
    if tool_call:
        tool_name = tool_call.get("tool", "")
        arguments = tool_call.get("arguments") or {}
        logger.info("Вызов MCP-инструмента: %s %s", tool_name, arguments)
        try:
            response = mcp_client.call_tool(tool_name, arguments)
        except Exception as exc:  # noqa: BLE001
            answer = f"Не удалось обратиться к MCP-серверу: {exc}"
        else:
            if response.get("ok"):
                answer = format_result(tool_name, response.get("result"))
            else:
                answer = f"Ошибка при вызове инструмента: {response.get('error')}"
        remember(chat_id, "assistant", answer)
        await send_long_message(update, answer)
        return

    remember(chat_id, "assistant", llm_reply)
    await send_long_message(update, llm_reply)


# ---------------------------------------------------------------------------
# Обработчики Telegram
# ---------------------------------------------------------------------------

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (
        "Привет! Я помощник по каталогу книг 📚\n\n"
        "Просто напишите, что хотите сделать, например:\n"
        "• покажи все книги\n"
        "• найди книгу Мастер и Маргарита\n"
        "• покажи книги в жанре фантастика\n"
        "• добавь книгу Дюна Фрэнк Герберт 900 фантастика\n"
        "• что за книга с ID 5\n"
        "• похожие книги для ID 5\n"
        "• какая статистика по каталогу\n"
        "• посоветуй что-нибудь почитать\n"
        "• найди информацию о книге Дюна в открытой библиотеке\n"
        "• сколько будет 10 * 5"
    )
    await update.message.reply_text(text)


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Очищает историю диалога (контекст)."""
    _history.pop(update.effective_chat.id, None)
    await update.message.reply_text("История диалога очищена.")


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return
    try:
        # Индикатор «печатает…» — не критичен: сбой сети не должен ломать ответ
        await update.effective_chat.send_action(ChatAction.TYPING)
    except Exception:  # noqa: BLE001
        logger.warning("Не удалось отправить индикатор печати (таймаут сети)")
    try:
        await process_user_message(update, update.message.text)
    except Exception:  # noqa: BLE001
        logger.exception("Ошибка при обработке сообщения")
        await update.message.reply_text(
            "Произошла ошибка при обработке запроса. Попробуйте ещё раз."
        )


def main() -> None:
    global client
    config.validate()
    client = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL)

    # Проверяем доступность MCP-сервера
    try:
        tools_list = mcp_client.get_tools()
        logger.info("MCP-сервер доступен, инструментов: %d", len(tools_list))
    except Exception as exc:  # noqa: BLE001
        logger.warning("MCP-сервер недоступен (%s). Запустите mcp_server/server.py", exc)

    application = Application.builder().token(config.TELEGRAM_API_TOKEN).build()
    application.add_handler(CommandHandler("start", cmd_start))
    application.add_handler(CommandHandler("clear", cmd_clear))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))

    logger.info("Бот запущен")
    application.run_polling()


if __name__ == "__main__":
    main()
