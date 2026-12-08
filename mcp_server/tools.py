"""MCP-инструменты: описания (JSON Schema) и реализации.

Каждый инструмент описан объектом с полями name, description и inputSchema —
именно в таком виде их видит языковая модель.
"""
import ast
import operator
import random
from typing import Any, Callable

import requests

import db

# ---------------------------------------------------------------------------
# Безопасный калькулятор (eval() запрещён — используем AST)
# ---------------------------------------------------------------------------

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval(expression: str) -> float:
    """Вычисляет арифметическое выражение через AST без выполнения произвольного кода."""
    tree = ast.parse(str(expression).strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Слишком большая степень")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
            return _UNARYOPS[type(node.op)](_eval(node.operand))
        raise ValueError("Недопустимое выражение")

    return _eval(tree)


# ---------------------------------------------------------------------------
# Реализации инструментов
# ---------------------------------------------------------------------------

def list_books() -> list[dict]:
    """Возвращает список всех книг из базы данных."""
    conn = db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, title, author, genre, price FROM books ORDER BY id"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def find_book(name: str) -> list[dict]:
    """Находит книги по частичному совпадению названия."""
    conn = db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, title, author, genre, price FROM books "
            "WHERE LOWER(title) LIKE LOWER(?) ORDER BY id",
            (f"%{name}%",),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def find_books_by_genre(genre: str) -> list[dict]:
    """Находит книги по категории (жанру)."""
    conn = db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, title, author, genre, price FROM books "
            "WHERE LOWER(genre) LIKE LOWER(?) ORDER BY id",
            (f"%{genre}%",),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def add_book(title: str, author: str, genre: str, price: float) -> dict:
    """Добавляет книгу в базу данных."""
    conn = db.get_connection()
    try:
        cursor = conn.execute(
            "INSERT INTO books (title, author, genre, price) VALUES (?, ?, ?, ?)",
            (title, author, genre, float(price)),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id, title, author, genre, price FROM books WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return dict(row)
    finally:
        conn.close()


def get_book_by_id(book_id: int) -> dict | None:
    """Возвращает книгу по её идентификатору."""
    conn = db.get_connection()
    try:
        row = conn.execute(
            "SELECT id, title, author, genre, price FROM books WHERE id = ?",
            (int(book_id),),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def find_similar_books(book_id: int) -> dict:
    """Находит похожие книги: тот же жанр или тот же автор (кроме самой книги).

    Возвращает словарь с базовой книгой и списком похожих — чтобы клиент
    понимал, относительно какой книги искалось сходство.
    """
    book = get_book_by_id(book_id)
    if not book:
        return {"base_book": None, "similar": []}
    conn = db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, title, author, genre, price FROM books "
            "WHERE id != ? AND (genre = ? OR author = ?) "
            "ORDER BY CASE WHEN author = ? THEN 0 ELSE 1 END, id LIMIT 10",
            (int(book_id), book["genre"], book["author"], book["author"]),
        ).fetchall()
        return {"base_book": book, "similar": [dict(row) for row in rows]}
    finally:
        conn.close()


def get_stats() -> dict:
    """Возвращает статистику по базе: количество книг по жанрам и средняя цена."""
    conn = db.get_connection()
    try:
        total = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
        by_genre = [
            dict(row)
            for row in conn.execute(
                "SELECT genre, COUNT(*) AS count, ROUND(AVG(price), 2) AS avg_price "
                "FROM books GROUP BY genre ORDER BY count DESC"
            ).fetchall()
        ]
        avg_price = conn.execute("SELECT ROUND(AVG(price), 2) FROM books").fetchone()[0]
        return {"total": total, "avg_price": avg_price, "by_genre": by_genre}
    finally:
        conn.close()


def get_random_book() -> dict | None:
    """Возвращает случайную книгу из базы данных."""
    conn = db.get_connection()
    try:
        row = conn.execute(
            "SELECT id, title, author, genre, price FROM books "
            "ORDER BY RANDOM() LIMIT 1"
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def search_open_library(query: str) -> dict:
    """Ищет информацию о книгах в открытой библиотеке Open Library (без API-ключа)."""
    url = "https://openlibrary.org/search.json"
    params = {"q": query, "limit": 5, "fields": "title,author_name,first_publish_year,edition_count"}
    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    data = response.json()
    docs = data.get("docs", [])
    results = []
    for doc in docs:
        authors = ", ".join(doc.get("author_name", [])[:3])
        results.append(
            {
                "title": doc.get("title"),
                "authors": authors,
                "first_publish_year": doc.get("first_publish_year"),
                "editions": doc.get("edition_count"),
            }
        )
    return {"query": query, "num_found": data.get("numFound", 0), "results": results}


def calculate(expression: str) -> float:
    """Вычисляет математическое выражение (безопасно, без eval)."""
    return safe_eval(expression)


# ---------------------------------------------------------------------------
# Описания инструментов в формате MCP (JSON Schema)
# ---------------------------------------------------------------------------

MCP_TOOLS: list[dict] = [
    {
        "name": "list_books",
        "description": "Возвращает список всех книг из базы данных",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "find_book",
        "description": "Находит книги по частичному совпадению названия",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Часть названия книги для поиска"}
            },
            "required": ["name"],
        },
    },
    {
        "name": "find_books_by_genre",
        "description": "Находит книги по жанру (категории)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "genre": {"type": "string", "description": "Жанр книги, например: Фантастика"}
            },
            "required": ["genre"],
        },
    },
    {
        "name": "add_book",
        "description": "Добавляет книгу в базу данных",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Название книги"},
                "author": {"type": "string", "description": "Автор книги"},
                "genre": {"type": "string", "description": "Жанр книги"},
                "price": {"type": "number", "description": "Цена книги в рублях"},
            },
            "required": ["title", "author", "genre", "price"],
        },
    },
    {
        "name": "get_book_by_id",
        "description": "Возвращает книгу по её идентификатору (ID)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "book_id": {"type": "integer", "description": "Идентификатор книги"}
            },
            "required": ["book_id"],
        },
    },
    {
        "name": "find_similar_books",
        "description": "Находит похожие книги (тот же жанр или тот же автор) для книги с указанным ID",
        "inputSchema": {
            "type": "object",
            "properties": {
                "book_id": {"type": "integer", "description": "Идентификатор книги"}
            },
            "required": ["book_id"],
        },
    },
    {
        "name": "get_stats",
        "description": "Возвращает статистику по базе книг: количество по жанрам и средняя цена",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_random_book",
        "description": "Возвращает случайную книгу из базы данных",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "search_open_library",
        "description": "Ищет информацию о книгах в открытой онлайн-библиотеке Open Library по любому запросу",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Поисковый запрос (название, автор)"}
            },
            "required": ["query"],
        },
    },
    {
        "name": "calculate",
        "description": "Вычисляет математическое выражение (только числа и +, -, *, /, //, %, **)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Математическое выражение, например: 2+2*10"}
            },
            "required": ["expression"],
        },
    },
]

_DISPATCH: dict[str, Callable[..., Any]] = {
    "list_books": list_books,
    "find_book": find_book,
    "find_books_by_genre": find_books_by_genre,
    "add_book": add_book,
    "get_book_by_id": get_book_by_id,
    "find_similar_books": find_similar_books,
    "get_stats": get_stats,
    "get_random_book": get_random_book,
    "search_open_library": search_open_library,
    "calculate": calculate,
}


def call_tool(name: str, arguments: dict | None = None) -> dict:
    """Вызывает инструмент по имени и возвращает результат в едином формате."""
    func = _DISPATCH.get(name)
    if func is None:
        return {"ok": False, "error": f"Неизвестный инструмент: {name}"}
    try:
        result = func(**(arguments or {}))
        return {"ok": True, "tool": name, "result": result}
    except Exception as exc:  # noqa: BLE001 — ошибки возвращаем клиенту в JSON
        return {"ok": False, "tool": name, "error": str(exc)}
