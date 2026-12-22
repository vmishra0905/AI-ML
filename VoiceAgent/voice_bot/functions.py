import logging
import os
import ssl
from datetime import datetime
from typing import Any, Callable
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from voice_bot.bot_logic import SEARCH_FAILED_MESSAGE

logger = logging.getLogger("voice_agent.functions")

SERPER_URL = "https://google.serper.dev/search"

FUNCTION_SCHEMAS = [
    {
        "name": "google_search",
        "description": (
            "Search Google for current or factual information. Use for news, "
            "facts, prices, weather, people, places, or anything the user asks "
            "to look up."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A short, specific Google search query.",
                },
                "num_results": {
                    "type": "integer",
                    "description": "How many results to return, 1 to 5. Default 3.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_current_time",
        "description": "Get the current local time.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_current_date",
        "description": "Get today's date and day of the week.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "end_conversation",
        "description": "End the conversation after the user says goodbye.",
        "parameters": {"type": "object", "properties": {}},
        "defer_until_eot": True,
    },
]


def _now() -> datetime:
    """Get the current date and time in the bot's timezone.

    Input:  none (reads BOT_TIMEZONE from .env, e.g. "Asia/Kolkata").
    Output: timezone-aware datetime; uses the computer's timezone if
            BOT_TIMEZONE is not set or is invalid.
    """
    tz_name = os.getenv("BOT_TIMEZONE")
    if tz_name:
        try:
            return datetime.now(ZoneInfo(tz_name))
        except ZoneInfoNotFoundError:
            logger.warning("Unknown BOT_TIMEZONE %r, using system time", tz_name)
    return datetime.now().astimezone()


def get_current_time(**_: Any) -> dict:
    """Tool: tell the AI the current time.

    Input:  none (extra arguments from the AI are ignored).
    Output: {"time": "2:20 PM", "timezone": "IST"}.
    """
    now = _now()
    return {"time": now.strftime("%I:%M %p").lstrip("0"), "timezone": now.tzname()}


def get_current_date(**_: Any) -> dict:
    """Tool: tell the AI today's date and day of the week.

    Input:  none (extra arguments from the AI are ignored).
    Output: {"date": "Tuesday, November 10, 2026"}.
    """
    now = _now()
    return {"date": now.strftime("%A, %B %d, %Y")}


def end_conversation(**_: Any) -> dict:
    """Tool: let the AI end the conversation after the user says goodbye.

    The session itself is closed by AgentSession.begin_ending() in app.py.

    Input:  none (extra arguments from the AI are ignored).
    Output: {"status": "ending", "note": ...} for the AI to read.
    """
    return {"status": "ending", "note": "The session will close after you finish speaking."}


def google_search(query: str, num_results: int = 3, **_: Any) -> dict:
    """Tool: search Google through the Serper.dev API.

    Input:  query       - search text, e.g. "latest news on SpaceX".
            num_results - how many results to return (limited to 1-5).
    Output: on success {"query", "answer"?, "knowledge_graph"?,
                        "results": [{"title", "snippet", "link", "source"}]};
            on failure {"error": ..., "message": spoken apology}.
    """
    api_key = os.getenv("SERPER_API_KEY")
    if not api_key:
        return {"error": "SERPER_API_KEY is not configured.", "message": SEARCH_FAILED_MESSAGE}

    num_results = max(1, min(int(num_results or 3), 5))

    try:
        with httpx.Client(timeout=10, verify=ssl.create_default_context()) as client:
            response = client.post(
                SERPER_URL,
                headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
                json={"q": query, "num": max(num_results, 5)},
            )
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Serper request failed: %s", exc)
        return {"error": str(exc), "message": SEARCH_FAILED_MESSAGE}

    result: dict[str, Any] = {"query": query}

    answer_box = data.get("answerBox") or {}
    answer = answer_box.get("answer") or answer_box.get("snippet")
    if answer:
        result["answer"] = answer

    knowledge = data.get("knowledgeGraph") or {}
    if knowledge.get("description"):
        result["knowledge_graph"] = {
            "title": knowledge.get("title"),
            "description": knowledge.get("description"),
        }

    result["results"] = [
        {
            "title": item.get("title"),
            "snippet": item.get("snippet"),
            "link": item.get("link"),
            "source": urlparse(item.get("link") or "").netloc.removeprefix("www."),
        }
        for item in (data.get("organic") or [])[:num_results]
    ]

    if not result["results"] and "answer" not in result and "knowledge_graph" not in result:
        result["message"] = "No results found for that query."

    return result


HANDLERS: dict[str, Callable[..., dict]] = {
    "google_search": google_search,
    "get_current_time": get_current_time,
    "get_current_date": get_current_date,
    "end_conversation": end_conversation,
}


def dispatch(name: str, arguments: dict) -> dict:
    """Find a tool by name in HANDLERS and run it.

    Input:  name      - tool name from the AI, e.g. "google_search".
            arguments - dict of the tool's arguments, e.g. {"query": "..."}.
    Output: the tool's result dict, or {"error": ...} if the tool is
            unknown or raises an exception.
    """
    handler = HANDLERS.get(name)
    if handler is None:
        return {"error": f"Unknown function {name}"}
    try:
        return handler(**arguments)
    except Exception as exc:
        logger.exception("Function %s failed", name)
        return {"error": str(exc)}
