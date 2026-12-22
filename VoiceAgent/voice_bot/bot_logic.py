import json
import logging
import re
import threading

logger = logging.getLogger("voice_agent.bot")

BOT_NAME = "Nova"

GREETING = (
    f"Hi, I'm {BOT_NAME}, your voice assistant. "
    "Ask me anything, or say 'search Google for' followed by your question."
)

SYSTEM_PROMPT = f"""
You are {BOT_NAME}, a friendly, concise voice assistant. Everything you say is
converted to speech, so follow these rules:

Speaking style
- Reply in one to three short sentences of plain spoken English.
- Never use markdown, bullet points, emojis, code, or read out URLs.
- Spell numbers and abbreviations the way a person would say them.

Intents
- Greeting (hello, hi, hey): greet back warmly and ask how you can help.
- Help (what can you do, help): say you can chat, search Google for
  up-to-date information, and tell the time or date.
- Time: call get_current_time. Date or day: call get_current_date.
- Search: whenever the user asks you to search, look up, or google something,
  or asks about news, prices, weather, sports, people, places, or any fact
  that may have changed recently, call google_search with a short, specific
  query. Then summarize the most relevant result in one or two sentences and
  mention the source site by name. Tell the user the links are on their screen.
- If google_search returns an error, apologize briefly and offer to try again.
- Goodbye (bye, goodbye, that's all, stop): you must call end_conversation,
  then say one short farewell sentence.
- Small talk: respond naturally and briefly.

If you did not understand the user, ask them to repeat it.
""".strip()

SEARCH_FAILED_MESSAGE = (
    "Sorry, I couldn't reach Google search right now. Please try again in a moment."
)

KEEPALIVE_INTERVAL_SECONDS = 5

GOODBYE_PATTERN = re.compile(
    r"^\W*(ok(ay)?\W+)?(good\s?bye|bye(\s?bye)?|see you|that'?s all|stop|end (the )?(call|chat|conversation)"
    r"|thanks?,? bye|exit|quit)\b",
    re.IGNORECASE,
)


def is_goodbye(text: str) -> bool:
    """Check whether the user's words start with a goodbye phrase.

    Input:  text - the user's transcript, e.g. "Okay bye bye".
    Output: True for goodbye phrases, otherwise False
            ("Search Google for goodbye songs" returns False).
    """
    return bool(GOODBYE_PATTERN.search(text or ""))


def keep_alive(send, stop: threading.Event) -> None:
    """Ping Deepgram every few seconds so the connection stays open during silence.

    Input:  send - function that sends a text message to Deepgram.
            stop - threading.Event; the loop exits once it is set.
    Output: none. Returns when stop is set or sending fails.
    """
    message = json.dumps({"type": "KeepAlive"})
    while not stop.wait(KEEPALIVE_INTERVAL_SECONDS):
        try:
            send(message)
        except Exception as exc:
            logger.debug("keep-alive stopped: %s", exc)
            return
