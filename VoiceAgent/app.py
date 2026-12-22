import json
import logging
import os
import threading
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, render_template
from flask_sock import ConnectionClosed, Sock
from websockets.exceptions import ConnectionClosed as DeepgramClosed
from websockets.sync.client import connect

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

from voice_bot.agent_config import DEEPGRAM_AGENT_URL, build_settings, list_providers  # noqa: E402
from voice_bot.bot_logic import is_goodbye, keep_alive  # noqa: E402
from voice_bot.functions import dispatch  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("voice_agent")

END_SESSION_FALLBACK_SECONDS = 8

app = Flask(__name__)
sock = Sock(app)


@app.route("/")
def index():
    """Serve the web page that shows the Nova bot widget.

    Input:  none (HTTP GET "/").
    Output: rendered HTML from templates/index.html.
    """
    return render_template("index.html")


@app.route("/health")
def health():
    """Report whether the server is up and both API keys are loaded.

    Input:  none (HTTP GET "/health").
    Output: JSON {"status": "ok", "deepgram_key": bool, "serper_key": bool}.
    """
    return {
        "status": "ok",
        "deepgram_key": bool(os.getenv("DEEPGRAM_API_KEY")),
        "serper_key": bool(os.getenv("SERPER_API_KEY")),
        "search": "serper",
    }


@app.route("/providers")
def providers():
    """List the ASR (speech-to-text) and TTS (text-to-speech) choices.

    Input:  none (HTTP GET "/providers").
    Output: JSON with asr/tts option lists used by the widget dropdowns.
    """
    return list_providers()


class AgentSession:
    """Relays one browser connection to one Deepgram Voice Agent connection."""

    def __init__(self, browser, deepgram) -> None:
        """Store both connections and set up the session's shared state.

        Input:  browser  - flask-sock WebSocket connected to the user's page.
                deepgram - open websockets connection to the Deepgram agent.
        Output: none.
        """
        self.browser = browser
        self.deepgram = deepgram
        self.browser_lock = threading.Lock()
        self.stop = threading.Event()
        self.ending = False

    def send_browser(self, data) -> None:
        """Send audio or text to the browser, one thread at a time.

        Input:  data - bytes (bot voice audio) or str (JSON event).
        Output: none. Sets self.stop if the browser has disconnected.
        """
        with self.browser_lock:
            try:
                self.browser.send(data)
            except Exception:
                self.stop.set()

    def send_browser_json(self, payload: dict) -> None:
        """Convert a dictionary to JSON and send it to the browser.

        Input:  payload - dict, e.g. {"type": "SessionEnd"}.
        Output: none.
        """
        self.send_browser(json.dumps(payload))

    def end_session(self) -> None:
        """Tell the browser the conversation is over and stop the session.

        Input:  none.
        Output: none. Sends {"type": "SessionEnd"} once and sets self.stop.
        """
        if not self.stop.is_set():
            self.send_browser_json({"type": "SessionEnd"})
        self.stop.set()

    def begin_ending(self) -> None:
        """Mark the session as ending after the user says goodbye.

        The session closes when the farewell audio finishes, or after
        END_SESSION_FALLBACK_SECONDS if that never happens. Runs only once.

        Input:  none.
        Output: none. Sets self.ending and starts the fallback timer.
        """
        if self.ending:
            return
        self.ending = True
        timer = threading.Timer(END_SESSION_FALLBACK_SECONDS, self.end_session)
        timer.daemon = True
        timer.start()

    def deepgram_reader(self) -> None:
        """Forward everything Deepgram sends to the browser (runs in its own thread).

        Also reacts to special events: starts tool calls for
        FunctionCallRequest, checks user transcripts for goodbye, logs
        errors, and ends the session after the farewell audio.

        Input:  none (reads from self.deepgram).
        Output: none. Sets self.stop when Deepgram closes or the session ends.
        """
        try:
            for message in self.deepgram:
                if self.stop.is_set():
                    break
                if isinstance(message, bytes):
                    self.send_browser(message)
                    continue

                event = json.loads(message)
                event_type = event.get("type")

                if event_type == "FunctionCallRequest":
                    threading.Thread(
                        target=self.handle_function_calls, args=(event,), daemon=True
                    ).start()
                elif event_type == "ConversationText" and event.get("role") == "user":
                    if is_goodbye(event.get("content", "")):
                        self.begin_ending()
                elif event_type == "Error":
                    logger.error("Deepgram error: %s", event)
                elif event_type == "Warning":
                    logger.warning("Deepgram warning: %s", event)

                self.send_browser(message)

                if event_type == "AgentAudioDone" and self.ending:
                    self.end_session()
                    break
        except DeepgramClosed as exc:
            logger.info("Deepgram connection closed: %s", exc)
        finally:
            self.stop.set()

    def handle_function_calls(self, event: dict) -> None:
        """Run the tools the AI asked for and send the results back to Deepgram.

        Input:  event - FunctionCallRequest dict, e.g.
                {"type": "FunctionCallRequest",
                 "functions": [{"id", "name", "arguments", "client_side"}]}.
        Output: none. Sends a FunctionCallResponse to Deepgram for each tool,
                SearchResults to the browser for google_search, and starts
                ending the session for end_conversation.
        """
        for call in event.get("functions", []):
            if not call.get("client_side", True):
                continue

            name = call.get("name", "")
            try:
                arguments = json.loads(call.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}

            logger.info("Function call %s(%s)", name, arguments)
            result = dispatch(name, arguments)

            if name == "google_search":
                self.send_browser_json({"type": "SearchResults", **result})
            elif name == "end_conversation":
                self.begin_ending()

            try:
                self.deepgram.send(
                    json.dumps(
                        {
                            "type": "FunctionCallResponse",
                            "id": call.get("id"),
                            "name": name,
                            "content": json.dumps(result),
                        }
                    )
                )
            except DeepgramClosed:
                self.stop.set()
                return

    def read_start(self) -> tuple[str | None, str | None]:
        """Read the first browser message, which may name the ASR and TTS.

        The widget sends {"type": "Start", "asr": "...", "tts": "..."}.
        If the first message is already audio, defaults are used.

        Input:  none (reads from self.browser).
        Output: (asr_id, tts_id), either of which may be None.
        """
        try:
            first = self.browser.receive(timeout=15)
        except Exception:
            return None, None
        if isinstance(first, bytes):
            if first:
                self.deepgram.send(first)
            return None, None
        try:
            payload = json.loads(first)
        except (TypeError, json.JSONDecodeError):
            return None, None
        if payload.get("type") != "Start":
            return None, None
        return payload.get("asr"), payload.get("tts")

    def run(self) -> None:
        """Start the session and relay mic audio from the browser to Deepgram.

        Reads the user's ASR/TTS choice, sends the Settings message, starts
        the reader and keep-alive threads, then loops until the session stops.

        Input:  none.
        Output: none. Returns when the session ends; closes the Deepgram socket.
        """
        asr, tts = self.read_start()
        settings = build_settings(asr=asr, tts=tts)
        logger.info(
            "Session ASR=%s TTS=%s search=serper",
            settings["agent"]["listen"]["provider"]["model"],
            settings["agent"]["speak"]["provider"]["model"],
        )
        self.deepgram.send(json.dumps(settings))
        threading.Thread(target=self.deepgram_reader, daemon=True).start()
        threading.Thread(target=keep_alive, args=(self.deepgram.send, self.stop), daemon=True).start()

        try:
            while not self.stop.is_set():
                data = self.browser.receive(timeout=1)
                if isinstance(data, bytes) and data:
                    self.deepgram.send(data)
        except (ConnectionClosed, DeepgramClosed):
            pass
        finally:
            self.stop.set()
            self.deepgram.close()


@sock.route("/ws")
def agent_socket(browser):
    """Handle one voice session for a browser that opened the /ws WebSocket.

    Connects to Deepgram with the API key and hands both connections to
    AgentSession.

    Input:  browser - flask-sock WebSocket connected to the user's page.
    Output: none. Sends {"type": "Error", ...} to the browser if setup fails.
    """
    api_key = os.getenv("DEEPGRAM_API_KEY")
    if not api_key:
        browser.send(json.dumps({"type": "Error", "description": "DEEPGRAM_API_KEY is not set on the server."}))
        return

    try:
        with connect(
            DEEPGRAM_AGENT_URL,
            additional_headers={"Authorization": f"Token {api_key}"},
            max_size=None,
        ) as deepgram:
            AgentSession(browser, deepgram).run()
    except Exception as exc:
        logger.exception("Agent session failed")
        try:
            browser.send(json.dumps({"type": "Error", "description": str(exc)}))
        except Exception:
            pass


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    app.run(host="127.0.0.1", port=port, debug=os.getenv("FLASK_DEBUG") == "1", threaded=True)
