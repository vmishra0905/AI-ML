# Nova - Deepgram Voice Search Bot (Flask)

A conversational voice bot built with Flask and the [Deepgram Voice Agent API](https://developers.deepgram.com/docs/voice-agent).
When you open the app, a bot widget pops up. Tap the mic and speak: it answers naturally and searches Google (via [Serper](https://serper.dev)) when you ask it to look something up.

## Features

- Real-time speech-to-text and text-to-speech through Deepgram. Pick the ASR model and TTS voice in the widget before you tap the mic
- LLM reasoning (`gpt-4o-mini`, managed by Deepgram)
- `google_search` function: the bot speaks a short summary and shows result links in the chat
- Basic bot skills: greeting, help, current time and date, and goodbye (ends the session)
- Barge-in: start talking while the bot speaks and it stops to listen
- API keys stay on the server; the browser only talks to the local Flask app

## Setup

```bash
cd "voice AGENT"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in DEEPGRAM_API_KEY and SERPER_API_KEY
```

## Run

```bash
python app.py
```

Open http://127.0.0.1:8000. The bot appears in the bottom-right corner. Tap the mic, allow microphone access, and try:

- "Hello, what can you do?"
- "What time is it?"
- "Search Google for the latest news on SpaceX."
- "Goodbye."

Set `PORT` to change the port (avoid 5000 on macOS, which AirPlay uses). `GET /health` reports whether both keys are loaded.

## Project layout

```
app.py                 Flask app: page, /health, and the /ws relay to Deepgram
voice_bot/
  agent_config.py      ASR/TTS choices and the Deepgram Settings message
  bot_logic.py         Persona prompt, greeting, keep-alive and fallbacks
  functions.py         Function schemas and handlers (Serper search, time, date, end)
templates/index.html   Landing page with the bot widget
static/
  style.css            Widget styles
  app.js               Mic capture, WebSocket, playback, chat transcript
  audio-processor.js   AudioWorklet that converts mic audio to 16 kHz PCM
```
