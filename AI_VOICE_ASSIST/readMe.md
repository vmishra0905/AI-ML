import os

from voice_bot.bot_logic import GREETING, SYSTEM_PROMPT
from voice_bot.functions import FUNCTION_SCHEMAS

DEEPGRAM_AGENT_URL = "wss://agent.deepgram.com/v1/agent/converse"

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000

# Speech-to-text (ASR) engines the user can pick. All use Deepgram listen.
ASR_OPTIONS = {
    "nova-3": {
        "label": "Deepgram Nova-3",
        "description": "Latest Deepgram speech-to-text. Best accuracy for live conversation.",
        "provider": {"type": "deepgram", "model": "nova-3", "smart_format": True},
    },
    "nova-2": {
        "label": "Deepgram Nova-2",
        "description": "Previous Deepgram speech-to-text. Fast and reliable.",
        "provider": {"type": "deepgram", "model": "nova-2", "smart_format": True},
    },
    "nova-2-general": {
        "label": "Deepgram Nova-2 General",
        "description": "Nova-2 tuned for general conversation.",
        "provider": {"type": "deepgram", "model": "nova-2-general", "smart_format": True},
    },
}

# Text-to-speech (TTS) voices the user can pick. All use Deepgram Aura.
TTS_OPTIONS = {
    "aura-2-thalia-en": {
        "label": "Thalia (female)",
        "description": "Deepgram Aura-2. Clear conversational female voice.",
        "provider": {"type": "deepgram", "model": "aura-2-thalia-en"},
    },
    "aura-2-andromeda-en": {
        "label": "Andromeda (female)",
        "description": "Deepgram Aura-2. Warm female voice.",
        "provider": {"type": "deepgram", "model": "aura-2-andromeda-en"},
    },
    "aura-2-helena-en": {
        "label": "Helena (female)",
        "description": "Deepgram Aura-2. Calm female voice.",
        "provider": {"type": "deepgram", "model": "aura-2-helena-en"},
    },
    "aura-2-apollo-en": {
        "label": "Apollo (male)",
        "description": "Deepgram Aura-2. Conversational male voice.",
        "provider": {"type": "deepgram", "model": "aura-2-apollo-en"},
    },
    "aura-2-orion-en": {
        "label": "Orion (male)",
        "description": "Deepgram Aura-2. Deeper male voice.",
        "provider": {"type": "deepgram", "model": "aura-2-orion-en"},
    },
    "aura-2-arcas-en": {
        "label": "Arcas (male)",
        "description": "Deepgram Aura-2. Neutral male voice.",
        "provider": {"type": "deepgram", "model": "aura-2-arcas-en"},
    },
}

DEFAULT_ASR = "nova-3"
DEFAULT_TTS = os.getenv("DEEPGRAM_VOICE", "aura-2-thalia-en")
if DEFAULT_TTS not in TTS_OPTIONS:
    DEFAULT_TTS = "aura-2-thalia-en"


def list_providers() -> dict:
    """Return the ASR and TTS choices shown in the widget.

    Input:  none.
    Output: dict with asr/tts option lists and the current defaults.
    """
    return {
        "asr": {
            "default": DEFAULT_ASR,
            "options": [
                {"id": key, "label": value["label"], "description": value["description"]}
                for key, value in ASR_OPTIONS.items()
            ],
        },
        "tts": {
            "default": DEFAULT_TTS,
            "options": [
                {"id": key, "label": value["label"], "description": value["description"]}
                for key, value in TTS_OPTIONS.items()
            ],
        },
        "search": "serper",
    }


def resolve_asr(asr_id: str | None) -> str:
    """Return a valid ASR id, falling back to the default.

    Input:  asr_id - value from the browser, e.g. "nova-3".
    Output: a key that exists in ASR_OPTIONS.
    """
    if asr_id in ASR_OPTIONS:
        return asr_id
    return DEFAULT_ASR


def resolve_tts(tts_id: str | None) -> str:
    """Return a valid TTS id, falling back to the default.

    Input:  tts_id - value from the browser, e.g. "aura-2-thalia-en".
    Output: a key that exists in TTS_OPTIONS.
    """
    if tts_id in TTS_OPTIONS:
        return tts_id
    return DEFAULT_TTS


def build_settings(asr: str | None = None, tts: str | None = None) -> dict:
    """Build the Settings message that configures the Deepgram voice agent.

    Sets the audio formats, the chosen speech-to-text model, the AI model with
    the system prompt and tools (including Serper Google search), the chosen
    text-to-speech voice, and the opening greeting.

    Input:  asr - ASR option id, e.g. "nova-3".
            tts - TTS option id, e.g. "aura-2-apollo-en".
    Output: dict with "type": "Settings", ready to send as JSON.
    """
    asr_id = resolve_asr(asr)
    tts_id = resolve_tts(tts)
    return {
        "type": "Settings",
        "audio": {
            "input": {"encoding": "linear16", "sample_rate": INPUT_SAMPLE_RATE},
            "output": {
                "encoding": "linear16",
                "sample_rate": OUTPUT_SAMPLE_RATE,
                "container": "none",
            },
        },
        "agent": {
            "listen": {"provider": ASR_OPTIONS[asr_id]["provider"]},
            "think": {
                "provider": {
                    "type": "open_ai",
                    "model": os.getenv("DEEPGRAM_LLM_MODEL", "gpt-4o-mini"),
                    "temperature": 0.6,
                },
                "prompt": SYSTEM_PROMPT,
                "functions": FUNCTION_SCHEMAS,
            },
            "speak": {"provider": TTS_OPTIONS[tts_id]["provider"]},
            "greeting": GREETING,
        },
    }
