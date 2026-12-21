"""Voice synthesis package for OpenSira."""

from opensira.voice.tts import (
    AVAILABLE_VOICES,
    DEFAULT_VOICE,
    clean_text_for_speech,
    list_voices,
    synthesize_speech_mp3,
)

__all__ = [
    "AVAILABLE_VOICES",
    "DEFAULT_VOICE",
    "clean_text_for_speech",
    "list_voices",
    "synthesize_speech_mp3",
]
