"""Voice synthesis (Neural TTS via edge-tts) and speech text cleaner for OpenSira."""

from __future__ import annotations

import re
from typing import Any

AVAILABLE_VOICES: list[dict[str, str]] = [
    {"id": "id-ID-GadisNeural", "label": "Gadis (Indonesia, Wanita)", "lang": "id-ID"},
]

DEFAULT_VOICE = "id-ID-GadisNeural"


def clean_text_for_speech(text: str, max_chars: int = 1800) -> str:
    """Strip markdown formatting, code fences, and raw URLs for natural speech output."""
    cleaned = re.sub(r"```[\s\S]*?```", " (kode disingkat) ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^\)]+)\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[#*_~>|]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0] + "."
    return cleaned


async def synthesize_speech_mp3(
    text: str,
    voice: str = DEFAULT_VOICE,
    rate: str = "+0%",
) -> bytes:
    """Synthesize spoken MP3 audio bytes using Microsoft Edge Neural TTS."""
    spoken = clean_text_for_speech(text)
    if not spoken:
        return b""

    import edge_tts

    valid_ids = {v["id"] for v in AVAILABLE_VOICES}
    chosen_voice = voice if voice in valid_ids else DEFAULT_VOICE

    communicate = edge_tts.Communicate(text=spoken, voice=chosen_voice, rate=rate)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            chunks.append(chunk["data"])
    return b"".join(chunks)


def list_voices() -> list[dict[str, Any]]:
    return list(AVAILABLE_VOICES)
