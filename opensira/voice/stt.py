"""Speech-to-Text (STT) using Gemini multimodal audio understanding."""

from __future__ import annotations

import httpx

from opensira.engines.base import EngineError


async def transcribe_audio_gemini(
    audio_base64: str,
    mime_type: str,
    api_key: str | None,
    model: str = "gemini-3.5-flash-lite",
) -> str:
    """Transcribe base64-encoded audio (webm/ogg/wav/mp4) into Indonesian text via Gemini."""
    if not api_key:
        raise EngineError("GEMINI_API_KEY is not configured for voice transcription.")

    # Normalize mime type (strip codecs parameter like 'audio/webm;codecs=opus')
    clean_mime = (mime_type or "audio/webm").split(";")[0].strip() or "audio/webm"

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Transkripsikan ucapan dalam audio ini secara akurat dalam Bahasa Indonesia. "
                            "Kembalikan HANYA teks transkripsinya saja tanpa tanda kutip, tanpa penjelasan, "
                            "dan tanpa simbol markdown. Jika tidak ada ucapan manusia yang jelas, kembalikan string kosong."
                        )
                    },
                    {
                        "inlineData": {
                            "mimeType": clean_mime,
                            "data": audio_base64,
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 512,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, params={"key": api_key}, json=payload)
            if resp.status_code >= 400:
                raise EngineError(f"Gemini STT HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
    except EngineError:
        raise
    except Exception as exc:
        raise EngineError(f"Gemini STT request failed: {exc}") from exc

    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts", []) or []
    text = " ".join(p.get("text", "") for p in parts if "text" in p).strip()
    return text
