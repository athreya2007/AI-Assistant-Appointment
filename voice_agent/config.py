"""Configuration loader for the LiveKit voice receptionist agent."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables and .env."""

    livekit_url: str
    livekit_api_key: str
    livekit_api_secret: str
    groq_api_key: str
    groq_model: str
    stt_model: str
    stt_language: str
    tts_model: str
    tts_voice: str


settings = Settings(
    livekit_url=os.getenv("LIVEKIT_URL", ""),
    livekit_api_key=os.getenv("LIVEKIT_API_KEY", ""),
    livekit_api_secret=os.getenv("LIVEKIT_API_SECRET", ""),
    groq_api_key=os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API", ""),
    groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    stt_model=os.getenv("LIVEKIT_STT_MODEL", "deepgram/nova-3"),
    stt_language=os.getenv("LIVEKIT_STT_LANGUAGE", "multi"),
    tts_model=os.getenv("LIVEKIT_TTS_MODEL", "inworld/inworld-tts-2"),
    tts_voice=os.getenv("LIVEKIT_TTS_VOICE", "Ashley"),
)
