"""
Text-to-Speech using ElevenLabs (free tier: 10,000 credits/month).

Outputs mu-law 8kHz audio directly so it can be streamed straight back
to Twilio's Media Stream without any resampling/conversion step.
"""
from elevenlabs.client import ElevenLabs

from app.config import settings
from app.utils.logger import logger

_client: ElevenLabs | None = None


def _get_client() -> ElevenLabs:
    global _client
    if _client is None:
        _client = ElevenLabs(api_key=settings.ELEVENLABS_API_KEY)
    return _client


def synthesize_speech(text: str) -> bytes:
    """
    Convert text to speech and return raw mu-law 8kHz audio bytes,
    ready to be base64-encoded and sent over Twilio's <Stream> WebSocket.
    """
    client = _get_client()
    try:
        audio_stream = client.text_to_speech.convert(
            voice_id=settings.ELEVENLABS_VOICE_ID,
            model_id="eleven_turbo_v2_5",   # low-latency model, ideal for real-time voice
            text=text,
            output_format="ulaw_8000",       # matches Twilio Media Streams format exactly
        )
        audio_bytes = b"".join(audio_stream)
        logger.debug(f"Synthesized {len(audio_bytes)} bytes of audio for: '{text[:50]}...'")
        return audio_bytes
    except Exception as e:
        logger.error(f"ElevenLabs TTS failed: {e}")
        return b""
