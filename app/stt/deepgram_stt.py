"""
Speech-to-Text using Deepgram's streaming API (free tier, low latency,
supports mu-law 8kHz audio which matches Twilio's Media Streams format
natively — no resampling required).
"""
import asyncio
from typing import Callable, Optional

from deepgram import (
    DeepgramClient,
    DeepgramClientOptions,
    LiveTranscriptionEvents,
    LiveOptions,
)

from app.config import settings
from app.utils.logger import logger


class DeepgramSTTStream:
    """
    Wraps a single Deepgram live transcription connection for one phone call.
    Twilio streams audio in mu-law 8kHz mono chunks — Deepgram supports this
    format directly via `encoding="mulaw", sample_rate=8000`.
    """

    def __init__(self, on_transcript: Callable[[str, bool], None]):
        """
        on_transcript(text, is_final): callback invoked with each partial
        or final transcript chunk. is_final=True means the customer has
        finished a spoken utterance (end of speech detected).
        """
        self.on_transcript = on_transcript
        self.connection = None
        config = DeepgramClientOptions(options={"keepalive": "true"})
        self.client = DeepgramClient(settings.DEEPGRAM_API_KEY, config)

    async def start(self):
        self.connection = self.client.listen.asynclive.v("1")

        async def handle_transcript(self_conn, result, **kwargs):
            transcript = result.channel.alternatives[0].transcript
            if not transcript:
                return
            self.on_transcript(transcript, result.is_final)

        async def handle_error(self_conn, error, **kwargs):
            logger.error(f"Deepgram STT error: {error}")

        self.connection.on(LiveTranscriptionEvents.Transcript, handle_transcript)
        self.connection.on(LiveTranscriptionEvents.Error, handle_error)

        options = LiveOptions(
            model="nova-2",
            language="en-US",
            encoding="mulaw",
            sample_rate=8000,
            channels=1,
            interim_results=True,
            endpointing=300,      # ms of silence to consider utterance complete
            utterance_end_ms="1000",
            vad_events=True,
            smart_format=True,
        )
        started = await self.connection.start(options)
        if not started:
            raise RuntimeError("Failed to start Deepgram connection")
        logger.info("Deepgram STT stream started")

    async def send_audio(self, chunk: bytes):
        if self.connection:
            await self.connection.send(chunk)

    async def finish(self):
        if self.connection:
            await self.connection.finish()
            logger.info("Deepgram STT stream closed")
