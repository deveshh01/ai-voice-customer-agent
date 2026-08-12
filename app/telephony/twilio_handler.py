"""
Telephony Provider Layer — handles inbound Twilio calls and connects them
to our Real-Time Media Server via a bidirectional <Stream> (WebSocket).
"""
from twilio.twiml.voice_response import VoiceResponse, Connect, Stream

from app.config import settings


def build_incoming_call_twiml() -> str:
    """
    Returns TwiML that greets the caller and opens a bidirectional media
    stream to our WebSocket endpoint, where audio is streamed both ways
    (caller -> STT, TTS -> caller) in real time.
    """
    response = VoiceResponse()

    connect = Connect()
    ws_url = settings.PUBLIC_BASE_URL.replace("https://", "wss://").replace("http://", "ws://")
    stream = Stream(url=f"{ws_url}/media-stream")
    connect.append(stream)
    response.append(connect)

    return str(response)
