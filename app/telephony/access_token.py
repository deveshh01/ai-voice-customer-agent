"""
Generates short-lived Twilio Access Tokens for the Voice JavaScript SDK.

This enables placing calls directly from a web browser (WebRTC) to our
agent — completely free, since it uses a TwiML Application instead of a
purchased phone number. This is the recommended zero-cost way to test
(and even demo) the voice agent when a local/mobile Twilio number isn't
free in your country.
"""
import uuid

from twilio.jwt.access_token import AccessToken
from twilio.jwt.access_token.grants import VoiceGrant

from app.config import settings


def generate_browser_call_token(identity: str | None = None) -> dict:
    """
    Returns a JWT access token the browser's Twilio.Device can use to
    place an outbound call into our TwiML App (which points at
    /incoming-call, the same handler used for real phone calls).
    """
    if not identity:
        identity = f"web-user-{uuid.uuid4().hex[:8]}"

    token = AccessToken(
        settings.TWILIO_ACCOUNT_SID,
        settings.TWILIO_API_KEY,
        settings.TWILIO_API_SECRET,
        identity=identity,
    )

    voice_grant = VoiceGrant(
        outgoing_application_sid=settings.TWILIO_TWIML_APP_SID,
        incoming_allow=True,
    )
    token.add_grant(voice_grant)

    return {"identity": identity, "token": token.to_jwt()}
