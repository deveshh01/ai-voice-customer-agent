"""
Main FastAPI application.

Implements the full architecture from the diagram:

  User (Phone Call)
     -> Telephony Provider Layer (Twilio SIP/PSTN)          [/incoming-call]
     -> Real-Time Media Server (WebSocket streaming)         [/media-stream]
     -> Speech-to-Text (Deepgram, streaming)
     -> Agent Orchestrator (Groq LLM + LangGraph + tools + RAG + business layer)
     -> Text-to-Speech (ElevenLabs)
     -> Audio Response back to User over the same WebSocket

Run with:  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import asyncio
import base64
import json

from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response

from app.business import mock_crm
from app.orchestrator.agent import get_agent_response, end_call_cleanup
from app.stt.deepgram_stt import DeepgramSTTStream
from app.telephony.access_token import generate_browser_call_token
from app.telephony.twilio_handler import build_incoming_call_twiml
from app.tts.elevenlabs_tts import synthesize_speech
from app.utils.logger import logger

app = FastAPI(title="Voice Agent — Customer Service Automation")


@app.get("/")
async def health_check():
    return {"status": "ok", "service": "voice-agent"}


@app.get("/call")
async def browser_call_page():
    """
    Serves the free browser-calling page (Twilio Voice SDK). No phone
    number required — this places a WebRTC call straight into the
    TwiML App, which routes to the same /incoming-call handler used
    for real PSTN calls.
    """
    html_path = Path(__file__).resolve().parent.parent / "dashboard" / "browser_call.html"
    return FileResponse(html_path)


@app.get("/token")
async def get_token():
    """Issues a short-lived Twilio Access Token for the browser Voice SDK."""
    return generate_browser_call_token()


@app.post("/incoming-call")
async def incoming_call(request: Request):
    """
    Twilio webhook: called when a customer dials the configured number.
    Returns TwiML that opens a bidirectional media stream to /media-stream.
    """
    form = await request.form()
    call_sid = form.get("CallSid", "unknown")
    from_number = form.get("From", "unknown")
    logger.info(f"Incoming call {call_sid} from {from_number}")
    mock_crm.log_call(call_sid, from_number, outcome="in_progress")

    twiml = build_incoming_call_twiml()
    return Response(content=twiml, media_type="application/xml")


@app.post("/call-status")
async def call_status(request: Request):
    """Twilio status callback: fires on call completion, used to finalize logs."""
    form = await request.form()
    call_sid = form.get("CallSid", "unknown")
    status = form.get("CallStatus", "unknown")
    if status == "completed":
        history = end_call_cleanup(call_sid)
        transcript = "\n".join(
            f"{m.type}: {m.content}" for m in history if isinstance(m.content, str)
        )
        mock_crm.log_call(call_sid, "unknown", transcript=transcript, outcome="completed", ended=True)
        logger.info(f"Call {call_sid} completed and logged")
    return {"ok": True}


@app.websocket("/media-stream")
async def media_stream(websocket: WebSocket):
    """
    Handles Twilio's bidirectional Media Stream protocol:
      - 'start' event: call metadata (call_sid, stream_sid)
      - 'media' event: base64-encoded mu-law 8kHz audio chunk from caller
      - 'stop' event: call ended

    Audio flow:
      caller audio -> Deepgram STT -> final transcript -> Agent -> ElevenLabs TTS
      -> base64 mu-law audio -> sent back to Twilio over this same socket
    """
    await websocket.accept()
    logger.info("Twilio media stream connected")

    call_sid = None
    stream_sid = None
    customer_phone = "unknown"

    async def send_audio_to_caller(audio_bytes: bytes):
        if not stream_sid:
            return
        payload = base64.b64encode(audio_bytes).decode("utf-8")
        await websocket.send_text(json.dumps({
            "event": "media",
            "streamSid": stream_sid,
            "media": {"payload": payload},
        }))

    async def handle_final_transcript(text: str):
        """Run the agent + TTS pipeline for a completed customer utterance."""
        logger.info(f"[{call_sid}] Customer said: {text}")
        reply_text = get_agent_response(call_sid, customer_phone, text)
        audio_bytes = synthesize_speech(reply_text)
        if audio_bytes:
            await send_audio_to_caller(audio_bytes)

    pending_tasks: set[asyncio.Task] = set()

    def on_transcript(text: str, is_final: bool):
        if is_final and text.strip():
            task = asyncio.create_task(handle_final_transcript(text))
            pending_tasks.add(task)
            task.add_done_callback(pending_tasks.discard)

    stt_stream = DeepgramSTTStream(on_transcript=on_transcript)
    await stt_stream.start()

    try:
        while True:
            raw_message = await websocket.receive_text()
            message = json.loads(raw_message)
            event = message.get("event")

            if event == "start":
                call_sid = message["start"]["callSid"]
                stream_sid = message["start"]["streamSid"]
                custom_params = message["start"].get("customParameters", {})
                customer_phone = custom_params.get("from", "unknown")
                logger.info(f"Stream started — call_sid={call_sid} stream_sid={stream_sid}")

                # Send an initial greeting proactively
                greeting = "Thanks for calling TechNova support. How can I help you today?"
                audio_bytes = synthesize_speech(greeting)
                if audio_bytes:
                    await send_audio_to_caller(audio_bytes)

            elif event == "media":
                audio_chunk = base64.b64decode(message["media"]["payload"])
                await stt_stream.send_audio(audio_chunk)

            elif event == "stop":
                logger.info(f"Stream stopped — call_sid={call_sid}")
                break

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected — call_sid={call_sid}")
    finally:
        await stt_stream.finish()
        for task in list(pending_tasks):
            task.cancel()
