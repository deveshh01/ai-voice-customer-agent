# 🎧 Voice Agent — AI Customer Service Phone Automation

A production-style **voice agent** that answers customer service phone calls,
understands intent with an LLM, retrieves answers from a company knowledge
base (RAG), checks order status, books appointments, and escalates complex
issues to a human — all built on **100% free-tier services**.

Built to match this architecture:

```
User (Phone Call)
   → Telephony Provider Layer (Twilio, SIP/PSTN)
   → Real-Time Media Server (WebSocket streaming)
   → Speech-to-Text (Deepgram, streaming)
   → Agent Orchestrator (Groq LLM + LangGraph + tools + guardrails + memory)
   → Business Tools Layer (mock CRM: orders, appointments, escalations)
   → Text-to-Speech (ElevenLabs)
   → Audio Response back to User
```

---

## 💸 Cost: $0 to build and test

| Component        | Service            | Free tier |
|-------------------|--------------------|-----------|
| Telephony         | Twilio             | Free trial credit + a free trial number |
| STT               | Deepgram           | $200 free credit on signup |
| LLM               | Groq Cloud         | Free, generous rate limits, very fast |
| TTS               | ElevenLabs         | 10,000 credits/month free |
| Vector DB         | ChromaDB           | Open-source, runs locally, $0 forever |
| Embeddings        | sentence-transformers | Open-source, runs locally, $0 forever |
| Business DB       | SQLite             | Built into Python, $0 forever |
| Dashboard         | Streamlit          | Open-source, $0 forever |

You can develop and fully test the entire agent (LLM + RAG + tools) **without
ever touching Twilio**, using the Streamlit text-chat dashboard. Only add
Twilio when you're ready to test with a real phone call.

---

## 📁 Project Structure

```
voice-agent/
├── app/
│   ├── main.py                    # FastAPI app: Twilio webhooks + WebSocket media stream
│   ├── config.py                  # Settings loaded from .env
│   ├── telephony/twilio_handler.py    # TwiML generation
│   ├── stt/deepgram_stt.py        # Streaming speech-to-text
│   ├── tts/elevenlabs_tts.py      # Text-to-speech
│   ├── llm/groq_llm.py            # Groq LLM wrapper
│   ├── rag/vector_store.py        # ChromaDB knowledge base
│   ├── orchestrator/
│   │   ├── agent.py               # LangGraph agent (brain), memory, guardrails
│   │   └── tools.py                # RAG search, order status, booking, escalation
│   ├── business/mock_crm.py       # SQLite mock CRM (orders/appointments/escalations)
│   └── utils/logger.py            # Structured logging
├── dashboard/streamlit_app.py     # Control center: test chat, KB manager, call logs
├── data/knowledge_base.md         # Sample company FAQ knowledge base
├── tests/test_agent.py            # Test suite
├── setup.py                       # One-time DB init + KB ingestion
├── requirements.txt
└── .env.example
```

---

## 🚀 Setup (Local)

### 1. Install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get your free API keys
| Service | Sign up link |
|---|---|
| Groq | https://console.groq.com/keys |
| Deepgram | https://console.deepgram.com/signup |
| ElevenLabs | https://elevenlabs.io/app/sign-up |
| Twilio | https://www.twilio.com/try-twilio |

Copy `.env.example` → `.env` and paste in your keys.

### 3. Initialize the database and knowledge base
```bash
python setup.py
```
This seeds sample orders into SQLite and ingests `data/knowledge_base.md`
into the local ChromaDB vector store.

### 4. Test the agent for free — no phone needed
```bash
streamlit run dashboard/streamlit_app.py
```
Open the **"Test Agent (Text)"** tab and chat with it directly. This runs
the *exact same* LLM + RAG + tools pipeline used on real calls — just
skipping STT/TTS, so it's instant and free. Try:
- *"What's the status of order ORD-1001?"*
- *"What's your return policy?"*
- *"Book me a repair appointment for tomorrow at 3pm, I'm Alex"*
- *"I want to speak to a human, this is unacceptable"*

### 5. Talk to it with real voice audio — 100% free, no phone number

**Important if you're outside the US/UK/Canada (e.g. India):** Twilio local
mobile numbers often require paid regulatory bundles and show prices in your
local currency. You do **not** need to buy a number at all. Twilio only
requires a purchased number for *inbound* calls from a real phone. For
*outbound* calls placed from a browser (via Twilio's Voice SDK), you only
need a free **TwiML Application** — this project is set up to use exactly
that path by default.

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Twilio needs a **public URL** to reach your server:
```bash
# In a separate terminal — ngrok has a free tier
ngrok http 8000
```
Copy the `https://xxxx.ngrok-free.app` URL into `.env` as `PUBLIC_BASE_URL`.

Then in the Twilio Console (all free, no card charge):
1. **Voice → TwiML → TwiML Apps → Create new TwiML App.**
   Set **Voice Request URL** to `https://xxxx.ngrok-free.app/incoming-call`
   (method: HTTP POST). Copy the App's SID into `.env` as `TWILIO_TWIML_APP_SID`.
2. **Account → API keys & tokens → Create API key** (Standard type).
   Copy the SID/Secret into `.env` as `TWILIO_API_KEY` / `TWILIO_API_SECRET`.
3. Restart the server, then open **`http://localhost:8000/call`** in Chrome
   or Firefox (allow microphone access), and click **📞 Call**.
   You're now talking to your AI agent through your laptop mic — the exact
   same STT → LLM → RAG → TTS pipeline, with zero telephony cost.

### 5b. (Optional) Real PSTN phone number, if you want an actual dial-in number

If you're in the US/UK/Canada, or don't mind the local cost, you can still
buy a Twilio number and set its **A Call Comes In** webhook to
`https://xxxx.ngrok-free.app/incoming-call`, then call it from any phone —
the backend logic is identical either way.

---

## 🧠 How the Agent Orchestrator Works

- **LLM (Reasoning Engine):** Groq-hosted Llama 3.3 70B — chosen for very
  low latency, essential for natural-feeling voice conversations.
- **Memory Store:** per-call conversation history, keyed by `call_sid`
  (in-memory dict; swap for Redis if you need multi-worker scaling).
- **Conversation State:** managed by a LangGraph `StateGraph` — explicit,
  inspectable, and easy to extend with new nodes/tools.
- **Tool Calling:** 4 tools the LLM can invoke — `search_knowledge_base`
  (RAG), `check_order_status`, `schedule_appointment`, `escalate_to_human`.
- **Guardrails:** a strict system prompt keeps responses short (phone
  conversations need brevity), on-topic, and honest — the model is told to
  use tools rather than guess, and to escalate anything sensitive.
- **Retry Logic:** LLM calls are retried once on transient failure.
- **Safety cutoff:** `MAX_TURNS` prevents runaway loops on a single call.

## 📚 RAG Pipeline

`data/knowledge_base.md` is chunked by `##` section headers and embedded
locally with `sentence-transformers` (no API call, no cost), then stored in
a persistent **ChromaDB** collection. At query time, the agent's
`search_knowledge_base` tool does a cosine-similarity search and returns the
top 3 relevant chunks to the LLM as context — the classic RAG pattern.

Add more knowledge via the Streamlit dashboard's **Knowledge Base** tab, or
edit `data/knowledge_base.md` and re-run `python setup.py`.

## 🗂️ Business Tools Layer

Implemented with SQLite (`app/business/mock_crm.py`) so the whole project
runs at zero infrastructure cost. It's designed as a clean interface —
in production, swap the function bodies for real API calls (Salesforce,
HubSpot, Google Calendar, Stripe, etc.) without changing anything else in
the agent or tools layer.

---

## ⚠️ Notes on Real-Time Voice Latency

For truly production-grade low-latency voice (sub-500ms end-to-end), you'd
typically stream partial LLM tokens straight into TTS sentence-by-sentence
rather than waiting for a full response, and use Deepgram's/ElevenLabs'
native WebSocket streaming instead of request/response calls. This build
uses interim (non-final) transcripts for UI feedback and final transcripts
to trigger the agent, then does a single TTS call per reply — simpler to
reason about and debug, at the cost of a bit more latency. The
`stt/deepgram_stt.py` and `tts/elevenlabs_tts.py` modules are isolated
specifically so you can upgrade to full token-streaming TTS later without
touching the rest of the app.

## 🧪 Running Tests
```bash
pytest tests/ -v
```
Business-logic tests run with no API keys required. The LLM smoke test is
skipped automatically unless `GROQ_API_KEY` is set.

---

## 🔒 Production Hardening Checklist (before real customer traffic)

- [ ] Move per-call memory from in-process dict → Redis
- [ ] Add authentication/signature validation on Twilio webhooks
      (`twilio.request_validator`)
- [ ] Replace mock CRM with real CRM/calendar/payment integrations
- [ ] Add rate limiting and monitoring/alerting (the diagram's
      "Observability & Infrastructure" layer — e.g. Prometheus + Grafana)
- [ ] Add call recording consent/compliance handling per your jurisdiction
- [ ] Load-test the WebSocket media server before scaling call volume
