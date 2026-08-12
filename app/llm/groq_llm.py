"""
LLM reasoning engine using Groq Cloud (free tier, very low latency —
critical for real-time voice interactions).

Wraps langchain_groq.ChatGroq so it can be used directly or plugged
into the LangGraph agent orchestrator.
"""
from langchain_groq import ChatGroq

from app.config import settings
from app.utils.logger import logger


def get_llm(temperature: float = 0.3, streaming: bool = False) -> ChatGroq:
    """Return a configured Groq chat model instance."""
    if not settings.GROQ_API_KEY:
        logger.warning("GROQ_API_KEY not set — LLM calls will fail until configured in .env")
    return ChatGroq(
        model=settings.GROQ_MODEL,
        api_key=settings.GROQ_API_KEY,
        temperature=temperature,
        streaming=streaming,
    )
