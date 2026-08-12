"""
Centralized configuration for the Voice Agent.
Loads all settings from environment variables (.env file).
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Twilio
    TWILIO_ACCOUNT_SID: str = ""
    TWILIO_AUTH_TOKEN: str = ""
    TWILIO_PHONE_NUMBER: str = ""          # optional — only needed for real PSTN inbound calls

    # Twilio Voice SDK (browser calling — FREE, no phone number purchase required)
    TWILIO_API_KEY: str = ""
    TWILIO_API_SECRET: str = ""
    TWILIO_TWIML_APP_SID: str = ""

    # Deepgram STT
    DEEPGRAM_API_KEY: str = ""

    # Groq LLM
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"

    # ElevenLabs TTS
    ELEVENLABS_API_KEY: str = ""
    ELEVENLABS_VOICE_ID: str = "21m00Tcm4TlvDq8ikWAM"

    # App
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    PUBLIC_BASE_URL: str = ""

    # RAG
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Business DB
    SQLITE_DB_PATH: str = "./data/business.db"

    # Escalation
    HUMAN_AGENT_PHONE: str = ""


settings = Settings()
