"""
Configuration management with AWS Secrets Manager support.

Priority:
1. AWS Secrets Manager (if AWS_SECRET_NAME is set)
2. Environment variables
3. Default values
"""
from __future__ import annotations
import os
import json
from functools import lru_cache
from typing import Optional, Dict, Any
from pydantic import Field
from pydantic_settings import BaseSettings

# AWS Secrets Manager integration
_aws_secrets: Dict[str, Any] = {}

def _load_aws_secrets() -> Dict[str, Any]:
    """Load secrets from AWS Secrets Manager."""
    global _aws_secrets
    
    if _aws_secrets:
        return _aws_secrets
    
    secret_name = os.getenv("AWS_SECRET_NAME")
    if not secret_name:
        return {}
    
    region_name = os.getenv("AWS_REGION", "us-east-1")
    
    try:
        import boto3
        from botocore.exceptions import ClientError
        
        session = boto3.session.Session()
        client = session.client(
            service_name='secretsmanager',
            region_name=region_name
        )
        
        response = client.get_secret_value(SecretId=secret_name)
        _aws_secrets = json.loads(response['SecretString'])
        print(f"[CONFIG] Loaded secrets from AWS: {secret_name}")
        return _aws_secrets
        
    except Exception as e:
        print(f"[CONFIG] AWS Secrets Manager error: {e}")
        return {}


def _get_secret_value(path: str, default: str = "") -> str:
    """
    Get value from AWS secrets using dot notation path.
    Example: "database.host" returns secrets["database"]["host"]
    """
    secrets = _load_aws_secrets()
    if not secrets:
        return default
    
    parts = path.split(".")
    value = secrets
    for part in parts:
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return default
    
    return str(value) if value else default


class Settings(BaseSettings):
    """Application settings loaded from AWS Secrets Manager or environment."""
    
    # ===========================================
    # AWS Configuration
    # ===========================================
    aws_secret_name: str = Field(default="", alias="AWS_SECRET_NAME")
    aws_region: str = Field(default="us-east-1", alias="AWS_REGION")
    
    # ===========================================
    # Application
    # ===========================================
    app_name: str = Field(default="voice-agent", alias="APP_NAME")
    env: str = Field(default="development", alias="ENV")
    debug: bool = Field(default=False, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: str = Field(default="json", alias="LOG_FORMAT")
    
    # ===========================================
    # Server
    # ===========================================
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    
    # Public URLs for Twilio callbacks
    public_base_url: str = Field(default="", alias="PUBLIC_BASE_URL")
    public_wss_url: str = Field(default="", alias="PUBLIC_WSS_URL")
    
    # ===========================================
    # Container Service Discovery
    # ===========================================
    # These are set based on your cluster configuration
    # ECS: Use service discovery names (e.g., stt.voice-agent.local)
    # K8s: Use service names (e.g., stt-service:8002)
    
    # LLM Service - Using 8B parameter model (quantized Q4_K_M = ~4.7GB RAM)
    llm_url: str = Field(default="http://llm:11434/api/generate", alias="LLM_URL")
    llm_model: str = Field(default="llama3.1:8b-instruct-q4_K_M", alias="LLM_MODEL")
    llm_timeout_sec: float = Field(default=30.0, alias="LLM_TIMEOUT_SEC")
    llm_max_retries: int = Field(default=2, alias="LLM_MAX_RETRIES")
    
    # STT Service
    # With 'base' model on CPU: ~500-800ms expected
    # With 'tiny' model on CPU: ~300-500ms expected
    stt_url: str = Field(default="http://stt:8002/stt", alias="STT_URL")
    stt_timeout_sec: float = Field(default=8.0, alias="STT_TIMEOUT_SEC")  # Reduced from 15s
    
    # TTS Service  
    tts_url: str = Field(default="http://tts:8001/tts_ulaw", alias="TTS_URL")
    tts_timeout_sec: float = Field(default=8.0, alias="TTS_TIMEOUT_SEC")  # Reduced from 10s
    tts_style: str = Field(default="neutral", alias="TTS_STYLE")
    
    # ===========================================
    # Twilio (from AWS Secrets or env)
    # ===========================================
    twilio_account_sid: str = Field(default="", alias="TWILIO_ACCOUNT_SID")
    twilio_auth_token: str = Field(default="", alias="TWILIO_AUTH_TOKEN")
    twilio_from_number: str = Field(default="", alias="TWILIO_FROM_NUMBER")
    
    # ===========================================
    # Database (from AWS Secrets or env)
    # ===========================================
    # Individual fields (populated from secrets)
    db_host: str = Field(default="", alias="DB_HOST")
    db_port: int = Field(default=1433, alias="DB_PORT")
    db_user: str = Field(default="", alias="DB_USER")
    db_password: str = Field(default="", alias="DB_PASSWORD")
    db_name: str = Field(default="master", alias="DB_NAME")
    
    # Connection string (built from above or set directly)
    mssql_url: str = Field(default="", alias="MSSQL_URL")
    
    # ===========================================
    # Storage
    # ===========================================
    redis_url: str = Field(default="redis://redis:6379/0", alias="REDIS_URL")
    redis_prefix: str = Field(default="va:", alias="REDIS_PREFIX")
    redis_call_ttl_sec: int = Field(default=3600, alias="REDIS_CALL_TTL_SEC")
    
    # ===========================================
    # Agent Configuration
    # ===========================================
    agent_name: str = Field(default="Sarah", alias="AGENT_NAME")
    company_name: str = Field(default="Endeavor", alias="COMPANY_NAME")
    transfer_number: str = Field(default="", alias="TRANSFER_NUMBER")
    
    # ===========================================
    # Voice Activity Detection
    # OPTIMIZED for faster turn detection
    # ===========================================
    vad_rms_start: int = Field(default=480, alias="VAD_RMS_START")  # Reduced from 520 - more sensitive
    vad_rms_continue: int = Field(default=350, alias="VAD_RMS_CONTINUE")  # Reduced from 380
    vad_start_frames: int = Field(default=3, alias="VAD_START_FRAMES")  # Reduced from 4
    vad_silence_ms: int = Field(default=400, alias="VAD_SILENCE_MS")  # Reduced from 500ms for faster response
    vad_min_turn_ms: int = Field(default=350, alias="VAD_MIN_TURN_MS")  # Reduced from 400ms
    vad_max_turn_ms: int = Field(default=8000, alias="VAD_MAX_TURN_MS")
    vad_min_turn_frames: int = Field(default=10, alias="VAD_MIN_TURN_FRAMES")  # Reduced from 12
    vad_min_avg_rms: int = Field(default=400, alias="VAD_MIN_AVG_RMS")  # More sensitive (from 450)
    vad_min_peak_rms: int = Field(default=700, alias="VAD_MIN_PEAK_RMS")  # More sensitive (from 800)
    
    # Echo/barge-in
    post_tts_ignore_ms: int = Field(default=1200, alias="POST_TTS_IGNORE_MS")  # Reduced from 1400ms
    echo_block_ms: int = Field(default=1400, alias="ECHO_BLOCK_MS")  # Reduced from 1600ms
    bargein_rms_boost: int = Field(default=350, alias="BARGEIN_RMS_BOOST")
    
    # Reprompt
    min_user_chars: int = Field(default=2, alias="MIN_USER_CHARS")
    reprompt_cooldown_sec: float = Field(default=2.0, alias="REPROMPT_COOLDOWN_SEC")
    
    # ===========================================
    # Latency Optimization Feature Flags
    # ===========================================
    # Streaming features (enable for low latency)
    enable_llm_streaming: bool = Field(default=True, alias="ENABLE_LLM_STREAMING")
    enable_tts_streaming: bool = Field(default=True, alias="ENABLE_TTS_STREAMING")
    enable_filler_audio: bool = Field(default=True, alias="ENABLE_FILLER_AUDIO")
    enable_precached_greeting: bool = Field(default=True, alias="ENABLE_PRECACHED_GREETING")
    
    # Filler audio settings
    filler_audio_delay_ms: int = Field(default=400, alias="FILLER_AUDIO_DELAY_MS")  # Start filler after this delay
    filler_phrases: str = Field(default="Okay...|Got it...|Hmm...|Let me check...", alias="FILLER_PHRASES")
    
    # Streaming thresholds
    streaming_sentence_min_chars: int = Field(default=20, alias="STREAMING_SENTENCE_MIN_CHARS")
    llm_stream_buffer_tokens: int = Field(default=3, alias="LLM_STREAM_BUFFER_TOKENS")
    
    # Performance tuning
    stt_in_memory: bool = Field(default=True, alias="STT_IN_MEMORY")  # Avoid disk I/O
    warmup_on_startup: bool = Field(default=True, alias="WARMUP_ON_STARTUP")
    
    # ===========================================
    # Compliance
    # ===========================================
    calling_hours_start: int = Field(default=9, alias="CALLING_HOURS_START")
    calling_hours_end: int = Field(default=20, alias="CALLING_HOURS_END")
    record_calls: bool = Field(default=False, alias="RECORD_CALLS")
    recording_bucket: str = Field(default="", alias="RECORDING_BUCKET")
    
    # ===========================================
    # Prompts (Local file)
    # ===========================================
    # Prompts are loaded from local prompts/system_prompt.json file
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._load_from_aws_secrets()
    
    def _load_from_aws_secrets(self):
        """Override settings with AWS Secrets Manager values."""
        secrets = _load_aws_secrets()
        if not secrets:
            return
        
        # Database
        db = secrets.get("database", {})
        if db:
            if db.get("host"):
                self.db_host = db["host"]
            if db.get("port"):
                self.db_port = int(db["port"])
            if db.get("user"):
                self.db_user = db["user"]
            if db.get("password"):
                self.db_password = db["password"]
            if db.get("database"):
                self.db_name = db["database"]
            
            # Build MSSQL URL if not set
            if not self.mssql_url and self.db_host and self.db_user:
                self.mssql_url = f"mssql://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"
        
        # Twilio
        twilio = secrets.get("twilio", {})
        if twilio:
            if twilio.get("TWILIO_ACCOUNT_SID"):
                self.twilio_account_sid = twilio["TWILIO_ACCOUNT_SID"]
            if twilio.get("TWILIO_AUTH_TOKEN"):
                self.twilio_auth_token = twilio["TWILIO_AUTH_TOKEN"]
            if twilio.get("TWILIO_FROM_NUMBER"):
                self.twilio_from_number = twilio["TWILIO_FROM_NUMBER"]
        
        # Transfer number
        if secrets.get("transfer_number"):
            self.transfer_number = secrets["transfer_number"]
        
        # LLM config (optional in secrets)
        llm = secrets.get("llm", {})
        if llm:
            if llm.get("url"):
                self.llm_url = llm["url"]
            if llm.get("model"):
                self.llm_model = llm["model"]
    
    @property
    def is_production(self) -> bool:
        return self.env.lower() == "production"
    
    @property
    def twilio_configured(self) -> bool:
        return bool(self.twilio_account_sid and self.twilio_auth_token)
    
    @property
    def redis_configured(self) -> bool:
        return bool(self.redis_url)
    
    @property
    def mssql_configured(self) -> bool:
        return bool(self.mssql_url) or bool(self.db_host and self.db_user)
    
    @property
    def database_connection_string(self) -> str:
        """Get database connection string."""
        if self.mssql_url:
            return self.mssql_url
        if self.db_host and self.db_user:
            return f"mssql://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"
        return ""


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


settings = get_settings()

