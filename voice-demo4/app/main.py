"""
Voice Agent Gateway - Main Application
Production-ready FastAPI application for voice agent calls.

OPTIMIZATIONS:
- Streaming LLM/TTS pipeline for reduced latency
- Pre-cached greetings and filler audio
- Service warmup on startup
"""
from __future__ import annotations
import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, WebSocket, Request, HTTPException
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel

from app.config import settings
from app.utils.logging import setup_logging, get_logger, APICallTracker
from app.utils.metrics import get_metrics, get_metrics_content_type
from app.storage.state import get_state_store, CallState
from app.services.llm import get_llm_client, close_llm_client, LLMClient
from app.services.speech import get_stt_client, get_tts_client, close_speech_clients
from app.handlers.twilio_stream import TwilioStreamHandler

# Try to import optimized streaming handler
try:
    from app.handlers.streaming_handler import OptimizedStreamHandler
    STREAMING_HANDLER_AVAILABLE = True
except ImportError as e:
    STREAMING_HANDLER_AVAILABLE = False
    logger = None  # Will be initialized later

# Use LLM brain (preferred) or template brain (fallback)
try:
    from app.core.llm_brain import LLMBrain, get_brain
    USE_LLM_BRAIN = True
except ImportError:
    from app.core.brain import ConversationBrain as LLMBrain, get_brain
    USE_LLM_BRAIN = False

# MSSQL is optional
try:
    from app.storage.mssql import get_mssql_store
    MSSQL_AVAILABLE = True
except ImportError:
    MSSQL_AVAILABLE = False
    async def get_mssql_store():
        return None

# Prompts loader
from app.utils.prompts import init_prompts, get_system_prompt

# Initialize logging
setup_logging()
logger = get_logger(__name__)


class AppState:
    """Application-level state and dependencies."""
    state_store = None
    mssql_store = None
    llm_client = None
    stt_client = None
    tts_client = None
    brain = None
    stream_handler = None
    twilio_client = None


app_state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    logger.info("Starting Voice Agent Gateway", env=settings.env)
    
    # ========================================
    # STEP 1: Load system prompt from local file
    # ========================================
    try:
        prompt = await init_prompts()
        logger.info("System prompt initialized", 
                   source="local",
                   length=len(prompt))
    except Exception as e:
        logger.error(f"Failed to load system prompt: {e}")
        raise
    
    # Initialize state store (in-memory)
    app_state.state_store = await get_state_store()
    
    # Initialize MSSQL store (optional)
    try:
        app_state.mssql_store = await get_mssql_store()
    except Exception as e:
        logger.warning(f"MSSQL not available: {e}")
        app_state.mssql_store = None
    
    # Initialize services
    app_state.llm_client = await get_llm_client()
    app_state.stt_client = await get_stt_client()
    app_state.tts_client = await get_tts_client()
    
    # Warm up all services to avoid cold-start latency
    logger.info("Warming up services...")
    warmup_tasks = []
    
    # LLM warmup
    warmup_tasks.append(app_state.llm_client.warmup())
    
    # TTS warmup (pre-cache fillers and greetings)
    if settings.warmup_on_startup:
        warmup_tasks.append(app_state.tts_client.warmup())
    
    await asyncio.gather(*warmup_tasks, return_exceptions=True)
    logger.info("Service warmup complete")
    
    # Initialize Twilio client first (needed for transfers)
    if settings.twilio_configured:
        try:
            from twilio.rest import Client as TwilioClient
            app_state.twilio_client = TwilioClient(
                settings.twilio_account_sid,
                settings.twilio_auth_token
            )
            logger.info("Twilio client initialized")
        except Exception as e:
            logger.warning(f"Twilio client init failed: {e}")
    
    # Initialize brain with transfer number
    app_state.brain = LLMBrain(
        llm_client=app_state.llm_client,
        transfer_number=settings.transfer_number
    )
    logger.info(f"Brain initialized: {'LLM' if USE_LLM_BRAIN else 'Template'}")
    
    # Initialize stream handler - use optimized version if available
    if STREAMING_HANDLER_AVAILABLE and settings.enable_llm_streaming:
        logger.info("Using OPTIMIZED streaming handler")
        app_state.stream_handler = OptimizedStreamHandler(
            stt=app_state.stt_client,
            tts=app_state.tts_client,
            brain=app_state.brain,
            llm_client=app_state.llm_client,
            state_store=app_state.state_store,
            mssql=app_state.mssql_store,
            twilio_client=app_state.twilio_client,
        )
    else:
        logger.info("Using standard stream handler")
        app_state.stream_handler = TwilioStreamHandler(
            stt=app_state.stt_client,
            tts=app_state.tts_client,
            brain=app_state.brain,
            state_store=app_state.state_store,
            mssql=app_state.mssql_store,
            twilio_client=app_state.twilio_client,
        )
    
    logger.info("Voice Agent Gateway ready")
    
    yield
    
    # Cleanup
    logger.info("Shutting down...")
    
    if app_state.state_store:
        await app_state.state_store.disconnect()
    if app_state.mssql_store:
        await app_state.mssql_store.disconnect()
    
    await close_llm_client()
    await close_speech_clients()
    
    logger.info("Shutdown complete")


app = FastAPI(
    title="Voice Agent Gateway",
    description="Production voice agent for outbound calling",
    version="1.0.0",
    lifespan=lifespan
)


# ===========================================
# Request/Response Models
# ===========================================

class CallStartRequest(BaseModel):
    to: str
    customer_name: Optional[str] = None
    zip: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class CallStartResponse(BaseModel):
    ok: bool
    call_id: Optional[str] = None
    call_sid: Optional[str] = None
    error: Optional[str] = None


class CallStatusResponse(BaseModel):
    call_id: str
    status: str
    direction: str
    duration_sec: Optional[float] = None
    turn_count: int = 0
    goal: str = "unknown"


# ===========================================
# TwiML Helper
# ===========================================

def generate_stream_twiml(call_id: str) -> str:
    if not settings.public_wss_url:
        raise HTTPException(status_code=500, detail="PUBLIC_WSS_URL not configured")
    
    wss_url = settings.public_wss_url
    if "?" in wss_url:
        wss_url = f"{wss_url}&call_id={call_id}"
    else:
        wss_url = f"{wss_url}?call_id={call_id}"
    
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <Stream url="{wss_url}" track="inbound_track" />
  </Connect>
</Response>"""


# ===========================================
# Health & Metrics
# ===========================================

@app.get("/healthz")
async def health_check():
    return {
        "ok": True,
        "service": "voice-agent-gateway",
        "env": settings.env,
        "llm_available": app_state.llm_client.is_available if app_state.llm_client else False,
        "twilio_configured": settings.twilio_configured,
        "mssql_configured": settings.mssql_configured,
        "state_store": "in-memory",
    }


@app.get("/readyz")
async def readiness_check():
    issues = []
    
    if not app_state.llm_client or not app_state.llm_client.is_available:
        issues.append("LLM unavailable")
    
    if not app_state.state_store:
        issues.append("State store not initialized")
    
    if issues:
        return JSONResponse(status_code=503, content={"ok": False, "issues": issues})
    
    return {"ok": True}


@app.get("/metrics")
async def prometheus_metrics():
    return Response(content=get_metrics(), media_type=get_metrics_content_type())


# ===========================================
# Twilio Webhooks
# ===========================================

@app.post("/twilio/voice")
async def twilio_voice_webhook(request: Request):
    call_id = request.query_params.get("call_id") or str(uuid.uuid4())
    form = await request.form()
    call_sid = form.get("CallSid")
    
    async with APICallTracker(logger, "TWILIO_WEBHOOK", endpoint="/twilio/voice") as tracker:
        tracker.add_metric("call_id", call_id)
        tracker.add_metric("call_sid", call_sid)
        
        logger.info("Twilio voice webhook received", 
                   call_id=call_id, 
                   call_sid=call_sid,
                   event="voice_webhook")
        
        call_state = await app_state.state_store.get_or_create(
            call_id,
            direction="outbound",
            twilio_call_sid=call_sid
        )
        call_state.twilio_call_sid = call_sid
        await app_state.state_store.save(call_state)
        
        twiml = generate_stream_twiml(call_id)
        return Response(content=twiml, media_type="text/xml")


@app.post("/twilio/incoming")
async def twilio_incoming_webhook(request: Request):
    call_id = str(uuid.uuid4())
    form = await request.form()
    call_sid = form.get("CallSid")
    from_number = form.get("From")
    to_number = form.get("To")
    
    logger.info("Incoming call", call_id=call_id, from_number=from_number)
    
    # Check DNC
    if from_number and await app_state.state_store.is_dnc(from_number):
        return Response(
            content='<?xml version="1.0"?><Response><Reject/></Response>',
            media_type="text/xml"
        )
    
    call_state = await app_state.state_store.get_or_create(
        call_id,
        direction="inbound",
        twilio_call_sid=call_sid,
        from_number=from_number,
        to_number=to_number
    )
    await app_state.state_store.save(call_state)
    
    twiml = generate_stream_twiml(call_id)
    return Response(content=twiml, media_type="text/xml")


@app.post("/twilio/status")
async def twilio_status_webhook(request: Request):
    form = await request.form()
    call_sid = form.get("CallSid")
    call_status = form.get("CallStatus")
    
    logger.info("Call status update", call_sid=call_sid, status=call_status)
    
    call_state = await app_state.state_store.get_by_twilio_sid(call_sid)
    if call_state and call_status in ("completed", "busy", "failed", "no-answer", "canceled"):
        call_state.status = call_status
        call_state.ended_at = time.time()
        await app_state.state_store.save(call_state)
    
    return {"ok": True}


# ===========================================
# WebSocket
# ===========================================

@app.websocket("/ws/twilio")
async def twilio_websocket(websocket: WebSocket):
    call_id = websocket.query_params.get("call_id")
    await app_state.stream_handler.handle_connection(websocket, call_id)


# ===========================================
# Call Management API
# ===========================================

@app.post("/calls/start", response_model=CallStartResponse)
async def start_call(request: CallStartRequest):
    async with APICallTracker(logger, "CALL_START", endpoint="/calls/start") as tracker:
        if not app_state.twilio_client:
            tracker.set_error("Twilio not configured", "ConfigError")
            return CallStartResponse(ok=False, error="Twilio not configured")
        
        if not settings.public_base_url:
            tracker.set_error("PUBLIC_BASE_URL not configured", "ConfigError")
            return CallStartResponse(ok=False, error="PUBLIC_BASE_URL not configured")
        
        to_number = request.to.strip()
        if not to_number:
            tracker.set_error("Missing 'to' number", "ValidationError")
            return CallStartResponse(ok=False, error="Missing 'to' number")
        
        tracker.add_metric("to_number_last4", to_number[-4:] if to_number else "")
        tracker.add_metric("customer_name", request.customer_name or "unknown")
        
        # Check DNC
        if await app_state.state_store.is_dnc(to_number):
            tracker.set_error("Number on DNC list", "DNCError")
            logger.warning("Call blocked - DNC", to_number_last4=to_number[-4:])
            return CallStartResponse(ok=False, error="Number on DNC list")
        
        call_id = str(uuid.uuid4())
        tracker.add_metric("call_id", call_id)
        
        call_state = CallState(
            call_id=call_id,
            direction="outbound",
            to_number=to_number,
            from_number=settings.twilio_from_number,
            customer_name=request.customer_name,
            zip_code=request.zip,
            status="initiating"
        )
        
        if request.customer_name:
            call_state.slots["customer_name"] = request.customer_name
        if request.zip:
            call_state.slots["zip"] = request.zip
        
        await app_state.state_store.save(call_state)
        
        try:
            voice_url = f"{settings.public_base_url}/twilio/voice?call_id={call_id}"
            status_url = f"{settings.public_base_url}/twilio/status"
            
            twilio_call = app_state.twilio_client.calls.create(
                to=to_number,
                from_=settings.twilio_from_number,
                url=voice_url,
                method="POST",
                status_callback=status_url,
                status_callback_method="POST",
                status_callback_event=["initiated", "ringing", "answered", "completed"]
            )
            
            call_state.twilio_call_sid = twilio_call.sid
            call_state.status = "initiated"
            await app_state.state_store.save(call_state)
            
            tracker.add_metric("call_sid", twilio_call.sid)
            logger.info("Outbound call initiated", 
                       call_id=call_id, 
                       call_sid=twilio_call.sid, 
                       to_number_last4=to_number[-4:],
                       customer_name=request.customer_name or "unknown",
                       event="call_initiated")
            
            return CallStartResponse(ok=True, call_id=call_id, call_sid=twilio_call.sid)
            
        except Exception as e:
            tracker.set_error(str(e), type(e).__name__)
            logger.error("Failed to initiate call", 
                        call_id=call_id,
                        error=str(e),
                        error_type=type(e).__name__)
            return CallStartResponse(ok=False, error=str(e))


@app.get("/calls/{call_id}", response_model=CallStatusResponse)
async def get_call_status(call_id: str):
    call_state = await app_state.state_store.get(call_id)
    
    if not call_state:
        raise HTTPException(status_code=404, detail="Call not found")
    
    return CallStatusResponse(
        call_id=call_state.call_id,
        status=call_state.status,
        direction=call_state.direction,
        duration_sec=call_state.duration_sec if call_state.ended_at else None,
        turn_count=call_state.turn_count,
        goal=call_state.goal
    )


@app.get("/calls")
async def list_calls(limit: int = 50):
    call_ids = await app_state.state_store.list_active(limit=limit)
    
    calls = []
    for call_id in call_ids:
        state = await app_state.state_store.get(call_id)
        if state:
            calls.append({
                "call_id": state.call_id,
                "status": state.status,
                "direction": state.direction,
                "customer_name": state.customer_name,
                "created_at": state.created_at,
                "turn_count": state.turn_count,
            })
    
    calls.sort(key=lambda x: x.get("created_at", 0), reverse=True)
    return {"calls": calls[:limit]}


@app.get("/stats")
async def get_stats():
    if app_state.mssql_store:
        try:
            return await app_state.mssql_store.get_call_stats(hours=24)
        except Exception as e:
            logger.error(f"Stats query failed: {e}")
    
    call_ids = await app_state.state_store.list_active(limit=1000)
    return {"active_calls": len(call_ids), "note": "Detailed stats require MSSQL"}
