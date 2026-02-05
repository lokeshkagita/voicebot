"""
Prometheus metrics for monitoring.
"""
from __future__ import annotations
import time
from typing import Optional, Callable
from functools import wraps
from contextlib import contextmanager

try:
    from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False


# ===========================================
# Metrics Definitions
# ===========================================

if PROMETHEUS_AVAILABLE:
    # Call metrics
    CALLS_TOTAL = Counter(
        "voice_agent_calls_total",
        "Total number of calls",
        ["direction", "outcome"]  # direction: inbound/outbound, outcome: completed/failed/dnc
    )
    
    CALLS_ACTIVE = Gauge(
        "voice_agent_calls_active",
        "Number of active calls"
    )
    
    CALL_DURATION = Histogram(
        "voice_agent_call_duration_seconds",
        "Call duration in seconds",
        buckets=[10, 30, 60, 120, 300, 600]
    )
    
    # Turn metrics
    TURNS_TOTAL = Counter(
        "voice_agent_turns_total",
        "Total conversation turns",
        ["intent"]
    )
    
    TURN_LATENCY = Histogram(
        "voice_agent_turn_latency_seconds",
        "End-to-end turn latency (user finish speaking to agent starts speaking)",
        buckets=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    )
    
    # Service latencies
    LLM_LATENCY = Histogram(
        "voice_agent_llm_latency_seconds",
        "LLM inference latency",
        buckets=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    )
    
    STT_LATENCY = Histogram(
        "voice_agent_stt_latency_seconds",
        "Speech-to-text latency",
        buckets=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    )
    
    TTS_LATENCY = Histogram(
        "voice_agent_tts_latency_seconds",
        "Text-to-speech latency",
        buckets=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    )
    
    # Error metrics
    ERRORS_TOTAL = Counter(
        "voice_agent_errors_total",
        "Total errors by type",
        ["service", "error_type"]  # service: llm/stt/tts/twilio
    )
    
    # Circuit breaker state
    CIRCUIT_BREAKER_STATE = Gauge(
        "voice_agent_circuit_breaker_state",
        "Circuit breaker state (0=closed, 1=open, 2=half-open)",
        ["service"]
    )
    
    # ===========================================
    # Streaming Pipeline Metrics (NEW)
    # ===========================================
    
    # Time to first audio (key UX metric)
    TIME_TO_FIRST_AUDIO = Histogram(
        "voice_agent_time_to_first_audio_seconds",
        "Time from turn end to first audio byte sent to Twilio",
        buckets=[0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    )
    
    # LLM time to first token
    LLM_TIME_TO_FIRST_TOKEN = Histogram(
        "voice_agent_llm_ttft_seconds",
        "LLM time to first token (streaming mode)",
        buckets=[0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
    )
    
    # Streaming pipeline stages
    PIPELINE_STAGE_LATENCY = Histogram(
        "voice_agent_pipeline_stage_seconds",
        "Latency of each pipeline stage",
        ["stage"],  # stage: vad, stt, llm_first, tts_first, total
        buckets=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    )
    
    # Filler audio usage
    FILLER_AUDIO_PLAYED = Counter(
        "voice_agent_filler_audio_played_total",
        "Number of times filler audio was played"
    )
    
    # Barge-in events
    BARGE_IN_EVENTS = Counter(
        "voice_agent_barge_in_total",
        "Number of barge-in (user interruption) events"
    )


# ===========================================
# Metric Helpers
# ===========================================

@contextmanager
def track_latency(histogram):
    """Context manager to track operation latency."""
    if not PROMETHEUS_AVAILABLE:
        yield
        return
    
    start = time.perf_counter()
    try:
        yield
    finally:
        duration = time.perf_counter() - start
        histogram.observe(duration)


def track_llm_latency():
    """Track LLM latency. Returns context manager."""
    if PROMETHEUS_AVAILABLE:
        return track_latency(LLM_LATENCY)
    return _null_context()


def track_stt_latency():
    """Track STT latency. Returns context manager."""
    if PROMETHEUS_AVAILABLE:
        return track_latency(STT_LATENCY)
    return _null_context()


def track_tts_latency():
    """Track TTS latency. Returns context manager."""
    if PROMETHEUS_AVAILABLE:
        return track_latency(TTS_LATENCY)
    return _null_context()


def track_turn_latency():
    """Track end-to-end turn latency."""
    if PROMETHEUS_AVAILABLE:
        return track_latency(TURN_LATENCY)
    return _null_context()


def record_call_start():
    """Record a call starting."""
    if PROMETHEUS_AVAILABLE:
        CALLS_ACTIVE.inc()


def record_call_end(direction: str, outcome: str, duration_sec: float):
    """Record a call ending."""
    if PROMETHEUS_AVAILABLE:
        CALLS_ACTIVE.dec()
        CALLS_TOTAL.labels(direction=direction, outcome=outcome).inc()
        CALL_DURATION.observe(duration_sec)


def record_turn(intent: str):
    """Record a conversation turn."""
    if PROMETHEUS_AVAILABLE:
        TURNS_TOTAL.labels(intent=intent).inc()


def record_error(service: str, error_type: str):
    """Record an error."""
    if PROMETHEUS_AVAILABLE:
        ERRORS_TOTAL.labels(service=service, error_type=error_type).inc()


def set_circuit_breaker_state(service: str, state: int):
    """Set circuit breaker state (0=closed, 1=open, 2=half-open)."""
    if PROMETHEUS_AVAILABLE:
        CIRCUIT_BREAKER_STATE.labels(service=service).set(state)


def record_time_to_first_audio(duration_sec: float):
    """Record time from turn end to first audio byte."""
    if PROMETHEUS_AVAILABLE:
        TIME_TO_FIRST_AUDIO.observe(duration_sec)


def record_llm_ttft(duration_sec: float):
    """Record LLM time to first token."""
    if PROMETHEUS_AVAILABLE:
        LLM_TIME_TO_FIRST_TOKEN.observe(duration_sec)


def record_pipeline_stage(stage: str, duration_sec: float):
    """Record latency of a pipeline stage."""
    if PROMETHEUS_AVAILABLE:
        PIPELINE_STAGE_LATENCY.labels(stage=stage).observe(duration_sec)


def record_filler_played():
    """Record filler audio being played."""
    if PROMETHEUS_AVAILABLE:
        FILLER_AUDIO_PLAYED.inc()


def record_barge_in():
    """Record a barge-in event."""
    if PROMETHEUS_AVAILABLE:
        BARGE_IN_EVENTS.inc()


def get_metrics() -> bytes:
    """Get Prometheus metrics output."""
    if PROMETHEUS_AVAILABLE:
        return generate_latest()
    return b"# prometheus_client not installed\n"


def get_metrics_content_type() -> str:
    """Get content type for metrics endpoint."""
    if PROMETHEUS_AVAILABLE:
        return CONTENT_TYPE_LATEST
    return "text/plain"


@contextmanager
def _null_context():
    """Null context manager for when prometheus is not available."""
    yield
