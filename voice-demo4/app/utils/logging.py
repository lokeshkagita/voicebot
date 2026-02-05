"""
Comprehensive Structured Logging for Voice Agent

Features:
- CloudWatch-compatible JSON logs
- API call tracking with start/end timestamps
- Latency measurement decorators
- Request tracing with call_id and trace_id
- Error categorization for monitoring
"""
from __future__ import annotations
import asyncio
import logging
import sys
import json
import time
import uuid
from contextvars import ContextVar
from typing import Any, Optional, Callable, Dict
from functools import wraps
from datetime import datetime, timezone

from app.config import settings

# Context variables for call tracing
_call_id: ContextVar[Optional[str]] = ContextVar("call_id", default=None)
_trace_id: ContextVar[Optional[str]] = ContextVar("trace_id", default=None)
_request_id: ContextVar[Optional[str]] = ContextVar("request_id", default=None)


def set_call_context(call_id: str, trace_id: Optional[str] = None) -> None:
    """Set the current call context for logging."""
    _call_id.set(call_id)
    _trace_id.set(trace_id or call_id)
    _request_id.set(str(uuid.uuid4())[:8])


def clear_call_context() -> None:
    """Clear the call context."""
    _call_id.set(None)
    _trace_id.set(None)
    _request_id.set(None)


def get_call_id() -> Optional[str]:
    """Get current call ID from context."""
    return _call_id.get()


def get_trace_id() -> Optional[str]:
    """Get current trace ID from context."""
    return _trace_id.get()


class JSONFormatter(logging.Formatter):
    """
    CloudWatch-compatible JSON log formatter.
    
    Output format is optimized for CloudWatch Logs Insights queries:
    - Consistent field names
    - ISO8601 timestamps
    - Structured extra fields
    """
    
    def format(self, record: logging.LogRecord) -> str:
        # Use ISO8601 format with milliseconds for CloudWatch
        timestamp = datetime.fromtimestamp(record.created, tz=timezone.utc)
        
        log_data = {
            "timestamp": timestamp.isoformat(timespec='milliseconds'),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        
        # Add call context if present
        call_id = _call_id.get()
        if call_id:
            log_data["call_id"] = call_id
        
        trace_id = _trace_id.get()
        if trace_id:
            log_data["trace_id"] = trace_id
        
        request_id = _request_id.get()
        if request_id:
            log_data["request_id"] = request_id
        
        # Add extra fields (for structured data)
        if hasattr(record, "extra_fields"):
            log_data.update(record.extra_fields)
        
        # Add exception info
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
            log_data["exception_type"] = record.exc_info[0].__name__ if record.exc_info[0] else "Unknown"
        
        # Add source location for debugging
        if settings.debug:
            log_data["source"] = f"{record.filename}:{record.lineno}"
        
        return json.dumps(log_data, default=str)


class TextFormatter(logging.Formatter):
    """Human-readable formatter for development."""
    
    def format(self, record: logging.LogRecord) -> str:
        # Timestamp with milliseconds
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S.%f")[:-3]
        
        call_id = _call_id.get()
        prefix = f"[{call_id[:8]}] " if call_id else ""
        
        base = f"{ts} {record.levelname:7} {prefix}{record.getMessage()}"
        
        if hasattr(record, "extra_fields"):
            extras = " | ".join(f"{k}={v}" for k, v in record.extra_fields.items())
            base = f"{base} | {extras}"
        
        if record.exc_info:
            base = f"{base}\n{self.formatException(record.exc_info)}"
        
        return base


class CallLogger:
    """
    Logger wrapper with extra field support and structured logging.
    
    Supports CloudWatch-friendly structured logging with:
    - Key-value pairs as extra fields
    - Automatic call context injection
    - API call tracking helpers
    """
    
    def __init__(self, name: str):
        self._logger = logging.getLogger(name)
    
    def _log(self, level: int, msg: str, **kwargs: Any) -> None:
        extra = {"extra_fields": kwargs} if kwargs else {}
        self._logger.log(level, msg, extra=extra)
    
    def debug(self, msg: str, **kwargs: Any) -> None:
        self._log(logging.DEBUG, msg, **kwargs)
    
    def info(self, msg: str, **kwargs: Any) -> None:
        self._log(logging.INFO, msg, **kwargs)
    
    def warning(self, msg: str, **kwargs: Any) -> None:
        self._log(logging.WARNING, msg, **kwargs)
    
    def error(self, msg: str, **kwargs: Any) -> None:
        self._log(logging.ERROR, msg, **kwargs)
    
    def exception(self, msg: str, **kwargs: Any) -> None:
        self._logger.exception(msg, extra={"extra_fields": kwargs} if kwargs else {})
    
    # === API Call Tracking Helpers ===
    
    def api_call_start(self, api_name: str, endpoint: str = "", **extra) -> Dict[str, Any]:
        """
        Log the start of an API call. Returns context dict for api_call_end.
        
        Usage:
            ctx = logger.api_call_start("LLM", endpoint="/api/generate")
            # ... do the call ...
            logger.api_call_end(ctx, success=True, response_size=1234)
        """
        start_time = time.time()
        request_id = str(uuid.uuid4())[:12]
        
        self._log(logging.INFO, f"{api_name} API call started", 
                  api=api_name,
                  endpoint=endpoint,
                  api_request_id=request_id,
                  event="api_call_start",
                  start_ts=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                  **extra)
        
        return {
            "api_name": api_name,
            "endpoint": endpoint,
            "start_time": start_time,
            "request_id": request_id,
        }
    
    def api_call_end(self, ctx: Dict[str, Any], success: bool = True, 
                     error: str = None, error_type: str = None, **extra) -> float:
        """
        Log the end of an API call. Returns latency in milliseconds.
        """
        end_time = time.time()
        latency_ms = (end_time - ctx["start_time"]) * 1000
        
        log_data = {
            "api": ctx["api_name"],
            "endpoint": ctx.get("endpoint", ""),
            "api_request_id": ctx["request_id"],
            "event": "api_call_end",
            "success": success,
            "latency_ms": round(latency_ms, 2),
            "start_ts": datetime.fromtimestamp(ctx["start_time"], tz=timezone.utc).isoformat(timespec='milliseconds'),
            "end_ts": datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            **extra
        }
        
        if error:
            log_data["error"] = error
        if error_type:
            log_data["error_type"] = error_type
        
        level = logging.INFO if success else logging.ERROR
        status = "completed" if success else "failed"
        
        self._log(level, f"{ctx['api_name']} API call {status}", **log_data)
        
        return latency_ms


def setup_logging() -> None:
    """Configure logging based on settings."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    
    # Remove existing handlers
    for handler in root.handlers[:]:
        root.removeHandler(handler)
    
    # Create handler
    handler = logging.StreamHandler(sys.stdout)
    
    # Use JSON format for production (CloudWatch), text for development
    if settings.log_format.lower() == "json" or settings.is_production:
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(TextFormatter())
    
    root.addHandler(handler)
    
    # Quiet noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("botocore").setLevel(logging.WARNING)
    logging.getLogger("boto3").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def get_logger(name: str) -> CallLogger:
    """Get a logger instance."""
    return CallLogger(name)


def log_latency(operation: str, api_name: str = None):
    """
    Decorator to log operation latency with API call tracking.
    
    Args:
        operation: Human-readable operation name
        api_name: Optional API name for categorization (e.g., "LLM", "STT", "TTS")
    """
    def decorator(func):
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            logger = get_logger(func.__module__)
            
            # Start tracking
            ctx = logger.api_call_start(
                api_name or operation, 
                endpoint=func.__name__,
                function=func.__name__,
                module=func.__module__
            )
            
            try:
                result = await func(*args, **kwargs)
                latency = logger.api_call_end(ctx, success=True)
                return result
            except Exception as e:
                logger.api_call_end(
                    ctx, 
                    success=False, 
                    error=str(e),
                    error_type=type(e).__name__
                )
                raise
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            logger = get_logger(func.__module__)
            
            ctx = logger.api_call_start(
                api_name or operation,
                endpoint=func.__name__,
                function=func.__name__,
                module=func.__module__
            )
            
            try:
                result = func(*args, **kwargs)
                latency = logger.api_call_end(ctx, success=True)
                return result
            except Exception as e:
                logger.api_call_end(
                    ctx,
                    success=False,
                    error=str(e),
                    error_type=type(e).__name__
                )
                raise
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    
    return decorator


def log_api_call(api_name: str):
    """
    Simpler decorator for API call tracking.
    
    Usage:
        @log_api_call("LLM")
        async def generate_response(prompt):
            ...
    """
    return log_latency(api_name, api_name=api_name)


class APICallTracker:
    """
    Context manager for tracking API calls with detailed metrics.
    
    Usage:
        async with APICallTracker(logger, "LLM", endpoint="/generate") as tracker:
            response = await llm.generate(prompt)
            tracker.add_metric("tokens", 150)
            tracker.add_metric("model", "llama3.1:8b-instruct-q4_K_M")
    """
    
    def __init__(self, logger: CallLogger, api_name: str, endpoint: str = "", **extra):
        self.logger = logger
        self.api_name = api_name
        self.endpoint = endpoint
        self.extra = extra
        self.metrics: Dict[str, Any] = {}
        self.ctx: Optional[Dict[str, Any]] = None
        self.success = True
        self.error = None
        self.error_type = None
    
    def add_metric(self, key: str, value: Any):
        """Add a metric to be logged on completion."""
        self.metrics[key] = value
    
    def set_error(self, error: str, error_type: str = None):
        """Mark the call as failed."""
        self.success = False
        self.error = error
        self.error_type = error_type
    
    async def __aenter__(self):
        self.ctx = self.logger.api_call_start(self.api_name, self.endpoint, **self.extra)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            self.success = False
            self.error = str(exc_val)
            self.error_type = exc_type.__name__
        
        self.logger.api_call_end(
            self.ctx,
            success=self.success,
            error=self.error,
            error_type=self.error_type,
            **self.metrics
        )
        
        return False  # Don't suppress exceptions
    
    def __enter__(self):
        self.ctx = self.logger.api_call_start(self.api_name, self.endpoint, **self.extra)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            self.success = False
            self.error = str(exc_val)
            self.error_type = exc_type.__name__
        
        self.logger.api_call_end(
            self.ctx,
            success=self.success,
            error=self.error,
            error_type=self.error_type,
            **self.metrics
        )
        
        return False
