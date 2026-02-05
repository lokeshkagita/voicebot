"""
LLM client with circuit breaker, retries, and proper JSON extraction.
Designed for low-latency voice applications.

FEATURES:
- Comprehensive API call logging with timestamps
- Circuit breaker for fault tolerance
- Streaming support for token-by-token generation
- Sentence-level yielding for early TTS start
- Connection pooling and keep-alive
"""
from __future__ import annotations
import json
import re
import time
import asyncio
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, AsyncGenerator
from enum import Enum
from datetime import datetime, timezone

import httpx

from app.config import settings
from app.utils.logging import get_logger, APICallTracker
from app.utils.metrics import track_llm_latency, record_error, set_circuit_breaker_state

logger = get_logger(__name__)

# Sentence-ending patterns for streaming
SENTENCE_END_PATTERN = re.compile(r'[.!?]\s*$')
SENTENCE_SPLIT_PATTERN = re.compile(r'(?<=[.!?])\s+')


class CircuitState(Enum):
    CLOSED = 0
    OPEN = 1
    HALF_OPEN = 2


@dataclass
class CircuitBreaker:
    """Simple circuit breaker for fault tolerance."""
    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    half_open_requests: int = 2
    
    state: CircuitState = CircuitState.CLOSED
    failures: int = 0
    last_failure_time: float = 0.0
    half_open_successes: int = 0
    
    def record_success(self) -> None:
        """Record a successful call."""
        if self.state == CircuitState.HALF_OPEN:
            self.half_open_successes += 1
            if self.half_open_successes >= self.half_open_requests:
                self.state = CircuitState.CLOSED
                self.failures = 0
                self.half_open_successes = 0
                logger.info("Circuit breaker closed", state="CLOSED")
        elif self.state == CircuitState.CLOSED:
            self.failures = 0
    
    def record_failure(self) -> None:
        """Record a failed call."""
        self.failures += 1
        self.last_failure_time = time.time()
        self.half_open_successes = 0
        
        if self.failures >= self.failure_threshold:
            self.state = CircuitState.OPEN
            logger.warning("Circuit breaker opened", 
                          state="OPEN", 
                          failures=self.failures,
                          threshold=self.failure_threshold)
    
    def can_execute(self) -> bool:
        """Check if a call can be executed."""
        if self.state == CircuitState.CLOSED:
            return True
        
        if self.state == CircuitState.OPEN:
            if time.time() - self.last_failure_time >= self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
                self.half_open_successes = 0
                logger.info("Circuit breaker half-open", state="HALF_OPEN")
                return True
            return False
        
        # HALF_OPEN
        return True


def _clean_text(text: str) -> str:
    """Clean LLM response text."""
    text = (text or "").strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^(agent:)\s*", "", text, flags=re.I)
    return text


def _extract_json(s: str) -> Optional[Dict[str, Any]]:
    """
    Robustly extract JSON object from LLM response.
    Handles markdown code fences, prose wrapping, etc.
    """
    if not s:
        return None
    
    s = s.strip()
    
    # Remove code fences
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    s = s.strip()
    
    # Fast path: clean JSON
    if s.startswith("{") and s.endswith("}"):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    
    # Scan for first balanced {...}
    start = s.find("{")
    if start < 0:
        return None
    
    depth = 0
    in_string = False
    escape = False
    
    for i in range(start, len(s)):
        ch = s[i]
        
        if escape:
            escape = False
            continue
        
        if ch == "\\":
            escape = True
            continue
        
        if ch == '"':
            in_string = not in_string
            continue
        
        if in_string:
            continue
        
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = s[start:i+1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return None
    
    return None


class LLMClient:
    """
    LLM client optimized for voice agent use.
    
    Features:
    - Circuit breaker for fault tolerance
    - Automatic retries with backoff
    - JSON response extraction
    - Comprehensive latency tracking
    - CloudWatch-compatible logging
    """
    
    def __init__(
        self,
        url: str = None,
        model: str = None,
        timeout_sec: float = None,
        max_retries: int = None
    ):
        self.url = url or settings.llm_url
        self.model = model or settings.llm_model
        self.timeout = timeout_sec or settings.llm_timeout_sec
        self.max_retries = max_retries or settings.llm_max_retries
        
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout, connect=10.0)
        )
        self._circuit = CircuitBreaker()
        self._warmed_up = False
        
        logger.info("LLM client initialized", 
                   url=self.url, 
                   model=self.model,
                   timeout=self.timeout,
                   max_retries=self.max_retries)
    
    async def close(self) -> None:
        """Close HTTP client."""
        await self._http.aclose()
        logger.info("LLM client closed")
    
    async def warmup(self) -> bool:
        """
        Warm up the LLM by sending a simple request.
        This loads the model into GPU memory.
        """
        async with APICallTracker(logger, "LLM", endpoint="/warmup") as tracker:
            try:
                payload = {
                    "model": self.model,
                    "prompt": "Say 'ready'.",
                    "stream": False,
                    "options": {"num_predict": 8, "temperature": 0.0}
                }
                response = await self._http.post(self.url, json=payload)
                response.raise_for_status()
                self._warmed_up = True
                tracker.add_metric("model", self.model)
                tracker.add_metric("warmed_up", True)
                logger.info("LLM warmup complete", model=self.model)
                return True
            except Exception as e:
                tracker.set_error(str(e), type(e).__name__)
                logger.error("LLM warmup failed", error=str(e), model=self.model)
                return False
    
    async def generate(
        self,
        prompt: str,
        system: str = "",
        num_predict: int = 160,
        temperature: float = 0.4
    ) -> str:
        """
        Generate text completion.
        
        Args:
            prompt: User prompt
            system: System prompt
            num_predict: Max tokens to generate
            temperature: Sampling temperature
        
        Returns:
            Generated text (cleaned)
        """
        if not self._circuit.can_execute():
            set_circuit_breaker_state("llm", self._circuit.state.value)
            logger.warning("LLM circuit breaker OPEN - request blocked",
                          circuit_state=self._circuit.state.name)
            raise LLMUnavailableError("LLM circuit breaker is open")
        
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        
        payload = {
            "model": self.model,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "num_predict": int(num_predict),
                "temperature": float(temperature)
            }
        }
        
        last_error = None
        
        for attempt in range(self.max_retries + 1):
            async with APICallTracker(logger, "LLM", endpoint="/api/generate") as tracker:
                tracker.add_metric("model", self.model)
                tracker.add_metric("attempt", attempt + 1)
                tracker.add_metric("num_predict", num_predict)
                tracker.add_metric("temperature", temperature)
                tracker.add_metric("prompt_length", len(full_prompt))
                
                try:
                    with track_llm_latency():
                        response = await self._http.post(self.url, json=payload)
                        response.raise_for_status()
                        data = response.json()
                    
                    result = _clean_text(data.get("response", ""))
                    tracker.add_metric("response_length", len(result))
                    tracker.add_metric("eval_count", data.get("eval_count", 0))
                    tracker.add_metric("total_duration_ns", data.get("total_duration", 0))
                    
                    self._circuit.record_success()
                    set_circuit_breaker_state("llm", 0)
                    return result
                    
                except httpx.TimeoutException as e:
                    last_error = e
                    tracker.set_error(str(e), "TimeoutException")
                    record_error("llm", "timeout")
                    logger.warning("LLM timeout", attempt=attempt + 1, max_retries=self.max_retries)
                    
                except httpx.HTTPStatusError as e:
                    last_error = e
                    tracker.set_error(str(e), f"HTTP_{e.response.status_code}")
                    record_error("llm", f"http_{e.response.status_code}")
                    logger.warning("LLM HTTP error", 
                                  status_code=e.response.status_code,
                                  attempt=attempt + 1)
                    
                except Exception as e:
                    last_error = e
                    tracker.set_error(str(e), type(e).__name__)
                    record_error("llm", "unknown")
                    logger.error("LLM error", error=str(e), error_type=type(e).__name__)
            
            if attempt < self.max_retries:
                await asyncio.sleep(0.2 * (attempt + 1))
        
        self._circuit.record_failure()
        set_circuit_breaker_state("llm", self._circuit.state.value)
        raise LLMError(f"LLM failed after {self.max_retries + 1} attempts: {last_error}")
    
    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 150
    ) -> str:
        """
        Chat-style completion using Ollama API.
        
        Args:
            messages: List of {"role": "system/user/assistant", "content": "..."}
            temperature: Sampling temperature
            max_tokens: Max tokens to generate
        
        Returns:
            Assistant response text
        """
        # Convert messages to prompt format for Ollama
        system_prompt = ""
        conversation = []
        
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            
            if role == "system":
                system_prompt = content
            elif role == "user":
                conversation.append(f"User: {content}")
            elif role == "assistant":
                conversation.append(f"Assistant: {content}")
        
        # Build prompt
        prompt = "\n".join(conversation)
        
        # Use generate method
        return await self.generate(
            prompt=prompt,
            system=system_prompt,
            num_predict=max_tokens,
            temperature=temperature
        )
    
    async def generate_streaming(
        self,
        prompt: str,
        system: str = "",
        num_predict: int = 160,
        temperature: float = 0.4,
        yield_sentences: bool = True
    ) -> AsyncGenerator[str, None]:
        """
        Generate text completion with streaming.
        
        Yields text as it's generated - either token-by-token or sentence-by-sentence.
        This enables starting TTS while the LLM is still generating.
        
        Args:
            prompt: User prompt
            system: System prompt
            num_predict: Max tokens to generate
            temperature: Sampling temperature
            yield_sentences: If True, yield complete sentences. If False, yield tokens.
        
        Yields:
            Text chunks (sentences or tokens)
        """
        if not self._circuit.can_execute():
            set_circuit_breaker_state("llm", self._circuit.state.value)
            logger.warning("LLM streaming blocked - circuit breaker OPEN")
            yield "Sorry, I'm having trouble right now."
            return
        
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        
        payload = {
            "model": self.model,
            "prompt": full_prompt,
            "stream": True,  # Enable streaming!
            "options": {
                "num_predict": int(num_predict),
                "temperature": float(temperature)
            }
        }
        
        buffer = ""
        token_count = 0
        first_token_time = None
        start_time = time.time()
        
        ctx = logger.api_call_start("LLM_STREAMING", endpoint="/api/generate",
                                    model=self.model,
                                    num_predict=num_predict,
                                    streaming=True)
        
        try:
            async with self._http.stream("POST", self.url, json=payload) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    
                    try:
                        data = json.loads(line)
                        token = data.get("response", "")
                        
                        if token:
                            if first_token_time is None:
                                first_token_time = time.time()
                                ttft = (first_token_time - start_time) * 1000
                                logger.info("LLM time-to-first-token", 
                                           ttft_ms=round(ttft, 1),
                                           model=self.model)
                            
                            token_count += 1
                            buffer += token
                            
                            if yield_sentences:
                                # Yield complete sentences
                                while True:
                                    match = SENTENCE_SPLIT_PATTERN.search(buffer)
                                    if match:
                                        sentence = buffer[:match.end()].strip()
                                        buffer = buffer[match.end():]
                                        if sentence and len(sentence) >= settings.streaming_sentence_min_chars:
                                            yield _clean_text(sentence)
                                    else:
                                        break
                            else:
                                # Yield tokens in small batches
                                if token_count % settings.llm_stream_buffer_tokens == 0:
                                    if buffer.strip():
                                        yield buffer
                                        buffer = ""
                        
                        # Check if done
                        if data.get("done", False):
                            break
                            
                    except json.JSONDecodeError:
                        continue
                
                # Yield remaining buffer
                remaining = _clean_text(buffer.strip())
                if remaining:
                    yield remaining
                
                self._circuit.record_success()
                set_circuit_breaker_state("llm", 0)
                
                total_time = (time.time() - start_time) * 1000
                logger.api_call_end(ctx, success=True,
                                   token_count=token_count,
                                   total_time_ms=round(total_time, 1),
                                   ttft_ms=round((first_token_time - start_time) * 1000, 1) if first_token_time else 0)
                
        except httpx.TimeoutException as e:
            logger.api_call_end(ctx, success=False, error=str(e), error_type="TimeoutException")
            self._circuit.record_failure()
            record_error("llm", "streaming_timeout")
            if buffer.strip():
                yield _clean_text(buffer.strip())
            
        except Exception as e:
            logger.api_call_end(ctx, success=False, error=str(e), error_type=type(e).__name__)
            self._circuit.record_failure()
            record_error("llm", "streaming_error")
            # Return fallback
            yield "Sorry, could you repeat that?"
    
    async def generate_streaming_full(
        self,
        prompt: str,
        system: str = "",
        num_predict: int = 160,
        temperature: float = 0.4
    ) -> tuple[str, AsyncGenerator[str, None]]:
        """
        Returns both the full response and a streaming generator.
        
        Useful when you need to both stream to TTS and save the full response.
        
        Returns:
            Tuple of (full_response_future, streaming_generator)
        """
        full_response = []
        
        async def wrapped_generator():
            async for chunk in self.generate_streaming(
                prompt=prompt,
                system=system,
                num_predict=num_predict,
                temperature=temperature,
                yield_sentences=True
            ):
                full_response.append(chunk)
                yield chunk
        
        return full_response, wrapped_generator()
    
    async def generate_json(
        self,
        prompt: str,
        system: str = "",
        num_predict: int = 220,
        temperature: float = 0.2,
        fallback: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Generate a JSON response.
        
        Args:
            prompt: User prompt
            system: System prompt
            num_predict: Max tokens
            temperature: Sampling temperature
            fallback: Fallback response if parsing fails
        
        Returns:
            Parsed JSON object
        """
        default_fallback = {
            "say": "Sorry, could you repeat that?",
            "next_goal": "rapport",
            "slot_updates": {},
            "end_call": False,
            "handoff": False
        }
        fallback = fallback or default_fallback
        
        json_guard = (
            "You MUST output ONLY a single valid JSON object. "
            "No markdown, no code fences, no explanation, no extra text. "
            "Start with { and end with }."
        )
        
        enhanced_system = f"{system}\n\n{json_guard}"
        
        for attempt in range(2):
            try:
                raw = await self.generate(
                    prompt=prompt,
                    system=enhanced_system,
                    num_predict=num_predict,
                    temperature=temperature
                )
                
                obj = _extract_json(raw)
                if isinstance(obj, dict):
                    return obj
                
                logger.warning("JSON parse failed", 
                              attempt=attempt + 1,
                              raw_preview=raw[:200])
                
                # Tighten prompt for retry
                enhanced_system = (
                    f"{system}\n\n{json_guard}\n\n"
                    "Your previous response was not valid JSON. "
                    f"If you cannot comply, output exactly: {json.dumps(fallback)}"
                )
                
            except LLMError:
                break
        
        logger.error("JSON generation failed, using fallback")
        return {**fallback, "_fallback": True}
    
    @property
    def is_available(self) -> bool:
        """Check if LLM is available."""
        return self._circuit.can_execute()


class LLMError(Exception):
    """LLM request failed."""
    pass


class LLMUnavailableError(LLMError):
    """LLM is unavailable (circuit breaker open)."""
    pass


# Singleton instance
_client: Optional[LLMClient] = None


async def get_llm_client() -> LLMClient:
    """Get the LLM client singleton."""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


async def close_llm_client() -> None:
    """Close the LLM client."""
    global _client
    if _client:
        await _client.close()
        _client = None
