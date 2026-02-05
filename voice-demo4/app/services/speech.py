"""
Production Speech Services Client

Features:
- STT (Speech-to-Text) with Whisper - in-memory processing
- TTS (Text-to-Speech) with style support and streaming
- Audio format conversion
- Connection pooling and retry logic
- Pre-cached greeting audio
- Filler audio for perceived latency reduction
- Comprehensive API call logging with timestamps

OPTIMIZATIONS:
- In-memory audio processing (no disk I/O)
- Sentence-level TTS streaming
- Pre-cached common phrases
"""

from __future__ import annotations
import asyncio
import audioop
import io
import struct
import tempfile
import wave
import time
import re
from typing import Optional, AsyncGenerator, Dict, List

import httpx

from app.config import settings
from app.utils.logging import get_logger, APICallTracker
from app.utils.metrics import track_stt_latency, track_tts_latency, record_error

logger = get_logger(__name__)

# Sentence split pattern for streaming TTS
SENTENCE_PATTERN = re.compile(r'(?<=[.!?])\s+')


# =============================================================================
# AUDIO CONVERSION
# =============================================================================

class AudioConverter:
    """Audio format conversions for voice pipeline."""
    
    @staticmethod
    def mulaw_to_linear(mulaw_bytes: bytes) -> bytes:
        """Convert μ-law to 16-bit linear PCM."""
        return audioop.ulaw2lin(mulaw_bytes, 2)
    
    @staticmethod
    def linear_to_mulaw(linear_bytes: bytes) -> bytes:
        """Convert 16-bit linear PCM to μ-law."""
        return audioop.lin2ulaw(linear_bytes, 2)
    
    @staticmethod
    def resample_8k_to_16k(audio_8k: bytes) -> bytes:
        """Resample from 8kHz to 16kHz."""
        return audioop.ratecv(audio_8k, 2, 1, 8000, 16000, None)[0]
    
    @staticmethod
    def mulaw_to_wav16k(mulaw_bytes: bytes) -> bytes:
        """Convert μ-law 8kHz to WAV 16kHz mono (for Whisper)."""
        # μ-law to linear
        linear_8k = audioop.ulaw2lin(mulaw_bytes, 2)
        
        # Resample to 16kHz
        linear_16k = audioop.ratecv(linear_8k, 2, 1, 8000, 16000, None)[0]
        
        # Wrap in WAV container
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(linear_16k)
        
        return buf.getvalue()
    
    @staticmethod
    def mulaw_to_wav16k_path(mulaw_bytes: bytes) -> str:
        """Convert μ-law to WAV file and return path."""
        wav_data = AudioConverter.mulaw_to_wav16k(mulaw_bytes)
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav_data)
            return f.name


# =============================================================================
# STT CLIENT
# =============================================================================

class STTClient:
    """
    Speech-to-Text client for Whisper service.
    
    Features:
    - In-memory processing (no disk I/O)
    - Comprehensive latency tracking
    - Retry logic with exponential backoff
    - CloudWatch-compatible logging
    """
    
    def __init__(
        self,
        url: str = None,
        timeout: float = None,
        max_retries: int = 2
    ):
        self.url = url or settings.stt_url
        self.timeout = timeout or settings.stt_timeout_sec
        self.max_retries = max_retries
        
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout, connect=10.0),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5)
        )
        
        logger.info("STT client initialized", 
                   url=self.url, 
                   timeout=self.timeout,
                   max_retries=self.max_retries)
    
    async def close(self):
        await self._http.aclose()
        logger.info("STT client closed")
    
    async def transcribe(self, audio_bytes: bytes) -> str:
        """
        Transcribe audio bytes (WAV format expected).
        
        Args:
            audio_bytes: WAV format audio data
            
        Returns:
            Transcribed text
        """
        for attempt in range(self.max_retries + 1):
            async with APICallTracker(logger, "STT", endpoint="/stt") as tracker:
                tracker.add_metric("audio_bytes", len(audio_bytes))
                tracker.add_metric("attempt", attempt + 1)
                
                try:
                    with track_stt_latency():
                        files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
                        response = await self._http.post(self.url, files=files)
                        response.raise_for_status()
                    
                    data = response.json()
                    text = data.get("text", "").strip()
                    
                    tracker.add_metric("text_length", len(text))
                    tracker.add_metric("text_preview", text[:50] if text else "")
                    
                    logger.info("STT transcription complete",
                               audio_bytes=len(audio_bytes),
                               text_length=len(text),
                               text_preview=text[:50] if text else "(empty)")
                    
                    return text
                    
                except httpx.TimeoutException as e:
                    tracker.set_error(str(e), "TimeoutException")
                    record_error("stt", "timeout")
                    logger.warning("STT timeout", 
                                  attempt=attempt + 1, 
                                  max_retries=self.max_retries)
                    if attempt == self.max_retries:
                        raise
                    await asyncio.sleep(0.1 * (attempt + 1))
                    
                except httpx.HTTPStatusError as e:
                    tracker.set_error(str(e), f"HTTP_{e.response.status_code}")
                    record_error("stt", f"http_{e.response.status_code}")
                    logger.error("STT HTTP error", 
                                status_code=e.response.status_code,
                                attempt=attempt + 1)
                    if attempt == self.max_retries:
                        raise
                    await asyncio.sleep(0.1 * (attempt + 1))
                    
                except Exception as e:
                    tracker.set_error(str(e), type(e).__name__)
                    record_error("stt", "unknown")
                    logger.error("STT error", 
                                error=str(e), 
                                error_type=type(e).__name__)
                    if attempt == self.max_retries:
                        raise
                    await asyncio.sleep(0.1 * (attempt + 1))
        
        return ""
    
    async def transcribe_file(self, file_path: str) -> str:
        """Transcribe audio from file path."""
        logger.debug("STT transcribe from file", file_path=file_path)
        with open(file_path, "rb") as f:
            audio_bytes = f.read()
        return await self.transcribe(audio_bytes)
    
    async def transcribe_mulaw(self, mulaw_bytes: bytes) -> str:
        """Transcribe μ-law audio (converts to WAV first) - IN MEMORY."""
        logger.debug("STT transcribe from mulaw", mulaw_bytes=len(mulaw_bytes))
        wav_bytes = AudioConverter.mulaw_to_wav16k(mulaw_bytes)
        return await self.transcribe(wav_bytes)
    
    async def transcribe_mulaw_direct(self, mulaw_bytes: bytes) -> str:
        """
        Transcribe μ-law audio directly without writing to disk.
        This is the preferred method for low-latency operation.
        """
        async with APICallTracker(logger, "STT", endpoint="/stt_direct") as tracker:
            tracker.add_metric("mulaw_bytes", len(mulaw_bytes))
            
            conversion_start = time.time()
            
            # Convert to WAV in memory
            wav_bytes = AudioConverter.mulaw_to_wav16k(mulaw_bytes)
            
            conversion_ms = (time.time() - conversion_start) * 1000
            tracker.add_metric("conversion_ms", round(conversion_ms, 1))
            logger.debug("Audio conversion complete", 
                        conversion_ms=round(conversion_ms, 1),
                        mulaw_bytes=len(mulaw_bytes),
                        wav_bytes=len(wav_bytes))
            
            # Transcribe
            text = await self.transcribe(wav_bytes)
            tracker.add_metric("text_length", len(text))
            
            return text


# =============================================================================
# TTS CLIENT
# =============================================================================

class TTSClient:
    """
    Text-to-Speech client with style support and streaming.
    
    Features:
    - Sentence-level streaming for early playback
    - Pre-cached filler audio
    - Pre-cached greetings
    - Comprehensive latency tracking
    - CloudWatch-compatible logging
    """
    
    def __init__(
        self,
        url: str = None,
        timeout: float = None,
        max_retries: int = 2
    ):
        self.url = url or settings.tts_url
        self.timeout = timeout or settings.tts_timeout_sec
        self.max_retries = max_retries
        
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout, connect=10.0),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5)
        )
        
        # Pre-cached audio for common phrases (populated by warmup)
        self._greeting_cache: Dict[str, bytes] = {}
        self._filler_cache: List[bytes] = []
        self._filler_index = 0
        
        logger.info("TTS client initialized", 
                   url=self.url, 
                   timeout=self.timeout,
                   max_retries=self.max_retries)
    
    async def close(self):
        await self._http.aclose()
        logger.info("TTS client closed")
    
    async def warmup(self) -> None:
        """
        Pre-generate common audio to reduce first-call latency.
        Call this during application startup.
        """
        logger.info("TTS warmup starting")
        warmup_start = time.time()
        
        # Pre-cache filler phrases
        if settings.enable_filler_audio:
            filler_phrases = settings.filler_phrases.split("|")
            for phrase in filler_phrases:
                try:
                    async with APICallTracker(logger, "TTS", endpoint="/warmup_filler") as tracker:
                        tracker.add_metric("phrase", phrase.strip())
                        audio = await self.synthesize(phrase.strip(), style="calm")
                        if audio:
                            self._filler_cache.append(audio)
                            tracker.add_metric("audio_bytes", len(audio))
                            logger.debug("Cached filler phrase", 
                                        phrase=phrase.strip(),
                                        audio_bytes=len(audio))
                except Exception as e:
                    logger.warning("Failed to cache filler", 
                                  phrase=phrase,
                                  error=str(e))
        
        # Pre-cache generic greeting
        if settings.enable_precached_greeting:
            try:
                async with APICallTracker(logger, "TTS", endpoint="/warmup_greeting") as tracker:
                    audio = await self.synthesize("Hello?", style="neutral")
                    if audio:
                        self._greeting_cache["generic"] = audio
                        tracker.add_metric("audio_bytes", len(audio))
                        logger.debug("Cached generic greeting", audio_bytes=len(audio))
            except Exception as e:
                logger.warning("Failed to cache greeting", error=str(e))
        
        warmup_ms = (time.time() - warmup_start) * 1000
        logger.info("TTS warmup complete", 
                   warmup_ms=round(warmup_ms, 1),
                   fillers_cached=len(self._filler_cache),
                   greetings_cached=len(self._greeting_cache))
    
    def get_filler_audio(self) -> Optional[bytes]:
        """Get next filler audio from cache (round-robin)."""
        if not self._filler_cache:
            return None
        
        audio = self._filler_cache[self._filler_index % len(self._filler_cache)]
        self._filler_index += 1
        return audio
    
    def get_cached_greeting(self, name: str = None) -> Optional[bytes]:
        """Get cached greeting if available."""
        if name and name in self._greeting_cache:
            return self._greeting_cache[name]
        return self._greeting_cache.get("generic")
    
    async def cache_greeting(self, name: str, text: str) -> bytes:
        """Generate and cache a personalized greeting."""
        async with APICallTracker(logger, "TTS", endpoint="/cache_greeting") as tracker:
            tracker.add_metric("name", name)
            tracker.add_metric("text_length", len(text))
            
            audio = await self.synthesize(text, style="neutral")
            if audio:
                self._greeting_cache[name] = audio
                tracker.add_metric("audio_bytes", len(audio))
            return audio
    
    async def synthesize(
        self, 
        text: str, 
        style: str = "neutral"
    ) -> bytes:
        """
        Synthesize speech from text with style.
        
        Args:
            text: Text to synthesize
            style: One of "neutral", "calm", "firm", "convincing"
        
        Returns:
            Audio bytes (μ-law format for Twilio)
        """
        if not text or not text.strip():
            return b""
        
        for attempt in range(self.max_retries + 1):
            async with APICallTracker(logger, "TTS", endpoint="/tts_ulaw") as tracker:
                tracker.add_metric("text_length", len(text.strip()))
                tracker.add_metric("style", style)
                tracker.add_metric("attempt", attempt + 1)
                tracker.add_metric("text_preview", text[:30] if text else "")
                
                try:
                    with track_tts_latency():
                        response = await self._http.post(
                            self.url,
                            json={"text": text.strip(), "style": style}
                        )
                        response.raise_for_status()
                    
                    audio = response.content
                    if not audio:
                        raise ValueError("Empty audio response")
                    
                    duration_ms = len(audio) / 8  # 8 bytes per ms at 8kHz μ-law
                    tracker.add_metric("audio_bytes", len(audio))
                    tracker.add_metric("audio_duration_ms", round(duration_ms, 1))
                    
                    logger.info("TTS synthesis complete",
                               text_length=len(text.strip()),
                               audio_bytes=len(audio),
                               audio_duration_ms=round(duration_ms, 1),
                               style=style)
                    
                    return audio
                    
                except httpx.TimeoutException as e:
                    tracker.set_error(str(e), "TimeoutException")
                    record_error("tts", "timeout")
                    logger.warning("TTS timeout", 
                                  attempt=attempt + 1,
                                  max_retries=self.max_retries)
                    if attempt == self.max_retries:
                        raise
                    await asyncio.sleep(0.1 * (attempt + 1))
                    
                except httpx.HTTPStatusError as e:
                    tracker.set_error(str(e), f"HTTP_{e.response.status_code}")
                    record_error("tts", f"http_{e.response.status_code}")
                    logger.error("TTS HTTP error", 
                                status_code=e.response.status_code,
                                attempt=attempt + 1)
                    if attempt == self.max_retries:
                        raise
                    await asyncio.sleep(0.1 * (attempt + 1))
                    
                except Exception as e:
                    tracker.set_error(str(e), type(e).__name__)
                    record_error("tts", "unknown")
                    logger.error("TTS error", 
                                error=str(e),
                                error_type=type(e).__name__)
                    if attempt == self.max_retries:
                        raise
                    await asyncio.sleep(0.1 * (attempt + 1))
        
        return b""
    
    async def synthesize_streaming(
        self,
        text: str,
        style: str = "neutral"
    ) -> AsyncGenerator[bytes, None]:
        """
        Synthesize text sentence-by-sentence, yielding audio chunks.
        
        This enables starting playback before the full TTS is complete.
        Each yielded chunk is a complete sentence's audio.
        
        Args:
            text: Full text to synthesize
            style: TTS style
            
        Yields:
            Audio bytes for each sentence
        """
        if not text or not text.strip():
            return
        
        # Split into sentences
        sentences = SENTENCE_PATTERN.split(text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            sentences = [text.strip()]
        
        logger.debug("TTS streaming started", 
                    sentence_count=len(sentences),
                    total_length=len(text))
        
        for i, sentence in enumerate(sentences):
            async with APICallTracker(logger, "TTS", endpoint="/tts_streaming_sentence") as tracker:
                tracker.add_metric("sentence_index", i)
                tracker.add_metric("sentence_length", len(sentence))
                tracker.add_metric("total_sentences", len(sentences))
                
                try:
                    audio = await self.synthesize(sentence, style)
                    if audio:
                        tracker.add_metric("audio_bytes", len(audio))
                        yield audio
                except Exception as e:
                    tracker.set_error(str(e), type(e).__name__)
                    logger.error("TTS streaming error", 
                                sentence_index=i,
                                error=str(e))
                    # Continue with next sentence
    
    async def synthesize_wav(
        self, 
        text: str, 
        style: str = "neutral"
    ) -> bytes:
        """Synthesize to WAV format."""
        # Use wav endpoint if available
        wav_url = self.url.replace("/tts_ulaw", "/tts_wav")
        
        async with APICallTracker(logger, "TTS", endpoint="/tts_wav") as tracker:
            tracker.add_metric("text_length", len(text.strip()))
            tracker.add_metric("style", style)
            
            try:
                response = await self._http.post(
                    wav_url,
                    json={"text": text.strip(), "style": style}
                )
                response.raise_for_status()
                audio = response.content
                tracker.add_metric("audio_bytes", len(audio))
                return audio
            except Exception as e:
                tracker.set_error(str(e), type(e).__name__)
                logger.error("TTS WAV error", error=str(e))
                raise


# =============================================================================
# CLIENT SINGLETONS
# =============================================================================

_stt_client: Optional[STTClient] = None
_tts_client: Optional[TTSClient] = None


async def get_stt_client() -> STTClient:
    """Get STT client singleton."""
    global _stt_client
    if _stt_client is None:
        _stt_client = STTClient()
    return _stt_client


async def get_tts_client() -> TTSClient:
    """Get TTS client singleton."""
    global _tts_client
    if _tts_client is None:
        _tts_client = TTSClient()
    return _tts_client


async def close_speech_clients():
    """Close all speech clients."""
    global _stt_client, _tts_client
    
    if _stt_client:
        await _stt_client.close()
        _stt_client = None
    
    if _tts_client:
        await _tts_client.close()
        _tts_client = None
