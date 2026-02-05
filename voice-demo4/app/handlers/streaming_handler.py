"""
Optimized Streaming Twilio Handler

This handler implements a fully streaming pipeline:
- LLM streams tokens as they're generated
- TTS starts on first complete sentence
- Audio playback starts immediately
- Filler audio during processing delays

Key latency optimizations:
1. Streaming LLM (sentence-by-sentence yield)
2. Streaming TTS (parallel with LLM)
3. Filler audio during processing
4. Pre-cached greetings
5. In-memory audio processing (no disk I/O)
6. Reduced VAD thresholds

Target: <1.5s from user turn end to first response audio
"""

from __future__ import annotations
import asyncio
import audioop
import base64
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, List

from fastapi import WebSocket

from app.config import settings
from app.utils.logging import get_logger, set_call_context, clear_call_context, APICallTracker
from app.utils.metrics import (
    record_call_start, record_call_end, record_turn, record_error,
    record_time_to_first_audio, record_pipeline_stage,
    record_filler_played, record_barge_in
)
from app.services.speech import STTClient, TTSClient, AudioConverter
from app.services.llm import LLMClient

logger = get_logger(__name__)

# Import brain
try:
    from app.core.llm_brain import LLMBrain, ConversationState, Stage
except ImportError:
    from app.core.brain import ConversationBrain as LLMBrain, ConversationState, Stage

# Audio constants
BYTES_PER_FRAME = 160  # 8kHz * 2 bytes / 100 = 160 bytes per 20ms
FRAME_DURATION_MS = 20


@dataclass
class OptimizedStreamState:
    """State for an active media stream with latency tracking."""
    ws: WebSocket
    call_id: str = "unknown"
    stream_sid: Optional[str] = None
    twilio_call_sid: Optional[str] = None
    
    # Connection
    closed: bool = False
    connected_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)  # For connection health
    direction: str = "outbound"  # "outbound" or "inbound"
    
    # Audio timing
    stream_start_ts: float = 0.0
    last_tts_start: float = 0.0
    last_tts_end: float = 0.0
    is_speaking: bool = False
    
    # Barge-in
    barge_in_detected: bool = False
    
    # VAD state
    turn_buf: bytearray = field(default_factory=bytearray)
    in_speech: bool = False
    silence_count: int = 0
    turn_frames: int = 0
    turn_rms_sum: int = 0
    turn_rms_peak: int = 0
    
    # Processing state
    processing: bool = False
    processing_start: float = 0.0
    filler_played: bool = False
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    
    # Conversation
    conv_state: Optional[ConversationState] = None
    last_agent_text: str = ""
    
    # Latency tracking
    latency_log: List[Dict] = field(default_factory=list)
    
    def log_latency(self, stage: str, duration_ms: float, details: str = ""):
        """Log latency for a pipeline stage."""
        entry = {
            "ts": time.time(),
            "stage": stage,
            "ms": round(duration_ms, 1),
            "details": details
        }
        self.latency_log.append(entry)
        logger.debug(f"LATENCY {stage}: {duration_ms:.0f}ms {details}")
    
    async def send_json(self, data: Dict[str, Any]) -> None:
        """Send JSON to WebSocket."""
        if self.closed:
            return
        try:
            await self.ws.send_text(json.dumps(data))
        except Exception:
            self.closed = True
    
    async def send_audio_frame(self, frame: bytes) -> None:
        """Send a single audio frame to Twilio."""
        if self.closed:
            return
        await self.send_json({
            "event": "media",
            "streamSid": self.stream_sid,
            "media": {"payload": base64.b64encode(frame).decode("ascii")}
        })
    
    async def clear_playback(self) -> None:
        """Clear Twilio's audio buffer (for barge-in)."""
        if self.stream_sid:
            await self.send_json({"event": "clear", "streamSid": self.stream_sid})
        self.last_tts_end = 0
        self.is_speaking = False


class OptimizedStreamHandler:
    """
    Optimized Twilio Media Streams handler with streaming pipeline.
    
    Key improvements over baseline:
    - LLM streaming: Start TTS while LLM is still generating
    - TTS streaming: Play audio while later sentences synthesize
    - Filler audio: Reduce perceived silence during processing
    - Pre-cached greetings: Instant call start
    """
    
    def __init__(
        self,
        stt: STTClient,
        tts: TTSClient,
        brain: LLMBrain,
        llm_client: LLMClient,
        state_store,
        mssql=None,
        twilio_client=None
    ):
        self.stt = stt
        self.tts = tts
        self.brain = brain
        self.llm = llm_client
        self.state_store = state_store
        self.mssql = mssql
        self.twilio_client = twilio_client
        
        # VAD parameters (optimized for lower latency)
        self.rms_start = settings.vad_rms_start
        self.rms_continue = settings.vad_rms_continue
        self.silence_frames = max(1, settings.vad_silence_ms // FRAME_DURATION_MS)
        self.min_turn_frames = settings.vad_min_turn_frames
        self.min_avg_rms = settings.vad_min_avg_rms
        self.min_peak_rms = settings.vad_min_peak_rms
        
        logger.info(f"Optimized handler initialized: silence_frames={self.silence_frames}, "
                   f"streaming_llm={settings.enable_llm_streaming}, "
                   f"streaming_tts={settings.enable_tts_streaming}, "
                   f"filler={settings.enable_filler_audio}")
    
    async def handle_connection(
        self,
        ws: WebSocket,
        call_id: str = None,
        customer_name: str = "there",
        customer_phone: str = ""
    ) -> None:
        """Handle WebSocket connection with optimized pipeline."""
        await ws.accept()
        
        state = OptimizedStreamState(ws=ws, call_id=call_id or str(uuid.uuid4()))
        state.conv_state = ConversationState(
            call_id=state.call_id,
            customer_name=customer_name,
            customer_phone=customer_phone
        )
        
        set_call_context(state.call_id)
        record_call_start()
        
        logger.info("Optimized WebSocket connected", call_id=state.call_id)
        
        try:
            await self._process_messages(state)
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
            record_error("twilio", "websocket_error")
        finally:
            await self._cleanup(state)
    
    async def _process_messages(self, state: OptimizedStreamState) -> None:
        """Process incoming messages with optimized handling and keepalive."""
        # Timeout for receive - allows periodic health checks
        RECEIVE_TIMEOUT = 30.0  # 30 seconds
        MAX_IDLE_SECONDS = 300.0  # 5 minutes max idle before warning
        
        while not state.closed:
            try:
                # Use timeout to allow periodic connection health checks
                raw = await asyncio.wait_for(
                    state.ws.receive_text(), 
                    timeout=RECEIVE_TIMEOUT
                )
                
                # Update last activity timestamp
                state.last_activity = time.time()
                
                data = json.loads(raw)
                event = data.get("event")
                
                if event == "start":
                    await self._handle_start(state, data)
                elif event == "media":
                    await self._handle_media(state, data)
                elif event == "mark":
                    pass  # Mark events for playback confirmation
                elif event == "stop":
                    logger.info("Stream stopped by Twilio")
                    break
            
            except asyncio.TimeoutError:
                # Check connection health during idle periods
                idle_time = time.time() - state.last_activity
                call_duration = time.time() - state.connected_at
                
                if idle_time > MAX_IDLE_SECONDS:
                    logger.warning("Long idle period",
                                  idle_seconds=int(idle_time),
                                  call_duration=int(call_duration))
                
                # Log periodic status for long calls
                if call_duration > 240:  # 4+ minutes
                    logger.info("Long call active",
                               duration_min=int(call_duration / 60),
                               idle_sec=int(idle_time))
                
                # Connection is still alive, continue
                continue
                    
            except Exception as e:
                if "1000" in str(e) or "1001" in str(e):
                    break
                logger.error(f"Message error: {e}")
                break
    
    async def _handle_start(self, state: OptimizedStreamState, data: Dict) -> None:
        """Handle stream start with immediate greeting."""
        start_data = data.get("start", {})
        state.stream_sid = start_data.get("streamSid")
        state.twilio_call_sid = start_data.get("callSid")
        state.stream_start_ts = time.time()
        
        # Get customer info from state store
        if state.twilio_call_sid:
            call_state = await self.state_store.get_by_twilio_sid(state.twilio_call_sid)
            if call_state:
                state.call_id = call_state.call_id
                state.conv_state.call_id = call_state.call_id
                if call_state.customer_name:
                    state.conv_state.customer_name = call_state.customer_name
                set_call_context(state.call_id)
        
        logger.info("Stream started", 
                   stream_sid=state.stream_sid,
                   customer=state.conv_state.customer_name)
        
        greeting_start = time.time()
        
        # Pass direction for appropriate greeting (outbound vs inbound)
        state.conv_state.direction = state.direction
        greeting_text, style = await self.brain.get_opening(state.conv_state, direction=state.direction)
        
        # OUTBOUND CALLS: Always use personalized identity confirmation greeting
        # Don't use cached generic greetings - we need to say "Hey, is this {name}?"
        if state.direction == "outbound" and state.conv_state.customer_name and state.conv_state.customer_name != "there":
            # For outbound with known customer, always synthesize the personalized greeting
            # This ensures we say "Hey, is this {name}?" not a generic cached greeting
            logger.debug("Outbound call - using personalized identity confirmation", 
                        customer=state.conv_state.customer_name,
                        greeting=greeting_text)
            audio = await self.tts.synthesize(greeting_text, style=style)
            await self._play_audio(state, audio)
            state.log_latency("greeting_personalized", (time.time() - greeting_start) * 1000)
        else:
            # For inbound or unknown customer, can use cached generic greeting
            cached = self.tts.get_cached_greeting(state.conv_state.customer_name)
            if cached:
                logger.debug("Using cached greeting")
                await self._play_audio(state, cached)
                state.log_latency("greeting_cached", (time.time() - greeting_start) * 1000)
            else:
                audio = await self.tts.synthesize(greeting_text, style=style)
                await self._play_audio(state, audio)
                state.log_latency("greeting_generated", (time.time() - greeting_start) * 1000)
        
        self._reset_turn(state)
    
    async def _handle_media(self, state: OptimizedStreamState, data: Dict) -> None:
        """Handle incoming audio with optimized VAD."""
        if state.closed:
            return
        
        media = data.get("media", {})
        payload = media.get("payload", "")
        track = media.get("track", "inbound")
        
        if track != "inbound" or not payload:
            return
        
        try:
            audio = base64.b64decode(payload)
            linear_audio = audioop.ulaw2lin(audio, 2)
            rms = audioop.rms(linear_audio, 2)
        except Exception:
            return
        
        current_time = time.time()
        is_playing = state.is_speaking or current_time < state.last_tts_end
        
        # === BARGE-IN DETECTION ===
        if is_playing and rms > 1200:
            logger.info("BARGE-IN!", rms=rms)
            state.barge_in_detected = True
            record_barge_in()  # Track metric
            await state.clear_playback()
            state.in_speech = True
            state.turn_buf = bytearray(audio)
            state.turn_frames = 1
            state.turn_rms_sum = rms
            state.turn_rms_peak = rms
            state.silence_count = 0
            return
        
        # During playback, don't process normal speech
        if is_playing:
            return
        
        # === FILLER AUDIO DURING PROCESSING ===
        if state.processing and settings.enable_filler_audio and not state.filler_played:
            processing_duration = (current_time - state.processing_start) * 1000
            if processing_duration > settings.filler_audio_delay_ms:
                filler = self.tts.get_filler_audio()
                if filler:
                    logger.debug(f"Playing filler after {processing_duration:.0f}ms")
                    asyncio.create_task(self._play_audio(state, filler))
                    state.filler_played = True
                    record_filler_played()  # Track metric
        
        # During processing, still accumulate audio for possible new turn
        if state.processing:
            if state.in_speech:
                state.turn_buf.extend(audio)
                state.turn_frames += 1
                state.turn_rms_sum += rms
                state.turn_rms_peak = max(state.turn_rms_peak, rms)
            return
        
        # === NORMAL SPEECH DETECTION ===
        is_speech = rms > self.rms_start
        
        if is_speech:
            if not state.in_speech:
                logger.debug("Speech started", rms=rms)
                state.in_speech = True
                state.silence_count = 0
                state.turn_buf = bytearray(audio)
                state.turn_frames = 1
                state.turn_rms_sum = rms
                state.turn_rms_peak = rms
            else:
                state.turn_buf.extend(audio)
                state.turn_frames += 1
                state.turn_rms_sum += rms
                state.turn_rms_peak = max(state.turn_rms_peak, rms)
                state.silence_count = 0
        else:
            if state.in_speech:
                state.turn_buf.extend(audio)
                state.turn_frames += 1
                state.turn_rms_sum += rms
                state.silence_count += 1
                
                # Check for turn end
                if state.silence_count >= self.silence_frames:
                    avg_rms = state.turn_rms_sum / max(1, state.turn_frames)
                    duration_ms = state.turn_frames * FRAME_DURATION_MS
                    
                    if duration_ms < 200 or avg_rms < 200:
                        self._reset_turn(state)
                    else:
                        logger.info("Finalizing turn", duration_ms=duration_ms, avg_rms=int(avg_rms))
                        await self._finalize_turn(state)
    
    async def _finalize_turn(self, state: OptimizedStreamState) -> None:
        """Finalize user turn and start processing."""
        if not state.in_speech:
            return
        
        audio = bytes(state.turn_buf)
        frames = state.turn_frames
        avg_rms = state.turn_rms_sum // max(1, frames)
        peak_rms = state.turn_rms_peak
        
        self._reset_turn(state)
        
        if frames < self.min_turn_frames or avg_rms < self.min_avg_rms or peak_rms < self.min_peak_rms:
            return
        
        # Process turn asynchronously
        asyncio.create_task(self._process_turn_streaming(state, audio))
    
    async def _process_turn_streaming(self, state: OptimizedStreamState, audio: bytes) -> None:
        """
        Process user turn with streaming pipeline.
        
        Pipeline:
        1. STT (still blocking, but in-memory)
        2. LLM streaming (sentence-by-sentence)
        3. TTS streaming (parallel with LLM)
        4. Audio playback (starts as soon as first sentence ready)
        """
        async with state.turn_lock:
            state.processing = True
            state.processing_start = time.time()
            state.filler_played = False
            
            turn_start = time.time()
            
            try:
                # === STEP 1: STT ===
                stt_start = time.time()
                
                # Use in-memory processing
                user_text = await self.stt.transcribe_mulaw_direct(audio)
                
                stt_duration = (time.time() - stt_start) * 1000
                state.log_latency("stt", stt_duration, f"'{user_text[:30]}...'")
                record_pipeline_stage("stt", stt_duration / 1000)  # Track metric
                
                if state.closed or not user_text.strip():
                    return
                
                # Echo detection
                if self._is_echo(user_text, state):
                    logger.debug("Echo detected", text=user_text[:30])
                    return
                
                logger.info("USER", text=user_text)
                
                # === STEP 2 & 3: STREAMING LLM + TTS ===
                if settings.enable_llm_streaming and settings.enable_tts_streaming:
                    await self._process_streaming_pipeline(state, user_text)
                else:
                    # Fallback to blocking pipeline
                    await self._process_blocking_pipeline(state, user_text)
                
                # Log total turn latency
                total_duration = (time.time() - turn_start) * 1000
                state.log_latency("total_turn", total_duration)
                record_pipeline_stage("total", total_duration / 1000)  # Track metric
                logger.info(f"Turn complete: {total_duration:.0f}ms total")
                
                # Check for transfer or end
                if self.brain.should_transfer(state.conv_state):
                    await self._initiate_transfer(state)
                
                if self.brain.should_end_call(state.conv_state):
                    await asyncio.sleep(2)  # Let final message play
                    state.closed = True
                    
            except Exception as e:
                logger.exception(f"Turn error: {e}")
                record_error("brain", "turn_error")
                
                # Fallback response
                await self._speak(state, "Sorry, I didn't catch that. Could you say that again?", "neutral")
            
            finally:
                state.processing = False
    
    async def _process_streaming_pipeline(self, state: OptimizedStreamState, user_text: str) -> None:
        """
        HYBRID STREAMING PIPELINE - Best of both worlds.
        
        Strategy:
        1. Use brain.process_turn() for ALL decision logic (stages, transfers, patterns)
        2. Stream TTS sentence-by-sentence for the response
        
        Why this is clever:
        - Brain's pattern matching handles 70%+ of cases with ZERO LLM latency
        - Brain maintains conversation state, stages, transfer flags properly
        - TTS streaming is where we save real time (not LLM streaming for short responses)
        - Style is properly selected based on user mood
        """
        turn_start = time.time()
        
        # ============================================
        # STEP 1: Use brain for ALL decision logic
        # ============================================
        # This handles:
        # - Pattern matching (instant responses for objections, confirmations, etc.)
        # - Stage transitions (OPENING → INTRO → DISCOVERY → PITCH → TRANSFER)
        # - Transfer/end call decisions
        # - Mood detection and TTS style selection
        # - pitch_question_asked flag (critical for transfer logic!)
        
        response, style, state.conv_state = await self.brain.process_turn(
            state.conv_state,
            user_text
        )
        
        brain_duration = (time.time() - turn_start) * 1000
        state.log_latency("brain_processing", brain_duration, f"stage={state.conv_state.stage.value}")
        
        # Get style as string (brain returns Mood enum or string)
        style_str = style.value if hasattr(style, 'value') else str(style)
        
        logger.info("AGENT", 
                   text=response, 
                   style=style_str,
                   stage=state.conv_state.stage.value,
                   pitch_asked=state.conv_state.pitch_question_asked)
        
        state.last_agent_text = response
        record_turn(state.conv_state.stage.value)
        
        # ============================================
        # STEP 2: Stream TTS sentence-by-sentence
        # ============================================
        # This is where we save real latency - start playing audio
        # while later sentences are still synthesizing
        
        if state.closed or state.barge_in_detected:
            return
        
        tts_start = time.time()
        first_audio_played = False
        
        if settings.enable_tts_streaming:
            # Stream TTS sentence by sentence
            async for audio in self.tts.synthesize_streaming(response, style=style_str):
                if state.barge_in_detected or state.closed:
                    break
                
                if not first_audio_played:
                    ttfa = (time.time() - turn_start) * 1000
                    state.log_latency("time_to_first_audio", ttfa, f"'{response[:30]}...'")
                    record_time_to_first_audio(ttfa / 1000)
                    first_audio_played = True
                
                await self._play_audio(state, audio)
        else:
            # Blocking TTS fallback
            audio = await self.tts.synthesize(response, style=style_str)
            if audio and not state.barge_in_detected:
                ttfa = (time.time() - turn_start) * 1000
                state.log_latency("time_to_first_audio", ttfa)
                record_time_to_first_audio(ttfa / 1000)
                await self._play_audio(state, audio)
        
        tts_duration = (time.time() - tts_start) * 1000
        state.log_latency("tts_streaming", tts_duration)
    
    async def _process_blocking_pipeline(self, state: OptimizedStreamState, user_text: str) -> None:
        """Fallback blocking pipeline (original behavior)."""
        # Process with brain
        response, style, state.conv_state = await self.brain.process_turn(
            state.conv_state,
            user_text
        )
        
        record_turn(state.conv_state.stage.value)
        
        # Speak response
        await self._speak(state, response, style)
    
    async def _speak(self, state: OptimizedStreamState, text: str, style: str) -> None:
        """Synthesize and play speech."""
        if not text or state.closed:
            return
        
        style_str = style.value if hasattr(style, 'value') else str(style)
        
        logger.info("AGENT", text=text, style=style_str)
        state.last_agent_text = text
        
        try:
            if settings.enable_tts_streaming:
                # Stream sentence by sentence
                async for audio in self.tts.synthesize_streaming(text, style=style_str):
                    if state.barge_in_detected or state.closed:
                        break
                    await self._play_audio(state, audio)
            else:
                # Blocking TTS
                audio = await self.tts.synthesize(text, style=style_str)
                await self._play_audio(state, audio)
        except Exception as e:
            logger.error(f"TTS error: {e}")
    
    async def _play_audio(self, state: OptimizedStreamState, audio: bytes) -> None:
        """
        Stream audio frame-by-frame with barge-in detection.
        """
        if not audio or state.closed:
            return
        
        state.last_tts_start = time.time()
        state.is_speaking = True
        state.barge_in_detected = False
        
        try:
            for i in range(0, len(audio), BYTES_PER_FRAME):
                if state.closed or state.barge_in_detected:
                    break
                
                chunk = audio[i:i + BYTES_PER_FRAME]
                if len(chunk) < BYTES_PER_FRAME:
                    chunk += b'\x7f' * (BYTES_PER_FRAME - len(chunk))
                
                await state.send_audio_frame(chunk)
                
                # Pace at ~60% of realtime to avoid buffer buildup
                await asyncio.sleep(FRAME_DURATION_MS / 1000 * 0.6)
            
            if state.barge_in_detected:
                logger.info("Playback interrupted by barge-in")
                await state.clear_playback()
            else:
                state.last_tts_end = time.time() + 0.1
                
        finally:
            state.is_speaking = False
    
    def _reset_turn(self, state: OptimizedStreamState) -> None:
        """Reset VAD state for next turn."""
        state.in_speech = False
        state.silence_count = 0
        state.turn_buf = bytearray()
        state.turn_frames = 0
        state.turn_rms_sum = 0
        state.turn_rms_peak = 0
    
    def _is_echo(self, text: str, state: OptimizedStreamState) -> bool:
        """Detect if text is echo of agent speech."""
        if not state.last_agent_text:
            return False
        
        user_words = set(text.lower().split())
        agent_words = set(state.last_agent_text.lower().split())
        
        if len(user_words) < 3:
            return False
        
        overlap = len(user_words & agent_words) / len(user_words)
        return overlap > 0.6
    
    async def _initiate_transfer(self, state: OptimizedStreamState) -> None:
        """Transfer call to licensed agent."""
        transfer_number = self.brain.get_transfer_number(state.conv_state)
        
        if not transfer_number or not self.twilio_client or not state.twilio_call_sid:
            logger.warning("Cannot transfer: missing configuration")
            return
        
        logger.info("Initiating transfer", to=transfer_number)
        
        try:
            self.twilio_client.calls(state.twilio_call_sid).update(
                twiml=f'<Response><Dial>{transfer_number}</Dial></Response>'
            )
            logger.info("Transfer initiated")
        except Exception as e:
            logger.error(f"Transfer failed: {e}")
            record_error("twilio", "transfer_failed")
    
    async def _cleanup(self, state: OptimizedStreamState) -> None:
        """Clean up resources and log final metrics."""
        state.closed = True
        clear_call_context()
        
        duration = time.time() - state.connected_at
        
        # Log latency summary
        if state.latency_log:
            logger.info("Latency summary", latencies=state.latency_log)
        
        # Save final state
        try:
            call_state = await self.state_store.get(state.call_id)
            if call_state:
                call_state.status = "completed"
                call_state.ended_at = time.time()
                await self.state_store.save(call_state)
                
                # Persist to MSSQL
                if self.mssql:
                    try:
                        # Handle both old (turns) and new (messages) attribute names
                        if state.conv_state is None:
                            transcript = "[]"
                        elif hasattr(state.conv_state, 'messages'):
                            transcript = json.dumps(state.conv_state.messages)
                        elif hasattr(state.conv_state, 'turns'):
                            transcript = json.dumps(state.conv_state.turns)
                        else:
                            transcript = "[]"
                        await self.mssql.finalize_call(
                            state.call_id,
                            state.conv_state.end_reason if state.conv_state else "completed",
                            transcript
                        )
                    except Exception as e:
                        logger.error(f"MSSQL error: {e}")
        except Exception as e:
            logger.error(f"Cleanup error: {e}")
        
        end_reason = state.conv_state.end_reason if state.conv_state and hasattr(state.conv_state, 'end_reason') and state.conv_state.end_reason else "completed"
        record_call_end("outbound", end_reason, duration)
        logger.info("Call ended", 
                   call_id=state.call_id,
                   duration=f"{duration:.1f}s",
                   reason=state.conv_state.end_reason if state.conv_state else "unknown")

