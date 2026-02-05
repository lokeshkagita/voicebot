"""
Production Twilio Media Streams Handler

Features:
- Real-time audio streaming with Silero VAD
- Production-grade Adaptive Echo Cancellation (AEC)
- Twilio Mark events for precise playback timing
- Style-aware TTS integration
- Call transfer support
- Comprehensive error handling
- CloudWatch-compatible API call logging
"""

from __future__ import annotations
import asyncio
import audioop
import base64
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from fastapi import WebSocket

from app.config import settings
from app.utils.logging import get_logger, set_call_context, clear_call_context, APICallTracker
from app.utils.metrics import record_call_start, record_call_end, record_turn, record_error, record_barge_in
from app.services.speech import STTClient, TTSClient, AudioConverter

logger = get_logger(__name__)

# Use LLM brain (preferred) or template brain (fallback)
USE_LLM_BRAIN = True
try:
    from app.core.llm_brain import LLMBrain, ConversationState, Stage
    logger.info("Using LLM Brain")
except ImportError as e:
    logger.warning(f"LLM Brain not available: {e}, falling back to template brain")
    from app.core.brain import ConversationBrain as LLMBrain, ConversationState, Stage
    USE_LLM_BRAIN = False

# Try to import Silero VAD
USE_SILERO_VAD = False
SileroVAD = None
try:
    from app.core.vad import SileroVAD as _SileroVAD
    SileroVAD = _SileroVAD
    USE_SILERO_VAD = True
    logger.info("Silero VAD loaded")
except ImportError as e:
    logger.warning(f"Silero VAD not available: {e}")

# Try to import Hybrid Echo Detector (preferred over old Production AEC)
HybridEchoDetector = None
try:
    from app.core.echo_detector import HybridEchoDetector as _HybridEchoDetector
    HybridEchoDetector = _HybridEchoDetector
    logger.info("Hybrid Echo Detector loaded")
except ImportError as e:
    logger.warning(f"Hybrid Echo Detector not available: {e}")

# Audio constants
BYTES_PER_FRAME = 160  # 8kHz * 2 bytes / 100 = 160 bytes per 20ms
FRAME_DURATION_MS = 20


@dataclass
class StreamState:
    """State for an active media stream."""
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
    last_tts_start: float = 0.0  # When TTS started playing
    last_tts_end: float = 0.0    # When TTS will finish playing
    is_speaking: bool = False    # Is agent currently speaking?
    
    # Barge-in detection
    barge_in_detected: bool = False  # Set by media handler when user interrupts
    _check_barge_in: bool = False    # Internal flag for speak_streaming
    
    # Silero VAD
    vad: Any = None
    
    # Hybrid Echo Detector (replaces old Production AEC)
    echo_detector: Any = None
    
    # VAD state
    turn_buf: bytearray = field(default_factory=bytearray)
    in_speech: bool = False
    silence_count: int = 0
    speech_start_frames: int = 0
    turn_frames: int = 0
    turn_rms_sum: int = 0
    turn_rms_peak: int = 0
    
    # Processing
    processing: bool = False
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_agent_text: str = ""
    
    # Conversation history for LLM
    history: list = field(default_factory=list)
    
    # Output queue (kept for compatibility)
    out_q: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=2000))
    sender_task: Optional[asyncio.Task] = None
    
    # Conversation state
    conv_state: Optional[ConversationState] = None
    
    # Mark events for playback tracking
    pending_mark: Optional[str] = None
    playback_confirmed_end: float = 0.0
    
    def __post_init__(self):
        """Initialize VAD and AEC after dataclass creation."""
        # Initialize Silero VAD
        if USE_SILERO_VAD and SileroVAD is not None:
            try:
                self.vad = SileroVAD(
                    sample_rate=8000,
                    threshold=0.5,
                    min_speech_ms=100,
                    min_silence_ms=300,
                )
                logger.info("Silero VAD initialized")
            except Exception as e:
                logger.warning(f"Failed to init Silero VAD: {e}")
                self.vad = None
        
        # Initialize Hybrid Echo Detector
        if HybridEchoDetector is not None:
            try:
                self.echo_detector = HybridEchoDetector(sample_rate=8000)
                logger.info("Hybrid Echo Detector initialized")
            except Exception as e:
                logger.warning(f"Failed to init Echo Detector: {e}")
                self.echo_detector = None
    
    async def send_json(self, data: Dict[str, Any]) -> None:
        if self.closed:
            return
        try:
            await self.ws.send_text(json.dumps(data))
        except Exception:
            self.closed = True
    
    async def sender_loop(self) -> None:
        """Background task to send audio frames and mark events."""
        while not self.closed:
            try:
                item = await asyncio.wait_for(self.out_q.get(), timeout=0.5)
                if item is None:
                    break
                
                # Check if this is a mark event
                if isinstance(item, tuple) and item[0] == "mark":
                    mark_id = item[1]
                    await self.send_json({
                        "event": "mark",
                        "streamSid": self.stream_sid,
                        "mark": {"name": mark_id}
                    })
                else:
                    # Regular audio chunk
                    await self.send_json({
                        "event": "media",
                        "streamSid": self.stream_sid,
                        "media": {"payload": item}
                    })
            except asyncio.TimeoutError:
                continue
            except Exception:
                break
    
    async def speak_streaming(self, audio: bytes) -> bool:
        """
        Stream audio frame-by-frame with barge-in detection.
        
        Returns: True if completed, False if interrupted
        """
        if not audio or self.closed:
            return True
        
        self.last_tts_start = time.time()
        self.is_speaking = True
        self.barge_in_detected = False
        
        # Feed TTS audio to echo detector for spectral comparison
        duration_ms = (len(audio) / BYTES_PER_FRAME) * FRAME_DURATION_MS
        if self.echo_detector is not None:
            try:
                # Convert ulaw to linear PCM16 for echo detector
                linear_tts = audioop.ulaw2lin(audio, 2)
                self.echo_detector.feed_tts(linear_tts, duration_ms)
            except Exception:
                pass
        
        try:
            for i in range(0, len(audio), BYTES_PER_FRAME):
                if self.closed or self.barge_in_detected:
                    break
                
                chunk = audio[i:i + BYTES_PER_FRAME]
                if len(chunk) < BYTES_PER_FRAME:
                    chunk += b'\x7f' * (BYTES_PER_FRAME - len(chunk))
                
                # Send frame directly
                await self.send_json({
                    "event": "media",
                    "streamSid": self.stream_sid,
                    "media": {"payload": base64.b64encode(chunk).decode("ascii")}
                })
                
                # Pace slightly faster than realtime to avoid buffer buildup
                await asyncio.sleep(FRAME_DURATION_MS / 1000 * 0.6)
            
            # Check if we were interrupted
            if self.barge_in_detected:
                logger.info("Playback interrupted by barge-in")
                # Clear Twilio buffer
                await self.send_json({"event": "clear", "streamSid": self.stream_sid})
                self.last_tts_end = 0
                return False
            
            self.last_tts_end = time.time() + 0.1
            return True
            
        finally:
            self.is_speaking = False
    
    # Keep old method for compatibility
    async def speak(self, audio: bytes) -> None:
        """Queue audio for playback - calls speak_streaming."""
        await self.speak_streaming(audio)
    
    async def interrupt(self) -> None:
        """Clear output queue (barge-in)."""
        while not self.out_q.empty():
            try:
                self.out_q.get_nowait()
            except asyncio.QueueEmpty:
                break
        
        if self.stream_sid:
            await self.send_json({"event": "clear", "streamSid": self.stream_sid})
        
        # Reset VAD state
        if self.vad is not None:
            self.vad.reset()
        
        # Reset Echo Detector
        if self.echo_detector is not None:
            self.echo_detector.reset()
        
        # Clear timing
        self.last_tts_end = 0
        self.last_tts_start = 0
        self.pending_mark = None
        self.playback_confirmed_end = time.time()  # Mark as ended now


class TwilioStreamHandler:
    """Production-grade Twilio Media Streams handler."""
    
    def __init__(
        self,
        stt: STTClient,
        tts: TTSClient,
        brain,  # LLMBrain or ConversationBrain
        state_store,
        mssql=None,
        twilio_client=None
    ):
        self.stt = stt
        self.tts = tts
        self.brain = brain
        self.state_store = state_store
        self.mssql = mssql
        self.twilio_client = twilio_client
        
        # VAD parameters
        self.rms_start = settings.vad_rms_start
        self.rms_continue = settings.vad_rms_continue
        self.start_frames = settings.vad_start_frames
        self.silence_frames = max(1, settings.vad_silence_ms // FRAME_DURATION_MS)
        self.min_turn_frames = settings.vad_min_turn_frames
        self.min_avg_rms = settings.vad_min_avg_rms
        self.min_peak_rms = settings.vad_min_peak_rms
        self.bargein_boost = settings.bargein_rms_boost
        self.max_turn_bytes = int((settings.vad_max_turn_ms / FRAME_DURATION_MS) * BYTES_PER_FRAME)
    
    async def handle_connection(
        self,
        ws: WebSocket,
        call_id: str = None,
        customer_name: str = "there",
        customer_phone: str = ""
    ) -> None:
        """Handle WebSocket connection."""
        await ws.accept()
        
        state = StreamState(ws=ws, call_id=call_id or "unknown")
        state.conv_state = ConversationState(
            call_id=state.call_id,
            customer_name=customer_name,
            customer_phone=customer_phone
        )
        
        set_call_context(state.call_id)
        state.sender_task = asyncio.create_task(state.sender_loop())
        record_call_start()
        
        logger.info("WebSocket connected", call_id=state.call_id)
        
        try:
            await self._process_messages(state)
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
            record_error("twilio", "websocket_error")
        finally:
            await self._cleanup(state)
    
    async def _process_messages(self, state: StreamState) -> None:
        """Process incoming messages with keepalive for long calls."""
        RECEIVE_TIMEOUT = 30.0  # 30 seconds
        MAX_IDLE_SECONDS = 300.0  # 5 minutes max idle
        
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
                    # Twilio confirms our audio finished playing
                    mark_name = data.get("mark", {}).get("name", "")
                    if mark_name and mark_name == state.pending_mark:
                        state.playback_confirmed_end = time.time()
                        state.pending_mark = None
                        logger.debug("Playback confirmed ended", mark=mark_name)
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
    
    async def _handle_start(self, state: StreamState, data: Dict) -> None:
        """Handle stream start."""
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
                   twilio_sid=state.twilio_call_sid,
                   customer=state.conv_state.customer_name,
                   direction=state.direction)
        
        # Send opening with direction for appropriate greeting
        state.conv_state.direction = state.direction
        opening, style = await self.brain.get_opening(state.conv_state, direction=state.direction)
        await self._speak(state, opening, style)
        
        self._reset_turn(state)
    
    async def _handle_media(self, state: StreamState, data: Dict) -> None:
        """Handle incoming audio with Production AEC."""
        if state.closed:
            return
        
        media = data.get("media", {})
        payload = media.get("payload", "")
        track = media.get("track", "inbound")
        
        # Only process inbound audio
        if track != "inbound" or not payload:
            return
        
        try:
            audio = base64.b64decode(payload)
            linear_audio = audioop.ulaw2lin(audio, 2)
        except Exception:
            return
        
        current_time = time.time()
        
        # Determine if agent is speaking (use is_speaking flag from speak_streaming)
        is_playing = state.is_speaking or current_time < state.last_tts_end
        time_since_end = current_time - state.last_tts_end if state.last_tts_end > 0 else 999
        
        # Calculate RMS for speech detection
        rms = audioop.rms(linear_audio, 2)
        
        # === BARGE-IN DETECTION ===
        if is_playing and rms > 1200:  # High RMS during playback = user talking
            logger.info("BARGE-IN detected", 
                       rms=rms, 
                       call_id=state.call_id,
                       time_since_tts_start=(current_time - state.last_tts_start) if state.last_tts_start else 0)
            record_barge_in()  # Track metric
            state.barge_in_detected = True  # This stops speak_streaming
            state.in_speech = True
            state.turn_buf = bytearray(audio)  # Start capturing user speech
            state.turn_frames = 1
            state.turn_rms_sum = rms
            state.turn_rms_peak = rms
            state.silence_count = 0
            return  # Don't process more until speak_streaming stops
        
        # During playback, don't process normal speech (only barge-in above)
        if is_playing:
            return
        
        # === AFTER PLAYBACK - NORMAL SPEECH DETECTION ===
        
        # Use Hybrid Echo Detector if available
        is_speech = False
        if state.echo_detector is not None:
            try:
                # Get VAD probability if Silero VAD is available
                vad_prob = 0.0
                if state.vad is not None:
                    try:
                        # SileroVAD.process_chunk returns (is_speech, probability, state_str)
                        _, vad_prob, _ = state.vad.process_chunk(linear_audio)
                    except Exception:
                        vad_prob = 0.5 if rms > 500 else 0.0
                
                is_speech, reason = state.echo_detector.is_user_speech(linear_audio, rms, vad_prob)
                logger.debug(f"Echo detection: speech={is_speech}, reason={reason}")
            except Exception as e:
                is_speech = rms > 500
        else:
            is_speech = rms > self.rms_start
        
        if state.processing:
            if state.in_speech:
                state.turn_buf.extend(audio)
                state.turn_frames += 1
                state.turn_rms_sum += rms
                state.turn_rms_peak = max(state.turn_rms_peak, rms)
            return
        
        if is_speech:
            if not state.in_speech:
                logger.info("Speech started", rms=rms)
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
                
                if state.silence_count >= self.silence_frames:
                    avg_rms = state.turn_rms_sum / max(1, state.turn_frames)
                    duration_ms = state.turn_frames * FRAME_DURATION_MS
                    
                    if duration_ms < 200 or avg_rms < 200:
                        self._reset_turn(state)
                    else:
                        logger.info("Finalizing turn", duration_ms=duration_ms, avg_rms=int(avg_rms))
                        await self._finalize_turn(state)
                elif state.turn_frames > 500:
                    await self._finalize_turn(state)
    
    async def _finalize_turn(self, state: StreamState) -> None:
        """Finalize user turn."""
        if not state.in_speech:
            return
        
        audio = bytes(state.turn_buf)
        frames = state.turn_frames
        avg_rms = state.turn_rms_sum // max(1, frames)
        peak_rms = state.turn_rms_peak
        
        self._reset_turn(state)
        
        if frames < self.min_turn_frames or avg_rms < self.min_avg_rms or peak_rms < self.min_peak_rms:
            return
        
        asyncio.create_task(self._process_turn(state, audio))
    
    def _reset_turn(self, state: StreamState) -> None:
        """Reset VAD state."""
        state.in_speech = False
        state.silence_count = 0
        state.speech_start_frames = 0
        state.turn_buf = bytearray()
        state.turn_frames = 0
        state.turn_rms_sum = 0
        state.turn_rms_peak = 0
    
    async def _process_turn(self, state: StreamState, audio: bytes) -> None:
        """Process complete user turn with comprehensive logging."""
        async with state.turn_lock:
            state.processing = True
            turn_start = time.time()
            
            async with APICallTracker(logger, "TURN_PROCESSING", endpoint="/process_turn") as tracker:
                tracker.add_metric("call_id", state.call_id)
                tracker.add_metric("audio_bytes", len(audio))
                
                try:
                    # Transcribe
                    stt_start = time.time()
                    wav_path = AudioConverter.mulaw_to_wav16k_path(audio)
                    try:
                        user_text = await self.stt.transcribe_file(wav_path)
                    finally:
                        try:
                            os.remove(wav_path)
                        except OSError:
                            pass
                    
                    stt_latency = (time.time() - stt_start) * 1000
                    tracker.add_metric("stt_latency_ms", round(stt_latency, 1))
                    
                    if state.closed or not user_text.strip():
                        tracker.add_metric("skipped", "empty_or_closed")
                        return
                    
                    # Echo detection
                    if self._is_echo(user_text, state):
                        logger.debug("Echo detected", text=user_text[:30])
                        tracker.add_metric("skipped", "echo_detected")
                        return
                    
                    logger.info("USER speech received", 
                               text=user_text,
                               stt_latency_ms=round(stt_latency, 1))
                    tracker.add_metric("user_text_length", len(user_text))
                    
                    # Process with brain
                    brain_start = time.time()
                    response, style, state.conv_state = await self.brain.process_turn(
                        state.conv_state, 
                        user_text
                    )
                    brain_latency = (time.time() - brain_start) * 1000
                    tracker.add_metric("brain_latency_ms", round(brain_latency, 1))
                    tracker.add_metric("stage", state.conv_state.stage.value)
                    
                    record_turn(state.conv_state.stage.value)
                    
                    # Speak response
                    tts_start = time.time()
                    await self._speak(state, response, style)
                    tts_latency = (time.time() - tts_start) * 1000
                    tracker.add_metric("tts_latency_ms", round(tts_latency, 1))
                    
                    # Total turn latency
                    total_latency = (time.time() - turn_start) * 1000
                    tracker.add_metric("total_turn_latency_ms", round(total_latency, 1))
                    
                    logger.info("Turn completed",
                               stt_ms=round(stt_latency, 1),
                               brain_ms=round(brain_latency, 1),
                               tts_ms=round(tts_latency, 1),
                               total_ms=round(total_latency, 1),
                               stage=state.conv_state.stage.value)
                    
                    # Check for transfer
                    if self.brain.should_transfer(state.conv_state):
                        await self._initiate_transfer(state)
                    
                    # Check for end
                    if self.brain.should_end_call(state.conv_state):
                        await asyncio.sleep(3)  # Let final message play
                        state.closed = True
                        
                        # Handle DNC
                        if state.conv_state.dnc_requested:
                            call_state = await self.state_store.get(state.call_id)
                            if call_state and call_state.to_number:
                                await self.state_store.add_to_dnc(call_state.to_number)
                                logger.info("Added to DNC", phone=call_state.to_number[-4:])
                    
                except Exception as e:
                    tracker.set_error(str(e), type(e).__name__)
                    logger.exception("Turn processing error",
                                    call_id=state.call_id,
                                    error=str(e),
                                    error_type=type(e).__name__)
                    record_error("brain", "turn_error")
                    
                    # Fallback response
                    await self._speak(state, "Sorry, I didn't catch that. Could you say that again?", "neutral")
                
                finally:
                    state.processing = False
    
    async def _speak(self, state: StreamState, text: str, style) -> None:
        """Synthesize and play speech."""
        if not text or state.closed:
            return
        
        # Handle both string and enum styles
        style_str = style.value if hasattr(style, 'value') else str(style)
        
        logger.info("AGENT", text=text, style=style_str)
        state.last_agent_text = text
        
        try:
            audio = await self.tts.synthesize(text, style=style_str)
            await state.speak(audio)
        except Exception as e:
            logger.error(f"TTS error: {e}")
    
    def _is_echo(self, text: str, state: StreamState) -> bool:
        """Detect if text is echo of agent speech."""
        if not state.last_agent_text:
            return False
        
        user_words = set(text.lower().split())
        agent_words = set(state.last_agent_text.lower().split())
        
        if len(user_words) < 3:
            return False
        
        overlap = len(user_words & agent_words) / len(user_words)
        return overlap > 0.6
    
    async def _initiate_transfer(self, state: StreamState) -> None:
        """Transfer call to licensed agent."""
        transfer_number = self.brain.get_transfer_number(state.conv_state)
        
        if not transfer_number:
            logger.warning("No transfer number configured")
            return
        
        if not self.twilio_client or not state.twilio_call_sid:
            logger.warning("Cannot transfer: missing Twilio client or call SID")
            return
        
        logger.info("Initiating transfer", 
                   to=transfer_number, 
                   call_sid=state.twilio_call_sid)
        
        try:
            self.twilio_client.calls(state.twilio_call_sid).update(
                twiml=f'<Response><Dial>{transfer_number}</Dial></Response>'
            )
            logger.info("Transfer initiated successfully")
        except Exception as e:
            logger.error(f"Transfer failed: {e}")
            record_error("twilio", "transfer_failed")
    
    async def _cleanup(self, state: StreamState) -> None:
        """Clean up resources."""
        state.closed = True
        clear_call_context()
        
        # Stop sender
        if state.sender_task:
            try:
                state.out_q.put_nowait(None)
            except asyncio.QueueFull:
                pass
            try:
                await asyncio.wait_for(state.sender_task, timeout=1.0)
            except asyncio.TimeoutError:
                state.sender_task.cancel()
        
        # Calculate duration
        duration = time.time() - state.connected_at
        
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
