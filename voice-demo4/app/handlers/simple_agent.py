"""
Simple Voice Agent - LLM-based with streaming TTS

Key features:
1. LLM handles ALL responses (no templates)
2. Short opening: "Hello, is this John?"
3. TTS streamed frame-by-frame (100ms chunks)
4. Barge-in checked between frames
5. Simple, clean, works
"""

from __future__ import annotations
import asyncio
import audioop
import base64
import json
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

from fastapi import WebSocket

from app.config import settings
from app.utils.logging import get_logger
from app.services.speech import STTClient, TTSClient, AudioConverter

logger = get_logger(__name__)

# Audio constants
FRAME_SIZE = 160  # 20ms at 8kHz mulaw
FRAME_MS = 20


@dataclass
class CallState:
    """Simple call state."""
    ws: WebSocket
    call_id: str = "unknown"
    stream_sid: Optional[str] = None
    customer_name: str = "there"
    
    # State
    closed: bool = False
    is_speaking: bool = False  # Is agent currently speaking?
    user_speaking: bool = False  # Is user currently speaking?
    
    # Audio buffer for user speech
    audio_buffer: bytearray = field(default_factory=bytearray)
    silence_frames: int = 0
    speech_frames: int = 0
    
    # Conversation history for LLM
    history: List[Dict[str, str]] = field(default_factory=list)
    
    # Barge-in flag
    interrupted: bool = False


class SimpleVoiceAgent:
    """
    Simple voice agent with:
    - LLM-based responses
    - Streaming TTS with barge-in
    """
    
    def __init__(self, stt: STTClient, tts: TTSClient, llm_client):
        self.stt = stt
        self.tts = tts
        self.llm = llm_client
        
        # VAD settings
        self.speech_threshold = 500  # RMS to start speech
        self.silence_threshold = 300  # RMS to end speech
        self.min_speech_frames = 5  # 100ms minimum speech
        self.silence_to_end = 25  # 500ms silence to end turn
    
    async def handle_call(self, ws: WebSocket, call_id: str, customer_name: str = "there"):
        """Handle a complete call."""
        state = CallState(ws=ws, call_id=call_id, customer_name=customer_name)
        
        try:
            # Wait for stream start
            while True:
                raw = await ws.receive_text()
                data = json.loads(raw)
                if data.get("event") == "start":
                    state.stream_sid = data.get("start", {}).get("streamSid")
                    logger.info("Stream started", stream_sid=state.stream_sid)
                    break
            
            # Send short greeting and wait for response
            await self._speak_streaming(state, f"Hello, is this {customer_name}?")
            
            # Main conversation loop
            await self._conversation_loop(state)
            
        except Exception as e:
            if "1000" not in str(e) and "1001" not in str(e):
                logger.error(f"Call error: {e}")
        finally:
            state.closed = True
            logger.info("Call ended", call_id=call_id)
    
    async def _conversation_loop(self, state: CallState):
        """Main conversation loop."""
        while not state.closed:
            # Wait for user to speak
            user_text = await self._listen(state)
            
            if state.closed or not user_text:
                continue
            
            logger.info("USER", text=user_text)
            
            # Add to history
            state.history.append({"role": "user", "content": user_text})
            
            # Get LLM response
            response = await self._get_llm_response(state)
            
            if state.closed:
                break
            
            logger.info("AGENT", text=response)
            
            # Add to history
            state.history.append({"role": "assistant", "content": response})
            
            # Speak with streaming (allows barge-in)
            await self._speak_streaming(state, response)
    
    async def _listen(self, state: CallState) -> Optional[str]:
        """Listen for user speech."""
        state.audio_buffer = bytearray()
        state.silence_frames = 0
        state.speech_frames = 0
        state.user_speaking = False
        
        while not state.closed:
            try:
                raw = await asyncio.wait_for(state.ws.receive_text(), timeout=30)
                data = json.loads(raw)
                
                if data.get("event") == "stop":
                    state.closed = True
                    return None
                
                if data.get("event") != "media":
                    continue
                
                # Get audio
                payload = data.get("media", {}).get("payload", "")
                if not payload:
                    continue
                
                audio = base64.b64decode(payload)
                
                # Calculate RMS
                try:
                    linear = audioop.ulaw2lin(audio, 2)
                    rms = audioop.rms(linear, 2)
                except Exception:
                    rms = 0
                
                # Voice Activity Detection
                if not state.user_speaking:
                    if rms >= self.speech_threshold:
                        state.speech_frames += 1
                        if state.speech_frames >= self.min_speech_frames:
                            state.user_speaking = True
                            state.audio_buffer = bytearray(audio)
                            state.silence_frames = 0
                            logger.debug("Speech started", rms=rms)
                    else:
                        state.speech_frames = 0
                else:
                    # Currently speaking
                    state.audio_buffer.extend(audio)
                    
                    if rms < self.silence_threshold:
                        state.silence_frames += 1
                        if state.silence_frames >= self.silence_to_end:
                            # End of speech
                            logger.debug("Speech ended", frames=len(state.audio_buffer) // FRAME_SIZE)
                            break
                    else:
                        state.silence_frames = 0
                    
                    # Max turn length (10 seconds)
                    if len(state.audio_buffer) > FRAME_SIZE * 500:
                        break
                
            except asyncio.TimeoutError:
                # No speech for 30 seconds
                if state.user_speaking and len(state.audio_buffer) > 0:
                    break
                continue
        
        # Transcribe
        if len(state.audio_buffer) < FRAME_SIZE * 5:  # Less than 100ms
            return None
        
        try:
            # Use in-memory transcription (faster - no disk I/O)
            text = await self.stt.transcribe_mulaw_direct(bytes(state.audio_buffer))
            return text.strip() if text else None
        except Exception as e:
            logger.error(f"STT error: {e}")
            return None
    
    async def _speak_streaming(self, state: CallState, text: str):
        """
        Speak with streaming - send audio frame by frame.
        Check for user speech between frames for barge-in.
        """
        if not text or state.closed:
            return
        
        state.is_speaking = True
        state.interrupted = False
        
        try:
            # Generate TTS audio
            audio = await self.tts.synthesize(text, style="neutral")
            if not audio:
                return
            
            # Send frame by frame
            for i in range(0, len(audio), FRAME_SIZE):
                if state.closed or state.interrupted:
                    break
                
                chunk = audio[i:i + FRAME_SIZE]
                if len(chunk) < FRAME_SIZE:
                    chunk += b'\x7f' * (FRAME_SIZE - len(chunk))
                
                # Send frame
                await state.ws.send_text(json.dumps({
                    "event": "media",
                    "streamSid": state.stream_sid,
                    "media": {"payload": base64.b64encode(chunk).decode("ascii")}
                }))
                
                # Small delay to match playback rate
                await asyncio.sleep(FRAME_MS / 1000 * 0.8)  # Slightly faster than realtime
                
                # Check for incoming audio (barge-in detection)
                try:
                    raw = await asyncio.wait_for(state.ws.receive_text(), timeout=0.001)
                    data = json.loads(raw)
                    
                    if data.get("event") == "media":
                        payload = data.get("media", {}).get("payload", "")
                        if payload:
                            user_audio = base64.b64decode(payload)
                            try:
                                linear = audioop.ulaw2lin(user_audio, 2)
                                rms = audioop.rms(linear, 2)
                            except Exception:
                                rms = 0
                            
                            # Detect barge-in (user speaking loudly)
                            if rms > 1500:  # High threshold during playback
                                logger.info("BARGE-IN detected!", rms=rms)
                                state.interrupted = True
                                
                                # Clear Twilio's buffer
                                await state.ws.send_text(json.dumps({
                                    "event": "clear",
                                    "streamSid": state.stream_sid
                                }))
                                
                                # Start capturing user speech
                                state.audio_buffer = bytearray(user_audio)
                                state.user_speaking = True
                                break
                    
                    elif data.get("event") == "stop":
                        state.closed = True
                        break
                        
                except asyncio.TimeoutError:
                    pass  # No message, continue sending
            
        finally:
            state.is_speaking = False
    
    async def _get_llm_response(self, state: CallState) -> str:
        """Get response from LLM."""
        
        system_prompt = f"""You are Sarah, a friendly phone agent from Endeavor Health Services.

You're calling {state.customer_name} about their health coverage.

RULES:
- Keep responses SHORT (1-2 sentences max)
- Be natural and conversational
- If they seem confused, explain briefly
- If they're not interested, respect that and end politely
- If they want to know more, ask if they have coverage currently
- Goal: Find out if they need health insurance help

NEVER:
- Be pushy or aggressive
- Give long explanations
- Repeat yourself
- Sound robotic

Current conversation stage: {'opening' if len(state.history) < 2 else 'mid-call'}
"""
        
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(state.history[-10:])  # Last 10 turns
        
        try:
            response = await self.llm.chat(messages)
            return response.strip()
        except Exception as e:
            logger.error(f"LLM error: {e}")
            return "Sorry, I didn't catch that. Could you say that again?"
