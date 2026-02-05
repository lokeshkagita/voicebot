"""
Silero VAD Integration

Silero VAD is a pre-trained voice activity detector that:
- Distinguishes real speech from noise/echo
- Works on CPU
- Very fast (~1ms per frame)
- High accuracy

Install: pip install silero-vad torch torchaudio
"""

import torch
import numpy as np
from typing import Tuple, Optional
from collections import deque
import time

# Lazy load model
_vad_model = None
_vad_utils = None


def get_vad_model():
    """Load Silero VAD model (cached)."""
    global _vad_model, _vad_utils
    
    if _vad_model is None:
        # Load model from torch hub
        model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=True  # Use ONNX for faster CPU inference
        )
        _vad_model = model
        _vad_utils = utils
    
    return _vad_model, _vad_utils


class SileroVAD:
    """
    Silero VAD wrapper for real-time speech detection.
    
    Features:
    - Detects speech vs silence/noise
    - Handles echo rejection when combined with timing
    - Provides speech probability (0.0 - 1.0)
    
    Note: Silero VAD requires specific chunk sizes:
    - 256 samples at 8kHz (32ms)
    - 512 samples at 16kHz (32ms)
    """
    
    def __init__(
        self,
        sample_rate: int = 8000,
        threshold: float = 0.65,          # Speech probability threshold (raised to filter AC/background noise)
        min_speech_ms: int = 150,         # Minimum speech duration (raised to filter noise bursts)
        min_silence_ms: int = 350,        # Minimum silence to end speech
        min_rms: int = 600,               # Minimum RMS to consider as potential speech
    ):
        self.sample_rate = sample_rate
        self.threshold = threshold
        
        # Silero requires exactly 256 samples at 8kHz or 512 at 16kHz
        if sample_rate == 8000:
            self.window_size_samples = 256  # 32ms
        elif sample_rate == 16000:
            self.window_size_samples = 512  # 32ms
        else:
            raise ValueError(f"Unsupported sample rate: {sample_rate}. Use 8000 or 16000.")
        
        self.window_size_ms = int(self.window_size_samples * 1000 / sample_rate)
        self.min_speech_frames = max(1, min_speech_ms // self.window_size_ms)
        self.min_silence_frames = max(1, min_silence_ms // self.window_size_ms)
        self.min_rms = min_rms
        
        # Load model
        self.model, self.utils = get_vad_model()
        
        # State
        self.is_speech = False
        self.speech_frames = 0
        self.silence_frames = 0
        self.buffer = np.array([], dtype=np.float32)
        
        # Echo protection
        self.playback_end_time = 0.0
        self.echo_protection_ms = 500  # Ignore VAD for 500ms after playback
    
    def set_playback_end(self, end_time: float) -> None:
        """Set when TTS playback will end."""
        self.playback_end_time = end_time
    
    def reset(self) -> None:
        """Reset VAD state."""
        self.is_speech = False
        self.speech_frames = 0
        self.silence_frames = 0
        self.buffer = np.array([], dtype=np.float32)
        # reset_states() only available on non-ONNX models
        if hasattr(self.model, 'reset_states'):
            self.model.reset_states()
    
    def process_chunk(self, audio_bytes: bytes) -> Tuple[bool, float, str]:
        """
        Process audio chunk and detect speech.
        
        Args:
            audio_bytes: Raw audio bytes (16-bit PCM)
            
        Returns:
            (is_speech, probability, state)
            - is_speech: True if user is speaking
            - probability: Speech probability 0.0-1.0
            - state: Current state string for debugging
        """
        current_time = time.time()
        
        # Echo protection - don't detect speech right after playback
        time_since_playback = current_time - self.playback_end_time
        if time_since_playback < (self.echo_protection_ms / 1000):
            return False, 0.0, f"echo_protection|{int(time_since_playback*1000)}ms"
        
        # Convert bytes to float32 samples
        samples = self._bytes_to_float(audio_bytes)
        
        # === RMS Gate: Filter out low-energy noise (AC, background hum) ===
        # RMS is computed on int16 scale (multiply by 32768)
        rms = int(np.sqrt(np.mean(samples ** 2)) * 32768)
        if rms < self.min_rms:
            # Too quiet to be real speech - reset speech counter
            self.speech_frames = 0
            return False, 0.0, f"low_rms|rms={rms}|thresh={self.min_rms}"
        
        # Add to buffer
        self.buffer = np.concatenate([self.buffer, samples])
        
        # Process complete windows (must be exactly window_size_samples)
        prob = 0.0
        state = "buffering"
        
        while len(self.buffer) >= self.window_size_samples:
            window = self.buffer[:self.window_size_samples]
            self.buffer = self.buffer[self.window_size_samples:]
            
            # Run VAD
            prob = self._get_speech_prob(window)
            is_speech_frame = prob >= self.threshold
            
            # State machine
            if not self.is_speech:
                if is_speech_frame:
                    self.speech_frames += 1
                    self.silence_frames = 0
                    if self.speech_frames >= self.min_speech_frames:
                        self.is_speech = True
                        state = f"speech_start|prob={prob:.2f}"
                    else:
                        state = f"maybe_speech|frames={self.speech_frames}|prob={prob:.2f}"
                else:
                    self.speech_frames = 0
                    state = f"silence|prob={prob:.2f}"
            else:
                if not is_speech_frame:
                    self.silence_frames += 1
                    self.speech_frames = 0
                    if self.silence_frames >= self.min_silence_frames:
                        self.is_speech = False
                        state = f"speech_end|prob={prob:.2f}"
                    else:
                        state = f"maybe_silence|frames={self.silence_frames}|prob={prob:.2f}"
                else:
                    self.silence_frames = 0
                    state = f"speaking|prob={prob:.2f}"
        
        return self.is_speech, prob, state
    
    def _get_speech_prob(self, samples: np.ndarray) -> float:
        """Get speech probability from model."""
        # Ensure correct length
        if len(samples) != self.window_size_samples:
            return 0.0
        
        # Convert to tensor
        tensor = torch.from_numpy(samples).float()
        
        # Run model
        with torch.no_grad():
            prob = self.model(tensor, self.sample_rate).item()
        
        return prob
    
    def _bytes_to_float(self, audio_bytes: bytes) -> np.ndarray:
        """Convert audio bytes to float32 samples normalized to [-1, 1]."""
        # Assume 16-bit PCM
        samples = np.frombuffer(audio_bytes, dtype=np.int16)
        return samples.astype(np.float32) / 32768.0


class SimpleWebRTCVAD:
    """
    Fallback: Simple WebRTC VAD wrapper.
    
    Less accurate than Silero but very fast and lightweight.
    Install: pip install webrtcvad
    """
    
    def __init__(
        self,
        sample_rate: int = 8000,
        aggressiveness: int = 3,  # 0-3, higher = more aggressive
        min_speech_ms: int = 100,
        min_silence_ms: int = 300,
        frame_ms: int = 20,
    ):
        import webrtcvad
        
        self.vad = webrtcvad.Vad(aggressiveness)
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_bytes = int(sample_rate * 2 * frame_ms / 1000)  # 16-bit = 2 bytes
        
        self.min_speech_frames = max(1, min_speech_ms // frame_ms)
        self.min_silence_frames = max(1, min_silence_ms // frame_ms)
        
        self.is_speech = False
        self.speech_frames = 0
        self.silence_frames = 0
        self.buffer = b""
        
        self.playback_end_time = 0.0
        self.echo_protection_ms = 500
    
    def set_playback_end(self, end_time: float) -> None:
        self.playback_end_time = end_time
    
    def reset(self) -> None:
        self.is_speech = False
        self.speech_frames = 0
        self.silence_frames = 0
        self.buffer = b""
    
    def process_chunk(self, audio_bytes: bytes) -> Tuple[bool, float, str]:
        """Process audio and detect speech."""
        current_time = time.time()
        
        # Echo protection
        time_since_playback = current_time - self.playback_end_time
        if time_since_playback < (self.echo_protection_ms / 1000):
            return False, 0.0, f"echo_protection|{int(time_since_playback*1000)}ms"
        
        # Add to buffer
        self.buffer += audio_bytes
        
        state = "buffering"
        prob = 0.0
        
        # Process complete frames
        while len(self.buffer) >= self.frame_bytes:
            frame = self.buffer[:self.frame_bytes]
            self.buffer = self.buffer[self.frame_bytes:]
            
            # Run VAD
            try:
                is_speech_frame = self.vad.is_speech(frame, self.sample_rate)
                prob = 1.0 if is_speech_frame else 0.0
            except Exception:
                is_speech_frame = False
                prob = 0.0
            
            # State machine (same as Silero)
            if not self.is_speech:
                if is_speech_frame:
                    self.speech_frames += 1
                    self.silence_frames = 0
                    if self.speech_frames >= self.min_speech_frames:
                        self.is_speech = True
                        state = "speech_start"
                    else:
                        state = f"maybe_speech|{self.speech_frames}"
                else:
                    self.speech_frames = 0
                    state = "silence"
            else:
                if not is_speech_frame:
                    self.silence_frames += 1
                    self.speech_frames = 0
                    if self.silence_frames >= self.min_silence_frames:
                        self.is_speech = False
                        state = "speech_end"
                    else:
                        state = f"maybe_silence|{self.silence_frames}"
                else:
                    self.silence_frames = 0
                    state = "speaking"
        
        return self.is_speech, prob, state


def get_vad(use_silero: bool = True, **kwargs):
    """
    Get a VAD instance.
    
    Args:
        use_silero: If True, use Silero VAD (better). If False, use WebRTC VAD.
    """
    if use_silero:
        try:
            return SileroVAD(**kwargs)
        except Exception as e:
            print(f"Failed to load Silero VAD: {e}, falling back to WebRTC")
            return SimpleWebRTCVAD(**kwargs)
    else:
        return SimpleWebRTCVAD(**kwargs)
