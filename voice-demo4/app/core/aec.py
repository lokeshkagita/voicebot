"""
Acoustic Echo Cancellation (AEC) Module

Uses a simple but effective approach:
1. Keep a buffer of what we sent (reference signal)
2. Correlate incoming audio with reference
3. Subtract the correlated portion (echo)
4. What remains is the user's voice

This is a simplified NLMS (Normalized Least Mean Squares) adaptive filter.
"""

import numpy as np
from collections import deque
from typing import Optional, Tuple
import struct
import time

class AcousticEchoCanceller:
    """
    Simple but effective AEC using adaptive filtering.
    
    Works by:
    1. Tracking what audio we send out
    2. When audio comes in, checking if it correlates with what we sent
    3. If it correlates highly = echo, subtract it
    4. If it doesn't correlate = real user speech
    """
    
    def __init__(
        self,
        sample_rate: int = 8000,
        frame_size: int = 160,  # 20ms at 8kHz
        filter_length: int = 800,  # 100ms of filter taps
        step_size: float = 0.1,
        echo_threshold: float = 0.3,  # Correlation threshold to detect echo
    ):
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.filter_length = filter_length
        self.step_size = step_size
        self.echo_threshold = echo_threshold
        
        # Adaptive filter weights
        self.weights = np.zeros(filter_length, dtype=np.float32)
        
        # Reference buffer (what we sent out)
        self.ref_buffer = deque(maxlen=filter_length + frame_size)
        for _ in range(filter_length + frame_size):
            self.ref_buffer.append(0.0)
        
        # Timing
        self.last_ref_time = 0.0
        self.is_playing = False
        
        # Stats
        self.echo_detected_count = 0
        self.clean_speech_count = 0
    
    def feed_reference(self, audio_bytes: bytes) -> None:
        """
        Feed the audio we're sending out (reference for echo cancellation).
        Call this when sending TTS audio to Twilio.
        """
        # Convert bytes to samples
        samples = self._bytes_to_samples(audio_bytes)
        
        # Add to reference buffer
        for sample in samples:
            self.ref_buffer.append(sample)
        
        self.last_ref_time = time.time()
        self.is_playing = True
    
    def mark_playback_ended(self) -> None:
        """Mark that we've stopped sending audio."""
        self.is_playing = False
    
    def process(self, audio_bytes: bytes) -> Tuple[bytes, bool, float]:
        """
        Process incoming audio and cancel echo.
        
        Args:
            audio_bytes: Raw audio from user's microphone
            
        Returns:
            (processed_audio, is_user_speaking, echo_level)
            - processed_audio: Echo-cancelled audio
            - is_user_speaking: True if real user speech detected
            - echo_level: 0.0-1.0 indicating how much was echo
        """
        # Convert to samples
        samples = self._bytes_to_samples(audio_bytes)
        n_samples = len(samples)
        
        if n_samples == 0:
            return audio_bytes, False, 0.0
        
        # Get reference signal
        ref = np.array(list(self.ref_buffer)[-self.filter_length:], dtype=np.float32)
        
        # If reference is silent, no echo to cancel
        ref_power = np.mean(ref ** 2)
        if ref_power < 100:  # Very quiet reference
            rms = np.sqrt(np.mean(samples ** 2))
            is_speech = rms > 300
            return audio_bytes, is_speech, 0.0
        
        # Apply adaptive filter to estimate echo
        output = np.zeros(n_samples, dtype=np.float32)
        
        for i in range(n_samples):
            # Get reference window
            if i < self.filter_length:
                if i > 0:
                    ref_window = np.concatenate([
                        ref[-(self.filter_length - i):],
                        samples[:i]
                    ])
                else:
                    ref_window = ref[-self.filter_length:]
            else:
                ref_window = samples[i - self.filter_length:i]
            
            if len(ref_window) < self.filter_length:
                ref_window = np.pad(ref_window, (self.filter_length - len(ref_window), 0))
            
            # Estimate echo
            echo_estimate = np.dot(self.weights, ref_window)
            
            # Subtract echo
            error = samples[i] - echo_estimate
            output[i] = error
            
            # Update filter (NLMS)
            norm = np.dot(ref_window, ref_window) + 1e-6
            self.weights += (self.step_size * error * ref_window) / norm
        
        # Calculate echo correlation
        input_power = np.mean(samples ** 2)
        output_power = np.mean(output ** 2)
        
        if input_power > 0:
            echo_reduction = 1.0 - (output_power / input_power)
            echo_reduction = max(0.0, min(1.0, echo_reduction))
        else:
            echo_reduction = 0.0
        
        # Determine if this is real user speech
        output_rms = np.sqrt(output_power)
        
        # If we reduced a lot of power AND remaining is quiet = mostly echo
        # If remaining is loud = user is speaking
        is_user_speaking = output_rms > 400 and echo_reduction < 0.7
        
        # Convert back to bytes
        processed_bytes = self._samples_to_bytes(output)
        
        # Update stats
        if is_user_speaking:
            self.clean_speech_count += 1
        elif echo_reduction > 0.3:
            self.echo_detected_count += 1
        
        return processed_bytes, is_user_speaking, echo_reduction
    
    def _bytes_to_samples(self, audio_bytes: bytes) -> np.ndarray:
        """Convert raw bytes to numpy array of samples."""
        # Assuming 16-bit signed PCM
        n_samples = len(audio_bytes) // 2
        if n_samples == 0:
            return np.array([], dtype=np.float32)
        
        samples = struct.unpack(f'{n_samples}h', audio_bytes[:n_samples * 2])
        return np.array(samples, dtype=np.float32)
    
    def _samples_to_bytes(self, samples: np.ndarray) -> bytes:
        """Convert numpy array back to bytes."""
        # Clip to valid range
        samples = np.clip(samples, -32768, 32767).astype(np.int16)
        return struct.pack(f'{len(samples)}h', *samples)
    
    def reset(self) -> None:
        """Reset the filter state."""
        self.weights = np.zeros(self.filter_length, dtype=np.float32)
        # Clear and reinitialize the reference buffer
        self.ref_buffer.clear()
        for _ in range(self.filter_length + self.frame_size):
            self.ref_buffer.append(0.0)
        self.is_playing = False


class SimpleEchoGate:
    """
    Simpler approach: Just gate audio based on timing and energy.
    
    This is less sophisticated than full AEC but more reliable:
    - Track when we're playing audio
    - During playback, require MUCH higher energy to detect speech
    - Use timing to determine echo vs real speech
    """
    
    def __init__(
        self,
        playback_threshold: int = 3500,   # RMS threshold during playback (raised)
        silence_threshold: int = 700,      # RMS threshold when silent (raised to filter AC noise)
        echo_decay_ms: int = 250,          # How long echo lingers after playback
        min_speech_frames: int = 4,        # Minimum consecutive frames for speech (raised)
    ):
        self.playback_threshold = playback_threshold
        self.silence_threshold = silence_threshold
        self.echo_decay_ms = echo_decay_ms
        self.min_speech_frames = min_speech_frames
        
        # State
        self.playback_end_time = 0.0
        self.consecutive_speech_frames = 0
        self.is_speaking = False
    
    def set_playback_end(self, end_time: float) -> None:
        """Set when playback will end."""
        self.playback_end_time = end_time
    
    def process_frame(self, rms: int) -> Tuple[bool, str]:
        """
        Process an audio frame.
        
        Returns:
            (is_user_speech, reason)
        """
        current_time = time.time()
        
        # Are we in echo danger zone?
        time_since_playback_end = current_time - self.playback_end_time
        in_playback = time_since_playback_end < 0
        in_echo_decay = 0 <= time_since_playback_end < (self.echo_decay_ms / 1000)
        
        # Determine threshold based on state
        if in_playback:
            threshold = self.playback_threshold
            state = "playback"
        elif in_echo_decay:
            # Gradually reduce threshold during decay
            decay_factor = time_since_playback_end / (self.echo_decay_ms / 1000)
            threshold = int(self.playback_threshold * (1 - decay_factor) + 
                          self.silence_threshold * decay_factor)
            state = "echo_decay"
        else:
            threshold = self.silence_threshold
            state = "silence"
        
        # Check if this frame is speech
        is_speech_frame = rms >= threshold
        
        if is_speech_frame:
            self.consecutive_speech_frames += 1
        else:
            self.consecutive_speech_frames = 0
        
        # Require consecutive frames to confirm speech
        is_confirmed_speech = self.consecutive_speech_frames >= self.min_speech_frames
        
        return is_confirmed_speech, f"{state}|rms={rms}|thresh={threshold}|consec={self.consecutive_speech_frames}"
    
    def reset(self) -> None:
        """Reset state."""
        self.playback_end_time = 0.0
        self.consecutive_speech_frames = 0
        self.is_speaking = False
