"""
Production Adaptive Echo Canceller (AEC)

This implements the NLMS (Normalized Least Mean Squares) algorithm
which is the industry standard for echo cancellation in VoIP.

How it works:
1. We keep a buffer of what we're sending (reference signal)
2. When audio comes in, it contains: user_speech + echo
3. Echo is a delayed, filtered version of our reference
4. We train an adaptive filter to predict the echo
5. We subtract the predicted echo from the input
6. What remains is (mostly) user speech

This is how Speex, WebRTC, and production systems do it.
"""

import numpy as np
from collections import deque
from typing import Tuple, Optional
import time


class AdaptiveEchoCanceller:
    """
    NLMS-based Adaptive Echo Canceller.
    
    This is the same algorithm used in:
    - WebRTC AEC
    - Speex DSP
    - Most VoIP systems
    """
    
    def __init__(
        self,
        sample_rate: int = 8000,
        filter_length_ms: int = 200,      # Echo tail length (how long echo persists)
        step_size: float = 0.5,            # NLMS step size (mu) - learning rate
        regularization: float = 1e-6,      # Prevents division by zero
    ):
        self.sample_rate = sample_rate
        self.filter_length = int(sample_rate * filter_length_ms / 1000)
        self.step_size = step_size
        self.regularization = regularization
        
        # Adaptive filter weights
        self.weights = np.zeros(self.filter_length, dtype=np.float32)
        
        # Reference buffer (what we're sending)
        self.ref_buffer = np.zeros(self.filter_length, dtype=np.float32)
        
        # State tracking
        self.is_playing = False
        self.playback_end_time = 0.0
        self.filter_adapted = False
        self.adaptation_frames = 0
        
        # Double-talk detection
        self.near_end_power = 0.0
        self.far_end_power = 0.0
        self.echo_power = 0.0
        self.dtd_threshold = 0.5  # Double-talk detection threshold
        
        # Performance tracking
        self.erle_db = 0.0  # Echo Return Loss Enhancement
    
    def feed_reference(self, samples: np.ndarray) -> None:
        """
        Feed reference signal (what we're sending out).
        Call this when sending TTS audio.
        """
        # Add to reference buffer
        for sample in samples:
            # Shift buffer left and add new sample
            self.ref_buffer = np.roll(self.ref_buffer, -1)
            self.ref_buffer[-1] = sample
        
        # Update far-end power estimate
        self.far_end_power = 0.99 * self.far_end_power + 0.01 * np.mean(samples ** 2)
        self.is_playing = True
    
    def set_playback_end(self, end_time: float) -> None:
        """Set when playback will end."""
        self.playback_end_time = end_time
    
    def process(self, mic_samples: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Process microphone input and cancel echo.
        
        Args:
            mic_samples: Input samples (may contain echo + speech)
            
        Returns:
            (cleaned_samples, debug_info)
        """
        current_time = time.time()
        self.is_playing = current_time < self.playback_end_time
        
        output = np.zeros_like(mic_samples, dtype=np.float32)
        
        for i, mic_sample in enumerate(mic_samples):
            # Predict echo using adaptive filter
            echo_estimate = np.dot(self.weights, self.ref_buffer)
            
            # Subtract echo estimate from mic input
            error = mic_sample - echo_estimate
            output[i] = error
            
            # === Double-Talk Detection ===
            # Don't adapt filter when user is speaking (double-talk)
            self.near_end_power = 0.99 * self.near_end_power + 0.01 * (error ** 2)
            self.echo_power = 0.99 * self.echo_power + 0.01 * (echo_estimate ** 2)
            
            # Check if this is double-talk
            is_double_talk = False
            if self.far_end_power > 1e-6:
                # If near-end power is much higher than expected echo, it's double-talk
                near_to_echo_ratio = self.near_end_power / (self.echo_power + 1e-10)
                is_double_talk = near_to_echo_ratio > self.dtd_threshold
            
            # === Update Adaptive Filter (NLMS) ===
            # Only adapt when:
            # 1. There's reference signal (far-end active)
            # 2. Not double-talk
            ref_power = np.dot(self.ref_buffer, self.ref_buffer)
            
            if ref_power > 1e-6 and not is_double_talk:
                # NLMS update
                norm_factor = ref_power + self.regularization
                update = self.step_size * error * self.ref_buffer / norm_factor
                self.weights += update
                self.adaptation_frames += 1
                self.filter_adapted = True
            
            # Shift reference buffer for next sample
            self.ref_buffer = np.roll(self.ref_buffer, -1)
            # Note: New reference samples are added via feed_reference()
        
        # Calculate ERLE (Echo Return Loss Enhancement)
        if self.echo_power > 1e-10:
            self.erle_db = 10 * np.log10(self.echo_power / (self.near_end_power + 1e-10))
        
        debug_info = {
            'is_playing': self.is_playing,
            'filter_adapted': self.filter_adapted,
            'adaptation_frames': self.adaptation_frames,
            'erle_db': round(self.erle_db, 1),
            'near_end_power': round(self.near_end_power, 2),
            'far_end_power': round(self.far_end_power, 2),
        }
        
        return output, debug_info
    
    def reset(self) -> None:
        """Reset the filter (but keep learned weights for faster re-convergence)."""
        self.is_playing = False
        self.playback_end_time = 0.0
        # Don't reset weights - they represent learned echo path


class ProductionEchoCanceller:
    """
    Production-ready echo canceller with:
    - Adaptive NLMS echo cancellation
    - Delay estimation (finds echo delay automatically)
    - Residual echo suppression
    - Double-talk handling
    - Non-linear processing for residual echo
    """
    
    def __init__(
        self,
        sample_rate: int = 8000,
        max_delay_ms: int = 300,         # Max echo delay to search
        filter_length_ms: int = 200,     # Echo tail length
        residual_suppression_db: float = -20,  # Suppress residual echo
    ):
        self.sample_rate = sample_rate
        self.max_delay_samples = int(sample_rate * max_delay_ms / 1000)
        self.filter_length = int(sample_rate * filter_length_ms / 1000)
        self.residual_suppression = 10 ** (residual_suppression_db / 20)
        
        # Main AEC
        self.aec = AdaptiveEchoCanceller(
            sample_rate=sample_rate,
            filter_length_ms=filter_length_ms,
        )
        
        # Reference signal history for delay estimation
        self.reference_history = deque(maxlen=self.max_delay_samples + self.filter_length)
        
        # Estimated delay
        self.estimated_delay = 0
        self.delay_confidence = 0.0
        
        # State
        self.playback_end_time = 0.0
        self.frames_processed = 0
        
        # Running buffers for delay estimation
        self.ref_buffer_for_correlation = np.zeros(self.max_delay_samples * 2, dtype=np.float32)
        self.mic_buffer_for_correlation = np.zeros(self.max_delay_samples * 2, dtype=np.float32)
    
    def feed_reference(self, audio_bytes: bytes, duration_ms: float) -> None:
        """Feed TTS audio as reference signal."""
        # Ensure buffer is even length (16-bit samples = 2 bytes each)
        if len(audio_bytes) % 2 != 0:
            audio_bytes = audio_bytes[:-1]
        
        if len(audio_bytes) < 2:
            return
        
        # Convert bytes to samples
        samples = self._bytes_to_float(audio_bytes)
        
        if len(samples) == 0:
            return
        
        # Store in history
        for s in samples:
            self.reference_history.append(s)
        
        # Update correlation buffer
        if len(samples) <= len(self.ref_buffer_for_correlation):
            self.ref_buffer_for_correlation = np.roll(
                self.ref_buffer_for_correlation, -len(samples)
            )
            self.ref_buffer_for_correlation[-len(samples):] = samples[-len(samples):]
        
        # Feed to AEC
        self.aec.feed_reference(samples)
        
        # Set playback timing
        self.playback_end_time = time.time() + (duration_ms / 1000)
        self.aec.set_playback_end(self.playback_end_time)
    
    def process(self, audio_bytes: bytes) -> Tuple[bytes, bool, str]:
        """
        Process incoming audio and remove echo.
        
        Args:
            audio_bytes: Microphone input (PCM16)
            
        Returns:
            (cleaned_audio, is_speech, debug_info)
        """
        current_time = time.time()
        is_playing = current_time < self.playback_end_time
        time_since_end = current_time - self.playback_end_time
        
        # Convert to float
        mic_samples = self._bytes_to_float(audio_bytes)
        
        # Handle empty input
        if len(mic_samples) == 0:
            return audio_bytes, False, "rms=0|empty"
        
        # Update mic buffer for delay estimation
        if len(mic_samples) <= len(self.mic_buffer_for_correlation):
            self.mic_buffer_for_correlation = np.roll(
                self.mic_buffer_for_correlation, -len(mic_samples)
            )
            self.mic_buffer_for_correlation[-len(mic_samples):] = mic_samples
        
        # Estimate delay periodically
        if self.frames_processed % 50 == 0 and is_playing:
            self._estimate_delay()
        
        # Run adaptive echo cancellation
        cleaned, aec_debug = self.aec.process(mic_samples)
        
        # === Residual Echo Suppression ===
        # After AEC, there may still be some residual echo
        # Apply gentle suppression during and shortly after playback
        if len(cleaned) > 0 and (is_playing or time_since_end < 0.5):
            # Calculate signal-to-echo ratio
            mic_power = np.mean(mic_samples ** 2)
            cleaned_power = np.mean(cleaned ** 2)
            
            if mic_power > 1e-6:
                reduction_ratio = cleaned_power / mic_power
                
                # If reduction is significant, AEC is working
                # If not, apply additional suppression
                if reduction_ratio > 0.5:  # AEC didn't help much
                    suppression = 0.3 if is_playing else 0.5 + (time_since_end * 1.0)
                    suppression = min(suppression, 1.0)
                    cleaned = cleaned * suppression
        
        # === Speech Detection ===
        if len(cleaned) > 0:
            cleaned_rms = np.sqrt(np.mean(cleaned ** 2)) * 32768
        else:
            cleaned_rms = 0
        
        # Determine if this is speech
        is_speech = False
        
        if is_playing:
            # During playback - very strict
            # Only detect speech if signal is strong AND very different from reference
            if cleaned_rms > 1500 and aec_debug.get('erle_db', 0) < -3:
                is_speech = True
        elif time_since_end < 1.0:
            # Shortly after playback - moderate
            if cleaned_rms > 800:
                is_speech = True
        else:
            # Long after playback - lenient
            if cleaned_rms > 400:
                is_speech = True
        
        self.frames_processed += 1
        
        # Convert back to bytes
        cleaned_int16 = (cleaned * 32768).astype(np.int16)
        cleaned_bytes = cleaned_int16.tobytes()
        
        debug = f"rms={int(cleaned_rms)}|erle={aec_debug.get('erle_db', 0)}|delay={self.estimated_delay}|playing={is_playing}"
        
        return cleaned_bytes, is_speech, debug
    
    def _estimate_delay(self) -> None:
        """Estimate echo delay using cross-correlation."""
        if len(self.reference_history) < self.max_delay_samples:
            return
        
        ref = self.ref_buffer_for_correlation
        mic = self.mic_buffer_for_correlation
        
        # Cross-correlation
        correlation = np.correlate(mic, ref, mode='valid')
        
        if len(correlation) > 0:
            best_delay = np.argmax(np.abs(correlation))
            max_corr = np.max(np.abs(correlation))
            
            # Normalize
            ref_power = np.sqrt(np.sum(ref ** 2))
            mic_power = np.sqrt(np.sum(mic ** 2))
            
            if ref_power > 1e-6 and mic_power > 1e-6:
                self.delay_confidence = max_corr / (ref_power * mic_power)
                
                if self.delay_confidence > 0.3:
                    self.estimated_delay = best_delay
    
    def _bytes_to_float(self, audio_bytes: bytes) -> np.ndarray:
        """Convert PCM16 bytes to float32 samples."""
        # Ensure even length
        if len(audio_bytes) % 2 != 0:
            audio_bytes = audio_bytes[:-1]
        
        if len(audio_bytes) < 2:
            return np.array([], dtype=np.float32)
        
        try:
            samples = np.frombuffer(audio_bytes, dtype=np.int16)
            return samples.astype(np.float32) / 32768.0
        except Exception:
            return np.array([], dtype=np.float32)
    
    def reset(self) -> None:
        """Reset state but keep learned echo path."""
        self.playback_end_time = 0.0
        self.aec.reset()


class SimpleButEffectiveAEC:
    """
    Simplified AEC that's reliable for production.
    
    Instead of complex adaptive filtering, uses:
    1. Spectral subtraction (remove frequency components similar to TTS)
    2. Timing gates
    3. Confidence scoring
    
    This is less sophisticated but more reliable.
    """
    
    def __init__(self, sample_rate: int = 8000, frame_size: int = 256):
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        
        # TTS spectrum tracking
        self.tts_spectrum = None
        self.tts_spectrum_count = 0
        
        # Timing
        self.playback_end_time = 0.0
        
        # Buffers
        self.input_buffer = np.array([], dtype=np.float32)
    
    def feed_reference(self, audio_bytes: bytes, duration_ms: float) -> None:
        """Feed TTS audio."""
        samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        
        # Process in frames and compute average spectrum
        for i in range(0, len(samples) - self.frame_size, self.frame_size):
            frame = samples[i:i + self.frame_size]
            spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame))))
            
            if self.tts_spectrum is None:
                self.tts_spectrum = spectrum
            else:
                # Running average
                alpha = 0.1
                self.tts_spectrum = alpha * spectrum + (1 - alpha) * self.tts_spectrum
            self.tts_spectrum_count += 1
        
        self.playback_end_time = time.time() + (duration_ms / 1000)
    
    def process(self, audio_bytes: bytes) -> Tuple[bytes, bool, str]:
        """
        Process audio using spectral subtraction.
        """
        current_time = time.time()
        is_playing = current_time < self.playback_end_time
        time_since_end = current_time - self.playback_end_time
        
        samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        
        # Add to buffer
        self.input_buffer = np.concatenate([self.input_buffer, samples])
        
        # Process complete frames
        output = np.array([], dtype=np.float32)
        
        while len(self.input_buffer) >= self.frame_size:
            frame = self.input_buffer[:self.frame_size]
            self.input_buffer = self.input_buffer[self.frame_size:]
            
            # Compute spectrum
            windowed = frame * np.hanning(len(frame))
            spectrum = np.fft.rfft(windowed)
            magnitude = np.abs(spectrum)
            phase = np.angle(spectrum)
            
            # Spectral subtraction during/after playback
            if self.tts_spectrum is not None and (is_playing or time_since_end < 1.0):
                # Subtract TTS spectrum (with over-subtraction factor)
                if is_playing:
                    subtraction_factor = 2.0  # Aggressive during playback
                else:
                    subtraction_factor = 1.0 + (1.0 - time_since_end)  # Fade out
                
                # Ensure same length
                min_len = min(len(magnitude), len(self.tts_spectrum))
                
                # Subtract
                cleaned_magnitude = magnitude.copy()
                cleaned_magnitude[:min_len] = np.maximum(
                    0,
                    magnitude[:min_len] - subtraction_factor * self.tts_spectrum[:min_len]
                )
                
                # Reconstruct
                cleaned_spectrum = cleaned_magnitude * np.exp(1j * phase)
                cleaned_frame = np.fft.irfft(cleaned_spectrum, n=self.frame_size)
            else:
                cleaned_frame = frame
            
            output = np.concatenate([output, cleaned_frame])
        
        # Calculate RMS of cleaned signal
        if len(output) > 0:
            cleaned_rms = np.sqrt(np.mean(output ** 2)) * 32768
        else:
            cleaned_rms = 0
        
        # Speech detection
        is_speech = False
        if is_playing:
            is_speech = cleaned_rms > 1200
        elif time_since_end < 1.0:
            is_speech = cleaned_rms > 600
        else:
            is_speech = cleaned_rms > 350
        
        # Convert back
        output_int16 = (output * 32768).astype(np.int16)
        output_bytes = output_int16.tobytes()
        
        debug = f"rms={int(cleaned_rms)}|playing={is_playing}|since_end={time_since_end:.1f}"
        
        return output_bytes, is_speech, debug
    
    def reset(self) -> None:
        self.playback_end_time = 0.0
        self.input_buffer = np.array([], dtype=np.float32)
