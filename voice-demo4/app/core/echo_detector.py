"""
Spectral Echo Detection

Instead of trying to cancel echo, we DETECT if incoming audio
is echo vs real speech by comparing spectral characteristics.

Key insight: Echo of our TTS will have similar frequency profile
to what we sent. Real user speech will be different.

This is simpler and more reliable than full AEC.
"""

import numpy as np
from collections import deque
from typing import Tuple, Optional
import struct
import time


class SpectralEchoDetector:
    """
    Detects if incoming audio is echo or real speech using spectral analysis.
    
    How it works:
    1. Keep a buffer of what we're playing (reference)
    2. When audio comes in, compute its frequency spectrum
    3. Compare to reference spectrum
    4. High correlation = echo, low correlation = real speech
    """
    
    def __init__(
        self,
        sample_rate: int = 8000,
        frame_size: int = 160,  # 20ms at 8kHz
        correlation_threshold: float = 0.6,  # Above this = probably echo
        history_seconds: float = 2.0,  # How much TTS audio to remember
    ):
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.correlation_threshold = correlation_threshold
        
        # Reference buffer - what we're playing
        history_frames = int(history_seconds * sample_rate / frame_size)
        self.reference_spectra = deque(maxlen=history_frames)
        
        # Timing
        self.playback_end_time = 0.0
        self.last_reference_time = 0.0
        
        # FFT settings
        self.fft_size = 256
        self.freq_bins = self.fft_size // 2
        
        # Running average of TTS spectrum (what our voice sounds like)
        self.tts_spectrum_avg = None
        self.tts_spectrum_count = 0
    
    def feed_reference(self, audio_bytes: bytes) -> None:
        """
        Feed audio we're sending out (TTS) as reference.
        Call this when queueing TTS audio.
        """
        samples = self._bytes_to_samples(audio_bytes)
        
        # Process in frame_size chunks
        for i in range(0, len(samples) - self.fft_size, self.frame_size):
            chunk = samples[i:i + self.fft_size]
            if len(chunk) == self.fft_size:
                spectrum = self._compute_spectrum(chunk)
                self.reference_spectra.append(spectrum)
                
                # Update running average
                if self.tts_spectrum_avg is None:
                    self.tts_spectrum_avg = spectrum.copy()
                else:
                    alpha = 0.1  # Smoothing factor
                    self.tts_spectrum_avg = alpha * spectrum + (1 - alpha) * self.tts_spectrum_avg
                self.tts_spectrum_count += 1
        
        self.last_reference_time = time.time()
    
    def set_playback_end(self, end_time: float) -> None:
        """Set when playback will end."""
        self.playback_end_time = end_time
    
    def is_echo(self, audio_bytes: bytes) -> Tuple[bool, float, str]:
        """
        Check if incoming audio is echo or real speech.
        
        Returns:
            (is_echo, correlation, debug_info)
        """
        current_time = time.time()
        
        # If we haven't played anything, can't be echo
        if self.tts_spectrum_avg is None or self.tts_spectrum_count < 10:
            return False, 0.0, "no_reference"
        
        # If playback ended long ago, probably not echo
        time_since_end = current_time - self.playback_end_time
        if time_since_end > 1.5:  # 1.5 seconds after playback
            return False, 0.0, f"playback_ended_{time_since_end:.1f}s"
        
        # Convert incoming audio
        samples = self._bytes_to_samples(audio_bytes)
        if len(samples) < self.fft_size:
            return False, 0.0, "too_short"
        
        # Compute spectrum of incoming audio
        incoming_spectrum = self._compute_spectrum(samples[:self.fft_size])
        
        # Compare to our TTS spectrum
        correlation = self._spectral_correlation(incoming_spectrum, self.tts_spectrum_avg)
        
        # Also check against recent reference frames
        max_recent_corr = 0.0
        for ref_spectrum in list(self.reference_spectra)[-20:]:  # Last 20 frames
            corr = self._spectral_correlation(incoming_spectrum, ref_spectrum)
            max_recent_corr = max(max_recent_corr, corr)
        
        # Use the higher of average or recent correlation
        final_correlation = max(correlation, max_recent_corr * 0.8)
        
        is_echo = final_correlation > self.correlation_threshold
        
        debug = f"corr={final_correlation:.2f}|recent={max_recent_corr:.2f}|since_end={time_since_end:.1f}s"
        
        return is_echo, final_correlation, debug
    
    def _compute_spectrum(self, samples: np.ndarray) -> np.ndarray:
        """Compute normalized magnitude spectrum."""
        # Apply Hanning window
        windowed = samples * np.hanning(len(samples))
        
        # FFT
        fft = np.fft.rfft(windowed, n=self.fft_size)
        magnitude = np.abs(fft)
        
        # Normalize
        magnitude = magnitude / (np.max(magnitude) + 1e-10)
        
        return magnitude
    
    def _spectral_correlation(self, spec1: np.ndarray, spec2: np.ndarray) -> float:
        """Compute correlation between two spectra."""
        # Ensure same length
        min_len = min(len(spec1), len(spec2))
        s1 = spec1[:min_len]
        s2 = spec2[:min_len]
        
        # Normalize
        s1 = s1 - np.mean(s1)
        s2 = s2 - np.mean(s2)
        
        # Correlation
        norm1 = np.linalg.norm(s1)
        norm2 = np.linalg.norm(s2)
        
        if norm1 < 1e-10 or norm2 < 1e-10:
            return 0.0
        
        correlation = np.dot(s1, s2) / (norm1 * norm2)
        
        return max(0.0, correlation)  # Clamp to [0, 1]
    
    def _bytes_to_samples(self, audio_bytes: bytes) -> np.ndarray:
        """Convert audio bytes to float samples."""
        n_samples = len(audio_bytes) // 2
        if n_samples == 0:
            return np.array([], dtype=np.float32)
        samples = np.frombuffer(audio_bytes[:n_samples * 2], dtype=np.int16)
        return samples.astype(np.float32) / 32768.0
    
    def reset(self) -> None:
        """Reset state (but keep learned TTS spectrum)."""
        self.reference_spectra.clear()
        self.playback_end_time = 0.0


class HybridEchoDetector:
    """
    Combines multiple methods for robust echo detection:
    1. Timing-based (during/after playback)
    2. RMS-based (echo is often louder)
    3. Spectral-based (echo sounds like TTS)
    4. Silero VAD (is it speech at all?)
    """
    
    def __init__(self, sample_rate: int = 8000):
        self.sample_rate = sample_rate
        self.spectral = SpectralEchoDetector(sample_rate=sample_rate)
        
        # Timing
        self.playback_start_time = 0.0
        self.playback_end_time = 0.0
        
        # RMS tracking
        self.tts_rms_history = deque(maxlen=50)
        self.tts_rms_avg = 0.0
    
    def feed_tts(self, audio_bytes: bytes, duration_ms: float) -> None:
        """Feed TTS audio we're about to play."""
        self.playback_start_time = time.time()
        self.playback_end_time = self.playback_start_time + (duration_ms / 1000)
        
        # Feed to spectral detector
        self.spectral.feed_reference(audio_bytes)
        self.spectral.set_playback_end(self.playback_end_time)
        
        # Track RMS
        samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        if len(samples) > 0:
            rms = np.sqrt(np.mean(samples ** 2))
            self.tts_rms_history.append(rms)
            self.tts_rms_avg = np.mean(self.tts_rms_history)
    
    def is_user_speech(self, audio_bytes: bytes, rms: int, vad_prob: float = 0.0) -> Tuple[bool, str]:
        """
        Determine if audio is real user speech (not echo).
        
        Args:
            audio_bytes: Incoming audio
            rms: Pre-computed RMS
            vad_prob: Speech probability from Silero VAD (0-1)
        
        Returns:
            (is_user_speech, reason)
        """
        # === Rule 0: Minimum RMS gate - filter AC/background noise ===
        MIN_SPEECH_RMS = 600
        if rms < MIN_SPEECH_RMS:
            return False, f"low_rms|rms={rms}"
        
        current_time = time.time()
        time_since_start = current_time - self.playback_start_time
        time_since_end = current_time - self.playback_end_time
        is_during_playback = current_time < self.playback_end_time
        
        # === Rule 1: First 300ms of playback - always echo ===
        if is_during_playback and time_since_start < 0.3:
            return False, "early_playback"
        
        # === Rule 2: Spectral correlation ===
        is_echo, correlation, spectral_debug = self.spectral.is_echo(audio_bytes)
        
        # === Rule 3: RMS comparison ===
        # Echo often has similar RMS to TTS
        # Add small epsilon to avoid division by zero
        rms_ratio = rms / (self.tts_rms_avg + 1e-6) if self.tts_rms_avg > 0 else 1.0
        rms_suspicious = 0.5 < rms_ratio < 2.0  # Very similar to TTS RMS
        
        # === Decision Matrix ===
        
        # During playback
        if is_during_playback:
            # Need ALL of: high VAD confidence, low spectral correlation, different RMS
            if vad_prob > 0.85 and correlation < 0.4 and not rms_suspicious:
                return True, f"barge_in|vad={vad_prob:.2f}|corr={correlation:.2f}"
            return False, f"during_playback|vad={vad_prob:.2f}|corr={correlation:.2f}"
        
        # Just after playback (0-1 second)
        if time_since_end < 1.0:
            # Echo fading - be cautious
            if is_echo:
                return False, f"echo_detected|{spectral_debug}"
            if vad_prob > 0.6 and correlation < 0.5:
                return True, f"post_playback_speech|vad={vad_prob:.2f}|corr={correlation:.2f}"
            return False, f"uncertain|vad={vad_prob:.2f}|corr={correlation:.2f}"
        
        # Long after playback - trust VAD
        if vad_prob > 0.4:
            return True, f"speech|vad={vad_prob:.2f}"
        
        return False, f"silence|vad={vad_prob:.2f}"
    
    def reset(self) -> None:
        """Reset for new turn."""
        self.spectral.reset()
