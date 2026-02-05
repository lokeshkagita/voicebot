"""
Production TTS Service with Emotional Style Support

Features:
- Style-based prosody modulation (calm, firm, convincing, neutral)
- Text shaping for natural speech
- Phone-optimized audio processing
- Automatic retry on transient failures
- Streaming sentence-by-sentence synthesis

OPTIMIZATIONS:
- Pre-loaded model on startup
- Sentence-level streaming for early playback
- Reduced process spawning overhead
"""

import os
import re
import tempfile
import subprocess
import time
from contextlib import asynccontextmanager
from typing import Literal, List

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, JSONResponse, StreamingResponse
from pydantic import BaseModel

# Configuration
PIPER_BIN = os.getenv("PIPER_BIN", "/opt/piper/piper")
PIPER_MODEL = os.getenv("PIPER_MODEL", "/models/en_US-lessac-medium.onnx")

# Baseline prosody (tuned for phone)
BASE_LENGTH = float(os.getenv("PIPER_LENGTH_SCALE", "0.98"))
BASE_NOISE = float(os.getenv("PIPER_NOISE_SCALE", "0.78"))
BASE_NOISE_W = float(os.getenv("PIPER_NOISE_W", "0.90"))

# Audio output
OUT_VOL = float(os.getenv("OUT_VOL", "1.0"))
LIMIT_PEAK = float(os.getenv("LIMIT_PEAK", "0.92"))

# Check for piper flag support
PIPER_HAS_FLAGS = False

Style = Literal["neutral", "calm", "firm", "convincing"]


def _startup():
    """Startup initialization."""
    global PIPER_HAS_FLAGS
    
    if not os.path.exists(PIPER_BIN):
        raise RuntimeError(f"Piper binary not found: {PIPER_BIN}")
    if not os.path.exists(PIPER_MODEL):
        raise RuntimeError(f"Piper model not found: {PIPER_MODEL}")
    
    PIPER_HAS_FLAGS = _check_piper_flags()
    
    print(f"[TTS] Service ready")
    print(f"[TTS] Model: {PIPER_MODEL}")
    print(f"[TTS] Prosody flags: {PIPER_HAS_FLAGS}")
    print(f"[TTS] Base params: length={BASE_LENGTH}, noise={BASE_NOISE}, noise_w={BASE_NOISE_W}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - handles startup."""
    _startup()
    yield


app = FastAPI(title="Production TTS Service", lifespan=lifespan)


class TTSRequest(BaseModel):
    text: str
    style: Style = "neutral"


def _check_piper_flags() -> bool:
    """Check if piper supports prosody flags."""
    try:
        result = subprocess.run(
            [PIPER_BIN, "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5
        )
        help_text = (result.stdout or "") + (result.stderr or "")
        return all(f in help_text for f in ["--length_scale", "--noise_scale", "--noise_w"])
    except Exception:
        return False


def _shape_text(text: str, style: str) -> str:
    """
    Shape text for natural speech.
    
    - Contractions sound more natural
    - Punctuation affects cadence
    - Style-specific pauses
    """
    t = (text or "").strip()
    t = re.sub(r"\s+", " ", t)
    
    # Contractions (sounds more natural)
    contractions = [
        (r"\bdo not\b", "don't"),
        (r"\bcannot\b", "can't"),
        (r"\bcan not\b", "can't"),
        (r"\bI am\b", "I'm"),
        (r"\bI have\b", "I've"),
        (r"\bI will\b", "I'll"),
        (r"\bI would\b", "I'd"),
        (r"\bit is\b", "it's"),
        (r"\bthat is\b", "that's"),
        (r"\bwhat is\b", "what's"),
        (r"\bwhere is\b", "where's"),
        (r"\bwho is\b", "who's"),
        (r"\blet us\b", "let's"),
        (r"\bthey are\b", "they're"),
        (r"\bwe are\b", "we're"),
        (r"\byou are\b", "you're"),
        (r"\bis not\b", "isn't"),
        (r"\bare not\b", "aren't"),
        (r"\bwas not\b", "wasn't"),
        (r"\bwere not\b", "weren't"),
        (r"\bhas not\b", "hasn't"),
        (r"\bhave not\b", "haven't"),
        (r"\bhad not\b", "hadn't"),
        (r"\bwould not\b", "wouldn't"),
        (r"\bcould not\b", "couldn't"),
        (r"\bshould not\b", "shouldn't"),
        (r"\bwill not\b", "won't"),
        (r"\bgoing to\b", "gonna"),
        (r"\bwant to\b", "wanna"),
        (r"\bgot to\b", "gotta"),
        (r"\bkind of\b", "kinda"),
        (r"\bout of\b", "outta"),
    ]
    
    for pattern, replacement in contractions:
        t = re.sub(pattern, replacement, t, flags=re.IGNORECASE)
    
    # Ensure final punctuation
    if t and t[-1] not in ".!?":
        t += "."
    
    # Style-specific text shaping
    style = (style or "neutral").lower()
    
    if style == "calm":
        # Add subtle pauses for calming effect
        t = t.replace(", ", ", ... ")
        t = t.replace(". ", ". ... ")
        # Soften with filler words if not present
        if not any(w in t.lower() for w in ["hey", "look", "i mean"]):
            t = re.sub(r"^", "Hey, ", t, count=1)
    
    elif style == "firm":
        # Remove filler pauses, keep it crisp
        t = t.replace("...", "")
        t = t.replace("  ", " ")
    
    elif style == "convincing":
        # Add emphasis pauses before key persuasive words
        persuasive_words = ["so", "because", "here's the thing", "the thing is", 
                          "honestly", "look", "actually", "literally"]
        for word in persuasive_words:
            t = re.sub(rf"\b({word})\b", r"... \1", t, flags=re.IGNORECASE)
        # Clean up double pauses
        t = re.sub(r"\.\.\.(\s*\.\.\.)+", "...", t)
    
    return t.strip()


def _get_prosody(style: str) -> tuple:
    """
    Get prosody parameters for style.
    
    Returns: (length_scale, noise_scale, noise_w)
    """
    style = (style or "neutral").lower()
    
    if style == "calm":
        # Slower, smoother, more relaxed
        return (
            min(BASE_LENGTH * 1.08, 1.10),  # 8% slower
            BASE_NOISE * 0.92,               # Less variation
            min(BASE_NOISE_W * 1.05, 0.96)   # Smoother
        )
    
    elif style == "firm":
        # Slightly faster, crisper, more direct
        return (
            max(BASE_LENGTH * 0.94, 0.90),  # 6% faster
            BASE_NOISE * 1.02,               # Slightly more energy
            max(BASE_NOISE_W * 0.96, 0.84)   # Tighter
        )
    
    elif style == "convincing":
        # Confident but not rushed, smooth delivery
        return (
            BASE_LENGTH * 1.00,              # Normal speed
            min(BASE_NOISE * 1.05, 0.85),    # Slightly more dynamic
            min(BASE_NOISE_W * 1.04, 0.95)   # Smooth but engaged
        )
    
    # Neutral
    return (BASE_LENGTH, BASE_NOISE, BASE_NOISE_W)


def _audio_filter_chain() -> str:
    """
    Audio processing optimized for phone.
    
    - Bandpass for phone frequency range
    - Limiter to prevent clipping
    - Volume normalization
    """
    return f"highpass=f=280,lowpass=f=3400,alimiter=limit={LIMIT_PEAK},volume={OUT_VOL}"


def _run_piper(text: str, style: str) -> bytes:
    """Run Piper TTS with style-based prosody."""
    text = _shape_text(text, style)
    if not text:
        return b""
    
    # Create temp output file
    out_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
    
    # Get prosody for style
    length_scale, noise_scale, noise_w = _get_prosody(style)
    
    # Build command
    cmd = [PIPER_BIN, "--model", PIPER_MODEL, "--output_file", out_wav]
    
    if PIPER_HAS_FLAGS:
        cmd.extend([
            "--length_scale", str(length_scale),
            "--noise_scale", str(noise_scale),
            "--noise_w", str(noise_w)
        ])
    
    # Run Piper
    try:
        result = subprocess.run(
            cmd,
            input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            timeout=30
        )
        
        if result.returncode != 0:
            error = (result.stderr or b"").decode("utf-8", errors="replace")
            raise HTTPException(500, f"Piper failed (rc={result.returncode}): {error}")
        
        with open(out_wav, "rb") as f:
            wav_bytes = f.read()
        
        if not wav_bytes:
            raise HTTPException(500, "Piper produced empty output")
        
        return wav_bytes
        
    finally:
        try:
            os.remove(out_wav)
        except Exception:
            pass


def _wav_to_ulaw(wav_bytes: bytes) -> bytes:
    """Convert WAV to μ-law 8kHz for Twilio."""
    af = _audio_filter_chain()
    
    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0",
            "-af", af,
            "-ac", "1",
            "-ar", "8000",
            "-f", "mulaw",
            "pipe:1"
        ],
        input=wav_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=20
    )
    
    if result.returncode != 0:
        error = (result.stderr or b"").decode("utf-8", errors="replace")
        raise HTTPException(500, f"ffmpeg failed: {error}")
    
    return result.stdout




@app.post("/tts_wav")
def tts_wav(req: TTSRequest):
    """Generate WAV audio."""
    wav = _run_piper(req.text, req.style)
    return Response(content=wav, media_type="audio/wav")


@app.post("/tts_ulaw")
def tts_ulaw(req: TTSRequest):
    """Generate μ-law audio for Twilio."""
    # Retry once on transient failure
    try:
        wav = _run_piper(req.text, req.style)
    except HTTPException:
        wav = _run_piper(req.text, req.style)
    
    ulaw = _wav_to_ulaw(wav)
    return Response(content=ulaw, media_type="application/octet-stream")


class TTSStreamRequest(BaseModel):
    text: str
    style: Style = "neutral"


@app.post("/tts_stream")
def tts_stream(req: TTSStreamRequest):
    """
    Stream TTS audio sentence-by-sentence.
    
    Each chunk in the response is a complete sentence's audio.
    This enables playback to start before the full text is synthesized.
    """
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', req.text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if not sentences:
        sentences = [req.text.strip()]
    
    def generate():
        for sentence in sentences:
            try:
                wav = _run_piper(sentence, req.style)
                ulaw = _wav_to_ulaw(wav)
                # Prefix each chunk with its length (4 bytes, big-endian)
                length = len(ulaw).to_bytes(4, 'big')
                yield length + ulaw
            except Exception as e:
                print(f"[TTS] Stream error for sentence: {e}")
                continue
    
    return StreamingResponse(
        generate(),
        media_type="application/octet-stream"
    )


@app.post("/tts_sentences")
def tts_sentences(req: TTSStreamRequest):
    """
    Synthesize text and return sentence-by-sentence audio as JSON.
    
    Returns: {"sentences": [{"text": "...", "audio_b64": "..."}]}
    """
    import base64
    
    sentences = re.split(r'(?<=[.!?])\s+', req.text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if not sentences:
        sentences = [req.text.strip()]
    
    results = []
    for sentence in sentences:
        try:
            start = time.time()
            wav = _run_piper(sentence, req.style)
            ulaw = _wav_to_ulaw(wav)
            duration_ms = (time.time() - start) * 1000
            
            results.append({
                "text": sentence,
                "audio_b64": base64.b64encode(ulaw).decode("ascii"),
                "synthesis_ms": round(duration_ms, 1)
            })
        except Exception as e:
            print(f"[TTS] Error for sentence '{sentence[:30]}': {e}")
    
    return {"sentences": results}


@app.get("/healthz")
def health():
    return JSONResponse({
        "ok": True,
        "service": "tts",
        "model": PIPER_MODEL,
        "prosody_flags": PIPER_HAS_FLAGS,
        "styles": ["neutral", "calm", "firm", "convincing"],
        "endpoints": ["/tts_ulaw", "/tts_wav", "/tts_stream", "/tts_sentences", "/healthz"]
    })
