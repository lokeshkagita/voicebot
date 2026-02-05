"""
Whisper STT Service - Production Ready

OPTIMIZATIONS:
- In-memory audio processing (no disk I/O for /stt_bytes endpoint)
- Reduced timeout for faster failure detection
- Connection keep-alive
- Optimized Whisper parameters for speed over accuracy

LATENCY GUIDE:
- tiny:    ~300-500ms on CPU, WER ~10% (fastest, less accurate)
- base:    ~500-800ms on CPU, WER ~7%  (good balance for voice agents)
- small:   ~1-2s on CPU, WER ~6%
- medium:  ~2-4s on CPU, WER ~5.5%
- large-v3: ~4-6s on CPU, WER ~5.2% (too slow for real-time on CPU!)

For production: Use GPU with 'small' or external service (Deepgram/AssemblyAI)
"""
import os
import io
import tempfile
import shutil
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse

# Configuration - optimized for production
# WHISPER_SIZE: 'small' recommended for GPU, 'base' for CPU-only
# WHISPER_DEVICE: 'cuda' for GPU instances, 'cpu' otherwise
WHISPER_SIZE = os.getenv("WHISPER_SIZE", "small")  # 'small' = good accuracy + reasonable speed on GPU
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")  # Use 'cuda' on AWS g4dn/g5 instances
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "4"))
TIMEOUT_SEC = int(os.getenv("TIMEOUT_SEC", "10"))

# Global state
_model = None
_executor: Optional[ThreadPoolExecutor] = None
_semaphore: Optional[asyncio.Semaphore] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - handles startup and shutdown."""
    global _executor, _semaphore
    
    _executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT)
    _semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    
    # Pre-load model
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(_executor, _init_model)
    
    print(f"[STT] Service ready (max_concurrent={MAX_CONCURRENT})")
    
    yield
    
    # Shutdown
    if _executor:
        _executor.shutdown(wait=False)


app = FastAPI(title="Whisper STT Service", lifespan=lifespan)


def _get_compute_type(device: str) -> str:
    """Get best compute type for device."""
    if device == "cuda":
        return "float16"
    return "int8"


def _init_model():
    """Initialize Whisper model."""
    global _model
    
    if _model is not None:
        return _model
    
    from faster_whisper import WhisperModel
    
    compute_type = _get_compute_type(WHISPER_DEVICE)
    
    print(f"[STT] Loading {WHISPER_SIZE} model on {WHISPER_DEVICE} with {compute_type}")
    
    _model = WhisperModel(
        WHISPER_SIZE,
        device=WHISPER_DEVICE,
        compute_type=compute_type
    )
    
    print(f"[STT] Model loaded successfully")
    return _model


def _transcribe_sync(file_path: str) -> str:
    """Synchronous transcription from file path (runs in thread pool)."""
    model = _init_model()
    
    try:
        # OPTIMIZED FOR SPEED: Using greedy decoding (beam_size=1)
        # This is ~2-3x faster than beam_size=3 with minimal accuracy loss
        # For phone audio quality, higher beam sizes don't help much anyway
        segments, info = model.transcribe(
            file_path,
            vad_filter=True,
            language="en",
            condition_on_previous_text=False,
            beam_size=1,          # Greedy decoding - MUCH faster
            best_of=1,            # Single pass
            temperature=0.0,      # Deterministic
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.5,  # Slightly more sensitive
            word_timestamps=False,    # Disable for speed
        )
        
        text = "".join(seg.text for seg in segments).strip()
        return text
        
    except ValueError:
        return ""
    except Exception as e:
        print(f"[STT] Transcription error: {e}")
        raise


def _transcribe_buffer_sync(audio_buffer: io.BytesIO) -> str:
    """
    Synchronous transcription from in-memory buffer.
    This avoids disk I/O for lower latency.
    
    SPEED OPTIMIZATIONS:
    - beam_size=1: Greedy decoding (~2-3x faster)
    - best_of=1: No multiple hypotheses
    - word_timestamps=False: Skip timestamp calculation
    """
    model = _init_model()
    
    try:
        # Reset buffer position
        audio_buffer.seek(0)
        
        segments, info = model.transcribe(
            audio_buffer,
            vad_filter=True,
            language="en",
            condition_on_previous_text=False,
            beam_size=1,          # Greedy decoding - MUCH faster
            best_of=1,            # Single pass  
            temperature=0.0,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.5,  # Slightly more sensitive
            word_timestamps=False,    # Disable for speed
        )
        
        text = "".join(seg.text for seg in segments).strip()
        return text
        
    except ValueError:
        return ""
    except Exception as e:
        print(f"[STT] Buffer transcription error: {e}")
        raise




@app.post("/stt")
async def transcribe(file: UploadFile = File(...)):
    """Transcribe audio file to text."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    suffix = os.path.splitext(file.filename)[1] or ".wav"
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = tmp.name
        shutil.copyfileobj(file.file, tmp)
    
    try:
        async with _semaphore:
            loop = asyncio.get_event_loop()
            
            try:
                text = await asyncio.wait_for(
                    loop.run_in_executor(_executor, _transcribe_sync, tmp_path),
                    timeout=TIMEOUT_SEC
                )
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Transcription timeout")
        
        return {"text": text}
        
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@app.post("/stt_bytes")
async def transcribe_bytes(request: Request):
    """
    Transcribe audio from raw bytes (no disk I/O).
    
    This is the low-latency endpoint - audio is processed entirely in memory.
    Expects WAV format audio in the request body.
    """
    body = await request.body()
    
    if not body:
        raise HTTPException(status_code=400, detail="Empty request body")
    
    # Wrap in BytesIO for Whisper
    audio_buffer = io.BytesIO(body)
    
    try:
        async with _semaphore:
            loop = asyncio.get_event_loop()
            
            try:
                text = await asyncio.wait_for(
                    loop.run_in_executor(_executor, _transcribe_buffer_sync, audio_buffer),
                    timeout=TIMEOUT_SEC
                )
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Transcription timeout")
        
        return {"text": text}
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/healthz")
async def health():
    """Health check."""
    return JSONResponse({
        "ok": True,
        "model_size": WHISPER_SIZE,
        "device": WHISPER_DEVICE,
        "max_concurrent": MAX_CONCURRENT,
        "endpoints": ["/stt", "/stt_bytes", "/healthz"]
    })
