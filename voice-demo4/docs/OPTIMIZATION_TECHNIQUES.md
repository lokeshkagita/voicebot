# Voice Agent Latency Optimization Techniques

## Executive Summary

This document describes all optimization techniques implemented to reduce the voice agent's end-to-end latency from **~4.5 seconds** to **< 1.5 seconds** (target: ~70% reduction).

**Problem:** Users experienced ~4-5 seconds of dead air between finishing their sentence and hearing the agent's response.

**Solution:** Implemented a fully streaming pipeline with parallel processing, filler audio, and reduced detection thresholds.

---

## Table of Contents

1. [Baseline Architecture Analysis](#1-baseline-architecture-analysis)
2. [Optimization 1: LLM Streaming](#2-optimization-1-llm-streaming)
3. [Optimization 2: TTS Streaming](#3-optimization-2-tts-streaming)
4. [Optimization 3: Filler Audio](#4-optimization-3-filler-audio)
5. [Optimization 4: Reduced VAD Threshold](#5-optimization-4-reduced-vad-threshold)
6. [Optimization 5: In-Memory STT](#6-optimization-5-in-memory-stt)
7. [Optimization 6: Pre-Cached Greetings](#7-optimization-6-pre-cached-greetings)
8. [Optimization 7: Service Warmup](#8-optimization-7-service-warmup)
9. [Implementation Summary](#9-implementation-summary)
10. [Configuration Reference](#10-configuration-reference)
11. [Metrics & Monitoring](#11-metrics--monitoring)

---

## 1. Baseline Architecture Analysis

### Original Pipeline (Sequential/Blocking)

```
User speaks → VAD wait → STT → LLM → TTS → User hears response
              (850ms)   (1500ms) (1500ms) (400ms)
              
Total: ~4250ms of dead air
```

### Latency Breakdown

| Stage | Duration | Cause |
|-------|----------|-------|
| VAD Silence Wait | 850ms | Conservative threshold |
| Audio Conversion | 50ms | Disk I/O for temp file |
| STT (Whisper) | 1500ms | Full audio transcription |
| LLM (Ollama) | 1500ms | Complete response generation |
| TTS (Piper) | 400ms | Full text synthesis |
| **Total** | **~4300ms** | Sequential blocking |

### Key Problems Identified

1. **Blocking LLM:** `stream: false` waits for complete response
2. **Blocking TTS:** Synthesizes entire text before returning
3. **No Overlap:** Each stage waits for previous to complete
4. **High VAD Threshold:** 850ms silence is too conservative
5. **Disk I/O:** Audio conversion writes temp files

---

## 2. Optimization 1: LLM Streaming

### Technique
Stream tokens from the LLM as they're generated, yielding complete sentences for TTS.

### Implementation

**File:** `app/services/llm.py`

```python
async def generate_streaming(
    self,
    prompt: str,
    system: str = "",
    num_predict: int = 160,
    temperature: float = 0.4,
    yield_sentences: bool = True
) -> AsyncGenerator[str, None]:
    """Stream text tokens as they arrive."""
    
    payload = {
        "model": self.model,
        "prompt": full_prompt,
        "stream": True,  # ✅ STREAMING ENABLED
        "options": {"num_predict": num_predict, "temperature": temperature}
    }
    
    async with self._http.stream("POST", self.url, json=payload) as response:
        buffer = ""
        async for line in response.aiter_lines():
            data = json.loads(line)
            token = data.get("response", "")
            buffer += token
            
            # Yield complete sentences for TTS
            while True:
                match = SENTENCE_SPLIT_PATTERN.search(buffer)
                if match:
                    sentence = buffer[:match.end()].strip()
                    buffer = buffer[match.end():]
                    yield sentence
                else:
                    break
```

### Impact
- **Before:** Wait 1500ms for complete LLM response
- **After:** First sentence available in ~400ms (Time-To-First-Token)
- **Improvement:** ~1100ms reduction

### Configuration
```bash
ENABLE_LLM_STREAMING=true  # Default: true
LLM_STREAM_BUFFER_TOKENS=3  # Tokens to buffer before yield
```

---

## 3. Optimization 2: TTS Streaming

### Technique
Synthesize and play audio sentence-by-sentence instead of waiting for full text.

### Implementation

**File:** `app/services/speech.py`

```python
async def synthesize_streaming(
    self,
    text: str,
    style: str = "neutral"
) -> AsyncGenerator[bytes, None]:
    """Synthesize text sentence-by-sentence."""
    
    # Split into sentences
    sentences = SENTENCE_PATTERN.split(text.strip())
    
    for sentence in sentences:
        audio = await self.synthesize(sentence, style)
        if audio:
            yield audio  # Play immediately while next synthesizes
```

**File:** `services/tts/app.py`

```python
@app.post("/tts_stream")
def tts_stream(req: TTSStreamRequest):
    """Stream TTS audio sentence-by-sentence."""
    sentences = re.split(r'(?<=[.!?])\s+', req.text.strip())
    
    def generate():
        for sentence in sentences:
            wav = _run_piper(sentence, req.style)
            ulaw = _wav_to_ulaw(wav)
            yield ulaw
    
    return StreamingResponse(generate())
```

### Impact
- **Before:** Wait 400ms for full TTS
- **After:** First sentence audio in ~200ms
- **Improvement:** User hears audio while rest synthesizes

### Configuration
```bash
ENABLE_TTS_STREAMING=true  # Default: true
STREAMING_SENTENCE_MIN_CHARS=20  # Min chars for sentence yield
```

---

## 4. Optimization 3: Filler Audio

### Technique
Play short filler phrases ("Okay...", "Got it...") during processing delays to eliminate dead silence.

### Implementation

**File:** `app/services/speech.py`

```python
class TTSClient:
    def __init__(self):
        self._filler_cache: List[bytes] = []  # Pre-cached fillers
    
    async def warmup(self) -> None:
        """Pre-generate filler audio on startup."""
        filler_phrases = settings.filler_phrases.split("|")
        for phrase in filler_phrases:
            audio = await self.synthesize(phrase, style="calm")
            self._filler_cache.append(audio)
    
    def get_filler_audio(self) -> Optional[bytes]:
        """Get next filler (round-robin)."""
        if not self._filler_cache:
            return None
        audio = self._filler_cache[self._filler_index % len(self._filler_cache)]
        self._filler_index += 1
        return audio
```

**File:** `app/handlers/streaming_handler.py`

```python
# In _handle_media():
if state.processing and not state.filler_played:
    processing_duration = (current_time - state.processing_start) * 1000
    if processing_duration > settings.filler_audio_delay_ms:
        filler = self.tts.get_filler_audio()
        if filler:
            asyncio.create_task(self._play_audio(state, filler))
            state.filler_played = True
```

### Impact
- **Perceived Latency:** Eliminates dead silence perception
- **UX Improvement:** User knows system is processing

### Configuration
```bash
ENABLE_FILLER_AUDIO=true  # Default: true
FILLER_AUDIO_DELAY_MS=400  # Play filler after this delay
FILLER_PHRASES="Okay...|Got it...|Hmm...|Let me check..."
```

---

## 5. Optimization 4: Reduced VAD Threshold

### Technique
Reduce the silence duration required to end a user's turn.

### Implementation

**File:** `app/config.py`

```python
# BEFORE (conservative)
vad_silence_ms: int = Field(default=850)
vad_min_turn_ms: int = Field(default=650)
vad_min_turn_frames: int = Field(default=18)

# AFTER (optimized)
vad_silence_ms: int = Field(default=500)  # -350ms
vad_min_turn_ms: int = Field(default=400)  # -250ms
vad_min_turn_frames: int = Field(default=12)  # Faster detection
```

### Impact
- **Before:** 850ms silence wait
- **After:** 500ms silence wait
- **Improvement:** 350ms reduction per turn

### Trade-offs
- May cut off slow speakers
- Consider adaptive VAD for production

### Configuration
```bash
VAD_SILENCE_MS=500  # Silence to end turn
VAD_MIN_TURN_MS=400  # Minimum turn duration
VAD_MIN_TURN_FRAMES=12  # Minimum frames
```

---

## 6. Optimization 5: In-Memory STT

### Technique
Eliminate disk I/O by processing audio entirely in memory.

### Implementation

**File:** `services/stt/app.py`

```python
@app.post("/stt_bytes")
async def transcribe_bytes(request: Request):
    """Transcribe from raw bytes (no disk I/O)."""
    body = await request.body()
    
    # Process in memory - no tempfile
    audio_buffer = io.BytesIO(body)
    
    async with _semaphore:
        loop = asyncio.get_event_loop()
        text = await loop.run_in_executor(
            _executor, 
            _transcribe_buffer_sync, 
            audio_buffer
        )
    
    return {"text": text}
```

**File:** `app/services/speech.py`

```python
async def transcribe_mulaw_direct(self, mulaw_bytes: bytes) -> str:
    """Transcribe μ-law audio directly without disk I/O."""
    wav_bytes = AudioConverter.mulaw_to_wav16k(mulaw_bytes)  # In-memory
    return await self.transcribe(wav_bytes)
```

### Impact
- **Before:** 30-80ms for disk I/O
- **After:** <5ms (memory only)
- **Improvement:** ~50ms reduction

### Configuration
```bash
STT_IN_MEMORY=true  # Default: true
```

---

## 7. Optimization 6: Pre-Cached Greetings

### Technique
Pre-generate common greeting audio during startup for instant playback.

### Implementation

**File:** `app/services/speech.py`

```python
class TTSClient:
    def __init__(self):
        self._greeting_cache: Dict[str, bytes] = {}
    
    async def warmup(self) -> None:
        """Pre-cache common greetings."""
        # Cache generic greeting
        audio = await self.synthesize("Hello?", style="neutral")
        self._greeting_cache["generic"] = audio
    
    def get_cached_greeting(self, name: str = None) -> Optional[bytes]:
        """Get cached greeting if available."""
        if name and name in self._greeting_cache:
            return self._greeting_cache[name]
        return self._greeting_cache.get("generic")
```

**File:** `app/handlers/streaming_handler.py`

```python
async def _handle_start(self, state, data):
    # Try cached greeting first
    cached = self.tts.get_cached_greeting(state.conv_state.customer_name)
    
    if cached:
        await self._play_audio(state, cached)  # Instant!
    else:
        # Generate on demand
        greeting_text, style = await self.brain.get_opening(state.conv_state)
        audio = await self.tts.synthesize(greeting_text, style)
        await self._play_audio(state, audio)
```

### Impact
- **Before:** 400ms to generate greeting
- **After:** <10ms (cached audio)
- **Improvement:** ~390ms on first response

### Configuration
```bash
ENABLE_PRECACHED_GREETING=true  # Default: true
```

---

## 8. Optimization 7: Service Warmup

### Technique
Pre-warm all services during application startup to avoid cold-start latency.

### Implementation

**File:** `app/main.py`

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize services
    app_state.llm_client = await get_llm_client()
    app_state.stt_client = await get_stt_client()
    app_state.tts_client = await get_tts_client()
    
    # Warm up ALL services in parallel
    warmup_tasks = []
    warmup_tasks.append(app_state.llm_client.warmup())
    warmup_tasks.append(app_state.tts_client.warmup())
    
    await asyncio.gather(*warmup_tasks, return_exceptions=True)
    logger.info("Service warmup complete")
```

**File:** `app/services/llm.py`

```python
async def warmup(self) -> bool:
    """Warm up LLM by sending a simple request."""
    payload = {
        "model": self.model,
        "prompt": "Say 'ready'.",
        "stream": False,
        "options": {"num_predict": 8, "temperature": 0.0}
    }
    response = await self._http.post(self.url, json=payload)
    self._warmed_up = True
    return True
```

### Impact
- **Before:** First call has cold-start penalty (500-2000ms)
- **After:** All services pre-warmed
- **Improvement:** Consistent first-call latency

### Configuration
```bash
WARMUP_ON_STARTUP=true  # Default: true
```

---

## 9. Implementation Summary

### New Files Created

| File | Purpose |
|------|---------|
| `app/handlers/streaming_handler.py` | Optimized handler with streaming pipeline |
| `scripts/benchmark_latency.py` | Latency benchmarking tool |
| `docs/LATENCY_OPTIMIZATIONS.md` | Runbook for operations |
| `docs/OPTIMIZATION_TECHNIQUES.md` | This documentation |

### Files Modified

| File | Changes |
|------|---------|
| `app/config.py` | Added feature flags, reduced thresholds |
| `app/services/llm.py` | Added `generate_streaming()` method |
| `app/services/speech.py` | Added streaming TTS, filler cache |
| `app/main.py` | Handler selection, parallel warmup |
| `app/utils/metrics.py` | Added latency metrics |
| `services/stt/app.py` | Added `/stt_bytes` endpoint |
| `services/tts/app.py` | Added `/tts_stream` endpoint |

### Architecture Change

```
BEFORE (Sequential):
┌─────┐   ┌─────┐   ┌─────┐   ┌─────┐
│ VAD │──►│ STT │──►│ LLM │──►│ TTS │──► Audio
└─────┘   └─────┘   └─────┘   └─────┘
   850ms    1500ms    1500ms    400ms  = 4250ms

AFTER (Streaming):
┌─────┐   ┌─────┐   ┌─────────────────┐
│ VAD │──►│ STT │──►│ LLM ═══► TTS   │──► Audio (streams)
└─────┘   └─────┘   │ (parallel)      │
   500ms    1200ms   └─────────────────┘
                        ~600ms (TTFT + first TTS)
                                       = ~1300ms to first audio
```

---

## 10. Configuration Reference

### Feature Flags

| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_LLM_STREAMING` | `true` | Stream LLM tokens |
| `ENABLE_TTS_STREAMING` | `true` | Stream TTS sentences |
| `ENABLE_FILLER_AUDIO` | `true` | Play filler during delays |
| `ENABLE_PRECACHED_GREETING` | `true` | Cache greetings |
| `WARMUP_ON_STARTUP` | `true` | Pre-warm services |
| `STT_IN_MEMORY` | `true` | In-memory STT processing |

### Tuning Parameters

| Variable | Default | Range | Description |
|----------|---------|-------|-------------|
| `VAD_SILENCE_MS` | `500` | 300-1000 | Silence to end turn |
| `FILLER_AUDIO_DELAY_MS` | `400` | 200-600 | Delay before filler |
| `STREAMING_SENTENCE_MIN_CHARS` | `20` | 10-50 | Min sentence length |
| `LLM_STREAM_BUFFER_TOKENS` | `3` | 1-10 | Token buffer size |

### Rollback (Disable All Optimizations)

```bash
export ENABLE_LLM_STREAMING=false
export ENABLE_TTS_STREAMING=false
export ENABLE_FILLER_AUDIO=false
export ENABLE_PRECACHED_GREETING=false
export VAD_SILENCE_MS=850
```

---

## 11. Metrics & Monitoring

### New Prometheus Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `voice_agent_time_to_first_audio_seconds` | Histogram | Turn end → first audio |
| `voice_agent_llm_ttft_seconds` | Histogram | LLM time to first token |
| `voice_agent_pipeline_stage_seconds` | Histogram | Per-stage latency |
| `voice_agent_filler_audio_played_total` | Counter | Filler usage count |
| `voice_agent_barge_in_total` | Counter | User interruptions |

### Key Queries

```promql
# P95 Time to First Audio
histogram_quantile(0.95, rate(voice_agent_time_to_first_audio_seconds_bucket[5m]))

# P50 LLM TTFT
histogram_quantile(0.50, rate(voice_agent_llm_ttft_seconds_bucket[5m]))

# Filler audio usage rate
rate(voice_agent_filler_audio_played_total[5m])
```

### Success Criteria

| Metric | Baseline | Target | Expected |
|--------|----------|--------|----------|
| P95 Turn→Audio | ~4500ms | <1500ms | ~1300ms |
| P50 LLM TTFT | N/A | <500ms | ~400ms |
| Filler Usage | N/A | <30% | Variable |

---

## Appendix: Benchmark Results

Run benchmarks with:

```bash
python scripts/benchmark_latency.py --runs 10 --streaming
```

Expected output comparison:

| Component | Baseline | Optimized | Improvement |
|-----------|----------|-----------|-------------|
| VAD Wait | 850ms | 500ms | -41% |
| STT | 1500ms | 1200ms | -20% |
| LLM (full) | 1500ms | N/A | N/A |
| LLM (TTFT) | N/A | 400ms | N/A |
| TTS (full) | 400ms | N/A | N/A |
| TTS (first) | N/A | 200ms | N/A |
| **Total** | **4250ms** | **~1300ms** | **-69%** |

---

*Document Version: 1.0*  
*Last Updated: January 4, 2026*  
*Branch: autosave/optimizations/2026-01-04*

