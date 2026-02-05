# Voice Agent - Complete System Documentation

## Table of Contents

1.  [System Overview](#1-system-overview)
2.  [Complete Call Flow](#2-complete-call-flow)
3.  [Architecture Layers](#3-architecture-layers)
4.  [Module Reference](#4-module-reference)
    -   [Gateway Application](#41-gateway-application-appmainpy)
    -   [Configuration](#42-configuration-appconfigpy)
    -   [Handlers](#43-handlers)
    -   [Core Components](#44-core-components)
    -   [Services](#45-services)
    -   [External Services](#46-external-services-stt--tts)
    -   [Storage](#47-storage)
    -   [Utilities](#48-utilities)
5.  [Echo Handling Strategy](#5-echo-handling-strategy)
6.  [Data Flow Diagrams](#6-data-flow-diagrams)
7.  [Configuration Reference](#7-configuration-reference)

---

## 1. System Overview

The Voice Agent is a production-ready conversational AI system designed for real-time telephony interactions via Twilio Media Streams. It enables natural voice conversations with callers using:

-   **Speech-to-Text (STT)**: Faster-Whisper for transcription
-   **Large Language Model (LLM)**: Ollama (llama3.1:8b-instruct-q4_K_M, ~4.7GB RAM) for conversation
-   **Text-to-Speech (TTS)**: Piper for voice synthesis

### Key Design Goals

Goal

Description

**Low Latency**

< 1.5s from user speech end to agent response

**Natural Conversation**

LLM-driven dialogue with context awareness

**Production Ready**

Circuit breakers, metrics, error handling

**Scalable**

Stateless handlers, optional Redis/MSSQL

---

## 2. Complete Call Flow

### Sequence Diagram

```
┌──────────┐    ┌─────────┐    ┌─────────────┐    ┌─────┐    ┌─────┐    ┌─────┐│  Caller  │    │ Twilio  │    │   Gateway   │    │ STT │    │ LLM │    │ TTS │└────┬─────┘    └────┬────┘    └──────┬──────┘    └──┬──┘    └──┬──┘    └──┬──┘     │               │                 │              │          │          │     │ Dials Number  │                 │              │          │          │     │──────────────>│                 │              │          │          │     │               │                 │              │          │          │     │               │ POST /call      │              │          │          │     │               │────────────────>│              │          │          │     │               │                 │              │          │          │     │               │ TwiML <Stream>  │              │          │          │     │               │<────────────────│              │          │          │     │               │                 │              │          │          │     │               │ WebSocket Open  │              │          │          │     │               │────────────────>│              │          │          │     │               │                 │──┐           │          │          │     │               │                 │  │ Play Pre- │          │          │     │               │  Greeting Audio │<─┘ cached    │          │          │     │<──────────────│<────────────────│   Greeting   │          │          │     │               │                 │              │          │          │     │ "Hello?"      │                 │              │          │          │     │──────────────>│                 │              │          │          │     │               │ Audio Frames    │              │          │          │     │               │────────────────>│              │          │          │     │               │                 │──┐           │          │          │     │               │                 │  │ VAD       │          │          │     │               │                 │<─┘ Detect    │          │          │     │               │                 │   Speech End │          │          │     │               │                 │              │          │          │     │               │                 │ POST /stt    │          │          │     │               │                 │─────────────>│          │          │     │               │                 │              │          │          │     │               │                 │ Text         │          │          │     │               │                 │<─────────────│          │          │     │               │                 │              │          │          │     │               │                 │ POST /generate (stream) │          │     │               │                 │─────────────────────────>│          │     │               │                 │              │          │          │     │               │                 │ Token Stream │          │          │     │               │                 │<─────────────────────────│          │     │               │                 │              │          │          │     │               │                 │ POST /tts (per sentence)│          │     │               │                 │────────────────────────────────────>│     │               │                 │              │          │          │     │               │                 │ Audio        │          │          │     │               │<────────────────│<────────────────────────────────────│     │<──────────────│                 │              │          │          │     │ "Hi! I'm...   │                 │              │          │          │     │               │                 │              │          │          │     │ [Cycle repeats for each turn]   │              │          │          │
```

### Step-by-Step Flow

1.  **Call Initiation**
    
    -   Caller dials the Twilio number
    -   Twilio sends HTTP webhook to `POST /call`
    -   Gateway returns TwiML with `<Stream>` directive
2.  **WebSocket Connection**
    
    -   Twilio opens WebSocket to `wss://server/ws/twilio`
    -   Gateway receives `start` event with call metadata
    -   **Immediately plays pre-cached greeting** (< 100ms)
3.  **Audio Streaming (Continuous)**
    
    -   Twilio sends 20ms μ-law audio frames
    -   Gateway accumulates and runs VAD
4.  **Turn Detection**
    
    -   VAD detects 500ms silence after speech
    -   Audio buffer is finalized
5.  **STT Processing**
    
    -   Audio converted μ-law → WAV 16kHz (in-memory)
    -   Sent to Whisper STT service
    -   Returns transcribed text
6.  **LLM Processing (Streaming)**
    
    -   Text + conversation history → Ollama
    -   Tokens stream back sentence-by-sentence
    -   Each sentence immediately sent to TTS
7.  **TTS + Playback (Parallel)**
    
    -   Sentence → Piper TTS → μ-law audio
    -   Audio frames streamed to Twilio
    -   User hears first sentence while LLM generates more
8.  **Barge-in Handling**
    
    -   If user speaks during TTS (RMS > 1200)
    -   Playback cleared, new turn begins

---

## 3. Architecture Layers

```
┌─────────────────────────────────────────────────────────────────────┐│                           CLIENT LAYER                               ││                    (Caller → Twilio → WebSocket)                     │└─────────────────────────────────────────────────────────────────────┘                                   │                                   ▼┌─────────────────────────────────────────────────────────────────────┐│                          GATEWAY LAYER                               ││  ┌─────────────┐  ┌───────────────────────┐  ┌──────────────────┐  ││  │   FastAPI   │  │  StreamingHandler     │  │   LLMBrain       │  ││  │  main.py    │──│  (streaming_handler)  │──│  (llm_brain.py)  │  ││  └─────────────┘  └───────────────────────┘  └──────────────────┘  │└─────────────────────────────────────────────────────────────────────┘                                   │                                   ▼┌─────────────────────────────────────────────────────────────────────┐│                         SERVICES LAYER                               ││  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐ ││  │    LLMClient    │  │    STTClient    │  │     TTSClient       │ ││  │  (services/llm) │  │ (services/speech│  │  (services/speech)  │ ││  └────────┬────────┘  └────────┬────────┘  └──────────┬──────────┘ │└───────────┼────────────────────┼───────────────────────┼────────────┘            │                    │                       │            ▼                    ▼                       ▼┌─────────────────────────────────────────────────────────────────────┐│                     EXTERNAL SERVICES LAYER                          ││  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐ ││  │     Ollama      │  │  Whisper STT    │  │     Piper TTS       │ ││  │   (Docker)      │  │   (Docker)      │  │     (Docker)        │ ││  └─────────────────┘  └─────────────────┘  └─────────────────────┘ │└─────────────────────────────────────────────────────────────────────┘                                   │                                   ▼┌─────────────────────────────────────────────────────────────────────┐│                         STORAGE LAYER                                ││  ┌─────────────────────────────┐  ┌───────────────────────────────┐ ││  │    InMemoryStateStore       │  │         MSSQL (optional)      │ ││  │  (LRU cache, TTL expiry)    │  │    (call logs persistence)    │ ││  └─────────────────────────────┘  └───────────────────────────────┘ │└─────────────────────────────────────────────────────────────────────┘
```

---

## 4. Module Reference

### 4.1 Gateway Application (`app/main.py`)

**Purpose**: FastAPI application entry point. Initializes all services, manages lifecycle.

**Key Components**:

```python
class AppState:    """Holds all application-level dependencies"""    state_store = None      # In-memory call state    mssql_store = None      # Optional SQL logging    llm_client = None       # LLM HTTP client    stt_client = None       # STT HTTP client      tts_client = None       # TTS HTTP client    brain = None            # Conversation logic    stream_handler = None   # WebSocket handler
```

**Endpoints**:

Endpoint

Method

Purpose

`/health`

GET

Health check

`/call`

POST

Twilio incoming webhook, returns TwiML

`/ws/twilio`

WebSocket

Media stream handler

`/metrics`

GET

Prometheus metrics

**Startup Flow**:

1.  Load configuration from env/AWS Secrets
2.  Initialize state stores
3.  Initialize service clients (LLM, STT, TTS)
4.  **Warm up all services** (critical for first call latency)
5.  Pre-cache greeting audio
6.  Initialize stream handler

---

### 4.2 Configuration (`app/config.py`)

**Purpose**: Centralized configuration with AWS Secrets Manager integration.

**Loading Priority**:

1.  AWS Secrets Manager (if `AWS_SECRET_NAME` set)
2.  Environment variables
3.  Default values

**Key Configuration Groups**:

```python
class Settings(BaseSettings):    # Server    host: str = "0.0.0.0"    port: int = 8000        # Services URLs    llm_url: str = "http://ollama:11434/api/generate"    stt_url: str = "http://stt:8000/stt"    tts_url: str = "http://tts:8000/tts"        # VAD Tuning    vad_silence_ms: int = 500      # Reduced from 850ms    vad_min_turn_ms: int = 400        # Feature Flags    enable_llm_streaming: bool = True    enable_tts_streaming: bool = True    enable_filler_audio: bool = True        # Twilio (from secrets)    twilio_account_sid: str    twilio_auth_token: str
```

---

### 4.3 Handlers

#### 4.3.1 Streaming Handler (`app/handlers/streaming_handler.py`) ⭐ **PRODUCTION**

**Purpose**: Optimized WebSocket handler with streaming pipeline.

**Key Features**:

-   ✅ **Echo Gating**: Ignores mic during TTS playback
-   ✅ **Barge-in Detection**: RMS threshold interruption
-   ✅ **Streaming LLM**: Sentence-by-sentence generation
-   ✅ **Streaming TTS**: Play while generating more
-   ✅ **Filler Audio**: "Okay...", "Got it..." during processing

**State Machine**:

```
┌──────────────┐     ┌────────────────┐     ┌──────────────┐│   LISTENING  │────>│   PROCESSING   │────>│   SPEAKING   ││  (VAD active)│     │ (STT→LLM→TTS)  │     │ (TTS playing)│└──────────────┘     └────────────────┘     └──────────────┘       ▲                                           │       │           ┌────────────────┐              │       └───────────│   BARGE-IN     │<─────────────┘                   │ (user interrupts)                   └────────────────┘
```

**Echo Handling (Production Approach)**:

```python
# Line 295-313: Echo gating + barge-inis_playing = state.is_speaking or current_time < state.last_tts_end# BARGE-IN DETECTIONif is_playing and rms > 1200:  # Hard threshold    state.barge_in_detected = True    await state.clear_playback()  # Stop TTS    # Start new turn...    return# During playback, DON'T process normal speech (echo gating)if is_playing:    return  # IGNORE mic audio
```

**Why This Works**:

-   Simple, reliable, debuggable
-   No CPU-intensive DSP in Python
-   Telephony echo already handled by carrier/WebRTC
-   We just need to NOT feed echo to STT

---

#### 4.3.2 Legacy Handler (`app/handlers/twilio_stream.py`)

**Purpose**: Original handler with complex echo cancellation.

**Uses**: `ProductionEchoCanceller` from `production_aec.py`

**⚠️ Warning**: The production_aec.py implements:

-   NLMS Adaptive Echo Cancellation
-   Cross-correlation delay estimation
-   Spectral subtraction

**Why NOT recommended for production**:

1.  Python is wrong runtime for real-time DSP
2.  ~10k-100k ops per 20ms frame causes jitter
3.  Reference timing not guaranteed with Twilio
4.  Double-talk detection is fragile
5.  Spectral subtraction distorts voices

**Recommendation**: Use `streaming_handler.py` with echo gating.

---

### 4.4 Core Components

#### 4.4.1 LLM Brain (`app/core/llm_brain.py`)

**Purpose**: Conversation logic, state machine, prompt engineering.

**Conversation Stages**:

```python
class Stage(Enum):    OPENING = "opening"      # "Hello, is this {name}?"    INTRO = "intro"          # Introduce ourselves    DISCOVERY = "discovery"  # "Do you have insurance?"    PITCH = "pitch"          # Offer to check eligibility    CONFIRMING = "confirming"# Wait for yes/no    TRANSFER = "transfer"    # Transfer to specialist    CLOSING = "closing"      # Goodbye
```

**Conversation State**:

```python
@dataclassclass ConversationState:    call_id: str    customer_name: str    stage: Stage    messages: List[Dict]     # Full conversation history    identity_confirmed: bool    has_insurance: bool    pitch_question_asked: bool  # CRITICAL: Only transfer after pitch    ready_for_transfer: bool    end_call: bool    dnc_requested: bool      # Do Not Call
```

**Key Methods**:

Method

Purpose

`get_opening()`

Generate greeting

`process_turn()`

Handle user input, return response

`analyze_response()`

Parse user intent

`should_transfer()`

Check if ready for handoff

`should_end_call()`

Check if call should end

---

#### 4.4.2 VAD (`app/core/vad.py`)

**Purpose**: Voice Activity Detection to find turn boundaries.

**Two Implementations**:

1.  **SileroVAD** (Preferred):
    
    -   PyTorch-based neural VAD
    -   High accuracy
    -   ~1ms per frame on CPU
2.  **SimpleWebRTCVAD** (Fallback):
    
    -   Lightweight, fast
    -   Less accurate

**State Machine**:

```
silence → maybe_speech (N frames) → speech_startspeech  → maybe_silence (M frames) → speech_end
```

---

#### 4.4.3 Production AEC (`app/core/production_aec.py`)

**Purpose**: Adaptive echo cancellation (NOT RECOMMENDED)

**Classes**:

-   `AdaptiveEchoCanceller`: NLMS algorithm
-   `ProductionEchoCanceller`: Full AEC + delay estimation
-   `SimpleButEffectiveAEC`: Spectral subtraction

**⚠️ As noted above, these are academically correct but NOT production-safe in Python. Use echo gating instead.**

---

### 4.5 Services

#### 4.5.1 LLM Client (`app/services/llm.py`)

**Purpose**: HTTP client for Ollama with circuit breaker.

**Key Features**:

-   Circuit breaker (5 failures → open)
-   Automatic retries with backoff
-   Streaming token generation
-   Sentence-level yielding

**Circuit Breaker States**:

```
CLOSED ─[5 failures]─> OPEN ─[30s]─> HALF_OPEN ─[2 successes]─> CLOSED
```

**Streaming Method**:

```python
async def generate_streaming(    self,    prompt: str,    system: str = "",    num_predict: int = 160,    yield_sentences: bool = True) -> AsyncGenerator[str, None]:    """    Stream tokens and yield complete sentences.    Enables TTS to start while LLM still generating.    """
```

---

#### 4.5.2 Speech Client (`app/services/speech.py`)

**Purpose**: STT and TTS HTTP clients.

**STT Client Features**:

-   In-memory audio processing (no disk I/O)
-   μ-law → WAV conversion
-   Timeout handling

**TTS Client Features**:

-   Style support (calm, firm, convincing, neutral)
-   Streaming synthesis
-   Pre-cached greetings
-   Filler audio cache

**Audio Conversion Pipeline**:

```
μ-law 8kHz ──> Linear PCM ──> Resample 16kHz ──> WAV container ──> Whisper
```

---

### 4.6 External Services (STT & TTS)

#### 4.6.1 STT Service (`services/stt/app.py`)

**Technology**: faster-whisper (CTranslate2 optimized Whisper)

**Endpoints**:

Endpoint

Method

Purpose

`/stt`

POST

File upload transcription

`/stt_bytes`

POST

In-memory transcription (faster)

`/health`

GET

Health check

**Configuration**:

```bash
WHISPER_SIZE=small      # tiny, base, small, medium, largeWHISPER_DEVICE=cpu      # cpu or cudaMAX_CONCURRENT=4        # Parallel transcriptionsTIMEOUT_SEC=20          # Request timeout
```

**Optimizations**:

-   VAD filtering (skip silence)
-   Beam search (accuracy)
-   In-memory processing (latency)

---

#### 4.6.2 TTS Service (`services/tts/app.py`)

**Technology**: Piper (ONNX neural TTS)

**Endpoints**:

Endpoint

Method

Purpose

`/tts`

POST

Standard synthesis

`/tts_stream`

POST

Sentence streaming

`/tts_sentences`

POST

Multi-sentence batch

`/health`

GET

Health check

**Styles** (prosody modulation):

Style

Length

Noise

Effect

neutral

0.98

0.78

Normal

calm

1.10

0.50

Slower, smoother

firm

0.95

0.60

Faster, clearer

convincing

1.02

0.70

Emphasized

**Text Shaping**:

-   Contractions (sounds natural): "I am" → "I'm"
-   Pause insertion: commas, periods
-   Phone number formatting

---

### 4.7 Storage

#### 4.7.1 State Store (`app/storage/state.py`)

**Purpose**: In-memory call state management.

**Implementation**: `InMemoryStateStore`

-   LRU eviction (max 1000 calls)
-   TTL expiry (2 hour default)
-   Thread-safe with asyncio locks

**CallState Fields**:

```python
@dataclassclass CallState:    call_id: str    status: str              # active, completed    twilio_call_sid: str    customer_name: str    turns: List[Tuple]       # Conversation history    created_at: float    ended_at: float
```

---

#### 4.7.2 MSSQL Store (`app/storage/mssql.py`)

**Purpose**: Persistent call logging (optional).

**Tables**:

-   `calls`: Call metadata, duration, outcome
-   `call_logs`: Per-turn transcripts

**Connection**: via `aioodbc` (async ODBC)

---

### 4.8 Utilities

#### 4.8.1 Logging (`app/utils/logging.py`)

**Features**:

-   Structured JSON logging
-   Per-call context (call_id)
-   Log levels from environment

#### 4.8.2 Metrics (`app/utils/metrics.py`)

**Prometheus Metrics**:

Metric

Type

Description

`voice_agent_calls_total`

Counter

Total calls

`voice_agent_call_duration_seconds`

Histogram

Call lengths

`voice_agent_turn_latency_seconds`

Histogram

End-to-end turn time

`voice_agent_llm_latency_seconds`

Histogram

LLM response time

`voice_agent_stt_latency_seconds`

Histogram

STT processing time

`voice_agent_tts_latency_seconds`

Histogram

TTS synthesis time

`voice_agent_time_to_first_audio_seconds`

Histogram

Turn → first audio

`voice_agent_errors_total`

Counter

Errors by type

#### 4.8.3 Secrets (`app/utils/secrets.py`)

**Purpose**: AWS Secrets Manager integration.

**Features**:

-   Caching (avoid repeated API calls)
-   Fallback to environment variables
-   Structured secret parsing (database, twilio, llm)

---

## 5. Echo Handling Strategy

### The Problem

When the agent speaks (TTS), the audio may echo back through the caller's mic. If we send this echo to STT, it will transcribe our own words as user input.

### Two Approaches

#### ❌ Complex AEC (production_aec.py) - NOT RECOMMENDED

```
Mic Input ──> NLMS Filter ──> Echo Estimate ──> Subtract ──> Cleaned Audio     ▲                              │     │         Reference Signal     │TTS ─┴────────────────────────────>─┘
```

**Problems**:

-   CPU-intensive (kills throughput)
-   Timing-sensitive (network jitter breaks it)
-   Python GC causes artifacts
-   Hard to debug

#### ✅ Echo Gating + Barge-in (streaming_handler.py) - RECOMMENDED

```python
if TTS_is_playing:    if mic_RMS > HARD_THRESHOLD:        # BARGE-IN: User is interrupting        stop_TTS()        start_new_turn()    else:        # IGNORE: This is echo        returnelse:    # NOT PLAYING: Process normally    send_to_STT()
```

**Why This Works**:

1.  **Carrier handles echo**: WebRTC/telephony already does AEC
2.  **Simple logic**: No DSP, no timing issues
3.  **Reliable**: Binary decision (playing or not)
4.  **Debuggable**: Easy to log and trace

---

## 6. Data Flow Diagrams

### Audio Processing Pipeline

```
                    ┌────────────────────────────────────────────┐                    │            INBOUND (User → System)         │                    └────────────────────────────────────────────┘                                        │                                        ▼┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐│  Twilio  │───>│  μ-law   │───>│   VAD    │───>│   STT    │───>│   LLM    ││ Inbound  │    │ Decode   │    │ Detect   │    │ Whisper  │    │ Ollama   │└──────────┘    └──────────┘    └──────────┘    └──────────┘    └──────────┘                                                                      │                    ┌────────────────────────────────────────────┐    │                    │           OUTBOUND (System → User)          │    │                    └────────────────────────────────────────────┘    │                                        ▲                              │                                        │                              ▼┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐│  Twilio  │<───│  μ-law   │<───│ 8kHz     │<───│   TTS    │<───│ Response ││ Outbound │    │ Encode   │    │ Downsamp │    │  Piper   │    │  Text    │└──────────┘    └──────────┘    └──────────┘    └──────────┘    └──────────┘
```

### Streaming Pipeline (Optimized)

```
Time ─────────────────────────────────────────────────────────────────────>STT:      [──────────────]                          │LLM:                      [─sentence1─][─sentence2─][─sentence3─]                               │             │             │TTS:                           [─────]       [─────]       [─────]                                  │             │             │Audio:                            [play1]       [play2]       [play3]          ◄──────────────────── ~1300ms to first audio ────────────────────►
```

---

## 7. Configuration Reference

### Environment Variables

Variable

Default

Description

`LLM_URL`

`http://ollama:11434/api/generate`

Ollama endpoint

`STT_URL`

`http://stt:8000/stt`

Whisper endpoint

`TTS_URL`

`http://tts:8000/tts`

Piper endpoint

`VAD_SILENCE_MS`

`500`

Silence to end turn

`ENABLE_LLM_STREAMING`

`true`

Stream LLM tokens

`ENABLE_TTS_STREAMING`

`true`

Stream TTS sentences

`ENABLE_FILLER_AUDIO`

`true`

Play fillers

`FILLER_AUDIO_DELAY_MS`

`400`

Delay before filler

`FILLER_PHRASES`

`Okay...|Got it...`

Filler texts

### Feature Flags

```bash
# Disable all optimizations (fallback to legacy)export ENABLE_LLM_STREAMING=falseexport ENABLE_TTS_STREAMING=falseexport ENABLE_FILLER_AUDIO=false# Or use legacy handler entirelyexport USE_LEGACY_HANDLER=true
```

---

## Summary

The Voice Agent is designed with clear separation of concerns:

1.  **Gateway** (`main.py`): HTTP/WebSocket entry point
2.  **Handler** (`streaming_handler.py`): Real-time audio processing with echo gating
3.  **Brain** (`llm_brain.py`): Conversation logic and state
4.  **Services** (`llm.py`, `speech.py`): HTTP clients with resilience
5.  **External** (`stt/app.py`, `tts/app.py`): ML model serving
6.  **Storage** (`state.py`, `mssql.py`): State management

**Key Insight**: The streaming handler uses **echo gating** (not complex AEC) because:

-   Telephony providers already handle echo at the network layer
-   Python is not suitable for real-time DSP
-   Simple gating is reliable, debuggable, and effective

---

*Document Version: 1.0*  
*Last Updated: January 5, 2026*