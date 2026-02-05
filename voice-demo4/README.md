# Voice Agent Production v10.0

## 🎯 Overview

Production-grade AI voice agent for health insurance outreach. Features intelligent conversation handling, emotional awareness, and seamless call transfers.

## ✨ Key Features

### Conversation Intelligence
- **LLM-Powered Understanding**: Uses Llama to understand complex user responses
- **Keyword Fast Path**: Quick intent detection for common responses
- **Context Memory**: Remembers what user said throughout conversation
- **Emotional Tracking**: Monitors and responds to user mood

### Voice Quality
- **Style-Aware TTS**: Adjusts voice tone based on user emotion
  - `calm` - Slower, soothing for angry/annoyed users
  - `firm` - Direct, efficient for busy users  
  - `convincing` - Confident for skeptical users
  - `neutral` - Default conversational tone
- **Natural Speech**: Uses contractions, filler words, casual phrasing
- **Phone-Optimized**: Audio tuned for phone frequency range

### Compliance & Safety
- **DNC Handling**: Respects do-not-call requests immediately
- **Anger Detection**: Gracefully exits after 2 angry responses
- **Transfer Verification**: Confirms before connecting to agent
- **Call Recording Ready**: Integrates with recording systems

## 📁 Project Structure

```
voice-agent-prod/
├── app/
│   ├── core/
│   │   └── brain.py          # Conversation intelligence
│   ├── handlers/
│   │   └── twilio_stream.py  # Real-time audio handling
│   ├── services/
│   │   ├── speech.py         # STT/TTS clients
│   │   └── llm.py            # LLM client
│   ├── storage/
│   │   ├── state.py          # In-memory state
│   │   └── mssql.py          # Database persistence
│   ├── utils/
│   │   ├── logging.py        # Structured logging
│   │   └── metrics.py        # Prometheus metrics
│   ├── config.py             # Configuration
│   └── main.py               # FastAPI app
├── services/
│   ├── stt/                  # Whisper STT service
│   └── tts/                  # Piper TTS service
├── docker-compose.yml
├── Dockerfile
└── .env
```

## 🚀 Quick Start

### 1. Configure Environment

```bash
cp .env.example .env
# Edit .env with your credentials:
# - TWILIO_ACCOUNT_SID
# - TWILIO_AUTH_TOKEN
# - TWILIO_FROM_NUMBER
# - TRANSFER_NUMBER
```

### 2. Start Services

```bash
# Build all services
docker-compose build

# Start everything
docker-compose up
```

### 3. Expose to Internet (for Twilio)

```bash
ngrok http 8000
# Update .env with ngrok URL:
# PUBLIC_BASE_URL=https://xxx.ngrok-free.app
# PUBLIC_WSS_URL=wss://xxx.ngrok-free.app/ws/twilio
```

### 4. Make Test Call

```bash
curl -X POST http://localhost:8000/calls/start \
  -H "Content-Type: application/json" \
  -d '{"to": "+1XXXXXXXXXX", "customer_name": "John"}'
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `AGENT_NAME` | Agent's name | Sarah |
| `COMPANY_NAME` | Company name | Endeavor |
| `TRANSFER_NUMBER` | Licensed agent phone | - |
| `LLM_URL` | Ollama/LLM endpoint | localhost:11434 |
| `LLM_MODEL` | Model name (quantized for low RAM) | llama3.1:8b-instruct-q4_K_M |
| `STT_URL` | Whisper service | localhost:8002 |
| `TTS_URL` | Piper service | localhost:8001 |
| `VAD_RMS_START` | Voice detection threshold | 520 |
| `VAD_SILENCE_MS` | Silence to end turn | 850 |

### TTS Styles

```python
# Automatic style selection based on mood
Mood.ANGRY    → Style.CALM       # Soothe them
Mood.ANNOYED  → Style.CALM       # De-escalate
Mood.RUSHED   → Style.FIRM       # Be efficient
Mood.SKEPTICAL→ Style.CONVINCING # Build confidence
Mood.NEUTRAL  → Style.NEUTRAL    # Normal conversation
```

## 📊 Conversation Flow

```
┌─────────────────────────────────────────────────────────────┐
│                         OPENING                              │
│  "Hey {name}, it's Sarah from Endeavor. We got a            │
│   notification about your coverage..."                       │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    CHECK COVERAGE                            │
│  "Do you have health insurance right now?"                   │
└──────────┬─────────────────────────────────────┬────────────┘
           ▼                                     ▼
┌──────────────────────┐             ┌────────────────────────┐
│    HAS COVERAGE      │             │     NO COVERAGE        │
│ "When did you last   │             │ "Are you working?      │
│  review your plan?"  │             │  You might qualify     │
└──────────┬───────────┘             │  for FREE coverage"    │
           │                         └───────────┬────────────┘
           ▼                                     ▼
┌─────────────────────────────────────────────────────────────┐
│                         PITCH                                │
│  "Want me to connect you with someone who can verify        │
│   your eligibility? Takes about 10 minutes."                │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                       TRANSFER                               │
│  "Awesome, connecting you now..."                            │
│  [Call transferred to licensed agent]                        │
└─────────────────────────────────────────────────────────────┘
```

## 🎭 Emotional Handling

### Angry User Flow
```
User: "Why the f*** are you calling me?!"

Agent (Style: CALM): 
"Whoa, hey, I'm really sorry. I can tell I caught you at a 
bad time. Look, I'm not trying to sell you anything. We just 
got a notification about your coverage. If you're all set, 
I'm gone. But if there's any chance you're missing out on 
something, I want to help. Up to you."

[If still angry after 2 attempts → graceful exit]
```

### Skeptical User Flow
```
User: "How do I know this isn't a scam?"

Agent (Style: CONVINCING):
"No, totally fair to be skeptical - there's a lot of scammy 
stuff out there. We're not asking for money or credit card 
or anything. It's literally just a free eligibility check 
for government subsidies. Totally legit."
```

## 📈 Metrics

Prometheus metrics available at `/metrics`:
- `voice_agent_calls_total` - Total calls by outcome
- `voice_agent_turns_total` - Conversation turns by stage
- `voice_agent_latency_seconds` - Response latency histogram
- `voice_agent_errors_total` - Errors by type

## 🔍 Debugging

### View Logs
```bash
docker-compose logs -f gateway
```

### Test TTS Styles
```bash
# Calm style
curl -X POST http://localhost:8001/tts_wav \
  -H "Content-Type: application/json" \
  -d '{"text": "I understand, and I apologize.", "style": "calm"}' \
  -o calm.wav

# Firm style  
curl -X POST http://localhost:8001/tts_wav \
  -H "Content-Type: application/json" \
  -d '{"text": "Quick question - do you have insurance?", "style": "firm"}' \
  -o firm.wav
```

### Test Intent Detection
```bash
curl -X POST http://localhost:8000/debug/intent \
  -H "Content-Type: application/json" \
  -d '{"text": "I already have an agent helping me"}'
```

## 🚀 Production Deployment

### AWS ECS Setup
1. Push images to ECR
2. Deploy LLM on g4dn.xlarge (GPU)
3. Deploy STT/TTS/Gateway on Fargate
4. Configure ALB with WebSocket support
5. Set up CloudWatch logging

### Scaling
- 1 g4dn.xlarge handles ~50 concurrent LLM requests
- Fargate auto-scales based on CPU/memory
- Redis for distributed state (optional)

## 📝 License

Proprietary - Endeavor Health Services
