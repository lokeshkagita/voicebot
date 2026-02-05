# Latency Optimizations Runbook

## Overview

This document describes the latency optimizations implemented in the voice agent system.

**Target:** Reduce P95 "turn-end → first audio" from ~4500ms to <1500ms

**Key Changes:**
1. LLM Streaming - Start TTS while LLM generates
2. TTS Streaming - Play audio while later sentences synthesize
3. Filler Audio - Reduce perceived silence
4. Reduced VAD Threshold - Faster turn detection
5. In-Memory STT - Eliminate disk I/O

---

## Feature Flags

All optimizations can be toggled via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_LLM_STREAMING` | `true` | Stream LLM tokens sentence-by-sentence |
| `ENABLE_TTS_STREAMING` | `true` | Stream TTS audio sentence-by-sentence |
| `ENABLE_FILLER_AUDIO` | `true` | Play filler audio during processing |
| `ENABLE_PRECACHED_GREETING` | `true` | Use pre-cached greetings |
| `FILLER_AUDIO_DELAY_MS` | `400` | Delay before playing filler |
| `FILLER_PHRASES` | `Okay...\|Got it...\|Hmm...` | Pipe-separated filler phrases |
| `VAD_SILENCE_MS` | `500` | Silence duration to end turn (was 850ms) |
| `STT_IN_MEMORY` | `true` | Use in-memory STT processing |

---

## Rollback Procedure

### Quick Disable (No Restart Required)

Set environment variables to disable streaming:

```bash
# Disable all optimizations
export ENABLE_LLM_STREAMING=false
export ENABLE_TTS_STREAMING=false
export ENABLE_FILLER_AUDIO=false
export ENABLE_PRECACHED_GREETING=false
export VAD_SILENCE_MS=850  # Original value
```

### Full Rollback

1. Switch to the baseline branch:
```bash
git checkout master  # or main
```

2. Rebuild and deploy:
```bash
docker-compose build gateway
docker-compose up -d gateway
```

---

## Monitoring

### Key Metrics

Watch these Prometheus metrics to verify improvements:

1. **Time to First Audio** (primary UX metric)
   - Metric: `voice_agent_time_to_first_audio_seconds`
   - Target: P95 < 1.5s

2. **LLM Time to First Token**
   - Metric: `voice_agent_llm_ttft_seconds`
   - Target: P50 < 500ms

3. **Pipeline Stage Latencies**
   - Metric: `voice_agent_pipeline_stage_seconds`
   - Labels: `stage=stt`, `stage=llm_first`, `stage=tts_first`, `stage=total`

4. **Filler Audio Usage**
   - Metric: `voice_agent_filler_audio_played_total`
   - Indicates how often users experience delays

5. **Barge-In Events**
   - Metric: `voice_agent_barge_in_total`
   - High values may indicate latency issues

### Grafana Dashboard Queries

```promql
# P95 Time to First Audio
histogram_quantile(0.95, rate(voice_agent_time_to_first_audio_seconds_bucket[5m]))

# P50 LLM TTFT
histogram_quantile(0.50, rate(voice_agent_llm_ttft_seconds_bucket[5m]))

# Filler audio rate
rate(voice_agent_filler_audio_played_total[5m])
```

---

## Benchmarking

### Running Benchmarks

```bash
# Basic benchmark
python scripts/benchmark_latency.py --runs 10

# With streaming comparison
python scripts/benchmark_latency.py --runs 20 --streaming

# Save results to file
python scripts/benchmark_latency.py --runs 10 --output results.json
```

### Expected Results

| Component | Baseline | Optimized | Improvement |
|-----------|----------|-----------|-------------|
| VAD Wait | 850ms | 500ms | -350ms |
| STT | 1500ms | 1200ms* | -300ms |
| LLM (blocking) | 1500ms | N/A | N/A |
| LLM (streaming TTFT) | N/A | 400ms | -1100ms |
| TTS (first sentence) | 400ms | 200ms | -200ms |
| **Total Pipeline** | **4250ms** | **<1500ms** | **>60%** |

*STT improvement from in-memory processing

---

## Troubleshooting

### High TTFT Despite Streaming

1. Check if streaming is enabled:
   ```python
   print(settings.enable_llm_streaming)  # Should be True
   ```

2. Verify LLM service supports streaming:
   ```bash
   curl -X POST http://llm:11434/api/generate \
     -d '{"model":"llama3.1:8b-instruct-q4_K_M","prompt":"test","stream":true}'
   ```

3. Check logs for streaming errors:
   ```bash
   docker logs voiceagent-gateway 2>&1 | grep -i stream
   ```

### Filler Audio Not Playing

1. Check if filler is enabled:
   ```python
   print(settings.enable_filler_audio)  # Should be True
   ```

2. Verify TTS warmup completed:
   ```bash
   docker logs voiceagent-gateway 2>&1 | grep -i warmup
   ```

3. Check filler cache:
   ```python
   print(len(app_state.tts_client._filler_cache))  # Should be > 0
   ```

### High Barge-In Rate

1. Reduce echo block time:
   ```bash
   export ECHO_BLOCK_MS=1200  # Default is 1400
   ```

2. Increase barge-in RMS threshold:
   ```bash
   export BARGEIN_RMS_BOOST=500  # Default is 350
   ```

---

## Architecture Changes

### Before (Blocking Pipeline)

```
User → VAD (850ms) → STT (1500ms) → LLM (1500ms) → TTS (400ms) → User
       Total: ~4250ms
```

### After (Streaming Pipeline)

```
User → VAD (500ms) → STT (1200ms) → LLM streams → TTS streams → User
                                    ↓             ↓
                                    First token   First audio
                                    (~400ms)      (~200ms after)
       
       Total to first audio: ~1200ms + 400ms + 200ms = ~1800ms
       (Filler audio at 400ms if needed)
```

---

## Files Changed

| File | Changes |
|------|---------|
| `app/config.py` | Added feature flags, reduced VAD thresholds |
| `app/services/llm.py` | Added `generate_streaming()` method |
| `app/services/speech.py` | Added streaming TTS, filler cache, warmup |
| `app/handlers/streaming_handler.py` | New optimized handler |
| `app/main.py` | Handler selection, warmup orchestration |
| `app/utils/metrics.py` | New pipeline metrics |
| `services/stt/app.py` | Added `/stt_bytes` in-memory endpoint |
| `services/tts/app.py` | Added `/tts_stream` endpoint |
| `scripts/benchmark_latency.py` | Latency benchmark tool |

---

## Canary Deployment

For gradual rollout:

1. Deploy to staging with all flags enabled
2. Run benchmark suite
3. If P95 < 1.5s, proceed to canary (2% traffic)
4. Monitor for 30 minutes
5. If stable, ramp to 25% → 50% → 100%

### Automatic Rollback Triggers

- P95 latency regression > 10%
- Error rate > 1%
- Accuracy drop > 2% (if monitored)

---

## Contact

For questions or issues with these optimizations, check:
1. Logs: `docker logs voiceagent-gateway`
2. Metrics: Grafana dashboard
3. Benchmark: `python scripts/benchmark_latency.py`

