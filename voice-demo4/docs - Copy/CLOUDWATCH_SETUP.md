# CloudWatch Integration Guide for Voice Agent

## Overview

This guide explains how to use AWS CloudWatch with the Voice Agent to monitor API calls, track latency, identify failures, and debug issues.

## Log Format

All logs are output in JSON format (when `LOG_FORMAT=json` or in production), making them perfect for CloudWatch Logs Insights queries.

### Sample Log Entry

```json
{  "timestamp": "2026-01-05T14:30:45.123Z",  "level": "INFO",  "logger": "app.services.llm",  "message": "LLM API call completed",  "call_id": "abc12345-def6-7890-ghij-klmnopqrstuv",  "trace_id": "abc12345",  "api": "LLM",  "endpoint": "/api/generate",  "event": "api_call_end",  "success": true,  "latency_ms": 1234.56,  "start_ts": "2026-01-05T14:30:44.000Z",  "end_ts": "2026-01-05T14:30:45.123Z",  "model": "llama3.1:8b-instruct-q4_K_M",  "token_count": 45}
```

## Setting Up CloudWatch

### 1. ECS/Fargate Configuration

For ECS tasks, logs are automatically sent to CloudWatch. Configure in your task definition:

```json
{  "containerDefinitions": [    {      "name": "voice-agent",      "logConfiguration": {        "logDriver": "awslogs",        "options": {          "awslogs-group": "/ecs/voice-agent",          "awslogs-region": "us-east-1",          "awslogs-stream-prefix": "ecs"        }      }    }  ]}
```

### 2. Create Log Group

```bash
aws logs create-log-group --log-group-name /ecs/voice-agentaws logs put-retention-policy --log-group-name /ecs/voice-agent --retention-in-days 30
```

### 3. Environment Variables

Set in your task definition or docker-compose:

```yaml
environment:  - LOG_FORMAT=json  - LOG_LEVEL=INFO  - ENV=production
```

## CloudWatch Logs Insights Queries

### Query 1: Find All Failed API Calls

```sql
fields @timestamp, api, endpoint, error, error_type, latency_ms, call_id| filter event = "api_call_end" and success = false| sort @timestamp desc| limit 100
```

### Query 2: API Latency by Service

```sql
fields @timestamp, api, latency_ms| filter event = "api_call_end" and success = true| stats avg(latency_ms) as avg_latency,         max(latency_ms) as max_latency,         min(latency_ms) as min_latency,        count(*) as call_count  by api
```

### Query 3: LLM Performance Over Time

```sql
fields @timestamp, latency_ms| filter api = "LLM" and event = "api_call_end"| stats avg(latency_ms) as avg_latency by bin(5m)
```

### Query 4: Turn-Level Latency Breakdown

```sql
fields @timestamp, call_id, stt_latency_ms, brain_latency_ms, tts_latency_ms, total_turn_latency_ms| filter api = "TURN_PROCESSING"| sort @timestamp desc| limit 50
```

### Query 5: Time to First Audio (Key UX Metric)

```sql
fields @timestamp, call_id, latency_ms as time_to_first_audio_ms| filter api = "LLM_STREAMING" and event = "api_call_end"| stats avg(latency_ms) as avg_ttfa,         pct(latency_ms, 50) as p50_ttfa,        pct(latency_ms, 95) as p95_ttfa,        pct(latency_ms, 99) as p99_ttfa  by bin(1h)
```

### Query 6: Error Rate by API

```sql
fields api| filter event = "api_call_end"| stats sum(case when success = true then 1 else 0 end) as successes,        sum(case when success = false then 1 else 0 end) as failures,        sum(case when success = false then 1 else 0 end) * 100.0 / count(*) as error_rate  by api
```

### Query 7: Call Flow Analysis

```sql
fields @timestamp, @message| filter call_id = "YOUR-CALL-ID-HERE"| sort @timestamp asc
```

### Query 8: Circuit Breaker Events

```sql
fields @timestamp, @message, state| filter @message like /Circuit breaker/| sort @timestamp desc| limit 100
```

### Query 9: Barge-in Analysis

```sql
fields @timestamp, call_id, rms| filter @message like /BARGE-IN/| stats count(*) as barge_in_count by bin(1h)
```

### Query 10: Call Duration and Outcome

```sql
fields @timestamp, call_id, duration, reason| filter @message like /Call ended/| parse @message "duration=*s" as duration_sec| stats avg(duration_sec) as avg_duration,        count(*) as total_calls  by reason
```

## CloudWatch Metrics

### Custom Metrics via Prometheus

The app exports Prometheus metrics at `/metrics`. You can use CloudWatch Container Insights or a Prometheus-to-CloudWatch exporter.

Key metrics:

-   `voice_agent_calls_total` - Total calls by direction and outcome
-   `voice_agent_turn_latency_seconds` - End-to-end turn latency
-   `voice_agent_llm_latency_seconds` - LLM inference latency
-   `voice_agent_stt_latency_seconds` - Speech-to-text latency
-   `voice_agent_tts_latency_seconds` - Text-to-speech latency
-   `voice_agent_time_to_first_audio_seconds` - Time from turn end to first audio
-   `voice_agent_errors_total` - Error count by service and type
-   `voice_agent_circuit_breaker_state` - Circuit breaker state (0=closed, 1=open, 2=half-open)

## CloudWatch Alarms

### Alarm 1: High Error Rate

```bash
aws cloudwatch put-metric-alarm   --alarm-name "VoiceAgent-HighErrorRate"   --alarm-description "API error rate above 5%"   --metric-name "voice_agent_errors_total"   --namespace "VoiceAgent"   --statistic Sum   --period 300   --threshold 10   --comparison-operator GreaterThanThreshold   --evaluation-periods 2   --alarm-actions arn:aws:sns:us-east-1:ACCOUNT:alerts
```

### Alarm 2: High Latency

```bash
aws cloudwatch put-metric-alarm   --alarm-name "VoiceAgent-HighLatency"   --alarm-description "P95 turn latency above 3 seconds"   --metric-name "voice_agent_turn_latency_seconds"   --namespace "VoiceAgent"   --extended-statistic p95   --period 300   --threshold 3.0   --comparison-operator GreaterThanThreshold   --evaluation-periods 2   --alarm-actions arn:aws:sns:us-east-1:ACCOUNT:alerts
```

### Alarm 3: Circuit Breaker Open

Create a metric filter for circuit breaker events:

```bash
aws logs put-metric-filter   --log-group-name /ecs/voice-agent   --filter-name CircuitBreakerOpen   --filter-pattern '{ $.message = "*Circuit breaker opened*" }'   --metric-transformations     metricName=CircuitBreakerOpenEvents,metricNamespace=VoiceAgent,metricValue=1aws cloudwatch put-metric-alarm   --alarm-name "VoiceAgent-CircuitBreakerOpen"   --alarm-description "Circuit breaker has opened"   --metric-name "CircuitBreakerOpenEvents"   --namespace "VoiceAgent"   --statistic Sum   --period 60   --threshold 1   --comparison-operator GreaterThanOrEqualToThreshold   --evaluation-periods 1   --alarm-actions arn:aws:sns:us-east-1:ACCOUNT:alerts
```

## CloudWatch Dashboard

Create a dashboard with these widgets:

### Widget 1: API Latency (Line Chart)

```sql
fields @timestamp, api, latency_ms| filter event = "api_call_end"| stats avg(latency_ms) by api, bin(5m)
```

### Widget 2: Error Rate (Line Chart)

```sql
fields @timestamp| filter event = "api_call_end"| stats sum(case when success = false then 1 else 0 end) * 100.0 / count(*) as error_rate   by bin(5m)
```

### Widget 3: Active Calls (Number)

Use the `/healthz` endpoint health check or Prometheus gauge.

### Widget 4: Call Outcomes (Pie Chart)

```sql
fields reason| filter @message like /Call ended/| stats count(*) by reason
```

## Log Field Reference

Field

Description

Example

`timestamp`

ISO8601 timestamp with milliseconds

`2026-01-05T14:30:45.123Z`

`level`

Log level

`INFO`, `WARNING`, `ERROR`

`call_id`

Unique call identifier

`abc12345-...`

`trace_id`

Trace ID for distributed tracing

`abc12345`

`api`

API service name

`LLM`, `STT`, `TTS`, `MSSQL`, `TWILIO`

`endpoint`

API endpoint

`/api/generate`

`event`

Event type

`api_call_start`, `api_call_end`

`success`

Whether call succeeded

`true`, `false`

`latency_ms`

Call latency in milliseconds

`1234.56`

`start_ts`

Call start timestamp

ISO8601

`end_ts`

Call end timestamp

ISO8601

`error`

Error message (if failed)

`Connection timeout`

`error_type`

Error type/class

`TimeoutException`

## Troubleshooting

### Finding Slow Calls

```sql
fields @timestamp, api, endpoint, latency_ms, call_id| filter event = "api_call_end" and latency_ms > 2000| sort latency_ms desc| limit 50
```

### Tracing a Specific Call

```sql
fields @timestamp, level, @message| filter call_id = "YOUR-CALL-ID"| sort @timestamp asc
```

### Finding LLM Failures

```sql
fields @timestamp, error, error_type, model, latency_ms| filter api = "LLM" and success = false| sort @timestamp desc| limit 100
```

### Analyzing STT Performance

```sql
fields @timestamp, latency_ms, audio_bytes, text_length| filter api = "STT" and event = "api_call_end"| stats avg(latency_ms) as avg_stt_ms,        avg(audio_bytes) as avg_audio_size,        avg(text_length) as avg_text_len  by bin(1h)
```

## Best Practices

1.  **Use structured queries**: The JSON log format enables powerful queries
2.  **Set up dashboards**: Create real-time dashboards for key metrics
3.  **Configure alarms**: Set up alarms before issues become problems
4.  **Use retention policies**: Keep logs for 30 days minimum for debugging
5.  **Enable X-Ray**: Consider AWS X-Ray for distributed tracing across services
6.  **Export to S3**: Archive logs to S3 for long-term analysis

## Cost Optimization

1.  **Log Level**: Use `LOG_LEVEL=INFO` in production (not DEBUG)
2.  **Retention**: Set appropriate retention periods (30 days recommended)
3.  **Metric Filters**: Use CloudWatch metric filters instead of ingesting all logs as metrics
4.  **Sampling**: Consider sampling for high-volume metrics