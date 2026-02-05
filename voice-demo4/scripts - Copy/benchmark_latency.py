#!/usr/bin/env python3
"""
Latency Benchmark Script for Voice Agent

This script measures the end-to-end latency of each pipeline component:
- STT latency
- LLM latency (blocking vs streaming)
- TTS latency (blocking vs streaming)
- Full pipeline latency

Usage:
    python scripts/benchmark_latency.py [--runs N] [--streaming]

Requirements:
    - Services running (stt, tts, llm)
    - pip install httpx asyncio
"""

import asyncio
import argparse
import time
import statistics
import json
from typing import List, Dict, Any
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx


# Default service URLs (match docker-compose)
STT_URL = os.getenv("STT_URL", "http://localhost:8002/stt")
TTS_URL = os.getenv("TTS_URL", "http://localhost:8001/tts_ulaw")
LLM_URL = os.getenv("LLM_URL", "http://localhost:11434/api/generate")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b-instruct-q4_K_M")


# Test data
SAMPLE_PROMPTS = [
    "Hello, how can I help you today?",
    "Do you currently have health insurance?",
    "I'd like to check if you qualify for any savings on your coverage.",
    "Great, let me connect you with a specialist who can verify your eligibility.",
]

SAMPLE_AUDIO_DURATION_MS = 2000  # Simulated audio duration


async def benchmark_stt(client: httpx.AsyncClient, runs: int = 5) -> Dict[str, float]:
    """Benchmark STT service."""
    print("\n📝 Benchmarking STT...")
    
    # Create a simple test WAV file in memory
    import wave
    import io
    import struct
    
    # Generate 2 seconds of silence (16kHz, 16-bit mono)
    sample_rate = 16000
    duration_sec = 2
    samples = [0] * (sample_rate * duration_sec)
    
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(struct.pack(f'{len(samples)}h', *samples))
    
    wav_bytes = wav_buffer.getvalue()
    
    latencies = []
    
    for i in range(runs):
        try:
            start = time.perf_counter()
            response = await client.post(
                STT_URL,
                files={"file": ("test.wav", wav_bytes, "audio/wav")}
            )
            response.raise_for_status()
            duration = (time.perf_counter() - start) * 1000
            latencies.append(duration)
            print(f"  Run {i+1}: {duration:.0f}ms")
        except Exception as e:
            print(f"  Run {i+1}: FAILED - {e}")
    
    if latencies:
        return {
            "p50": statistics.median(latencies),
            "p95": sorted(latencies)[int(len(latencies) * 0.95)] if len(latencies) >= 20 else max(latencies),
            "mean": statistics.mean(latencies),
            "min": min(latencies),
            "max": max(latencies),
            "runs": len(latencies)
        }
    return {}


async def benchmark_llm_blocking(client: httpx.AsyncClient, runs: int = 5) -> Dict[str, float]:
    """Benchmark LLM service (blocking mode)."""
    print("\n🧠 Benchmarking LLM (blocking)...")
    
    latencies = []
    
    for i in range(runs):
        prompt = SAMPLE_PROMPTS[i % len(SAMPLE_PROMPTS)]
        payload = {
            "model": LLM_MODEL,
            "prompt": f"Respond briefly to: {prompt}",
            "stream": False,
            "options": {"num_predict": 50, "temperature": 0.7}
        }
        
        try:
            start = time.perf_counter()
            response = await client.post(LLM_URL, json=payload, timeout=30)
            response.raise_for_status()
            duration = (time.perf_counter() - start) * 1000
            latencies.append(duration)
            result = response.json().get("response", "")[:50]
            print(f"  Run {i+1}: {duration:.0f}ms - '{result}...'")
        except Exception as e:
            print(f"  Run {i+1}: FAILED - {e}")
    
    if latencies:
        return {
            "p50": statistics.median(latencies),
            "p95": sorted(latencies)[int(len(latencies) * 0.95)] if len(latencies) >= 20 else max(latencies),
            "mean": statistics.mean(latencies),
            "min": min(latencies),
            "max": max(latencies),
            "runs": len(latencies)
        }
    return {}


async def benchmark_llm_streaming(client: httpx.AsyncClient, runs: int = 5) -> Dict[str, float]:
    """Benchmark LLM service (streaming mode) - measures time to first token."""
    print("\n🧠 Benchmarking LLM (streaming - time to first token)...")
    
    ttft_latencies = []  # Time to first token
    total_latencies = []
    
    for i in range(runs):
        prompt = SAMPLE_PROMPTS[i % len(SAMPLE_PROMPTS)]
        payload = {
            "model": LLM_MODEL,
            "prompt": f"Respond briefly to: {prompt}",
            "stream": True,
            "options": {"num_predict": 50, "temperature": 0.7}
        }
        
        try:
            start = time.perf_counter()
            first_token_time = None
            
            async with client.stream("POST", LLM_URL, json=payload, timeout=30) as response:
                async for line in response.aiter_lines():
                    if line and first_token_time is None:
                        try:
                            data = json.loads(line)
                            if data.get("response"):
                                first_token_time = time.perf_counter()
                        except:
                            pass
            
            total_time = (time.perf_counter() - start) * 1000
            total_latencies.append(total_time)
            
            if first_token_time:
                ttft = (first_token_time - start) * 1000
                ttft_latencies.append(ttft)
                print(f"  Run {i+1}: TTFT={ttft:.0f}ms, Total={total_time:.0f}ms")
            else:
                print(f"  Run {i+1}: Total={total_time:.0f}ms (no tokens)")
                
        except Exception as e:
            print(f"  Run {i+1}: FAILED - {e}")
    
    result = {}
    if ttft_latencies:
        result["ttft_p50"] = statistics.median(ttft_latencies)
        result["ttft_mean"] = statistics.mean(ttft_latencies)
    if total_latencies:
        result["total_p50"] = statistics.median(total_latencies)
        result["total_mean"] = statistics.mean(total_latencies)
    result["runs"] = len(total_latencies)
    
    return result


async def benchmark_tts(client: httpx.AsyncClient, runs: int = 5) -> Dict[str, float]:
    """Benchmark TTS service."""
    print("\n🔊 Benchmarking TTS...")
    
    latencies = []
    
    for i in range(runs):
        text = SAMPLE_PROMPTS[i % len(SAMPLE_PROMPTS)]
        
        try:
            start = time.perf_counter()
            response = await client.post(
                TTS_URL,
                json={"text": text, "style": "neutral"}
            )
            response.raise_for_status()
            duration = (time.perf_counter() - start) * 1000
            audio_size = len(response.content)
            audio_duration = audio_size / 8  # μ-law at 8kHz = 8 bytes/ms
            latencies.append(duration)
            print(f"  Run {i+1}: {duration:.0f}ms -> {audio_duration:.0f}ms audio")
        except Exception as e:
            print(f"  Run {i+1}: FAILED - {e}")
    
    if latencies:
        return {
            "p50": statistics.median(latencies),
            "p95": sorted(latencies)[int(len(latencies) * 0.95)] if len(latencies) >= 20 else max(latencies),
            "mean": statistics.mean(latencies),
            "min": min(latencies),
            "max": max(latencies),
            "runs": len(latencies)
        }
    return {}


async def run_benchmark(runs: int = 5, streaming: bool = True):
    """Run full benchmark suite."""
    print("=" * 60)
    print("Voice Agent Latency Benchmark")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  STT_URL: {STT_URL}")
    print(f"  TTS_URL: {TTS_URL}")
    print(f"  LLM_URL: {LLM_URL}")
    print(f"  LLM_MODEL: {LLM_MODEL}")
    print(f"  Runs per test: {runs}")
    print(f"  Streaming mode: {streaming}")
    
    async with httpx.AsyncClient(timeout=60) as client:
        results = {}
        
        # Warmup
        print("\n🔥 Warming up services...")
        try:
            await client.post(TTS_URL, json={"text": "warmup", "style": "neutral"}, timeout=10)
            await client.post(LLM_URL, json={"model": LLM_MODEL, "prompt": "hi", "stream": False, "options": {"num_predict": 1}}, timeout=30)
        except Exception as e:
            print(f"  Warmup warning: {e}")
        
        # STT Benchmark
        results["stt"] = await benchmark_stt(client, runs)
        
        # LLM Benchmark
        results["llm_blocking"] = await benchmark_llm_blocking(client, runs)
        
        if streaming:
            results["llm_streaming"] = await benchmark_llm_streaming(client, runs)
        
        # TTS Benchmark
        results["tts"] = await benchmark_tts(client, runs)
        
        # Summary
        print("\n" + "=" * 60)
        print("📊 SUMMARY")
        print("=" * 60)
        
        if results.get("stt"):
            print(f"\nSTT:")
            print(f"  P50: {results['stt']['p50']:.0f}ms")
            print(f"  Mean: {results['stt']['mean']:.0f}ms")
        
        if results.get("llm_blocking"):
            print(f"\nLLM (blocking):")
            print(f"  P50: {results['llm_blocking']['p50']:.0f}ms")
            print(f"  Mean: {results['llm_blocking']['mean']:.0f}ms")
        
        if results.get("llm_streaming"):
            print(f"\nLLM (streaming):")
            print(f"  TTFT P50: {results['llm_streaming'].get('ttft_p50', 'N/A'):.0f}ms")
            print(f"  TTFT Mean: {results['llm_streaming'].get('ttft_mean', 'N/A'):.0f}ms")
        
        if results.get("tts"):
            print(f"\nTTS:")
            print(f"  P50: {results['tts']['p50']:.0f}ms")
            print(f"  Mean: {results['tts']['mean']:.0f}ms")
        
        # Estimated full pipeline
        if all(k in results for k in ["stt", "llm_blocking", "tts"]):
            baseline = (
                results["stt"]["mean"] + 
                results["llm_blocking"]["mean"] + 
                results["tts"]["mean"] + 
                500  # VAD silence (500ms optimized)
            )
            print(f"\n📈 ESTIMATED PIPELINE LATENCY:")
            print(f"  Blocking mode: {baseline:.0f}ms")
            
            if results.get("llm_streaming"):
                optimized = (
                    results["stt"]["mean"] + 
                    results["llm_streaming"].get("ttft_mean", results["llm_streaming"].get("total_mean", 0)) + 
                    results["tts"]["mean"] * 0.5 +  # First sentence only
                    500  # VAD silence
                )
                print(f"  Streaming mode: {optimized:.0f}ms (estimated)")
                print(f"  Improvement: {(1 - optimized/baseline) * 100:.0f}% reduction")
        
        print("\n" + "=" * 60)
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark voice agent latency")
    parser.add_argument("--runs", type=int, default=5, help="Number of runs per test")
    parser.add_argument("--streaming", action="store_true", default=True, help="Include streaming benchmarks")
    parser.add_argument("--output", type=str, help="Output JSON file for results")
    args = parser.parse_args()
    
    results = asyncio.run(run_benchmark(args.runs, args.streaming))
    
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()

